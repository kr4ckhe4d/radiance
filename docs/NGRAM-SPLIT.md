# Splitting Qwen4-35B-A3B's n-gram table (research, branch `ngram-split`)

Goal: keep the 19.07 GiB PLE n-gram table of `qwen4-35b-a3b-iq6r-mtp-ple8.rad` out of locked host RAM on a
30 GB PC (RX 9070 XT 16 GB + R9700 32 GB) without the prefill cost of reading it from the container on disk.
Measured on that PC on 2026-12-10 with Radiance 2.8.0 (`stilldeadcode/radiance:latest`). Scripts and raw output:
[tools/ngram-research/](../tools/ngram-research/).

## What the table is

From the container's metadata (`rad-info --meta`, `--planes '*ple*'`):

- One layer (`blk.1.ple_ngram.weight`), 20,480,458,752 bytes of E4M3, rows of 2048 entries split over 16 heads
  of 128, so **160,003,584 rows of 128 bytes**. `ple_vocab_sizes` are 16 primes around 10,000,000 and
  `ple_offsets` put each head in its own 10M-row region.
- Heads 0-7 hash the last two tokens, heads 8-15 the last three (`ple_mult`, [ref_ngram.cpp](../libref/ref_ngram.cpp)):
  `id[h] = (t0*m0 ^ t1*m1 [^ t2*m2]) % vocab[h] + offset[h]`. All eight heads of one order are keyed by the same
  n-gram, so an n-gram's rows cost 8 x 128 B = 1 KiB, and which rows are hot follows n-gram frequency.
- Each token reads 16 rows. The result is `[T, 2048]` bf16 (4 KiB a token) and everything after it is device work.

## How Radiance reads it today

- `ngram-placement: ram` copies it into pinned host memory and the **device kernel** `embed_lookup_q_bf16`
  ([libgeneric/gen_model_bf16.hip](../libgeneric/gen_model_bf16.hip)) reads rows over PCIe. This is the fast
  case (prefill ~8,500 tok/s at 8K-60K on the R9700 alone), but it locks 19 GiB.
- `vram` would put it in VRAM, but `card_holds` ([engine_bringup.cpp](../core/engine_bringup.cpp)) wants the
  whole table on **every** card. Under `tp: 2` that includes the 16 GB 9070 XT, so it can never fit. (Radiance's
  error text "embed_lookup_q has host kernels only" is a fixed message; the device kernel exists and serves `ram`.)
- `disk` keeps it in the container and the **host** gather ([libavx/avx_ngram.cpp](../libavx/avx_ngram.cpp))
  reads missed rows with O_DIRECT through io_uring into an 80 MiB row cache. `disk=DIR` does the same from a
  copy of only the table, `DIR/ngram-<id>.bin`, filled once from the container.

## Measurements

### Where the disk time goes: the SSD, not the code

Random O_DIRECT 512-byte reads ([randread.py](../tools/ngram-research/randread.py), 8 s each), the access pattern
the disk gather uses:

| drive | 1 in flight | 32 in flight |
|---|---|---|
| SATA, Crucial BX500 (`/`, holds the `.rad`), over the table's 19 GiB | 4,544 reads/s | 24,368 reads/s |
| NVMe, Samsung 990 PRO (`/mnt/fast`), over 19 GiB of a GGUF | 14,608 reads/s | 392,472 reads/s |

The BX500 has no DRAM cache, so scattered reads over 19 GiB are slow. A ~118K-token prompt needs roughly a
million row reads (below), which is the 72-74 s measured on both one card and two. From the NVMe the same reads
take a few seconds, so prefill should approach the pinned-RAM case.

### How lookups spread over the table: no useful hot set

[sim.py](../tools/ngram-research/sim.py) hashes real token streams (Qwen4 tokenizer via `llama-tokenize`) with the
container's constants. Calibration: wikitext-2 train + llama.cpp C++, 4.3M tokens (0.86M distinct bigrams, 1.91M
trigrams). Held-out: four other texts. "First-time" = the row has not been read earlier in that text, so even a
perfect per-request cache must fetch it; a static hot set holds the calibration's most frequent n-grams.

| held-out text | tokens | rows read for the first time | with a 256 MiB hot set | with 2 GiB | with all 2.6 GiB of calibration n-grams |
|---|---|---|---|---|---|
| wikitext-2 test (prose) | 297K | 55.0% of lookups | 45.3% | 38.0% | 35.1% |
| Radiance core C++ | 412K | 31.3% | 28.7% | 27.0% | 26.0% |
| Python | 423K | 26.3% | 24.6% | 23.6% | 22.8% |
| Markdown write-ups | 265K | 36.8% | 34.4% | 32.9% | 31.8% |

So a prompt token needs 4-9 rows the engine has never read, and a hot set of common n-grams removes only a
quarter to a third of them on prose and less on code: the long tail of rare n-grams is most of the reads. **A
partial VRAM cache of hot rows is not worth building**; what helps is having all rows on fast memory.

### Free memory under `tp: 2`

Radiance budgets every rank as the smallest card (`card total 15.92 GiB` on both ranks), and Qwen4 shards its
experts evenly, so with the served config (128K, bf16 KV, `host-pool-mib: 6656`) the R9700 uses 14.8 of its
31.9 GiB: **about 17 GiB of VRAM idle**, 89% of the table. The 9070 XT is full.

## Options

| option | RAM locked | VRAM | code | expected prefill (~118K prompt) |
|---|---|---|---|---|
| today: `disk` from the SATA `.rad` | 9.4 GiB (tp 2) | - | none | 72 s |
| A. `disk=DIR` on the NVMe | same | - | none (and the shim mounts DIR) | near GPU-bound, ~15-20 s (to measure) |
| B. split: R9700 VRAM + pinned RAM tail | +2-3 GiB | 17 GiB on the R9700 | arch, placement, TP | GPU-bound |
| C. split: R9700 VRAM + NVMe tail | same | 17 GiB on the R9700 | B plus a mixed host/device gather | GPU-bound |
| D. hot-row cache in VRAM | same | 0.25-2 GiB | arch, placement, a cache | little better than today (table above) |
| E. 4-bit table (9.5 GiB) | same | 9.5 GiB a card, or B's split | new encoding, kernels, re-export; quality unknown | - |

**A** costs 19 GiB on the NVMe (25 GB free there now) and no code. It answers how much of the gap is the drive, and
it is the baseline a split must beat.

**B** is the real split. Sketch:

1. *Model (arch/qwen4exp_fp8/rad_block_ple.h).* Map the table as two weights, rows `[0, K)` and `[K, N)` (a
   row range of the one plane; `map_concat_shards` already maps pieces). Issue `embed_lookup_q` twice into two
   `[T, 2048]` buffers, the second with `vocab_off = K`, and add them. The kernel already writes a zero row for an
   id outside `[vocab_off, vocab_off + n_vocab)`, and `x + 0` is exact in bf16, so the sum is bit-identical to
   one gather; no kernel changes.
2. *Placement (core/engine_bringup.cpp, core/place/planner.cpp).* `is_ngram_table` gives both pieces one
   placement. Add a per-piece placement (say `ngram-placement: split=K` or `ngram-vram-mib`): the low piece is a
   static VRAM weight, the high one goes to `ram` (pinned, read by the same device kernel).
3. *Two cards.* Only the R9700 has room. The PLE layer is replicated today ("no collective"); the simplest exact
   form gives rank 1 both pieces and rank 0 neither, then sums `e` over the ranks with the existing all-reduce
   (rank 0 contributes zeros): 4 KiB a token, about 8 MiB for a 2,048-token prefill chunk over the cards' peer link
   (Radiance reports "the 2 cards reach each other's memory directly"). The alternative, rank 0 reading rank 1's
   VRAM through a peer mapping, avoids the all-reduce but needs a cross-rank weight pointer the planner does not
   have. Rank 1's VRAM budget must be raised by the low piece (today both ranks get the small card's budget).
4. *One card.* The R9700 alone has no idle VRAM at 128K; a split there trades experts or KV for table rows.
   Not a target.

Open questions for B: whether `declare` can differ per rank for a replicated layer (the budget code says
"declare runs per rank"), how the step's host-domain `ids` reach a device gather on rank 1 only, and how
`ngram_gather_to_host` and the row prefetcher (`core/runtime/rowprefetch.h`) treat two pieces.

## Building

The published image has no compiler. `docker/build.sh` builds ROCm 10.1's dev image, a patched libLLVM (VOPD
pairing), then Radiance; device kernels take 2-3 GB each under hipcc. That is hours on this PC (30 GB RAM); the
LAN box (5950X, 60 GB) can build it with `docker/build.sh -s <host>`. Option B touches only C++ in `core/` and
`arch/`, no device kernels, so a prototype could rebuild just those against the dev image.

## Recommendation

1. Try **A** first: copy the table to the NVMe (`ngram-placement: disk=/mnt/fast/radiance-ngram`, the shim mounting
   that directory) and measure prefill and decode at 8K-118K. It needs only the user's OK for 19 GiB of NVMe space.
2. If A leaves a real gap to pinned RAM, prototype **B** on this branch, building on the LAN box.
3. Drop **D**: the n-gram distribution has no hot set worth the VRAM.

## Results (2026-12-10)

### A, the table on the NVMe: done, and it closes the gap

`ngram-placement: disk=/mnt/fast/radiance-ngram` (the 19.07 GiB copy filled once in 41 s), both cards, 128K:
decode 316 tok/s (253 from the SATA `.rad`), prefill ~8-10K tok/s from 8K to ~118K tokens (1.6-2K before), a
~118K prompt in 15.7 s instead of 72 s, 4 streams 620 tok/s, locked RAM unchanged at 9.4 GiB. That is the speed
the table pinned in RAM gave on one card. The router serves it.

### B, one range split between the R9700's VRAM and pinned RAM: built, does not load on this PC

Implemented on this branch (`--ngram-vram-mib N`, `--ngram-vram-card`): `DeviceBackend::table_split_alloc` reserves
one virtual range, maps the owner card's VRAM handle over the first N MiB and a coarse-grained host handle over the
rest, and grants every card access to all of it; `Engine::copy_table_split` fills it (the card's part through a
pinned staging buffer). The kernel is unchanged. The image builds and all 200 host tests pass (`ef6fa338`).

It cannot start here: granting the RX 9070 XT access fails. Standalone (`hsa_amd_vmem_*` in the same container,
ROCm 10.1):

| R9700 VRAM part | host part | 9070 XT access |
|---|---|---|
| 1-14.5 GiB | 0-0.25 GiB | ok |
| 15 GiB | 0 | refused |
| 10 GiB | 4 GiB | ok |
| 12 GiB | 4 GiB | refused |

The kernel logs `amdgpu 0000:03:00.0: validate_and_fence failed: -12` (and a WARNING from
`amdgpu_bo_release_notify`) for each refusal: on the importing card, the peer VRAM it maps (a dma-buf import) and
the coarse host memory both count against its GTT size, 15.2 GiB here (half the RAM). Every rank reads the whole
table, so the 9070 XT must map all 19.07 GiB of it whatever the split, which never fits. Peer DMA itself works
(`CONFIG_PCI_P2PDMA`, `CONFIG_HSA_AMD_P2P`, both cards on the CPU's root complex at PCIe 5.0 x16, full BARs): the
owner reads its part at 340-430 GB/s, so the import is real P2P, not a copy to system memory.

What would make it load: a larger GTT (`amdgpu.gttsize=` on the kernel command line, a reboot), or a host part made
of locked user pages (which do not count) read through a second pointer, a kernel change. Neither is worth it now:

- The 9070 XT reads the R9700's VRAM at 23-26 GB/s, the same as pinned RAM over its own link, so the split speeds up
  only rank 1's reads.
- A already reaches pinned-RAM speed, and B would lock ~4 GiB more RAM than A to free 19 GiB of NVMe.

The idea worth keeping is per-rank halves: heads 0-7 are the table's first half and heads 8-15 the second, so if each
rank gathered only its own heads (a change to how the PLE embedding is sliced under tensor parallelism), the R9700
could hold its half (9.5 GiB) in its own VRAM with no peer mapping at all, and rank 0's half could stay on disk or in
pinned RAM.
