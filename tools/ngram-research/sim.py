# n-gram lookups of Qwen4's PLE table: how concentrated are they?
import ast, sys, collections, json
EOS = 248044; M = (23703573157769, 20109073645365, 8052911324071)
def load(n): return ast.literal_eval(open(f"{sys.argv[1]}/{n}.ids").read())
def grams(toks):
    """per position (bigram key, trigram key) as upstream hashes them (EOS fills history at the start)."""
    out = []
    t1 = t2 = EOS
    for t0 in toks:
        b = (t0 * M[0]) ^ (t1 * M[1])
        c = b ^ (t2 * M[2]) if t1 != EOS else b ^ (EOS * M[2])
        out.append((b, c)); t2, t1 = (t1 if t1 != EOS else EOS), t0
    return out
cal = grams(load("cal-wiki")) + grams(load("cal-cpp"))
cb = collections.Counter(b for b, _ in cal); cc = collections.Counter(c for _, c in cal)
# one hot list over both orders: a gram's 8 rows cost 8 x 128 B = 1 KiB
ranked = sorted([(n, 0, k) for k, n in cb.items()] + [(n, 1, k) for k, n in cc.items()], reverse=True)
print(f"calibration {len(cal):,} tokens: {len(cb):,} distinct bigrams, {len(cc):,} distinct trigrams "
      f"({(len(cb)+len(cc))/2**20:.2f} GiB of rows if all kept)")
budgets = [64, 256, 512, 1024, 2048, 4096]   # MiB
res = {}
for ev in ("ev-wiki", "ev-cpp", "ev-py", "ev-md"):
    g = grams(load(ev)); n = len(g)
    seen_b, seen_c = set(), set(); new = 0
    for b, c in g:
        new += (b not in seen_b) + (c not in seen_c); seen_b.add(b); seen_c.add(c)
    row = {"tokens": n, "distinct_bi": len(seen_b), "distinct_tri": len(seen_c),
           "first_touch_share": new / (2 * n)}
    for mib in budgets:
        k = mib * 1024                       # grams that fit
        hot_b = {key for _, o, key in ranked[:k] if o == 0}; hot_c = {key for _, o, key in ranked[:k] if o == 1}
        hit = sum((b in hot_b) + (c in hot_c) for b, c in g) / (2 * n)
        # misses that are also first touches in this text: what still has to come from storage
        sb, sc, cold = set(), set(), 0
        for b, c in g:
            if b not in hot_b and b not in sb: cold += 1
            if c not in hot_c and c not in sc: cold += 1
            sb.add(b); sc.add(c)
        row[mib] = {"hit": hit, "cold_after_hot": cold / (2 * n)}
    res[ev] = row
    print(f"{ev}: {n:,} tok, {len(seen_b):,} bigrams, {len(seen_c):,} trigrams; rows read for the first time "
          f"{row['first_touch_share']:.1%} of lookups")
    for mib in budgets:
        print(f"   hot {mib:5d} MiB: hit {row[mib]['hit']:.1%}, first-time misses left {row[mib]['cold_after_hot']:.1%}")
json.dump(res, open(f"{sys.argv[1]}/sim.json", "w"), indent=1)
