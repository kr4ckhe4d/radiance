# n-gram table research (docs/NGRAM-SPLIT.md)

- `sim.py DIR`: reads `DIR/{cal-wiki,cal-cpp,ev-wiki,ev-cpp,ev-py,ev-md}.ids` (token id lists from
  `llama-tokenize --ids`, Qwen4 tokenizer) and hashes them with the IQ6R container's PLE constants; prints how
  many lookups read a row for the first time and how much a static hot set of calibration n-grams covers.
  Output of the 2026-12-10 run: `sim.json`.
- `randread.py FILE OFFSET SPAN SIZE QD SECONDS`: random O_DIRECT reads (read-only), reads per second.
