# BM25 failures on the development set (step 4)

Best configuration: no stemming, k1 = 1.2, b = 0.75. A question is listed if its
Recall@10 is below 1: 9 of the 45 answerable development questions. Labels were
assigned by the AI assistant after reading each question and its top passages.

| Question | Language | Rank of the evidence | Main reason |
|---|---|---|---|
| q011 | fr | not found | French: no word in common with the evidence |
| q032 | fr | not found | French: no word in common with any passage |
| q036 | fr | not found | French: no word in common with any passage |
| q062 | fr | not found | French: only "tests" matches, and only in other passages |
| q058 | fr | 76 | French: only "contributions" matches |
| q088 (two passages) | fr | 2 and 11 | French: names match (LIME, Llama 2), but the second passage falls just outside the top 10 |
| q005 (two passages) | en | 1 and 12 | Two-part question: passages on LSTM and GRU gates push down the one on CNN layers |
| q027 | en | 14 | Label too strict: hadadi-2025-0149, at rank 4, also lists the five subset sizes |
| q030 (three pieces) | en | 2, 10 and 16 | Label too strict: hadadi-2025-0173, at rank 1, also states majority voting and the tie rule |

## What this shows

- **Language is the main weakness:** 6 of the 9 misses are French. French
  questions succeed only through words that are the same in both languages:
  names (OpenStack, IMDB, SELFEXPLAIN), numbers, or cognates ("structures").
- **English misses are few:** 3 of 34, and none scores 0 because of a wrong
  document. For all 34 English questions the top passage is from the right
  document; for French it is 8 of 11.
- **Some labels are incomplete:** 2 of the 9 misses. The labels were not changed
  here, because correcting only BM25's misses would favour BM25. They should be
  completed in step 5 by checking the top passages of every method.
