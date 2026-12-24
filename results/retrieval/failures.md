# What the best method still misses (step 5)

Hybrid + re-ranker. A question is listed if its Recall@10 is below 1.
Reasons were assigned by the AI assistant after reading the question and the top
passages. The test failures were read after scoring; nothing was changed.

## Test set (4 of 55)

| Question | Language | Rank of the evidence | Main reason |
|---|---|---|---|
| q014 | en | 11 | Asks for a chapter number: passages about the model itself outrank the outline that gives the number |
| q055 | en | 12 (5 before re-ranking) | Re-ranker error: it pushed down the passage saying why Llama 3 was chosen |
| q078 | en | 28 | Passages on explanation metrics in general outrank the one describing the FRESH pipeline |
| q099 (two passages) | fr | 1 and 30 | Two-part question: one half dominates |

## Development set (6 of 45)

| Question | Language | Rank of the evidence | Main reason |
|---|---|---|---|
| q001 | en | 13 (10 before re-ranking) | Asks for a number: general passages on the dataset outrank the one with the figure |
| q005 (two passages) | en | 1 and 29 | Two-part question: LSTM/GRU passages push down the one on CNN layers |
| q011 | fr | below the merged top 50 | Asks for a small detail (optimizer): general passages on the system win |
| q030 (three pieces) | en | one piece outside the top 10 | Multi-part question |
| q032 | fr | below the merged top 50 | Asks for a detail inside a passage mostly about research questions |
| q046 | en | 12 | Another thesis answers the same question in more detail |

## Patterns

- **Small details lose to general passages.** The models rank passages about the
  topic above the one with the exact figure, chapter or setting.
- **Multi-part questions** are answered on one half only. Searching each part
  separately could help.
- **French is no longer the main weakness:** 1 of the 4 test failures, against 6
  of BM25's 9 dev failures in step 4.

## Where BM25 did better

- q015 (test): BM25 finds the film "Inception" at rank 1; e5-base puts it at 58 and
  the final method at 9. The answer is in a figure caption.
- q063 (dev): BM25 rank 1, final method 3. The question uses exact names (TaRGET,
  TaRBench), which keyword search matches directly.

This is why the hybrid keeps BM25.
