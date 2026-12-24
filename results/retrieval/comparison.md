# Retrieval methods compared (step 5)

Settings were chosen on the development set and committed (c3eda7c) before the
test set was scored, once. Hybrid: e5-base, rank fusion constant 10; the
re-ranker reads the top 20 passages. Time is the median over 10 questions on a
2-core CPU, models already loaded.

## Test set (55 answerable questions: 42 English, 13 French)

| Method | R@1 | R@3 | R@5 | R@10 | R@20 | MRR | EN R@10 / MRR | FR R@10 / MRR | s per question |
|---|---|---|---|---|---|---|---|---|---|
| BM25 | 0.373 | 0.545 | 0.664 | 0.773 | 0.845 | 0.521 | 0.869 / 0.615 | 0.462 / 0.220 | 0.001 |
| Embeddings, e5-small | 0.391 | 0.636 | 0.682 | 0.836 | 0.955 | 0.555 | 0.857 / 0.587 | 0.769 / 0.454 | 0.028 |
| Embeddings, e5-base | 0.473 | 0.773 | 0.809 | 0.900 | 0.955 | 0.659 | 0.881 / 0.604 | 0.962 / 0.833 | 0.079 |
| Hybrid (BM25 + e5-base) | 0.509 | 0.727 | 0.864 | 0.918 | 0.973 | 0.669 | 0.905 / 0.662 | 0.962 / 0.692 | 0.079 |
| Hybrid + re-ranker | 0.736 | 0.873 | 0.882 | 0.936 | 0.973 | 0.841 | 0.929 / 0.804 | 0.962 / 0.962 | 5.668 |

Difference from BM25 on the same questions, with 95% intervals:

| Method | Recall@1 | Recall@10 | MRR |
|---|---|---|---|
| Embeddings, e5-small | +0.018 [-0.118, +0.155] | +0.064 [-0.055, +0.182] | +0.034 [-0.075, +0.136] |
| Embeddings, e5-base | +0.100 [-0.045, +0.236] | +0.127 [+0.009, +0.255] | +0.137 [+0.014, +0.262] |
| Hybrid (BM25 + e5-base) | +0.136 [+0.036, +0.236] | +0.145 [+0.036, +0.264] | +0.148 [+0.063, +0.231] |
| Hybrid + re-ranker | +0.364 [+0.227, +0.491] | +0.164 [+0.045, +0.282] | +0.320 [+0.203, +0.425] |

## Development set (45 answerable questions: 34 English, 11 French)

| Method | R@1 | R@3 | R@5 | R@10 | R@20 | MRR | EN R@10 / MRR | FR R@10 / MRR | s per question |
|---|---|---|---|---|---|---|---|---|---|
| BM25 | 0.504 | 0.715 | 0.767 | 0.878 | 0.889 | 0.654 | 0.985 / 0.746 | 0.545 / 0.369 | 0.002 |
| Embeddings, e5-small | 0.441 | 0.670 | 0.693 | 0.826 | 0.904 | 0.607 | 0.828 / 0.616 | 0.818 / 0.579 | 0.047 |
| Embeddings, e5-base | 0.496 | 0.681 | 0.781 | 0.870 | 0.893 | 0.652 | 0.887 / 0.635 | 0.818 / 0.706 | 0.101 |
| Hybrid (BM25 + e5-base) | 0.574 | 0.781 | 0.833 | 0.922 | 0.944 | 0.723 | 0.956 / 0.746 | 0.818 / 0.652 | 0.088 |
| Hybrid + re-ranker | 0.670 | 0.815 | 0.870 | 0.893 | 0.944 | 0.784 | 0.917 / 0.816 | 0.818 / 0.685 | 6.332 |

| Method | Recall@1 | Recall@10 | MRR |
|---|---|---|---|
| Embeddings, e5-small | -0.063 [-0.215, +0.089] | -0.052 [-0.178, +0.067] | -0.047 [-0.162, +0.070] |
| Embeddings, e5-base | -0.007 [-0.167, +0.159] | -0.007 [-0.111, +0.096] | -0.002 [-0.122, +0.120] |
| Hybrid (BM25 + e5-base) | +0.070 [-0.059, +0.211] | +0.044 [-0.044, +0.133] | +0.069 [-0.016, +0.164] |
| Hybrid + re-ranker | +0.167 [+0.033, +0.300] | +0.015 [-0.081, +0.111] | +0.130 [+0.033, +0.230] |

## How to read this

- **The hybrid with re-ranking is the best method on the test set**, and its gain
  over BM25 is clear on all three measures. Its MRR gain over the plain hybrid is
  clear on test (+0.172 [+0.103, +0.246]) but was not on dev (+0.061 [-0.034, +0.149]).
- **Embeddings mainly fix French.** In English, e5-base alone is not better than
  BM25 (test MRR difference -0.010 [-0.120, +0.104]).
- **The re-ranker is slow:** about 6 s per question. At Recall@5 it hardly beats
  the plain hybrid, so it pays off when only 1-3 passages go to the generator.

## Limits

- Few questions, 13 of them French on test: the intervals are wide.
- Labels were completed by judging the top 5 of every method (986 judgements,
  67 relevant), shuffled and with the method hidden. The judge is the AI that
  wrote the questions, and most passages were judged from an extract, with the
  full text read when in doubt. This is not an independent check.
- BM25's dev scores differ from step 4 because of the completed labels.
- 5 passage(s) are now evidence for both a dev and a test question
  (ghadami-2024-0005, hadadi-2025-0056, hadadi-2025-0140, kulik-2024-0052, stilwell-2024-0144), through labels added after the split.
- 13 of the 1,405 passages are longer than the models' 512-token limit, so their
  end is not read.
