# Answers and faithfulness checker: what goes wrong (step 6)

Qwen3-4B with 3 passages, settings frozen in commit 1a2998a before the test set
was used. Grades, sentence labels and reasons were given by the AI assistant that
also wrote the questions; the test grading was not blind (one model). Nothing was
changed after reading these failures.

## Answers: 16 of 55 answerable test questions are not fully correct

| Evidence in the 3 passages given to the model | Correct | Partly | Wrong |
|---|---|---|---|
| All of it | 39 | 8 | 0 |
| One of two pieces | 0 | 2 | 0 |
| None | 0 | 1 | 5 |

- **Wrong (5: q010, q014, q015, q028, q078):** retrieval did not give the
  evidence, and the model answered from a related passage instead of refusing.
  For example, q014 invents "chapter 2", and q010 turns ideas for future work
  into results.
- **Partly, evidence missing (q008, q055, q099):** one half of a two-part
  question, or a different reason from the reference.
- **Partly, evidence present (8):** a detail missing (q037, q096, q100), a false
  or extra claim (q002, q045, q066, q090), another valid point than the reference
  (q068). In q045 the model gives the size of the full dataset (34,000 sentences)
  as the size of the 40 documents used.

## "I don't know": 13 of 14 unanswerable questions refused

- q105 (French): asked for ChatGPT's results, it gives BERT's as ChatGPT's.
- The model never refused an answerable test question, but that includes the 6
  whose evidence was missing: it refuses when the topic is absent, less when a
  close passage is there.
- The score gate (-2.2) never fired on the test set: the lowest score of an
  unanswerable question was -1.21. All refusals came from the model.

## Citations: 20 of 96 sentences are not supported by the passages they cite

At least 8 of the 20 are supported by another passage the model was given: the
fact is right, the number in brackets is wrong. The others are invented or distorted.

## Checker (threshold 0.7 and number check)

| | Dev (tuned here) | Test |
|---|---|---|
| Unsupported sentences caught (recall) | 23 of 30 | 13 of 20 |
| Alarms that are right (precision) | 23 of 45 | 13 of 27 |
| Accuracy | 0.793 | 0.781 |
| Accuracy of never raising an alarm | 0.786 | 0.792 |
| Changed numbers caught | 16 of 18 | 18 of 20 |
| Sentences paired with another question's passage caught | 90 of 110 | 65 of 76 |

- **Accuracy is not better than never raising an alarm.** The checker is useful as
  a prompt to check a sentence, not as a verdict.
- **Missed (7):** one false detail in a mostly true sentence (S0, S11, S46, S72),
  the wrong system credited (S95), or a fact found in another passage (S27, S83).
- **False alarms (14):** supported sentences, some almost word for word (S61, the
  66.1% accuracy; S28, the parts of a prompt). The reason was not isolated.
- S = sentence number in `data/qa/sentence_labels_test.csv`.
- Small numbers: 20 unsupported test sentences, 6 of them French.
