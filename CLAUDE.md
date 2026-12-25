# CiteRAG: bilingual RAG over open-licensed AI theses

## Goal

A question-answering system over English theses and reports on AI engineering
topics from uO Research (ruor.uottawa.ca), the University of Ottawa's open
repository. Users may ask in English or French and get the answer in the same
language. It has:
- answers that cite their sources,
- "I don't know" when the documents don't contain the answer,
- a faithfulness checker that flags sentences the sources don't support,
- user uploads: users can add their own documents to ask questions about.

The uO Research documents are the built-in example and the benchmark.

This is a personal CV project (not a university assignment). It should be strong
enough to impress recruiters for AI Engineer roles.

## Constraints

- Runs on a CPU with free, open models. No paid APIs.
- Only public documents, nothing behind a student login.
- Built-in documents: English only, on AI, machine learning, data science or
  software engineering, readable enough for a fourth-year student to check.
- Only Creative Commons licences that allow showing passages in a public demo,
  and we follow their conditions (see Decisions).

## Plan

1. **Setup and documents**: project folder, Python environment, Git and GitHub
   repo, and 5-10 open-licensed documents from uO Research.
2. **Processing**: extract clean text and split it into passages.
3. **Test set**: 100-150 questions with correct answers and source passages,
   including unanswerable ones and some questions in French, split into
   development and test sets.
4. **Baseline**: BM25 search, measured with Recall@k and MRR.
5. **Better retrieval**: embeddings, hybrid search and re-ranking, compared in
   one table.
6. **Answers**: generation with citations and "I don't know", plus the
   faithfulness checker, with a measure of how often the checker is right.
7. **Product**: Gradio interface with user uploads, response-time logging,
   tests, and a recorded demo video. (Docker and the live demo dropped by the
   user, 2026-12-25.)
8. **CV packaging**: README with architecture, results and known failures, and
   CV bullet points.
9. **Optional**: fine-tune the embedding model or re-ranker (free Google Colab).

## Rules

- Work on one step at a time. Before each step, explain what we'll do, why, and
  what "done" looks like, then wait for the user's approval before doing anything.
- Keep the code simple and readable. After each step, explain it so the user can
  defend it in an interview, then stop.
- Never invent results. Every number must come from code we actually ran.
- Fix a random seed and record the configuration of every experiment.
- Tune on the development set. Use the test set only for final results, with no
  leakage or duplicates between them.
- Record each document's source URL, language, date and licence.
  Never commit the documents to GitHub.
- Analyze failures, not just scores.
- Update this file after each step.
- Keep status and progress notes in this file, not in the README. The README
  is rewritten at the end, when the user asks for it.
- No Claude or Anthropic attribution in commits or pull requests: no
  Co-Authored-By lines and no "Generated with" lines, ever.

## Progress

| Step | Status |
|---|---|
| 1. Setup and documents | Done 2026-12-24: 10 PDFs downloaded and verified; public repo https://github.com/lara-taan/cite-rag |
| 2. Processing | Done 2026-12-24: 1,405 passages from 10 documents (commit 09f69bc) |
| 3. Test set | Done 2026-12-24: 125 questions (dev 56, test 69), all 69 test questions reviewed by the AI assistant at the user's request |
| 4. Baseline | Done 2026-12-24: BM25 on dev, Recall@10 0.837, MRR 0.569 (English 0.946 / 0.667, French 0.500 / 0.268) |
| 5. Better retrieval | Done 2026-12-24: hybrid + re-ranker, on test Recall@10 0.936, MRR 0.841 (BM25: 0.773, 0.521) |
| 6. Answers | Done 2026-12-25: Qwen3-4B, on test 39 of 55 correct, 11 partly, 5 wrong; 13 of 14 unanswerable refused; checker recall 13/20, precision 13/27 |
| 7. Product | Done 2026-12-25: Gradio interface, uploads, time log, tests, and a recorded demo video instead of an online demo |
| 8. CV packaging | Done 2026-12-25: README with results, diagram, failures and demo video; MIT licence; CV bullets; setup tested from a fresh copy |
| 9. Optional fine-tuning | Not started |

## Decisions

Record each decision here with its reason.

- **Source: uO Research (ruor.uottawa.ca), 10 English items** (8 theses, 2
  reports), listed in `data/documents.csv`. Replaces the uOttawa academic
  regulations (dropped 2026-12-24 at the user's request; never downloaded).
- **Licences: only CC BY 4.0 and CC BY-SA 4.0** (CC0 would also be fine).
  NonCommercial and NoDerivatives items were excluded to avoid any doubt about a
  public demo. Licences were read from each item's `dc.rights.uri` record.
- **Licence conditions we follow:**
  - Attribution: every displayed passage shows title, author, link to the item
    and licence, and `docs/DOCUMENTS.md` (linked from the README) lists all sources.
  - Indicate changes: we say passages are extracted text, possibly re-split.
  - ShareAlike (saboor-yaraghi-2025): content adapted from it is shared under
    CC BY-SA 4.0.
  - Third-party material inside a thesis (reprinted papers, figures) may not be
    covered by the thesis licence. Check in step 2, and exclude such parts from
    the demo if needed.
- **Integrity:** downloads are checked against the MD5 checksum that uO Research
  publishes for each file; a mismatch is not saved.
- **Documents stay out of Git**, even though the licences would allow it (user's
  rule).
- **Language:** built-in documents are English; questions may be English or
  French, answered in the question's language. The test set includes French
  questions (cross-language retrieval: French question, English passage).
- **User uploads** are part of the product (step 7). They are not part of the
  benchmark.
- **No suitable teaching materials found:** the open-licensed course materials
  on uO Research are on other subjects (linear algebra, numerical analysis,
  chemistry) or NonCommercial. The Umple User Manual (software engineering,
  CC BY-SA 4.0, 28.5 MB) is a possible extra.
- **Seed 42**, stored with the other settings in `config.yaml`.
- **Git identity:** commits use the GitHub noreply email (set in this repo's
  Git config only), so the personal email never appears in public history.

- **Extraction: pdfminer.six, with pypdf for rotated pages.** pypdf glued words
  together on 4 of 10 PDFs (about 1 token in 1,000, each swallowing several
  words); pdfminer.six fixed all of them except real code identifiers. On rotated
  tables pdfminer reads one letter at a time, so pages where at least 90% of
  tokens are single characters use pypdf (10 pages). Figure text is not
  extracted, on purpose.
- **What is removed:** headers and footers (lines repeated near the edge of 30%
  of pages), page numbers, contents/list/abbreviation pages, reference lists
  (including Kulik's inline bibliographies), appendices, and lines where fewer
  than half of the tokens are words (table rows). The title page, abstract and
  acknowledgements are kept. 75% of the extracted words are kept overall.
- **Appendices are removed** for the benchmark corpus: they are mostly code,
  tables and examples. Kulik loses its legal definitions appendix (57% kept).
- **Passages:** about 250 words, 50 words of overlap, whole sentences, never
  across a numbered section heading; short ends (under 40 new words) are merged
  into the previous passage. Settings in `config.yaml` (`processing`). Passage
  length is a parameter we may tune in step 5, on the development set only.
- **Third-party content (`data/third_party.csv`), cautious defaults confirmed
  by the user on 2026-12-24:** chapters that reprint papers under a publisher's copyright
  are marked `hide_in_demo` (Saboor Yaraghi ch. 2-3 IEEE, Luitel ch. 4-5
  Springer, Ghadami ch. 4-5 Springer, Alkaldi ch. 6 licence unknown). Hadadi's
  papers are CC BY, so they are shown. 342 of 1,405 passages are hidden in the
  demo; all are kept in the local benchmark.
- **Test-set implication:** questions should come mostly from passages with
  `show_in_demo: true`, so the public demo can show the cited passage.
- **Test set design (step 3, approved 2026-12-24):**
  - `src/plan_questions.py` draws 100 shown-in-demo passages at random
    (seed 42, at least 5 per document, the rest in proportion to size), marks
    10 as two-passage questions, adds 25 unanswerable slots spread over the
    documents, and draws the language (25% French) within each type, so
    French questions are not the easy ones.
  - Questions were drafted by the AI assistant, paraphrased on purpose;
    French questions have French reference answers.
  - **Review (2026-12-24):** the user asked the AI assistant to do the review
    instead of a human. All 69 test questions were checked against the text
    around their quotes: 65 correct, 2 wrong, 2 unclear; all 4 fixed
    (`data/qa/review_log.csv`). Development questions were not reviewed. This
    is a self-review by the system that wrote the questions, not an
    independent check: say so in the README.
  - Evidence is an exact quote (at most 25 words) with its page, not a passage
    id. A passage is relevant if it contains a quote, so the test set survives
    a change of passage length: rerun `src/build_test_set.py`. For two-passage
    questions each quote is a piece retrieval must find (`evidence_pieces`).
  - Unanswerable questions are near misses on each document's topic; the proof
    is a list of regex terms any answer would need (`absent_terms`), checked to
    have no hit in that document's passages, plus a note on what the document
    does say (`near_miss`).
  - Split 45% dev / 55% test. Questions sharing a relevant passage are grouped
    and kept in one split; groups are assigned greedily (seeded order) to
    balance document, type and language. The build stops on any quote not
    found, wrong page, missing slot, duplicate, passage in both splits, or
    near-duplicate question across splits.
  - The test set is committed to the public repo (user's decision): it holds
    only short quotes, with attribution, under CC BY-SA 4.0 because of Saboor
    Yaraghi (`data/qa/SOURCES.md`).

- **BM25 baseline (step 4):** written by hand (`src/bm25.py`), tested against a
  hand calculation. English and French stop words are removed. Six
  configurations were run on dev (stemming on/off, three k1/b pairs), chosen by
  Recall@10, then MRR: no stemming, k1 1.2, b 0.75. The gaps between
  configurations are about 1-5 questions out of 45, so the choice is weakly
  supported.
- **Metrics:** Recall@k is 1 if any relevant passage is in the top k; for
  two-passage questions it is the share of evidence pieces found. MRR uses the
  first relevant passage. 95% intervals come from resampling the questions.
- **Retrieval methods (step 5):** BM25, multilingual-e5-small, multilingual-e5-base,
  hybrid (BM25 + e5-base, reciprocal rank fusion, constant 10) and hybrid +
  re-ranker (mmarco-mMiniLMv2, top 20). Models run on CPU, with revisions pinned
  in `config.yaml` (`retrieval`). Vectors are a cached numpy array: 1,405
  passages do not need a vector database.
- **Labels completed by blind pooling:** top 5 of every method, shuffled, method
  hidden; 986 judgements in `data/qa/pool_judgements.csv`, 67 relevant. BM25 was
  re-scored on the same labels. Same AI judge as the question writer, mostly
  from extracts: not an independent check, say so in the README.
- **The test set was scored once (2026-12-24)**, after the settings (c3eda7c) and
  the test labels (3afd128) were committed. Do not tune retrieval on it now;
  `evaluate_retrieval.py test` refuses to run again.
- **Chosen for the product: hybrid + re-ranker**, for its ranking (test MRR 0.841
  vs 0.669 for the hybrid). It costs about 6 s per question on this CPU. At
  Recall@5 the hybrid is almost as good (0.864 vs 0.882) in 0.08 s, so it is the
  fast fallback. Decide with the generator's speed in step 6.

- **Answer model (step 6): Qwen3-4B (Q4_K_M) with 3 passages**, run locally by
  llama.cpp b13692 (`tools/`, not in Git), temperature 0, thinking off. On dev it
  refused 11 of 11 unanswerable questions against 8 for Qwen3-1.7B, with similar
  quality (33 vs 31 of 45 correct, graded blind). With 2 passages: same number
  correct, 5 wrong instead of 3, median 50 s instead of 78 s: the faster option.
- **"I don't know":** the model replies NOT_FOUND, or the best re-ranker score is
  below -2.2 (chosen on dev). The gate never fired on test.
- **Faithfulness checker:** multilingual entailment model (mDeBERTa), best score
  over the cited passages and 3-sentence windows; flagged below 0.7 or if a number
  is not in the cited passages. Present a flag as "check this sentence", never as
  "this is false".
- **The test set was used once for step 6 (2026-12-25)**, after the settings were
  committed (1a2998a). The run was interrupted after 9 answers and resumed without
  regenerating them. Do not tune answers or the checker on it now.
- **Labels:** grades and sentence labels come from the AI assistant, saved before
  the checker ran; test grading was not blind. Say so in the README.
- **Speed per question on this CPU:** search 6.8 s, answer 70.5 s (medians, test),
  checker 9.65 s per sentence. To solve in step 7.

- **Product (step 7): the Gradio interface only** (`src/gradio_app.py`, run it with
  `python src/gradio_app.py`). On 2026-12-25 the user stopped the Docker work,
  before anything was built. The earlier FastAPI page (`src/server.py`, `web/`)
  was removed the same day at the user's request; it is in the Git history
  (last in commit e0b5745).
- **One pipeline (`src/pipeline.py`)** with the frozen step 6 settings feeds the
  interface. Only the 1,063 passages with `show_in_demo: true` are searched, so
  the benchmark scores (1,405 passages) do not describe the app exactly.
- **Uploads:** PDF or text, 10 MB and 60 pages at most, one per visitor, kept in
  memory, forgotten after 30 minutes without a question. Gradio first writes
  the file to a temporary folder; the app deletes it as soon as it is read.
  Uploads are not benchmarked.
- **Privacy:** the time log holds seconds per stage, never the question, answer
  or document. Gradio's analytics, run history, monitoring and API are off.
- **Leaving or pressing Stop** cuts the connection to the model, which reads 256
  tokens at a time so that it can stop between batches: free again after 6 s
  instead of 78 s. On 12 random dev questions, 8 answers were identical to step
  6 and 4 differed slightly; median 68 s against 78 s.
- **Demo video instead of an online demo (user's choice, 2026-12-25):**
  `demo/citerag-demo.mp4`, 1 min 38 s, published in the repo (step 8). Recorded
  from the real app with automated clicks; waits are sped up. Captions, title and
  end cards removed at the user's request (2026-12-25); the app's own line of
  measured seconds stays visible under each answer.
- **Name: CiteRAG** (user's choice, 2026-12-25); the GitHub repo is `cite-rag`.
  The local folder is still `rag-project`.

- **Licences of this repo (step 8):** MIT for the code (user's choice); the test
  set and demo recordings are CC BY-SA 4.0, because they contain extracts
  from Saboor Yaraghi.
- **README numbers are tested** (`tests/test_readme.py`): the scores must equal
  those in `results/`. Change the results first, never the README alone.
- **README redesign (2026-12-25, user's request):** English subtitle only, vertical
  diagram, chart drawn from the results by `docs/make_chart.py`, screenshots cut from
  the demo recording (`docs/images/`), credits moved to `docs/DOCUMENTS.md`. The user
  does not want the "waits are sped up / download the full demo" lines.
- **Setup tested in a fresh copy (2026-12-25):** packages, llama.cpp, documents,
  identical passages, tests, and one answered question. The models came from the
  local cache, so their 5 GB download was not retested. First indexing: about
  23 minutes.
- **CV bullets** are in `cv_bullets.md`, a local file kept out of Git.

## Known failures

- Step 7: answers are slow on this laptop (9 questions in the old FastAPI version:
  median 96 s in total, including any wait). The models leave under 1 GB of
  memory free; with other programs open, one answer took 137 s to write.
  Answers are not word-for-word identical between runs, even at temperature 0
  (cause not isolated).

- Step 6 (see `results/answers/failures.md`): all 5 wrong test answers had no
  evidence in the 3 passages; the model answers from a close passage instead of
  refusing. 20 of 96 sentences are not supported by the passage they cite, at
  least 8 only because the wrong passage is cited. The checker's accuracy (0.781)
  is no better than never raising an alarm (0.792).

- Step 5 (see `results/retrieval/failures.md` and `comparison.md`): the final
  method misses details (a figure, a chapter number, a setting) when general
  passages on the topic outrank them, and one half of two-part questions. In
  English, embeddings alone are not better than BM25. 5 passages are evidence
  in both splits through labels added after the split. 13 passages exceed the
  models' 512-token limit and are cut.

- Step 4 (see `results/retrieval/bm25_failures.md`): 6 of the 9 dev misses at 10
  are French questions. 2 others are incomplete labels, left unchanged so as not
  to favour BM25: in step 5, complete labels from the top passages of every
  method (pooling), for all methods alike.
- BM25's top score separates answerable from unanswerable English dev questions
  fairly well (AUC 0.837, 34 vs 9) but the ranges overlap, and there are only 2
  unanswerable French dev questions: not enough for "I don't know" by itself.

- Step 2 (see `results/processing/inspection.md`): footnotes, figure captions
  and table labels stay inline as noise; one reading-order glitch near an
  indented quotation; broken URLs; Kulik has no section labels and one
  passage that is only references.
- Step 3 (see `results/test_set/stats.json`): English questions share on
  average 62% of their content words with their evidence passage (range
  14-100%), which may flatter BM25 in step 4; French questions share almost
  none. Relevant passages are only those containing the exact quote: a
  passage that says the same thing in other words (abstract, conclusion) is
  not counted, except where added by hand (`also_answered_by`, one question).
  Unanswerable proofs check only the question's own document.
  The review was done by the same AI that wrote the questions, so it can miss
  its own blind spots.

## To verify

- Each item's PDF shows the same licence as its repository record.
- `pypdf` reads all 10 PDFs; text quality is not yet checked beyond the first pages.
