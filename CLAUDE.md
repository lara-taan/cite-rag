# Bilingual RAG over public university documents

## Goal

A French/English question-answering system over public university documents, with:
- answers that cite their sources,
- "I don't know" when the documents don't contain the answer,
- a faithfulness checker that flags sentences the sources don't support.

This is a personal CV project (not a university assignment). It should be strong
enough to impress recruiters for AI Engineer roles.

## Constraints

- Runs on a CPU with free, open models. No paid APIs.
- Only public documents, nothing behind a student login.

## Plan

1. **Setup and documents**: project folder, Python environment, Git and GitHub
   repo, and 10-30 public documents.
2. **Processing**: extract clean text and split it into passages.
3. **Test set**: 100-150 questions with correct answers and source passages,
   including unanswerable ones, split into development and test sets.
4. **Baseline**: BM25 search, measured with Recall@k and MRR.
5. **Better retrieval**: embeddings, hybrid search and re-ranking, compared in
   one table.
6. **Answers**: generation with citations and "I don't know", plus the
   faithfulness checker, with a measure of how often the checker is right.
7. **Product**: FastAPI, simple web app, response-time logging, tests, Docker,
   and a live demo (for example on Hugging Face Spaces).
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
- Record each document's source URL, language, date and usage permissions.
  Don't commit documents to the public repo unless their terms allow it.
- Analyze failures, not just scores.
- Update this file after each step.

## Progress

| Step | Status |
|---|---|
| 1. Setup and documents | In progress: skeleton, environment and manifest done; document list awaiting approval, then download and GitHub push |
| 2. Processing | Not started |
| 3. Test set | Not started |
| 4. Baseline | Not started |
| 5. Better retrieval | Not started |
| 6. Answers | Not started |
| 7. Product | Not started |
| 8. CV packaging | Not started |
| 9. Optional fine-tuning | Not started |

## Decisions

Record each decision here with its reason.

- **Source: University of Ottawa academic regulations.** Officially bilingual,
  with detailed rules, numbers and deadlines that make good test questions.
- **20 documents: 6 translated pairs, 4 English only, 4 French only.** The
  unpaired ones force cross-language retrieval (ask in French, answer in English).
- **Keep translated pairs in the same split.** Use `pair_id` in
  `data/documents.csv`; otherwise the same fact could leak from dev to test.
- **Documents stay out of Git.** No open licence or terms of use were found
  (checked 2026-12-23), so permissions are "unclear". Also resolve this before
  the public demo in step 7, which would display passages.
- **Seed 42**, stored with the other settings in `config.yaml`.

## To verify

- Raw checksums are stable between downloads of the same page.
- `document_date`: sections of one regulation have different effective dates;
  fill this from the downloaded text, not by guessing.
- The two A-3 pages give different approval years for A-3.1 (English: 2024,
  French: 2023). Check before writing test questions.
