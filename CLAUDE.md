# Bilingual RAG over open-licensed AI theses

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
7. **Product**: FastAPI, simple web app with user uploads, response-time
   logging, tests, Docker, and a live demo (for example on Hugging Face Spaces).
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
| 1. Setup and documents | Done 2026-12-24: 10 PDFs downloaded and verified; public repo https://github.com/lara-taan/rag-project |
| 2. Processing | Done 2026-12-24: 1,405 passages from 10 documents (commit 09f69bc). Third-party decisions are cautious defaults, waiting for the user |

| 3. Test set | Next: explain and wait for approval |
| 4. Baseline | Not started |
| 5. Better retrieval | Not started |
| 6. Answers | Not started |
| 7. Product | Not started |
| 8. CV packaging | Not started |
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
    and licence, and the README lists all sources.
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
- **Third-party content (`data/third_party.csv`), cautious defaults to confirm
  with the user:** chapters that reprint papers under a publisher's copyright
  are marked `hide_in_demo` (Saboor Yaraghi ch. 2-3 IEEE, Luitel ch. 4-5
  Springer, Ghadami ch. 4-5 Springer, Alkaldi ch. 6 licence unknown). Hadadi's
  papers are CC BY, so they are shown. 342 of 1,405 passages are hidden in the
  demo; all are kept in the local benchmark.
- **Test-set implication:** questions should come mostly from passages with
  `show_in_demo: true`, so the public demo can show the cited passage.

## Known failures

- Step 2 (see `results/processing/inspection.md`): footnotes, figure captions
  and table labels stay inline as noise; one reading-order glitch near an
  indented quotation; broken URLs; Kulik has no section labels and one
  passage that is only references.

## To verify

- Each item's PDF shows the same licence as its repository record.
- `pypdf` reads all 10 PDFs; text quality is not yet checked beyond the first pages.
