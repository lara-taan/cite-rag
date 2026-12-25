<div align="center">

# CiteRAG

**Bilingual retrieval-augmented question answering with source citations, abstention and sentence-level faithfulness checks**

![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![llama.cpp](https://img.shields.io/badge/llama.cpp-Qwen3--4B-555555)
![Gradio](https://img.shields.io/badge/Gradio-F97316?logo=gradio&logoColor=white)
![CPU inference](https://img.shields.io/badge/inference-CPU%20only-555555)
[![MIT licence](https://img.shields.io/badge/code-MIT-2EA44F)](LICENSE)

[Demo](#demo) · [Architecture](#architecture) · [Results](#results) · [Faithfulness](#faithfulness-verification) · [Evaluation](#evaluation-method) · [Limitations](#limitations) · [Quick start](#quick-start)

</div>

CiteRAG answers English and French questions about documents. It cites a passage for its
claims, says "I don't know" when it finds no answer, and marks sentences that their cited
passage may not support. It runs locally on a laptop CPU with open models, on 10
open-licensed AI theses and reports or on a document you upload.

| Held-out test set | Result | Context |
|---|---|---|
| Retrieval MRR | **0.841**, against 0.521 for BM25 | 55 answerable questions, 13 of them French |
| Fully correct answers | **39 of 55** | graded by an AI assistant, not by a human |
| Unanswerable questions refused | **13 of 14** | near-miss questions on the documents' topics |
| Unsupported sentences flagged | **13 of 20** | 14 of the 27 flags were false alarms |

Settings were fixed on a separate development set before the test set was scored.
See the [method](#evaluation-method) and the [limitations](#limitations).

## Demo

![The app answers an English question and opens the cited passage, then answers a French question and marks one sentence "à vérifier" (to be checked)](demo/citerag-demo.gif)

The three screenshots below are frames from the same recording of the app.

**A grounded answer with its citation.** *What exact match accuracy does TaRGET reach when repairing broken test cases?*

![Answer: TaRGET achieves a 66.1% exact match accuracy in repairing test cases, citing passage 1, which is open below with its title, author, link and licence](docs/images/grounded-answer.png)

**An unanswerable question.** *What accuracy does GPT-5 reach on the Umple state machines?*

![Answer: I don't know, the documents don't contain the answer. The passages the model read are still listed](docs/images/unanswerable-question.png)

**A flagged sentence.** *Comment LIME construit-il l'explication d'une prédiction ?* ("How does LIME build the explanation of a prediction?")

![French answer of two sentences. The second is highlighted and marked "à vérifier", with a note that about half of the alarms are false](docs/images/flagged-sentence.png)

The [faithfulness section](#faithfulness-verification) explains why this sentence was flagged.

## Key features

- **Cross-lingual questions:** ask in English or French about English documents; the
  answer comes back in the language of the question.
- **Hybrid retrieval:** BM25 and multilingual embeddings, fused and then re-ranked.
- **Citations you can open:** each one leads to the passage, with its title, author, pages
  and, for the built-in documents, link and licence.
- **Abstention:** the system can refuse to answer.
- **Sentence-level checks:** each sentence is compared with the passage it cites.
- **Uploads:** one PDF or text file per visitor (10 MB, 60 pages). The file is deleted once
  read, and its text is forgotten after 30 minutes without a question.

## Architecture

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "rankSpacing": 34, "nodeSpacing": 40}}}%%
flowchart TB
    Q(["Question in English or French"])
    Q --> B["<b>RETRIEVAL</b><br/>BM25: exact words"]
    Q --> E["<b>RETRIEVAL</b><br/>e5-base: meaning"]
    B --> F["<b>RETRIEVAL</b><br/>Reciprocal rank fusion"]
    E --> F
    F -->|top 20 passages| R["<b>RE-RANKING</b><br/>Multilingual cross-encoder"]
    R --> T{{"Best score above threshold?"}}
    T -->|"yes: top 3 passages"| G["<b>GENERATION</b><br/>Qwen3-4B on llama.cpp"]
    T -->|no| N["<b>ABSTENTION</b><br/>I don't know"]
    G -->|"no answer found"| N
    G -->|"cited sentences"| C["<b>VERIFICATION</b><br/>Entailment and number checks"]
    C --> A(["Answer with citations,<br/>doubtful sentences marked"])

    classDef io fill:#57606a,stroke:#57606a,color:#ffffff
    classDef retrieval fill:#1b64be,stroke:#1b64be,color:#ffffff
    classDef rerank fill:#6a4ce2,stroke:#6a4ce2,color:#ffffff
    classDef generation fill:#0b7285,stroke:#0b7285,color:#ffffff
    classDef abstain fill:#b02a37,stroke:#b02a37,color:#ffffff
    classDef verify fill:#9a5200,stroke:#9a5200,color:#ffffff
    class Q,T,A io
    class B,E,F retrieval
    class R rerank
    class G generation
    class N abstain
    class C verify
```

- **Documents:** text is extracted from the PDFs, cleaned of headers, contents pages and
  reference lists, then split into passages of about 250 words with a 50-word overlap.
- **Retrieval:** BM25 finds exact names; embeddings match a French question with an English
  passage. Fusion uses ranks only, because the two scores are not on the same scale.
- **Re-ranking:** a cross-encoder reads the question and each passage together, which is
  more accurate than comparing vectors but slower, so it only reads the top 20.
- **Abstention:** in the test run every refusal came from the language model. The score
  threshold never fired.
- **Interface:** passages appear first, then the answer as it is written, then the checks.

### Technology stack

| Technology | Role |
|---|---|
| BM25, written in Python ([bm25.py](src/bm25.py)) | Keyword search and baseline |
| multilingual-e5-base, Sentence Transformers | Passage and question embeddings |
| NumPy | Vector search; 1,405 passages do not need a vector database |
| mmarco-mMiniLMv2-L12-H384-v1 | Cross-encoder re-ranker |
| Qwen3-4B (Q4_K_M), llama.cpp | Answer generation |
| mDeBERTa-v3-base-xnli-multilingual, PyTorch | Entailment model for the faithfulness check |
| pdfminer.six, pypdf | PDF text extraction |
| Gradio | Web interface |
| pytest | Tests of the code, the data and this README's main scores |

## Results

All scores in this section come from the **held-out test set**, scored once.
The [evaluation section](#evaluation-method) compares them with the development set.

### Retrieval

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/retrieval-dark.svg">
  <img alt="Bar chart of retrieval on the test set. MRR rises from 0.521 for BM25 to 0.659 for embeddings, 0.669 for hybrid and 0.841 with the re-ranker. Recall@10 rises from 0.773 to 0.900, 0.918 and 0.936" src="docs/images/retrieval-light.svg" width="100%">
</picture>

| Method | Recall@1 | Recall@10 | MRR | MRR, French questions |
|---|---|---|---|---|
| BM25 (baseline) | 0.373 | 0.773 | 0.521 | 0.220 |
| Embeddings (multilingual-e5-base) | 0.473 | 0.900 | 0.659 | 0.833 |
| Hybrid (BM25 + embeddings) | 0.509 | 0.918 | 0.669 | 0.692 |
| **Hybrid + re-ranker (used)** | **0.736** | **0.936** | **0.841** | **0.962** |

The final method gains +0.320 MRR over BM25, with a 95% interval of [+0.203, +0.425].
There are 55 questions, only 13 of them French, so the French scores are rough.
On English questions alone, embeddings do not beat BM25.
[All methods, cut-offs and intervals](results/retrieval/comparison.md).

### Answers

| Measure | Result |
|---|---|
| Fully correct answers | 39 of 55 (11 partly correct, 5 wrong) |
| Unanswerable questions refused | 13 of 14 |
| Sentences supported by the passage they cite | 76 of 96 |
| Time per question on a 2-core laptop (median) | 6.8 s to search, 70.5 s to write, 9.65 s per sentence checked |

In all 5 wrong answers, the evidence was not among the 3 passages given to the model, which
answered from a similar passage instead of refusing.
[Scores](results/answers/answers_test.json) and [failure analysis](results/answers/failures.md).

## Faithfulness verification

A citation shows where a claim should come from, not that the passage says it. CiteRAG
checks every sentence of an answer in two ways, and flags it if either check fails:

1. **Entailment.** A multilingual model (mDeBERTa) estimates the probability that the cited
   passage implies the sentence. It reads the whole passage and windows of 3 consecutive
   sentences, and keeps the best score. Below 0.7, the sentence is flagged.
2. **Numbers.** A number that appears in no cited passage is flagged, whatever the
   entailment score.

A sentence without a citation is compared with all 3 passages.

### Two examples from the test set

| | Wrong citation | Invented detail |
|---|---|---|
| **Sentence** | "Il génère des exemples artificiels en perturbant l'entrée et détermine l'importance des caractéristiques en analysant les prédictions résultantes. [2]" | "The model that mixes the convolutional autoencoder with collaborative filtering is presented in chapter 2. [2]" |
| **Entailment score** | 0.175 | 0.770 |
| **Number missing from the passage** | none | 2 |
| **Outcome** | Flagged by entailment | Flagged by the number check only |
| **What was wrong** | The claim is right, but passage 1 supports it, not passage 2 | The right answer is chapter 4 |

The first example is the sentence shown in the [demo](#demo). A flag therefore means "check
this citation", not "this is false".

### How good is the checker?

It was measured on the 96 sentences of the test answers, 20 of them labelled unsupported.

| | Flagged | Not flagged |
|---|---|---|
| **Unsupported (20)** | 13 caught | 7 missed |
| **Supported (76)** | 14 false alarms | 62 passed |

| Precision | Recall | F1-score | Accuracy | Accuracy of never flagging |
|---|---|---|---|---|
| 0.481 (13 of 27) | 0.650 (13 of 20) | 0.553 | 0.781 | 0.792 |

**The checker does not reliably prevent hallucinations.** It misses a third of the
unsupported sentences, about half of its flags are wrong, and its accuracy (0.781) is no
better than never raising an alarm (0.792). Its misses are mostly one false detail in a
largely true sentence. The app therefore marks sentences for the reader to check, and never
removes them. [Scores](results/answers/faithfulness_test.json).

## Evaluation method

- **Questions:** 125, written from randomly drawn passages: 100 answerable and 25 near-miss
  questions that the documents do not answer. 30 are in French.
- **Two separate sets:** 56 development questions to choose every setting, and 69 test
  questions (55 answerable, 14 unanswerable) scored once, after the settings were committed.
- **Metrics:** Recall@k is the share of the evidence found in the top k passages. MRR
  averages 1 / rank of the first relevant passage. Intervals come from resampling the
  questions.
- **Relevance labels:** a passage counts if it contains the quoted evidence. Missing labels
  were added by judging the top 5 of every method, shuffled, with the method hidden.

| Final system | Development (used for tuning) | Test (held out) |
|---|---|---|
| Retrieval MRR, against BM25 | 0.784, against 0.654 | 0.841, against 0.521 |
| Fully correct answers | 33 of 45 | 39 of 55 |
| Unanswerable questions refused | 11 of 11 | 13 of 14 |
| Checker precision | 23 of 45 | 13 of 27 |
| Checker recall | 23 of 30 | 13 of 20 |

**Benchmark and app do not search the same passages.** The benchmark uses all 1,405 passages
of the 10 documents. The app searches only the 1,063 whose rights are clear for display, plus
your upload if you add one. The scores above therefore do not describe the app exactly, and
uploads are not benchmarked.

**Reproducibility:** the [questions and labels](data/qa), [settings](config.yaml) (seed 42 and
pinned model revisions) and [results](results) are in this repository. Repeated runs can
differ slightly in wording, even at temperature 0.

## Limitations

- **No independent human validation.** An AI assistant wrote the questions, reviewed the test
  questions, judged which passages were relevant, and graded the answers and sentences. The
  grading of the test answers was not blind.
- **Small samples:** 69 test questions, 17 of them French, and 20 unsupported sentences.
- **Slight overlap:** 5 passages are evidence for a question in both sets, through relevance
  labels added after the split.
- **Weak refusal on close topics:** when a similar passage is present but the evidence is
  missing, the model tends to answer anyway.
- **Slow on a CPU:** often one to two minutes per question.

### Possible improvements

None of these is implemented.

- Have people label a sample of the answers, and report how often they agree.
- Compare each sentence with all 3 passages, to separate a wrong citation from an
  unsupported claim.
- Fine-tune the re-ranker or the embeddings on questions from this domain.
- Benchmark uploaded documents, and add more French questions.

## Quick start

Tested on Windows with Python 3.11 only. It needs about 8 GB of free memory and 5 GB of disk
space for the models.

1. Install the packages:

   ```powershell
   git clone https://github.com/lara-taan/cite-rag.git
   cd cite-rag
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Download [llama.cpp b13692 for Windows](https://github.com/ggml-org/llama.cpp/releases/tag/b13692)
   (28 MB, MIT) and unzip it into `tools\llama.cpp`:

   ```powershell
   curl.exe -L -o llama.zip https://github.com/ggml-org/llama.cpp/releases/download/b13692/llama-b13692-bin-win-cpu-x64.zip
   Expand-Archive llama.zip tools\llama.cpp
   ```

3. Download the documents from uO Research and prepare the passages:

   ```powershell
   .\.venv\Scripts\python.exe src\download_documents.py
   .\.venv\Scripts\python.exe src\extract_pages.py
   .\.venv\Scripts\python.exe src\process_documents.py
   ```

4. Start the app, then open http://127.0.0.1:7860:

   ```powershell
   .\.venv\Scripts\python.exe src\gradio_app.py
   ```

   The first start downloads about 5 GB of models and indexes the passages (about 23 minutes
   on a 2-core laptop). Later starts take about half a minute.

Run the tests with `.\.venv\Scripts\python.exe -m pytest`. On another system, set
`LLAMA_SERVER` to the path of your own `llama-server`.

## Repository structure

```text
cite-rag/
├── config.yaml       settings, seed and pinned model revisions
├── requirements.txt  pinned Python packages
├── src/              pipeline.py (question to checked answer), gradio_app.py (interface),
│                     document processing, retrieval, generation, checker, evaluation scripts
├── tests/            pytest suite
├── data/             document list and rights; qa/ holds the questions and labels
├── results/          measured scores and failure analyses for each stage
├── docs/             document credits, screenshots and the chart script
└── demo/             screen recording: GIF, and a longer MP4 with an upload
```

## Licences and credits

- **Code:** [MIT](LICENSE).
- **Test set, demo recordings and screenshots:** [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/),
  because they contain extracts from the documents.
- **Documents:** 10 theses and reports from uO Research, under CC BY 4.0 or CC BY-SA 4.0. The
  PDFs are not in this repository. **[Titles, authors, links and licences](docs/DOCUMENTS.md)**.

This is a personal project, not affiliated with the University of Ottawa.
