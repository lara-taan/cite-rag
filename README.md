# CiteRAG

**Ask questions about your documents, with citations / Posez vos questions sur vos documents, avec citations**

CiteRAG answers questions in English or French, cites the passage behind each
sentence, says "I don't know" when the documents don't have the answer, and
marks sentences its sources may not support. It runs on a laptop CPU with free,
open models. Try it on 10 open-licensed AI theses and reports, or upload your
own PDF.

![The app answers an English question and opens the cited passage, then answers a French question and marks one sentence "à vérifier"](demo/citerag-demo.gif)

Waits are sped up, with the real times shown.
**[Download the full demo](https://github.com/lara-taan/cite-rag/raw/main/demo/citerag-demo.mp4)**
(MP4, 1 min 48 s, 3.3 MB, silent) to also see an "I don't know" and an uploaded document.

## Results

Measured once on a held-out test set, after the settings were committed.

**Finding the evidence** (55 answerable questions, 1,405 passages)

| Method | Recall@1 | Recall@10 | MRR | MRR, French questions |
|---|---|---|---|---|
| BM25 (baseline) | 0.373 | 0.773 | 0.521 | 0.220 |
| Embeddings (multilingual-e5-base) | 0.473 | 0.900 | 0.659 | 0.833 |
| Hybrid (BM25 + embeddings) | 0.509 | 0.918 | 0.669 | 0.692 |
| **Hybrid + re-ranker (used)** | **0.736** | **0.936** | **0.841** | **0.962** |

The gain in MRR over BM25 is +0.320, with a 95% interval of [+0.203, +0.425].
Only 13 of the 55 questions are French, so the French scores are rough.

**Answering** (Qwen3-4B, 3 passages)

| Measure | Result |
|---|---|
| Fully correct answers | 39 of 55 (11 partly correct, 5 wrong) |
| Unanswerable questions refused | 13 of 14 |
| Sentences supported by the passage they cite | 76 of 96 |
| Unsupported sentences caught by the checker | 13 of 20 |
| Checker alarms that are right | 13 of 27 |
| Time per question on a 2-core laptop (median) | 6.8 s to search, 70.5 s to write, 9.65 s per sentence checked |

Sources: [retrieval](results/retrieval/comparison.md), [answers](results/answers/answers_test.json),
[checker](results/answers/faithfulness_test.json).

## How it works

```mermaid
flowchart LR
    Q["Question<br/>(English or French)"] --> B["BM25<br/>shared words"]
    Q --> E["Embeddings<br/>shared meaning"]
    B --> F["Merge the<br/>two rankings"]
    E --> F
    F --> R["Re-ranker<br/>reads the top 20"]
    R --> G["Qwen3-4B writes<br/>from the best 3"]
    G -->|no answer found| N["I don't know"]
    G --> C["Checker compares each<br/>sentence with its source"]
    C --> A["Answer with citations<br/>and marked sentences"]
```

- **Documents:** text is extracted from the PDFs, cleaned of headers, contents and
  reference lists, and split into passages of about 250 words.
- **Search:** BM25 catches exact names, embeddings match a French question with
  an English passage, and the re-ranker puts the best passage first.
- **Uploads:** one PDF or text file per visitor, read, then deleted from disk; its
  text stays in memory until 30 minutes pass without a question.
- **Interface:** Gradio. Passages appear first, then the answer as it is written,
  then the checks.

## Known failures and limits

- **Wrong answers come from missed evidence.** In all 5, the right passage was not
  among the 3 given to the model, which answered from a similar one instead of
  refusing. [Full analysis](results/answers/failures.md).
- **The checker is a prompt to look, not a verdict.** About half of its alarms are
  false, and its accuracy (0.781) is no better than never raising an alarm (0.792).
- **It is slow:** often one to two minutes per question.
- **An AI assistant wrote the questions, reviewed the test questions, judged which
  passages were relevant and graded the answers.** No human has checked them
  independently, and the grading of the test answers was not blind.
- **Small samples:** 69 test questions, 17 of them French.
- **The scores don't cover everything in the app.** Uploads are not benchmarked, and
  the app searches only the 1,063 passages whose rights are clear for display.

## Run it (Windows, Python 3.11, about 8 GB of free memory)

1. Install the packages:

   ```powershell
   git clone https://github.com/lara-taan/cite-rag.git
   cd cite-rag
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. Download [llama.cpp b13692 for Windows](https://github.com/ggml-org/llama.cpp/releases/download/b13692/llama-b13692-bin-win-cpu-x64.zip)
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

4. Start the app, then open http://127.0.0.1:7860. The first start downloads about
   5 GB of models and indexes the passages (about 23 minutes on a 2-core laptop).
   Later starts take about half a minute.

   ```powershell
   .\.venv\Scripts\python.exe src\gradio_app.py
   ```

Run the tests with `.\.venv\Scripts\python.exe -m pytest`. On another system, set
`LLAMA_SERVER` to the path of your own `llama-server`; only Windows has been tested.

## How it was evaluated

- **125 questions** from randomly drawn passages: 100 answerable and 25 near-miss
  questions the documents don't answer; about a quarter are in French.
- **Development and test sets are separate.** Settings were chosen on 56 development
  questions, committed, and scored once on 69 test questions.
- **Everything is recorded:** the [questions](data/qa), [settings](config.yaml)
  (seed and model versions) and [results](results).

## Documents and licences

The code is under the [MIT licence](LICENSE). The [test set](data/qa/SOURCES.md) and the
demo recordings contain extracts from the documents and are shared under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The PDFs are not in this repository. In the app and video, passages are text extracted
from them and re-split, without figures or tables. Chapters that may belong to a publisher
are not displayed ([list](data/third_party.csv)).

| Document | Author | Year | Licence |
|---|---|---|---|
| [Explainable Prompt Learning for Movie Review Sentiment Analysis](https://hdl.handle.net/10393/46044) | Stilwell, Sean | 2024 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Reducing the Cost of Test Data Labelling for Deep-Learning Systems: An Empirical Study](https://hdl.handle.net/10393/49986) | Wu, Taoyu | 2024 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Bridging Content and Behavior: A Deep Dive into Hybrid Recommendation Systems for Enhancing Personalized User Experiences](https://hdl.handle.net/10393/46576) | Ghadami, Amirhossein | 2024 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Exploring How Well Llama3 can Generate State Machines Represented in Umple](https://hdl.handle.net/10393/50664) | Pathak, Parva | 2025 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Prioritization and Evolution of Regression Tests: Data-Driven Solutions for Continuous Integration Contexts](https://hdl.handle.net/10393/50482) | Saboor Yaraghi, Ahmadreza | 2025 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [A Language-Model-Based Approach for Detecting Incompleteness in Natural-Language Requirements](https://hdl.handle.net/10393/44990) | Luitel, Dipeeka | 2023 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Enhancing Text Readability Using Deep Learning Techniques](https://hdl.handle.net/10393/43831) | Alkaldi, Wejdan | 2022 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Automated Log Analysis: Failure Prediction and Anomaly Detection Using Machine Learning and Large Language Models](https://hdl.handle.net/10393/51042) | Hadadi, Fatemeh | 2025 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [The Dawn of the Human-Machine Era: A forecast of new and emerging language technologies](https://hdl.handle.net/10393/42795) | Sayers, Dave; Sousa-Silva, Rui; Höhn, Sviatlana; et al. | 2021 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [Benchmarking Differential Privacy and Existing Anonymization or De-identification Guidance](https://hdl.handle.net/10393/49785) | Kulik, Rafal | 2024 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

This is a personal project, not affiliated with the University of Ottawa.
