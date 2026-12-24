# Bilingual RAG over public university documents

A French/English question-answering system over public University of Ottawa
regulations. It aims to cite its sources, say "I don't know" when the documents
don't contain the answer, and flag sentences the sources don't support. It runs
on a CPU with free, open models.

**Status:** in progress (step 1 of 9, setup and documents). No results yet.

This is a personal project, not affiliated with the University of Ottawa.

## Setup (Windows PowerShell, Python 3.11)

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m pytest

## Documents

The documents are not in this repository because we found no licence allowing
redistribution. `data/documents.csv` lists each source. To fetch them:

    .\.venv\Scripts\python.exe src\download_documents.py
