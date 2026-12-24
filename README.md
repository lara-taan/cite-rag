# Question answering over open-licensed AI theses

A question-answering system over English theses and reports on AI, machine
learning and software engineering from uO Research, the University of Ottawa's
open repository. Questions can be asked in English or French, and the answer
comes in the same language. It aims to cite its sources, say "I don't know"
when the documents don't contain the answer, and flag sentences the sources
don't support. It runs on a CPU with free, open models.

**Status:** in progress. Step 1 of 9 (setup and documents) is done. No results yet.

This is a personal project, not affiliated with the University of Ottawa.

## Setup (Windows PowerShell, Python 3.11)

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m pytest

## Documents

Every document is under a Creative Commons licence (CC BY 4.0 or CC BY-SA 4.0).
`data/documents.csv` lists the title, author, date, source link and licence of
each one. The PDFs are not stored in this repository; to fetch them and check
them against the repository's checksums:

    .\.venv\Scripts\python.exe src\download_documents.py
