"""Step 7: documents added by visitors.

A document is kept in memory only, under a long random id that only its visitor
receives, and is forgotten after some time without a question.
"""
import json
import secrets
import subprocess
import sys
import threading
import time

import clean
import split
from generate import ROOT
from process_documents import to_sentences
from read_upload import UnreadableFile


def extract_pages(data, max_pages, timeout):
    """Read the file in a separate process (see read_upload.py)."""
    try:
        run = subprocess.run([sys.executable, str(ROOT / "src" / "read_upload.py"), str(max_pages)],
                             input=data, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise UnreadableFile("This file took too long to read.")
    if run.returncode != 0:
        raise UnreadableFile("This file could not be read.")
    result = json.loads(run.stdout)
    if "error" in result:
        raise UnreadableFile(result["error"])
    return result["pages"]


def make_passages(pages, doc_id, settings, max_passages):
    """The same splitting as for the theses, with only the cleaning that is safe for any document."""
    lines = [[x.strip() for x in clean.fix_characters(text).splitlines() if x.strip()] for text in pages]
    if len(lines) > 1:
        lines = clean.remove_headers_and_footers(lines, settings["header_edge_lines"], settings["header_min_fraction"])
    words = [w for page in lines for line in page for w in line.split()]
    if len(words) < 20:
        raise UnreadableFile("Almost no text was found. Scanned documents (images of pages) are not supported.")
    if sum(map(len, words)) / len(words) > 20:
        raise UnreadableFile("The words of this document could not be separated.")
    sentences = to_sentences(lines, clean.hyphenated_vocabulary(lines))
    passages = split.make_passages(sentences, settings["target_words"], settings["overlap_words"], settings["min_words"])
    if len(passages) > max_passages:
        raise UnreadableFile(f"This document is too long: {len(words)} words.")
    return [{**p, "id": f"{doc_id}-{i:04d}", "doc_id": doc_id} for i, p in enumerate(passages)]


def index_upload(data, title, pipeline, store, config, log):
    """Read a file, make it searchable, and keep it in the store. Returns its secret id and size."""
    s, doc_id = config["app"], store.new_id()
    start = time.perf_counter()
    pages = extract_pages(data, s["max_pages"], s["read_timeout_seconds"])
    passages = make_passages(pages, doc_id, config["processing"], s["max_passages"])
    read = time.perf_counter()
    source = {"title": title, "author": "", "item_url": "", "licence": "", "licence_url": ""}
    store.add(doc_id, pipeline.new_collection(passages, {doc_id: source}))
    log.write(source="new upload", pages=len(pages), passages=len(passages),
              read=round(read - start, 2), index=round(time.perf_counter() - read, 2))
    return {"document_id": doc_id, "title": title, "pages": len(pages), "passages": len(passages)}


class UploadStore:
    def __init__(self, max_documents, minutes, clock=time.monotonic):
        self.max_documents, self.seconds, self.clock = max_documents, minutes * 60, clock
        self.documents = {}  # id -> [collection, time of last use]
        self.lock = threading.Lock()

    @staticmethod
    def new_id():
        return secrets.token_urlsafe(24)  # 192 random bits: cannot be guessed

    def full(self):
        self.forget_old()
        return len(self.documents) >= self.max_documents

    def add(self, doc_id, collection):
        with self.lock:
            self.documents[doc_id] = [collection, self.clock()]

    def get(self, doc_id):
        self.forget_old()
        with self.lock:
            if doc_id not in self.documents:
                return None
            self.documents[doc_id][1] = self.clock()
            return self.documents[doc_id][0]

    def delete(self, doc_id):
        with self.lock:
            return self.documents.pop(doc_id, None) is not None

    def forget_old(self):
        with self.lock:
            limit = self.clock() - self.seconds
            self.documents = {i: d for i, d in self.documents.items() if d[1] > limit}
