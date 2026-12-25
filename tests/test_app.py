"""The pipeline and uploads with small fake models, so these tests take seconds, not minutes."""
import http.client
import io
import json
import socket
import threading
import time

import numpy as np
import pytest
import yaml

from generate import DONT_KNOW, REFUSAL, ROOT, LanguageModel, Stop
from pipeline import Pipeline
from read_upload import UnreadableFile, read_pages
from times import summarize
from uploads import UploadStore, make_passages

CONFIG = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
SOURCE = {"title": "A thesis", "author": "Doe, Jane", "item_url": "https://example.org/1", "licence": "CC BY 4.0",
          "licence_url": "https://creativecommons.org/licenses/by/4.0/"}


class FakeEmbedder:
    """Counts letters: texts with the same words get close vectors."""

    def encode(self, texts, **_):
        one = isinstance(texts, str)
        v = np.array([[t.lower().count(c) + 0.01 for c in "abcdefghijklmnopqrstuvwxyz"] for t in ([texts] if one else texts)])
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        return v[0] if one else v


class FakeReranker:
    def __init__(self, score=5.0):
        self.score, self.seen = score, {}

    def rerank(self, question, ranking, text_of, depth):
        self.seen.update({(question, pid): self.score - i for i, pid in enumerate(ranking[:depth])})
        return ranking


class FakeWriter:
    def __init__(self, *pieces):
        self.pieces, self.messages = pieces, []

    def stream(self, messages, stop=None):
        self.messages.append(messages)
        yield from self.pieces


class FakeChecker:
    def support(self, sentence, sources):
        return 0.1 if "wrong" in sentence else 0.9


def passage(i, text):
    return {"id": f"t-{i}", "doc_id": "t", "section": "", "page_start": i, "page_end": i, "text": text}


def make(writer, score=5.0):
    p = Pipeline(CONFIG, FakeEmbedder(), FakeReranker(score), writer, FakeChecker())
    built_in = p.new_collection([passage(1, "The optimizer is Adam."), passage(2, "The rate is 0.01."), passage(3, "Cats sleep.")], {"t": SOURCE})
    return p, built_in


def kind(events, name):
    return [e for e in events if e["type"] == name]


def ask(writer, question, score=5.0):
    p, built_in = make(writer, score)
    return list(p.ask(question, built_in)), p


# --- Answers ---

def test_an_answer_arrives_in_order_with_sources_and_checks():
    events, p = ask(FakeWriter("It is ", "Adam [1]. ", "This is wrong [2]."), "Which optimizer is used?")
    assert [e["type"] for e in events] == ["passages", "text", "text", "text", "answer", "check", "check", "done"]
    assert events[0]["passages"][0]["licence"] == "CC BY 4.0"
    assert [s["citations"] for s in kind(events, "answer")[0]["sentences"]] == [[1], [2]]
    assert [c["supported"] for c in kind(events, "check")] == [True, False]
    assert p.reranker.seen == {}  # the question is not kept


def test_the_refusal_word_is_never_shown_even_in_pieces():
    events, _ = ask(FakeWriter("NOT", "_FO", "UND"), "Quel est le taux de réussite ?")
    assert not kind(events, "text") and REFUSAL not in json.dumps(events)
    assert kind(events, "answer")[0]["message"] == DONT_KNOW["fr"]


def test_nothing_is_written_when_no_passage_is_relevant():
    writer = FakeWriter("Invented [1].")
    events, _ = ask(writer, "What is the capital of Peru?", score=CONFIG["answers"]["min_score"] - 1)
    assert kind(events, "answer")[0]["refused"]
    assert writer.messages == []


# --- Uploads ---

TEXT = ("The zebra project started in Lyon. Its budget is 700 euros and its leader is Mona. " * 5).encode()


def test_old_uploads_are_forgotten():
    now = [0]
    store = UploadStore(max_documents=1, minutes=30, clock=lambda: now[0])
    store.add("a", "collection")
    now[0] = 29 * 60
    assert store.get("a") == "collection" and store.full()  # a question restarts the 30 minutes
    now[0] = 58 * 60
    assert store.get("a") == "collection"
    now[0] = 89 * 60
    assert store.get("a") is None and not store.full()


def test_a_real_pdf_is_read_with_its_page_limit():
    from pypdf import PdfWriter
    pdf = PdfWriter()
    for _ in range(3):
        pdf.add_blank_page(200, 200)
    data = io.BytesIO()
    pdf.write(data)
    assert [p.strip() for p in read_pages(data.getvalue(), 3)] == ["", "", ""]
    with pytest.raises(UnreadableFile, match="3 pages"):
        read_pages(data.getvalue(), 2)
    with pytest.raises(UnreadableFile, match="Scanned"):
        make_passages(["", "", ""], "d", CONFIG["processing"], 300)


# --- Stopping ---

def test_stopping_before_the_first_word_frees_us_at_once():
    """The fake model server is like the real one: silent while it reads the question,
    and it hangs up when we do."""
    def serve(server):
        connection, _ = server.accept()
        while connection.recv(4096):
            pass
        connection.close()

    with socket.create_server(("127.0.0.1", 0)) as silent:
        threading.Thread(target=serve, args=(silent,), daemon=True).start()
        model = LanguageModel.__new__(LanguageModel)  # without starting the real server
        model.url, model.options = f"http://127.0.0.1:{silent.getsockname()[1]}", {}
        stop = Stop()
        threading.Timer(0.3, stop.now).start()
        start = time.perf_counter()
        with pytest.raises((OSError, http.client.HTTPException)):
            list(model.stream([], stop))
        assert time.perf_counter() - start < 2


# --- Times ---

def test_times_are_summarised_by_source_and_stage():
    rows = [{"source": "built-in", "waited": 0, "search": i, "answer": 10, "check": 1} for i in range(1, 11)]
    s = summarize([*rows, {"source": "built-in", "error": "RuntimeError"}])["built-in"]
    assert s["search"] == {"n": 10, "median": 5.5, "p90": 9} and s["total"]["median"] == 16.5 and s["errors"]["n"] == 1
