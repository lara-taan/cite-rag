"""The web app with small fake models, so these tests take seconds, not minutes."""
import asyncio
import io
import json
import re
import socket
import threading
import time

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from generate import DONT_KNOW, REFUSAL, ROOT, LanguageModel, Stop
from pipeline import Pipeline
from read_upload import UnreadableFile, read_pages
from server import Busy, TimeLog, Turns, close_when_left, create_app
from summarize_times import summarize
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


def client_for(writer, tmp_path, score=5.0):
    p, built_in = make(writer, score)
    return TestClient(create_app(CONFIG, p, built_in, TimeLog(tmp_path / "times.jsonl"))), p


def ask(client, question, document_id=None):
    r = client.post("/api/ask", json={"question": question, "document_id": document_id})
    assert r.status_code == 200, r.text
    return [json.loads(line) for line in r.text.splitlines()]


def kind(events, name):
    return [e for e in events if e["type"] == name]


# --- Answers ---

def test_an_answer_arrives_in_order_with_sources_and_checks(tmp_path):
    client, p = client_for(FakeWriter("It is ", "Adam [1]. ", "This is wrong [2]."), tmp_path)
    events = ask(client, "Which optimizer is used?")
    assert [e["type"] for e in events] == ["passages", "text", "text", "text", "answer", "check", "check", "done"]
    assert events[0]["passages"][0]["licence"] == "CC BY 4.0"
    assert [s["citations"] for s in kind(events, "answer")[0]["sentences"]] == [[1], [2]]
    assert [c["supported"] for c in kind(events, "check")] == [True, False]
    assert p.reranker.seen == {}  # the question is not kept


def test_the_refusal_word_is_never_shown_even_in_pieces(tmp_path):
    client, _ = client_for(FakeWriter("NOT", "_FO", "UND"), tmp_path)
    events = ask(client, "Quel est le taux de réussite ?")
    assert not kind(events, "text") and REFUSAL not in json.dumps(events)
    assert kind(events, "answer")[0]["message"] == DONT_KNOW["fr"]


def test_nothing_is_written_when_no_passage_is_relevant(tmp_path):
    writer = FakeWriter("Invented [1].")
    client, _ = client_for(writer, tmp_path, score=CONFIG["answers"]["min_score"] - 1)
    assert kind(ask(client, "What is the capital of Peru?"), "answer")[0]["refused"]
    assert writer.messages == []


def test_a_failure_gives_a_message_without_details(tmp_path):
    class Broken:
        def stream(self, messages, stop=None):
            raise RuntimeError("secret path")
    client, _ = client_for(Broken(), tmp_path)
    for _ in range(CONFIG["app"]["max_waiting"] + 3):  # a failure must give its place back
        events = ask(client, "Which optimizer is used?")
        assert events[-1]["type"] == "error" and "secret" not in json.dumps(events)


@pytest.mark.parametrize("question", ["", "ab", "x" * 501])
def test_empty_and_huge_questions_are_refused(tmp_path, question):
    client, _ = client_for(FakeWriter("x"), tmp_path)
    assert client.post("/api/ask", json={"question": question}).status_code == 422


# --- Uploads ---

TEXT = ("The zebra project started in Lyon. Its budget is 700 euros and its leader is Mona. " * 5).encode()


def upload(client, data, name="notes.txt"):
    return client.post("/api/documents", content=data, headers={"X-Filename": name})


def test_an_upload_is_private_and_can_be_deleted(tmp_path):
    client, _ = client_for(FakeWriter("The budget is 700 euros [1]."), tmp_path)
    r = upload(client, TEXT, "r%C3%A9sum%C3%A9.txt")
    assert r.status_code == 200, r.text
    doc = r.json()
    assert doc["title"] == "résumé.txt"
    mine = ask(client, "What is the budget?", doc["document_id"])
    assert all("zebra" in p["text"] for p in mine[0]["passages"])
    # Another visitor, without the id, never sees it.
    assert "zebra" not in json.dumps(ask(client, "What is the zebra budget?"))
    assert doc["document_id"] not in client.get("/api/status").text
    assert client.request("DELETE", "/api/documents", headers={"X-Document-Id": doc["document_id"]}).status_code == 200
    assert client.post("/api/ask", json={"question": "What is the budget?", "document_id": doc["document_id"]}).status_code == 404


def test_the_time_log_never_holds_the_question_or_the_document(tmp_path):
    client, _ = client_for(FakeWriter("The budget is 700 euros [1]."), tmp_path)
    doc = upload(client, TEXT, "salaries.txt").json()
    ask(client, "What is the budget?", doc["document_id"])
    log = (tmp_path / "times.jsonl").read_text(encoding="utf-8")
    assert len(log.splitlines()) == 2
    assert {"search", "answer", "check", "waited"} <= set(json.loads(log.splitlines()[1]))
    assert not re.search(r"budget|zebra|salaries|700", log) and doc["document_id"] not in log


def test_files_that_cannot_be_used_get_a_clear_message(tmp_path):
    client, _ = client_for(FakeWriter("x"), tmp_path)
    for data, words in [(b"%PDF-1.4 broken", "could not be read"), (b"\xff\xfe\x00binary", "not a PDF"), (b"Too short.", "no text")]:
        r = upload(client, data)
        assert r.status_code == 422 and words in r.json()["detail"]
    assert upload(client, b"x" * (CONFIG["app"]["max_megabytes"] * 1024 * 1024 + 1)).status_code == 413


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


# --- Turns ---

def test_only_one_question_at_a_time_and_a_full_queue_refuses():
    turns, order = Turns(max_waiting=1), []

    def work(name):
        with turns.turn():
            order.append(name + " in")
            time.sleep(0.1)
            order.append(name + " out")
    threads = [threading.Thread(target=work, args=(n,)) for n in "ab"]
    for t in threads:
        t.start()
        time.sleep(0.02)
    with pytest.raises(Busy):
        with turns.turn():
            pass
    for t in threads:
        t.join()
    assert order == ["a in", "a out", "b in", "b out"]
    with turns.turn():
        pass


def test_work_stops_when_the_visitor_leaves():
    stopped = []

    def results():
        try:
            yield "one"
            yield "two"
        finally:
            stopped.append(True)

    async def visit():
        lines = close_when_left(results(), Stop())
        assert await anext(lines) == "one"
        await lines.aclose()
    asyncio.run(visit())
    assert stopped


def test_leaving_before_the_first_word_frees_the_model_at_once():
    """The fake model server is like the real one: silent while it reads the question,
    and it hangs up when the visitor does."""
    def serve(server):
        connection, _ = server.accept()
        while connection.recv(4096):
            pass
        connection.close()

    with socket.create_server(("127.0.0.1", 0)) as silent:
        threading.Thread(target=serve, args=(silent,), daemon=True).start()
        model = LanguageModel.__new__(LanguageModel)  # without starting the real server
        model.url, model.options = f"http://127.0.0.1:{silent.getsockname()[1]}", {}
        turns, stop = Turns(max_waiting=1), Stop()

        def results():
            try:
                with turns.turn():
                    yield "passages"
                    yield from model.stream([], stop)
            except Exception:
                yield "error"

        async def visit():
            lines = close_when_left(results(), stop)
            assert await anext(lines) == "passages"
            waiting = asyncio.create_task(anext(lines))
            await asyncio.sleep(0.3)
            waiting.cancel()  # what the web server does when the visitor leaves
            with pytest.raises(asyncio.CancelledError):
                await waiting
        asyncio.run(visit())
        start = time.perf_counter()
        with turns.turn():
            pass
        assert time.perf_counter() - start < 2


# --- Page ---

def test_the_page_never_inserts_html_and_has_both_languages(tmp_path):
    client, _ = client_for(FakeWriter("x"), tmp_path)
    assert client.get("/").status_code == 200
    script = client.get("/app.js").text
    assert "innerHTML" not in script and "insertAdjacentHTML" not in script
    used = set(re.findall(r'data-t="(\w+)"', client.get("/").text))
    for language in ("en", "fr"):
        block = script.split(f"  {language}: {{")[1].split("\n  },")[0]
        assert not {k for k in used if not re.search(rf"\b{k}:", block)}


def test_times_are_summarised_by_source_and_stage():
    rows = [{"source": "built-in", "waited": 0, "search": i, "answer": 10, "check": 1} for i in range(1, 11)]
    s = summarize([*rows, {"source": "built-in", "error": "RuntimeError"}])["built-in"]
    assert s["search"] == {"n": 10, "median": 5.5, "p90": 9} and s["total"]["median"] == 16.5 and s["errors"]["n"] == 1
