"""The Gradio interface with the same small fake models as test_app.py."""
import json
from types import SimpleNamespace

from generate import DONT_KNOW, REFUSAL
from gradio_app import BUILT_IN, UPLOADED, create_demo, sources_html, TEXT
from test_app import CONFIG, TEXT as UPLOAD_TEXT, FakeWriter, make, passage, SOURCE
from times import TimeLog, summarize

VISITOR = SimpleNamespace(session_hash="visitor")


def handlers(writer, tmp_path):
    pipeline, built_in = make(writer)
    demo = create_demo(CONFIG, pipeline, built_in, TimeLog(tmp_path / "times.jsonl"))
    return {f.fn.__name__: f.fn for f in demo.fns.values() if f.fn}


def test_an_answer_shows_its_citations_flags_and_sources(tmp_path):
    ask = handlers(FakeWriter("It is Adam [1]. ", "This is wrong [2]."), tmp_path)["ask"]
    answer, sources = list(ask("Which optimizer is used?", BUILT_IN, None, VISITOR))[-1]
    assert "It is Adam. [1]" in answer
    assert answer.count('class="doubt"') == 1 and "This is wrong." in answer.split('class="doubt"')[1]
    assert "CC BY 4.0" in sources and "Doe, Jane" in sources
    rows = [json.loads(line) for line in (tmp_path / "times.jsonl").read_text(encoding="utf-8").splitlines()]
    assert summarize(rows)["built-in"]["total"]["n"] == 1


def test_the_refusal_word_is_never_shown(tmp_path):
    ask = handlers(FakeWriter("NOT", "_FOUND"), tmp_path)["ask"]
    steps = list(ask("Quel est le taux de réussite ?", BUILT_IN, None, VISITOR))
    assert REFUSAL not in str(steps) and DONT_KNOW["fr"] in steps[-1][0]


def test_text_from_documents_cannot_become_html(tmp_path):
    bad = passage(1, "<script>alert(1)</script><img src=x onerror=alert(1)>")
    shown = sources_html(TEXT["en"], [{**bad, **SOURCE, "title": "<b>x</b>", "item_url": "javascript:alert(1)"}])
    assert "<script" not in shown and "<img" not in shown and "<b>" not in shown and 'href="javascript' not in shown
    ask = handlers(FakeWriter("<img src=x> is Adam [1]."), tmp_path)["ask"]
    assert not any("<img" in answer for answer, _ in ask("Which optimizer is used?", BUILT_IN, None, VISITOR))


def test_an_upload_can_be_asked_then_forgotten_and_leaves_no_file(tmp_path):
    h = handlers(FakeWriter("The budget is 700 euros [1]."), tmp_path)
    file = tmp_path / "notes.txt"
    file.write_bytes(UPLOAD_TEXT)
    document, message, where = h["add"](str(file), None)
    assert not file.exists() and "Ready" in message
    assert "zebra" in list(h["ask"]("What is the budget?", UPLOADED, document, VISITOR))[-1][1]
    assert "zebra" not in str(list(h["ask"]("What is the zebra budget?", BUILT_IN, document, VISITOR)))
    h["remove"](document)
    assert "no longer here" in str(list(h["ask"]("What is the budget?", UPLOADED, document, VISITOR)))
    log = (tmp_path / "times.jsonl").read_text(encoding="utf-8")
    assert "budget" not in log and "notes" not in log and document["document_id"] not in log


def test_a_bad_file_gets_a_message_and_is_deleted(tmp_path):
    file = tmp_path / "scan.pdf"
    file.write_bytes(b"%PDF-1.4 broken")
    document, message, _ = handlers(FakeWriter("x"), tmp_path)["add"](str(file), None)
    assert document is None and "could not be read" in message and not file.exists()


def test_the_stop_button_ends_only_that_visitors_answer(tmp_path):
    seen = []

    class Slow:
        def stream(self, messages, stop=None):
            for word in ("one ", "two ", "three "):
                seen.append(word)
                yield word
    h = handlers(Slow(), tmp_path)
    steps = h["ask"]("Which optimizer is used?", BUILT_IN, None, VISITOR)
    for _ in range(3):  # searching, passages, first word
        next(steps)
    h["stop_answer"](SimpleNamespace(session_hash="somebody else"))
    next(steps)
    h["stop_answer"](VISITOR)
    rest = list(steps)
    assert len(rest) == 1 and "Stopped." in rest[0][0] and len(seen) == 3


def test_an_answer_cut_while_the_model_reads_says_stopped_and_is_not_an_error(tmp_path):
    class Cut:
        def stream(self, messages, stop=None):
            stop.now()
            raise ConnectionAbortedError
            yield
    steps = list(handlers(Cut(), tmp_path)["ask"]("Which optimizer is used?", BUILT_IN, None, VISITOR))
    assert "Stopped." in steps[-1][0] and not (tmp_path / "times.jsonl").exists()
