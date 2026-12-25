"""Step 6: write an answer from the retrieved passages, with citations.

The language model runs in llama.cpp's server, on this computer only. It gets
the question and a few numbered passages, and must cite them as [1], [2]...
Code then checks what can be checked without a model: do the cited numbers
exist, does every sentence have a citation, did the model refuse?
"""
import http.client
import json
import os
import re
import socket
import subprocess
import threading
import time
from pathlib import Path

import requests

from bm25 import ENGLISH_STOP, FRENCH_STOP
from split import split_sentences

ROOT = Path(__file__).resolve().parent.parent
REFUSAL = "NOT_FOUND"          # what the model writes when the passages do not answer
DONT_KNOW = {"en": "I don't know: the documents don't contain the answer.",
             "fr": "Je ne sais pas : les documents ne contiennent pas la réponse."}
# A refusal written in prose: "The report does not provide...", "Le taux n'est pas spécifié..."
PROSE_REFUSAL = re.compile(r"\b(passages?|report|thesis|rapport|thèse|question)\b.*\b(not|pas)\b[^.]{0,30}\b"
                           r"(provid|specif|mention|address|stat|spécifi|fourni|indiqu)"
                           r"|\b(not|pas)\b[^.]{0,30}\b(provid|specif|mention|address|stat|spécifi|fourni|indiqu)"
                           r"[^.]*\bpassages?\b", re.I)
LANGUAGE_NAME = {"en": "English", "fr": "French"}
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# A sentence that only points to a passage ("This is mentioned in [2].") and states no fact.
POINTER = re.compile(r"(this|it|cela|ceci|c'|il|elle)\s*(is|was|est)\s+(\w+\s+)?(in|dans)(\s+(the|le|passages?))*\W*", re.I)

SYSTEM = f"""You answer questions about academic documents, using only the numbered passages you are given.
Rules:
- Use only facts stated in the passages. Do not use other knowledge.
- Answer in 1 to 3 short sentences. Answer every part of the question.
- End every sentence with the number of the passage it comes from, like [1] or [2].
- If the passages do not contain the answer, reply with exactly {REFUSAL} and nothing else."""


def detect_language(question):
    """French if it has more French function words than English ones, or French accents."""
    words = re.findall(r"[^\W\d_]+", question.lower())
    french = sum(w in FRENCH_STOP - ENGLISH_STOP for w in words) + len(re.findall("[éèêàùçôîœ]", question.lower()))
    return "fr" if french > sum(w in ENGLISH_STOP - FRENCH_STOP for w in words) else "en"


def build_messages(question, language, passages):
    """passages: dicts with "title" and "text", best first."""
    blocks = [f'[{i}] From "{p["title"]}":\n{p["text"]}' for i, p in enumerate(passages, start=1)]
    user = "\n\n".join([*blocks, f"Question: {question}", f"Answer in {LANGUAGE_NAME[language]}."])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse_answer(text, n_passages):
    """Split the model's text into sentences with their citations.

    Citations to passages that were not given are removed and counted.
    A sentence without its own citation is kept and marked by an empty list."""
    if REFUSAL in text or not text.strip():
        return {"refused": True, "sentences": [], "invalid_citations": 0}
    # Models write "fact. [1]" as well as "fact [1].": move the citation inside the sentence.
    text = re.sub(r"([.!?])\s*((?:\[\d+(?:\s*,\s*\d+)*\]\s*)+)", lambda m: f" {m[2].strip()}{m[1]} ", text.strip())
    sentences, invalid = [], 0
    for line in text.splitlines():
        for sentence in split_sentences(line.strip()):
            numbers = [int(n) for group in CITATION.findall(sentence) for n in group.split(",")]
            valid = sorted({n for n in numbers if 1 <= n <= n_passages})
            invalid += sum(not 1 <= n <= n_passages for n in numbers)
            clean = re.sub(r"\s+([.!?,;])", r"\1", CITATION.sub("", sentence)).strip(" -*")
            if re.search(r"\w", clean) and not POINTER.fullmatch(clean):
                sentences.append({"text": re.sub(r"\s+", " ", clean), "citations": valid})
            elif sentences:  # a citation alone, or a pointer, belongs to the sentence before it
                sentences[-1]["citations"] = sorted({*sentences[-1]["citations"], *valid})
    # An answer that admits the passages lack the information counts as "I don't know".
    if any(PROSE_REFUSAL.search(s["text"]) for s in sentences):
        return {"refused": True, "sentences": [], "invalid_citations": invalid}
    return {"refused": not sentences, "sentences": sentences, "invalid_citations": invalid}


class Stop:
    """Lets another thread interrupt an answer, for example when the visitor leaves.

    The model reads the passages for about a minute before its first word. Nothing
    can be checked in between, so stopping cuts the connection we are waiting on."""

    def __init__(self):
        self.stopped, self.connection, self.lock = False, None, threading.Lock()

    def watch(self, connection):
        with self.lock:
            self.connection = connection
            if self.stopped:
                self.cut()

    def now(self):
        with self.lock:
            self.stopped = True
            self.cut()

    def cut(self):
        if self.connection:
            try:
                self.connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # already closed


class LanguageModel:
    """Starts llama.cpp's server for one model file, and stops it at the end.

    127.0.0.1 means that only this computer can reach the server."""

    def __init__(self, server, model_path, context, threads, reading_threads, port, max_tokens, seed, reading_batch=2048):
        self.url = f"http://127.0.0.1:{port}"
        self.options = {"temperature": 0, "seed": seed, "max_tokens": max_tokens,
                        "chat_template_kwargs": {"enable_thinking": False}}
        self.process = subprocess.Popen(
            [os.environ.get("LLAMA_SERVER") or str(ROOT / server), "-m", str(model_path), "-c", str(context), "-t", str(threads),
             "-tb", str(reading_threads), "-np", "1",
             "-b", str(reading_batch),  # it can only be interrupted between two batches
             "--cache-ram", "0",  # by default it keeps old prompts, up to 8 GB of memory
             "--host", "127.0.0.1", "--port", str(port)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(180):
            if self.process.poll() is not None:
                raise RuntimeError("the language model server stopped while starting")
            try:
                if requests.get(self.url + "/health", timeout=2).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(1)
        self.close()
        raise RuntimeError("the language model server did not start")

    def write(self, messages):
        """Returns the text and the server's own timings."""
        reply = requests.post(self.url + "/v1/chat/completions", json={"messages": messages, **self.options}, timeout=600)
        reply.raise_for_status()
        reply = reply.json()
        return reply["choices"][0]["message"]["content"].strip(), reply.get("timings", {})

    def stream(self, messages, stop=None):
        """The same request, but yields the text piece by piece while it is written."""
        body = json.dumps({"messages": messages, **self.options, "stream": True})
        connection = http.client.HTTPConnection(self.url.removeprefix("http://"), timeout=600)
        try:
            connection.connect()
            if stop:
                stop.watch(connection.sock)
            connection.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
            reply = connection.getresponse()
            if reply.status != 200:
                raise RuntimeError(f"the language model server answered {reply.status}")
            for line in reply:  # each line is "data: {json}", then "data: [DONE]"
                if line.startswith(b"data: {"):
                    choices = json.loads(line[6:])["choices"]
                    piece = choices[0]["delta"].get("content") if choices else None
                    if piece:
                        yield piece
        finally:
            connection.close()  # this also stops the writing

    def close(self):
        self.process.terminate()
        self.process.wait(timeout=30)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
