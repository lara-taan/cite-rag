"""Step 7: one question in, one checked answer out.

This is the frozen system of steps 5 and 6 in one place: hybrid search,
re-ranking, a cited answer or "I don't know", then the faithfulness check.
The interface (gradio_app.py) uses it for the built-in documents and for uploads.

`ask` is a generator: it gives each result as soon as it is ready, because the
whole answer takes more than a minute on a laptop.
"""
import csv
import time

import numpy as np

from bm25 import BM25
from evaluate_bm25 import load_jsonl
from faithfulness import EntailmentModel, is_supported, missing_numbers
from generate import DONT_KNOW, REFUSAL, ROOT, LanguageModel, build_messages, detect_language, parse_answer
from retrieval import EmbeddingSearch, Reranker, fuse


class Collection:
    """Some passages that can be searched together: the built-in documents, or one upload."""

    def __init__(self, passages, vectors, sources, bm25_settings):
        """sources: {doc_id: {"title": ..., "author": ..., ...}} shown next to each passage."""
        self.passages = {p["id"]: p for p in passages}
        self.ids = [p["id"] for p in passages]
        self.vectors, self.sources = vectors, sources
        self.bm25 = BM25(passages, **bm25_settings)

    def hybrid(self, question, question_vector, rrf_k, depth):
        words = [pid for pid, _ in self.bm25.search(question)]
        meaning = [self.ids[i] for i in np.argsort(-(self.vectors @ question_vector), kind="stable")]
        return fuse([words, meaning], rrf_k, depth)


class Pipeline:
    def __init__(self, config, embedder, reranker, writer, checker):
        """The four models are passed in, so the tests can use small fakes."""
        self.config, self.search_settings = config, config["retrieval"]["final"]
        self.embedder, self.reranker, self.writer, self.checker = embedder, reranker, writer, checker

    def new_collection(self, passages, sources):
        texts = ["passage: " + p["text"] for p in passages]
        vectors = self.embedder.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False)
        return Collection(passages, vectors, sources, self.config["retrieval"]["bm25"])

    def search(self, question, collection):
        """[(passage, re-ranker score)], best first."""
        s = self.search_settings
        vector = self.embedder.encode("query: " + question, normalize_embeddings=True, show_progress_bar=False)
        ranking = collection.hybrid(question, vector, s["rrf_k"], self.config["retrieval"]["fusion_depth"])
        text_of = {pid: collection.passages[pid]["text"] for pid in ranking}
        ranking = self.reranker.rerank(question, ranking, text_of, s["rerank_depth"])
        found = [(collection.passages[pid], self.reranker.seen[(question, pid)]) for pid in ranking[:s["rerank_depth"]]]
        self.reranker.seen.clear()  # that cache was for tuning: do not keep visitors' questions
        return found

    def ask(self, question, collection, stop=None):
        """Yields dictionaries: passages, text (the answer so far), answer, check (one per sentence), done.

        stop: a generate.Stop, to interrupt the writing."""
        a, f = self.config["answers"], self.config["faithfulness"]
        language, seconds = detect_language(question), {}

        start = time.perf_counter()
        found = self.search(question, collection)[:a["passages"]]
        given = [{**p, **collection.sources[p["doc_id"]]} for p, _ in found]
        seconds["search"] = round(time.perf_counter() - start, 2)
        yield {"type": "passages", "passages": given}

        start = time.perf_counter()
        text = ""
        if found[0][1] >= a["min_score"]:  # below: nothing relevant, so do not even try
            for piece in self.writer.stream(build_messages(question, language, given), stop):
                text += piece
                # Hold back the start of the text while it could still be the refusal code word.
                if not REFUSAL.startswith(text.strip()) and REFUSAL not in text:
                    yield {"type": "text", "text": text}
        answer = parse_answer(text, len(given))
        seconds["answer"] = round(time.perf_counter() - start, 2)
        yield {"type": "answer", "refused": answer["refused"], "sentences": answer["sentences"],
               "message": DONT_KNOW[language] if answer["refused"] else ""}

        start = time.perf_counter()
        for i, sentence in enumerate(answer["sentences"]):
            # A sentence without a citation is compared with every passage the model was given.
            cited = [given[n - 1]["text"] for n in sentence["citations"]] or [p["text"] for p in given]
            supported = is_supported(self.checker.support(sentence["text"], cited),
                                     missing_numbers(sentence["text"], cited), f["threshold"], f["check_numbers"])
            yield {"type": "check", "sentence": i, "supported": supported}
        seconds["check"] = round(time.perf_counter() - start, 2)
        yield {"type": "done", "seconds": seconds, "language": language, "refused": answer["refused"],
               "sentences": len(answer["sentences"])}


def load_models(config):
    """The real models. The first time, they are downloaded (about 5 GB in all)."""
    from huggingface_hub import hf_hub_download
    from sentence_transformers import SentenceTransformer
    r, a, f = config["retrieval"], config["answers"], config["faithfulness"]
    e, m = r["embeddings"][r["final"]["embedding"]], a["models"][a["model"]]
    path = hf_hub_download(m["repo"], m["file"], revision=m["revision"])
    writer = LanguageModel(a["server"], path, a["context"], a["threads"], a["reading_threads"], a["port"],
                           a["max_tokens"], config["seed"], config["app"]["reading_batch"])
    return (SentenceTransformer(e["model"], revision=e["revision"], device="cpu"), Reranker(**r["reranker"]), writer,
            EntailmentModel(f["model"], f["revision"], f["window_sentences"]))


def built_in_collection(config, embedder, show_hidden=False):
    """The 10 theses and reports, without the passages that may belong to a publisher."""
    r = config["retrieval"]
    e = r["embeddings"][r["final"]["embedding"]]
    passages = load_jsonl(ROOT / config["processing"]["passages_file"])
    vectors = EmbeddingSearch(passages, e["model"], e["revision"], r["cache_dir"], loaded_model=embedder).vectors
    keep = [i for i, p in enumerate(passages) if p["show_in_demo"] or show_hidden]
    with open(ROOT / config["documents"]["manifest"], encoding="utf-8") as file:
        sources = {row["doc_id"]: {k: row[k] for k in ("title", "author", "item_url", "licence", "licence_url")}
                   for row in csv.DictReader(file)}
    return Collection([passages[i] for i in keep], vectors[keep], sources, r["bm25"])
