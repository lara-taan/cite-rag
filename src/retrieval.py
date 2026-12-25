"""Step 5: embedding search, hybrid search and re-ranking.

Every method returns passage ids, best first, so they can all be measured the same way.
torch is imported only when a model is loaded, to keep tests and BM25 fast.
"""
import hashlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


class EmbeddingSearch:
    """One vector per passage; the best passages are the closest to the question's vector."""

    def __init__(self, passages, model, revision, cache_dir, loaded_model=None):
        from sentence_transformers import SentenceTransformer
        self.ids = [p["id"] for p in passages]
        self.model = loaded_model or SentenceTransformer(model, revision=revision, device="cpu")
        # E5 models were trained with these prefixes, so they must be added.
        texts = ["passage: " + p["text"] for p in passages]
        # The file name depends on the model and every text: a change means a new index.
        key = hashlib.md5("\n".join([model, revision, *texts]).encode("utf-8")).hexdigest()[:12]
        path = ROOT / cache_dir / f"{model.split('/')[-1]}-{key}.npy"
        if path.exists():
            self.vectors = np.load(path)
        else:
            print(f"Indexing {len(texts)} passages. This happens once and can take many minutes on a CPU.", flush=True)
            self.vectors = self.model.encode(texts, batch_size=16, normalize_embeddings=True, show_progress_bar=True)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, self.vectors)

    def search(self, query):
        vector = self.model.encode("query: " + query, normalize_embeddings=True, show_progress_bar=False)
        # Vectors have length 1, so the dot product is the cosine similarity.
        scores = self.vectors @ vector
        return [self.ids[i] for i in np.argsort(-scores, kind="stable")]


def fuse(rankings, rrf_k, depth):
    """Reciprocal rank fusion: each ranking gives a passage 1 / (rrf_k + rank) points.

    It uses ranks, not scores, because BM25 scores and cosine similarities are
    on different scales. A smaller rrf_k favours the very top of each ranking.
    """
    points = {}
    for ranking in rankings:
        for rank, pid in enumerate(ranking[:depth], start=1):
            points[pid] = points.get(pid, 0.0) + 1 / (rrf_k + rank)
    return sorted(points, key=lambda pid: (-points[pid], pid))


class Reranker:
    """Reads the question and a passage together: more accurate than comparing
    vectors, but too slow for the whole corpus, so it only sees the top passages."""

    def __init__(self, model, revision):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model, revision=revision, device="cpu", max_length=512)
        self.seen = {}  # (question, passage id) -> score, so tuning the depth is cheap

    def rerank(self, query, ranking, text_of, depth):
        todo = [pid for pid in ranking[:depth] if (query, pid) not in self.seen]
        if todo:
            scores = self.model.predict([(query, text_of[pid]) for pid in todo], batch_size=8, show_progress_bar=False)
            self.seen.update({(query, pid): float(s) for pid, s in zip(todo, scores)})
        return reorder_top(ranking, {pid: self.seen[(query, pid)] for pid in ranking[:depth]})


def reorder_top(ranking, scores):
    """Passages with a re-ranker score first, by that score; the others keep their order."""
    return sorted(scores, key=lambda pid: -scores[pid]) + [pid for pid in ranking if pid not in scores]
