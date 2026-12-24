"""Step 5: compare every retrieval method on the same questions.

Run from the project root:
  python src/evaluate_retrieval.py dev     tune, choose settings, measure speed
  python src/evaluate_retrieval.py test    final scores, with the frozen settings

The test run uses the settings in config.yaml (retrieval.final). It refuses to
start if code or settings have uncommitted changes, or if test results already
exist, so the test set is scored once, with settings fixed beforehand.
"""
import csv
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

import metrics
from bm25 import BM25
from evaluate_bm25 import breakdown, load_jsonl
from process_documents import git_commit
from retrieval import EmbeddingSearch, Reranker, fuse

ROOT = Path(__file__).resolve().parent.parent


class Methods:
    """Loads each model once and gives the ranking of any method for a question."""

    def __init__(self, config, passages):
        self.settings = config["retrieval"]
        self.text_of = {p["id"]: p["text"] for p in passages}
        bm25 = BM25(passages, **self.settings["bm25"])
        self.engines = {"bm25": lambda q: [pid for pid, _ in bm25.search(q)]}
        for name, m in self.settings["embeddings"].items():
            self.engines[name] = EmbeddingSearch(passages, m["model"], m["revision"], self.settings["cache_dir"]).search
        self.reranker = Reranker(**self.settings["reranker"])
        self.rankings = {}

    def first_stage(self, name, question):
        key = (name, question)
        if key not in self.rankings:
            self.rankings[key] = self.engines[name](question)
        return self.rankings[key]

    def hybrid(self, question, embedding, rrf_k):
        return fuse([self.first_stage("bm25", question), self.first_stage(embedding, question)],
                    rrf_k, self.settings["fusion_depth"])

    def rank(self, method, question, s):
        """s: settings with embedding, rrf_k and rerank_depth."""
        if method in self.engines:
            return self.first_stage(method, question)
        ranking = self.hybrid(question, s["embedding"], s["rrf_k"])
        if method == "hybrid+rerank":
            ranking = self.reranker.rerank(question, ranking, self.text_of, s["rerank_depth"])
        return ranking

    def names(self):
        return [*self.engines, "hybrid", "hybrid+rerank"]


def seconds_per_question(methods, questions, s):
    """Median time for one question, with nothing cached and the models already loaded."""
    result = {}
    for method in methods.names():
        times = []
        for q in questions:
            methods.rankings.clear()
            methods.reranker.seen.clear()
            start = time.perf_counter()
            methods.rank(method, q["question"], s)
            times.append(time.perf_counter() - start)
        result[method] = round(statistics.median(times), 3)
    return result


def compare(methods, questions, s, recall_at, seed):
    """Scores of every method, and its difference from BM25 on the same questions."""
    rows = {m: [{"question": q, "ranked": methods.rank(m, q["question"], s)} for q in questions] for m in methods.names()}
    measures = {"recall@1": lambda r: metrics.recall_at_k(r["ranked"], r["question"], 1),
                "recall@10": lambda r: metrics.recall_at_k(r["ranked"], r["question"], 10),
                "mrr": lambda r: metrics.reciprocal_rank(r["ranked"], r["question"])}
    table = {}
    for m, rs in rows.items():
        table[m] = {"all": metrics.summarize(rs, recall_at), "by_language": breakdown(rs, "language", recall_at),
                    "by_type": breakdown(rs, "type", recall_at)}
        if m != "bm25":
            table[m]["difference_from_bm25"] = {}
            for name, f in measures.items():
                gaps = [f(a) - f(b) for a, b in zip(rs, rows["bm25"])]
                table[m]["difference_from_bm25"][name] = {
                    "mean": round(metrics.mean(gaps), 3), "interval_95": metrics.bootstrap_interval(gaps, seed)}
    return table, rows


def tune(methods, questions, grid, recall_at):
    """Choose the hybrid first (Recall@10, then MRR), then how many passages to re-rank (MRR)."""
    def score(method, s):
        return metrics.summarize([{"question": q, "ranked": methods.rank(method, q["question"], s)} for q in questions], recall_at)

    hybrids = [{"embedding": e, "rrf_k": k, **score("hybrid", {"embedding": e, "rrf_k": k})}
               for e in methods.settings["embeddings"] for k in grid["rrf_k"]]
    best = max(hybrids, key=lambda r: (r["recall@10"], r["mrr"]))
    chosen = {"embedding": best["embedding"], "rrf_k": best["rrf_k"]}
    reranks = [{"rerank_depth": d, **score("hybrid+rerank", {**chosen, "rerank_depth": d})} for d in grid["rerank_depth"]]
    chosen["rerank_depth"] = max(reranks, key=lambda r: (r["mrr"], -r["rerank_depth"]))["rerank_depth"]
    return chosen, {"hybrid": hybrids, "hybrid+rerank": reranks}


def main():
    split = sys.argv[1]
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    settings, recall_at = config["retrieval"], config["bm25"]["recall_at"]
    out = ROOT / "results" / "retrieval"
    commit = git_commit()
    if split == "test":
        if commit.endswith("-dirty"):
            raise SystemExit("commit the code and settings before scoring the test set")
        if (out / "comparison_test.json").exists():
            raise SystemExit("the test set has already been scored")

    passages = load_jsonl(ROOT / config["processing"]["passages_file"])
    questions = [q for q in load_jsonl(ROOT / "data" / "qa" / f"{split}.jsonl") if q["type"] != "unanswerable"]
    methods = Methods(config, passages)
    results = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": commit, "split": split,
               "n_questions": len(questions), "seed": config["seed"], "settings": settings}
    if split == "dev":
        chosen, results["tuning"] = tune(methods, questions, settings["grid"], recall_at)
    else:
        chosen = settings["final"]
    results["chosen"] = chosen
    results["methods"], rows = compare(methods, questions, chosen, recall_at, config["seed"])
    results["seconds_per_question"] = seconds_per_question(methods, questions[:settings["timing_questions"]], chosen)

    (out / f"comparison_{split}.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with open(out / f"comparison_{split}_ranks.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "doc_id", "type", "language", *rows])
        for i, q in enumerate(questions):
            writer.writerow([q["id"], q["doc_id"], q["type"], q["language"],
                             *(metrics.first_relevant_rank(rows[m][i]["ranked"], q) or "not found" for m in rows)])

    for stage in results.get("tuning", {}).values():
        print(*stage, sep="\n")
    print("chosen:", chosen)
    for m, t in results["methods"].items():
        print(m, t["all"], "| fr", t["by_language"]["fr"]["recall@10"], t["by_language"]["fr"]["mrr"],
              "| en", t["by_language"]["en"]["recall@10"], t["by_language"]["en"]["mrr"], "|", results["seconds_per_question"][m], "s")
        print("    vs bm25:", t.get("difference_from_bm25"))


if __name__ == "__main__":
    main()
