"""Step 4: tune and measure BM25 on the development set.

Run from the project root:  python src/evaluate_bm25.py

The test set is never read here: it is kept for the final comparison (step 5).

Writes to results/retrieval/:
- bm25_dev.json: every configuration's scores, the chosen one, and its breakdowns
- bm25_dev_questions.csv: the chosen configuration's result for each question
"""
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import yaml

import metrics
from bm25 import BM25
from process_documents import git_commit

ROOT = Path(__file__).resolve().parent.parent


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def breakdown(rows, field, recall_at):
    values = sorted({r["question"][field] for r in rows})
    return {v: metrics.summarize([r for r in rows if r["question"][field] == v], recall_at) for v in values}


def separation(high, low):
    """Chance that a random value of `high` beats a random value of `low`
    (area under the ROC curve): 0.5 = no signal, 1.0 = perfect separation."""
    wins = sum((h > l) + 0.5 * (h == l) for h in high for l in low)
    return wins / (len(high) * len(low))


def top_score_signal(engine, answerable, unanswerable):
    """Does the best BM25 score tell answerable and unanswerable questions apart?"""
    def top(q):
        hits = engine.search(q["question"], k=1)
        return hits[0][1] if hits else 0.0

    result = {}
    for name, languages in (("all", ("en", "fr")), ("en", ("en",)), ("fr", ("fr",))):
        yes = [top(q) for q in answerable if q["language"] in languages]
        no = [top(q) for q in unanswerable if q["language"] in languages]
        result[name] = {"n_answerable": len(yes), "n_unanswerable": len(no),
                        "median_answerable": round(statistics.median(yes), 2),
                        "median_unanswerable": round(statistics.median(no), 2),
                        "auc": round(separation(yes, no), 3)}
    return result


def main():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    settings = config["bm25"]
    recall_at = settings["recall_at"]
    passages = load_jsonl(ROOT / config["processing"]["passages_file"])
    dev = load_jsonl(ROOT / "data" / "qa" / "dev.jsonl")
    answerable = [q for q in dev if q["type"] != "unanswerable"]
    unanswerable = [q for q in dev if q["type"] == "unanswerable"]

    runs = []
    for stem in settings["grid"]["stem"]:
        for k1, b in settings["grid"]["k1_b"]:
            engine = BM25(passages, k1=k1, b=b, stem=stem)
            rows = [{"question": q, "ranked": [pid for pid, _ in engine.search(q["question"])]} for q in answerable]
            runs.append({"config": {"stem": stem, "k1": k1, "b": b}, "scores": metrics.summarize(rows, recall_at),
                         "engine": engine, "rows": rows})
    best = max(runs, key=lambda r: (r["scores"][settings["select_by"]], r["scores"]["mrr"]))
    rows = best["rows"]

    intervals = {}
    for name, languages in (("overall", ("en", "fr")), ("en", ("en",)), ("fr", ("fr",))):
        part = [r for r in rows if r["question"]["language"] in languages]
        intervals[name] = {
            "recall@10": metrics.bootstrap_interval([metrics.recall_at_k(r["ranked"], r["question"], 10) for r in part], config["seed"]),
            "mrr": metrics.bootstrap_interval([metrics.reciprocal_rank(r["ranked"], r["question"]) for r in part], config["seed"])}

    results = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "split": "dev",
        "passages_searched": len(passages),
        "settings": settings,
        "runs": [{**r["config"], **r["scores"]} for r in runs],
        "best": best["config"],
        "overall": best["scores"],
        "intervals_95": intervals,
        "seed": config["seed"],
        "by_language": breakdown(rows, "language", recall_at),
        "by_type": breakdown(rows, "type", recall_at),
        "by_document": breakdown(rows, "doc_id", recall_at),
        "top_score_answerable_vs_unanswerable": top_score_signal(best["engine"], answerable, unanswerable),
    }
    out = ROOT / settings["results_dir"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "bm25_dev.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    with open(out / "bm25_dev_questions.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "doc_id", "type", "language", "first_relevant_rank", "recall@10", "top_passage"])
        for r in rows:
            q = r["question"]
            writer.writerow([q["id"], q["doc_id"], q["type"], q["language"],
                             metrics.first_relevant_rank(r["ranked"], q) or "not found",
                             metrics.recall_at_k(r["ranked"], q, 10), r["ranked"][0] if r["ranked"] else ""])

    for r in results["runs"]:
        print(r)
    print("best:", results["best"])
    for key in ("intervals_95", "by_language", "by_type", "by_document", "top_score_answerable_vs_unanswerable"):
        print(key)
        for name, scores in results[key].items():
            print("  ", name, scores)


if __name__ == "__main__":
    main()
