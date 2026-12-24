"""Step 6: save the passages retrieved for each question, with their re-ranker scores.

Run from the project root:  python src/retrieve_for_answers.py dev|test
Retrieval is frozen (step 5), so it runs once and every answer experiment reuses it.
The output holds document text, so it stays out of Git.
"""
import json
import sys
import time

import yaml

from evaluate_bm25 import load_jsonl
from evaluate_retrieval import ROOT, Methods


def main():
    split = sys.argv[1]
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    final = config["retrieval"]["final"]
    methods = Methods(config, load_jsonl(ROOT / config["processing"]["passages_file"]))
    rows = []
    for q in load_jsonl(ROOT / "data" / "qa" / f"{split}.jsonl"):
        start = time.perf_counter()
        hybrid = methods.hybrid(q["question"], final["embedding"], final["rrf_k"])
        reranked = methods.rank("hybrid+rerank", q["question"], final)
        top = reranked[:final["rerank_depth"]]
        rows.append({"id": q["id"], "hybrid": hybrid[:10], "reranked": top,
                     "scores": [round(methods.reranker.seen[(q["question"], pid)], 4) for pid in top],
                     "seconds": round(time.perf_counter() - start, 2)})
    path = ROOT / "data" / "interim" / f"retrieved_{split}.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(len(rows), "questions,", round(sum(r["seconds"] for r in rows)), "s")


if __name__ == "__main__":
    main()
