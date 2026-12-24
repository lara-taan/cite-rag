"""Step 5: collect passages to judge, without saying which method found them.

Run from the project root:  python src/pool_candidates.py dev|test

Takes the top passages of every method for each answerable question, leaves out
those already labelled or judged, and shuffles them. No score is computed or
shown. The output holds document text, so it stays out of Git (data/interim/).
"""
import csv
import json
import random
import sys
from pathlib import Path

import yaml

from evaluate_bm25 import load_jsonl
from evaluate_retrieval import Methods

ROOT = Path(__file__).resolve().parent.parent


def main():
    split = sys.argv[1]
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    settings = config["retrieval"]
    passages = load_jsonl(ROOT / config["processing"]["passages_file"])
    methods = Methods(config, passages)
    judged = set()
    path = ROOT / "data" / "qa" / "pool_judgements.csv"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            judged = {(r["slot"], r["passage_id"]) for r in csv.DictReader(f)}
    rng = random.Random(config["seed"])
    total = 0
    with open(ROOT / "data" / "interim" / f"pool_{split}.jsonl", "w", encoding="utf-8") as f:
        for q in load_jsonl(ROOT / "data" / "qa" / f"{split}.jsonl"):
            if q["type"] == "unanswerable":
                continue
            found = {pid for m in methods.names()
                     for pid in methods.rank(m, q["question"], settings["final"])[:settings["pool_depth"]]}
            new = sorted(pid for pid in found - set(q["relevant_passages"]) if (q["slot"], pid) not in judged)
            rng.shuffle(new)
            total += len(new)
            f.write(json.dumps({"slot": q["slot"], "question": q["question"], "answer": q["answer"], "type": q["type"],
                                "evidence": [e["quote"] for e in q["evidence"]],
                                "candidates": [{"id": pid, "text": methods.text_of[pid]} for pid in new]},
                               ensure_ascii=False) + "\n")
    print(total, "passages to judge")


if __name__ == "__main__":
    main()
