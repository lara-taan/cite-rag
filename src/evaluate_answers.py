"""Step 6: summarise the graded answers.

Run from the project root:  python src/evaluate_answers.py dev|test

Grades (data/qa/answer_grades_*.csv) were given by reading each answer next to
the reference answer: correct, partly, wrong or refused. Sentence labels
(data/qa/sentence_labels_*.csv) say whether the cited passages support a sentence.
"""
import csv
import json
import statistics
import sys
from collections import Counter

import yaml

from evaluate_bm25 import load_jsonl
from generate import ROOT


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def summarize(grades, questions):
    """grades: {question id: grade}"""
    out = {}
    for name in ("all", "en", "fr"):
        mine = [q for q in questions if name in ("all", q["language"])]
        yes = Counter(grades[q["id"]] for q in mine if q["type"] != "unanswerable")
        no = Counter(grades[q["id"]] for q in mine if q["type"] == "unanswerable")
        out[name] = {"answerable": sum(yes.values()),
                     **{g: yes[g] for g in ("correct", "partly", "wrong", "refused")},
                     "unanswerable": sum(no.values()), "rightly_refused": no["refused"]}
    return out


def main():
    split = sys.argv[1]
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    questions = load_jsonl(ROOT / "data" / "qa" / f"{split}.jsonl")
    rows = read_csv(ROOT / "data" / "qa" / f"answer_grades_{split}.csv")
    labels = read_csv(ROOT / "data" / "qa" / f"sentence_labels_{split}.csv")
    retrieval = [r["seconds"] for r in load_jsonl(ROOT / "data" / "interim" / f"retrieved_{split}.jsonl")]
    report = {"split": split, "config": config["answers"], "retrieval_median_seconds": statistics.median(retrieval)}
    for model, n in sorted({(r["model"], r["passages"]) for r in rows}):
        run = summarize({r["id"]: r["grade"] for r in rows if (r["model"], r["passages"]) == (model, n)}, questions)
        seconds = [a["seconds"] for a in load_jsonl(ROOT / "data" / "interim" / f"answers_{split}_{model}_{n}.jsonl")
                   if not a.get("gated")]
        run["generation_seconds"] = {"median": statistics.median(seconds), "max": max(seconds)}
        mine = [x for x in labels if x["model"] == model and n == "3"]  # only 3-passage answers were labelled
        if mine:
            run["sentences"] = {k: {"n": len(v), "supported": sum(x["supported"] == "1" for x in v)}
                                for k in ("all", "en", "fr") for v in [[x for x in mine if k in ("all", x["language"])]]}
            run["sentences"]["without_citation"] = sum(not x["cited"] for x in mine)
        report[f"{model}, {n} passages"] = run
    path = ROOT / "results" / "answers" / f"answers_{split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
