"""Step 6: how often is the faithfulness checker right?

Run from the project root:  python src/evaluate_faithfulness.py dev|test [report]
With "report", the scores saved by the last run are reused instead of running the model again.

Reads the generated sentences, and the labels written by reading each sentence
next to its cited passages, before the checker ran (data/qa/sentence_labels_*.csv).
"Positive" means "unsupported": precision is the share of alarms that are right,
recall the share of unsupported sentences that raise an alarm.
On dev it compares thresholds; on test it only uses the one frozen in config.yaml.

It also tests two kinds of sentences made wrong on purpose, from supported ones:
a changed number, and a sentence checked against passages of another question.
These are easier than real errors, so they are reported separately.
"""
import csv
import json
import random
import re
import statistics
import sys
import time

import yaml

from evaluate_bm25 import load_jsonl
from faithfulness import NUMBER, EntailmentModel, is_supported, missing_numbers
from generate import ROOT


def measure(alarms, unsupported):
    """alarms, unsupported: lists of booleans, one per sentence."""
    hits = sum(a and u for a, u in zip(alarms, unsupported))
    precision = hits / sum(alarms) if any(alarms) else None
    recall = hits / sum(unsupported) if any(unsupported) else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else 0.0
    return {"n": len(alarms), "unsupported": sum(unsupported), "alarms": sum(alarms), "right_alarms": hits,
            "precision": precision, "recall": recall, "f1": f1,
            "accuracy": sum(a == u for a, u in zip(alarms, unsupported)) / len(alarms)}


def change_a_number(sentence, rng):
    """Replace one number by a different one of the same form, or None if there is no number."""
    found = list(NUMBER.finditer(sentence))
    if not found:
        return None
    m = rng.choice(found)
    digits = [i for i, c in enumerate(m[0]) if c.isdigit()]
    i = digits[0]
    new = rng.choice([d for d in "123456789" if d != m[0][i]])
    return sentence[:m.start()] + m[0][:i] + new + m[0][i + 1:] + sentence[m.end():]


def main():
    split = sys.argv[1]
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    s = config["faithfulness"]
    passages = {p["id"]: p["text"] for p in load_jsonl(ROOT / config["processing"]["passages_file"])}
    sentences = json.loads((ROOT / "data" / "interim" / f"sentences_{split}.json").read_text(encoding="utf-8"))
    with open(ROOT / "data" / "qa" / f"sentence_labels_{split}.csv", encoding="utf-8") as f:
        supported = {int(r["n"]): r["supported"] == "1" for r in csv.DictReader(f)}

    rng = random.Random(config["seed"])
    items = [{**x, "kind": "real", "unsupported": not supported[x["n"]]} for x in sentences]
    good = [x for x in items if not x["unsupported"]]
    for x in good:
        changed = change_a_number(x["text"], rng)
        if changed:
            items.append({**x, "kind": "changed_number", "text": changed, "unsupported": True})
        other = rng.choice([y for y in good if y["question"] != x["question"]])
        items.append({**x, "kind": "other_passage", "passages": other["passages"], "unsupported": True})

    saved = ROOT / "data" / "interim" / f"checked_{split}.json"
    if "report" in sys.argv[2:]:
        items = json.loads(saved.read_text(encoding="utf-8"))
    else:
        model = EntailmentModel(s["model"], s["revision"], s["window_sentences"])
        for i, x in enumerate(items, 1):
            sources = [passages[p] for p in x["passages"]]
            start = time.perf_counter()
            x["score"] = model.support(x["text"], sources)
            x["seconds"] = time.perf_counter() - start
            x["missing"] = missing_numbers(x["text"], sources)
            if i % 10 == 0:
                print(i, "of", len(items), flush=True)
        saved.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
    times = [x["seconds"] for x in items if "seconds" in x]
    seconds = round(statistics.mean(times), 2) if times else None

    def result(rows, threshold, numbers):
        alarms = [not is_supported(x["score"], x["missing"], threshold, numbers) for x in rows]
        return measure(alarms, [x["unsupported"] for x in rows])

    real = [x for x in items if x["kind"] == "real"]
    report = {"split": split, "seed": config["seed"], "config": s, "seconds_per_sentence": seconds,
              "always_supported": measure([False] * len(real), [x["unsupported"] for x in real])}
    if split == "dev":
        grid = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
        report["thresholds"] = [{"threshold": t, "check_numbers": n, **result(real, t, n)}
                                for n in (False, True) for t in grid]
    if "threshold" in s:
        t, n = s["threshold"], s["check_numbers"]
        report["chosen"] = {"all": result(real, t, n)}
        for language in ("en", "fr"):
            report["chosen"][language] = result([x for x in real if x["language"] == language], t, n)
        for kind in ("changed_number", "other_passage"):
            report["chosen"][kind] = result([x for x in items if x["kind"] == kind], t, n)
    path = ROOT / "results" / "answers" / f"faithfulness_{split}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    show = lambda r: {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}
    print("seconds per sentence", report["seconds_per_sentence"], "| always supported", show(report["always_supported"]))
    for r in report.get("thresholds", []):
        print(show(r))
    for name, r in report.get("chosen", {}).items():
        print(name, show(r))


if __name__ == "__main__":
    main()
