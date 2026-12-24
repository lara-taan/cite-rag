"""Step 3a: decide, at random, what each question will be written from.

Run from the project root:  python src/plan_questions.py

Drawing passages at random (with the project seed) stops the question writer
from picking only easy passages. For each slot it also fixes, in advance, the
language (English or French) and the type (single passage, two passages or
unanswerable), so French questions aren't chosen to be the easy ones.

Writes data/qa/plan.csv (passage ids and slots only, no document text).
"""
import csv
import json
import random
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def allocate(counts, total, minimum):
    """Split `total` slots across documents: `minimum` each, the rest in proportion to size."""
    alloc = {doc: minimum for doc in counts}
    rest = total - minimum * len(counts)
    size = sum(counts.values())
    shares = {doc: rest * n / size for doc, n in counts.items()}
    for doc in counts:
        alloc[doc] += int(shares[doc])
    # Give the slots left by rounding down to the largest remainders.
    leftover = total - sum(alloc.values())
    for doc in sorted(counts, key=lambda d: shares[d] - int(shares[d]), reverse=True)[:leftover]:
        alloc[doc] += 1
    return alloc


def main():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    settings = config["questions"]
    rng = random.Random(config["seed"])
    with open(ROOT / config["processing"]["passages_file"], encoding="utf-8") as f:
        passages = [json.loads(line) for line in f]
    # Only passages the public demo may show, so every answer can be cited there.
    shown = [p for p in passages if p["show_in_demo"]]
    by_doc = {}
    for p in shown:
        by_doc.setdefault(p["doc_id"], []).append(p)

    alloc = allocate({d: len(ps) for d, ps in by_doc.items()}, settings["answerable_passages"], settings["min_per_document"])
    slots = []
    for doc in sorted(by_doc):
        for p in rng.sample(by_doc[doc], alloc[doc]):
            slots.append({"doc_id": doc, "passage_id": p["id"], "type": "single"})
    for slot in rng.sample(slots, settings["multi_passage"]):
        slot["type"] = "multi"

    # Unanswerable questions: spread over documents, near-misses on their topics.
    docs = sorted(by_doc)
    for i in range(settings["unanswerable"]):
        slots.append({"doc_id": docs[i % len(docs)], "passage_id": "", "type": "unanswerable"})

    # Language is drawn separately within each type, so every type has French questions.
    for kind in ("single", "multi", "unanswerable"):
        group = [s for s in slots if s["type"] == kind]
        n_french = round(settings["french_share"] * len(group))
        french = set(map(id, rng.sample(group, n_french)))
        for s in group:
            s["language"] = "fr" if id(s) in french else "en"

    for i, s in enumerate(slots, start=1):
        s["slot"] = f"s{i:03d}"
    out = ROOT / "data" / "qa" / "plan.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["slot", "doc_id", "passage_id", "type", "language"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(slots)
    print(f"{len(slots)} slots -> {out.relative_to(ROOT)}")
    print("per document:", dict(sorted(Counter(s["doc_id"] for s in slots).items())))
    print("per type and language:", dict(sorted(Counter((s["type"], s["language"]) for s in slots).items())))


if __name__ == "__main__":
    main()
