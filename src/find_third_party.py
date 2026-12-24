"""Step 2c: list places where a document may contain material it doesn't own.

Run from the project root:  python src/find_third_party.py

A thesis licence (e.g. CC BY) covers the author's own work. It may not cover
chapters published as papers (the publisher may hold copyright) or figures
reproduced from other works. This script only finds candidates; each one is
reviewed by hand and the decision is recorded in data/third_party.csv.

Writes data/interim/third_party_candidates.csv (kept out of Git: it quotes text).
"""
import csv
import json
import re
from pathlib import Path

import clean

ROOT = Path(__file__).resolve().parent.parent
PATTERNS = {
    "published chapter": r"(this|the following|present(ed)? in this)\s+(chapter|section|paper|work|article|thesis)\b.{0,150}\b(published|accepted|submitted|under review|appeared|is based on)\b",
    "publication list": r"\b(led|resulted)\s+(to|in)\s+the following\b.{0,60}\bpublications?\b|\bpublished the following\b",
    "reprinted": r"\b(reprinted|reproduced)\b",
    "permission": r"\bwith (the )?permission\b",
    "copyright": r"©|\bcopyright\b",
    "adapted from": r"\b(adapted|taken|borrowed|obtained) from\b",
    "source label": r"\b(image )?(source|credit|courtesy)\s*:",
}


def main():
    rows = []
    for path in sorted((ROOT / "data" / "interim" / "pages").glob("*.jsonl")):
        for line in open(path, encoding="utf-8"):
            page = json.loads(line)
            text = re.sub(r"\s+", " ", clean.fix_characters(page["text"]))
            for label, pattern in PATTERNS.items():
                for m in re.finditer(pattern, text, re.IGNORECASE):
                    snippet = text[max(0, m.start() - 120): m.end() + 120]
                    rows.append({"doc_id": page["doc_id"], "page": page["page"], "pattern": label, "snippet": snippet})
    out = ROOT / "data" / "interim" / "third_party_candidates.csv"
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["doc_id", "page", "pattern", "snippet"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} candidates -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
