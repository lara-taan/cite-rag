"""Draw a fixed random sample of passages for manual inspection.

Run from the project root:  python src/sample_passages.py [n]

The sample uses the project seed, so the same passages are drawn every time.
It is written to data/processed/inspection_sample.txt (kept out of Git:
it is document text); our notes on it go in results/processing/inspection.md.
"""
import json
import random
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    with open(ROOT / config["processing"]["passages_file"], encoding="utf-8") as f:
        passages = [json.loads(line) for line in f]
    sample = random.Random(config["seed"]).sample(passages, n)
    out = ROOT / "data" / "processed" / "inspection_sample.txt"
    with open(out, "w", encoding="utf-8") as f:
        for p in sample:
            f.write(f"=== {p['id']}  pages {p['page_start']}-{p['page_end']}  {p['n_words']} words  section: {p['section']}\n{p['text']}\n\n")
    print(f"{n} passages -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
