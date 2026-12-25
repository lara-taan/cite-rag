"""Step 7: summarise the web app's response times.

Run from the project root:  python src/summarize_times.py

Reads logs/times.jsonl (written by server.py) and prints, for each source and
stage, how many times it ran, the median and the 90th percentile in seconds.
"""
import json
import math
import statistics

import yaml

from evaluate_bm25 import load_jsonl
from generate import ROOT

STAGES = ("waited", "search", "answer", "check", "total", "read", "index")


def summarize(rows):
    table = {}
    for row in rows:
        if "error" in row:
            table.setdefault(row["source"], {}).setdefault("errors", []).append(1)
            continue
        if "answer" in row:
            row = {**row, "total": sum(row[k] for k in ("waited", "search", "answer", "check"))}
        for stage in STAGES:
            if stage in row:
                table.setdefault(row["source"], {}).setdefault(stage, []).append(row[stage])
    # 90th percentile: the smallest time that at least 90% of the runs do not exceed.
    return {source: {stage: {"n": len(v), "median": round(statistics.median(v), 2),
                             "p90": round(sorted(v)[math.ceil(0.9 * len(v)) - 1], 2)}
                     for stage, v in stages.items()} for source, stages in table.items()}


if __name__ == "__main__":
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    print(json.dumps(summarize(load_jsonl(ROOT / config["app"]["time_log"])), indent=1))
