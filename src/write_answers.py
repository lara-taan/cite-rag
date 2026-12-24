"""Step 6: generate an answer for every question of a split.

Run from the project root:  python src/write_answers.py dev qwen3-4b 3
                            (split, model name in config.yaml, number of passages)

If the best re-ranker score is under min_score, it says "I don't know" without
generating ("gated"). The dev runs used to choose that value had no such rule.
Each answer is saved at once, so an interrupted run continues where it stopped.
"""
import csv
import json
import sys
import time

import yaml
from huggingface_hub import hf_hub_download

from evaluate_bm25 import load_jsonl
from generate import ROOT, LanguageModel, build_messages, detect_language, parse_answer


def main():
    split, model_name, n_passages = sys.argv[1], sys.argv[2], int(sys.argv[3])
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    s = config["answers"]
    passages = {p["id"]: p for p in load_jsonl(ROOT / config["processing"]["passages_file"])}
    with open(ROOT / config["documents"]["manifest"], encoding="utf-8") as f:
        titles = {row["doc_id"]: row["title"] for row in csv.DictReader(f)}
    retrieved = {r["id"]: r for r in load_jsonl(ROOT / "data" / "interim" / f"retrieved_{split}.jsonl")}

    path = ROOT / "data" / "interim" / f"answers_{split}_{model_name}_{n_passages}.jsonl"
    done = {r["id"] for r in load_jsonl(path)} if path.exists() else set()
    todo = [q for q in load_jsonl(ROOT / "data" / "qa" / f"{split}.jsonl") if q["id"] not in done]
    if not todo:
        return print("nothing left to do")

    m = s["models"][model_name]
    model_path = hf_hub_download(m["repo"], m["file"], revision=m["revision"], local_files_only=True)
    with LanguageModel(s["server"], model_path, s["context"], s["threads"], s["reading_threads"], s["port"],
                       s["max_tokens"], config["seed"]) as model, open(path, "a", encoding="utf-8") as out:
        for q in todo:
            ids = retrieved[q["id"]]["reranked"][:n_passages]
            if retrieved[q["id"]]["scores"][0] < s["min_score"]:
                out.write(json.dumps({"id": q["id"], "passages": ids, "text": "", **parse_answer("", len(ids)),
                                      "gated": True, "seconds": 0.0}) + "\n")
                continue
            given = [{"title": titles[passages[i]["doc_id"]], "text": passages[i]["text"]} for i in ids]
            start = time.perf_counter()
            text, timings = model.write(build_messages(q["question"], detect_language(q["question"]), given))
            out.write(json.dumps({"id": q["id"], "passages": ids, "text": text, **parse_answer(text, len(ids)),
                                  "seconds": round(time.perf_counter() - start, 1),
                                  "tokens_read": timings.get("prompt_n"), "tokens_written": timings.get("predicted_n")},
                                 ensure_ascii=False) + "\n")
            out.flush()
    print(len(todo), "answers written")


if __name__ == "__main__":
    main()
