"""Step 2b: turn extracted pages into clean passages.

Run from the project root (after src/extract_pages.py):
    python src/process_documents.py

Writes:
  data/processed/passages.jsonl     one passage per line (kept out of Git)
  results/processing/stats.csv      what was kept and removed, per document
  results/processing/run.json       settings and library versions of this run
"""
import csv
import json
import platform
import re
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import yaml

import clean
import split
from download_documents import read_manifest

ROOT = Path(__file__).resolve().parent.parent


def hidden_pages(path):
    """{doc_id: set of page numbers} that must not be shown in the public demo.

    data/third_party.csv records, after a manual review, the parts of each
    document that may be under someone else's copyright (see find_third_party.py).
    """
    hidden = {}
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["decision"] == "hide_in_demo":
                first, last = (int(n) for n in row["pages"].split("-"))
                hidden.setdefault(row["doc_id"], set()).update(range(first, last + 1))
    return hidden


def load_pages(path):
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    pages = []
    for r in records:
        text = clean.fix_characters(r["text"])
        pages.append([line.strip() for line in text.splitlines() if line.strip()])
    return pages


def page_ranges(indexes):
    """{5, 6, 7, 10} -> "6-8, 11" (page numbers start at 1)."""
    ranges, numbers = [], sorted(i + 1 for i in indexes)
    for n in numbers:
        if ranges and n == ranges[-1][1] + 1:
            ranges[-1][1] = n
        else:
            ranges.append([n, n])
    return ", ".join(f"{a}-{b}" if a != b else str(a) for a, b in ranges)


def count_words(pages):
    return sum(len(line.split()) for lines in pages for line in lines)


def to_sentences(pages, vocabulary):
    """Walk the pages line by line, tracking the current section heading."""
    sentences = []
    section = ""
    for page_number, lines in enumerate(pages, start=1):
        block = []

        def flush():
            text = clean.join_lines(block, vocabulary)
            for s in split.split_sentences(text):
                sentences.append({"text": s, "page": page_number, "section": section})
            block.clear()

        i = 0
        while i < len(lines):
            line = lines[i]
            if split.CHAPTER_LINE.match(line) and i + 1 < len(lines):
                flush()
                section = f"{line} {lines[i + 1]}"  # "Chapter 2" + "Background"
                i += 2
                continue
            if split.is_heading(line):
                flush()
                section = line
            else:
                block.append(line)
            i += 1
        flush()
    return sentences


def process(doc_id, settings, hidden):
    pages = load_pages(ROOT / settings["pages_dir"] / f"{doc_id}.jsonl")
    stats = {"doc_id": doc_id, "pages": len(pages), "words_extracted": count_words(pages)}

    pages = clean.remove_headers_and_footers(pages, settings["header_edge_lines"], settings["header_min_fraction"])
    stats["words_after_headers"] = count_words(pages)

    front = clean.front_matter_pages(pages)
    pages = [[] if i in front else lines for i, lines in enumerate(pages)]
    body_start = max(front) + 1 if front else 0
    pages, back = clean.remove_back_matter(pages, body_start, settings["min_reference_share"])
    stats["front_matter_pages"] = page_ranges(front)
    stats["back_matter_pages"] = page_ranges(back)
    stats["words_after_sections"] = count_words(pages)

    pages = [[line for line in lines if not clean.is_noise_line(line)] for lines in pages]
    stats["words_after_noise"] = count_words(pages)

    vocabulary = clean.hyphenated_vocabulary(pages)
    sentences = to_sentences(pages, vocabulary)
    passages = split.make_passages(sentences, settings["target_words"], settings["overlap_words"], settings["min_words"])
    for i, p in enumerate(passages):
        p["id"] = f"{doc_id}-{i:04d}"
        p["doc_id"] = doc_id
        pages_used = set(range(p["page_start"], p["page_end"] + 1))
        p["show_in_demo"] = not (pages_used & hidden)

    sizes = sorted(p["n_words"] for p in passages)
    stats.update({
        "passages": len(passages),
        "words_min": sizes[0],
        "words_median": sizes[len(sizes) // 2],
        "words_max": sizes[-1],
        "share_kept": round(stats["words_after_noise"] / stats["words_extracted"], 3),
        "passages_hidden_in_demo": sum(not p["show_in_demo"] for p in passages),
    })
    return passages, stats


def git_commit():
    """The commit the code ran from, with "-dirty" if the code had uncommitted changes."""
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    try:
        dirty = git("status", "--porcelain", "--", "src", "config.yaml", "data/third_party.csv")
        return git("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")
    except OSError:
        return ""


def main():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    settings = config["processing"]
    rows = read_manifest(ROOT / config["documents"]["manifest"])
    hidden = hidden_pages(ROOT / "data" / "third_party.csv")

    all_passages, all_stats = [], []
    for row in rows:
        passages, stats = process(row["doc_id"], settings, hidden.get(row["doc_id"], set()))
        all_passages += passages
        all_stats.append(stats)
        print(f"{row['doc_id']:22s} {stats['passages']:4d} passages, kept {stats['share_kept']:.0%} of words")

    out = ROOT / settings["passages_file"]
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "doc_id", "section", "page_start", "page_end", "n_words", "show_in_demo", "text"]
    with open(out, "w", encoding="utf-8") as f:
        for p in all_passages:
            f.write(json.dumps({k: p[k] for k in fields}, ensure_ascii=False) + "\n")

    results = ROOT / settings["results_dir"]
    results.mkdir(parents=True, exist_ok=True)
    with open(results / "stats.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_stats[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_stats)
    run = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "settings": settings,
        "seed": config["seed"],
        "python": platform.python_version(),
        "libraries": {name: version(name) for name in ("pdfminer.six", "pypdf", "PyYAML")},
        "total_passages": len(all_passages),
    }
    (results / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")
    print(f"total: {len(all_passages)} passages -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
