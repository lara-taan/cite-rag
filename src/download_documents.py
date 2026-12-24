"""Download the documents listed in data/documents.csv.

Run from the project root:  python src/download_documents.py

Each file is checked against the MD5 checksum that the repository (uO Research)
publishes for it. A file that doesn't match is not saved, so we never work on a
corrupted or silently changed copy. Files already present and valid are skipped.
"""
import csv
import hashlib
import time
from datetime import date
from pathlib import Path

import requests
import yaml

ROOT = Path(__file__).resolve().parent.parent


def read_manifest(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_manifest(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def md5(content):
    return hashlib.md5(content).hexdigest()


def main():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["documents"]
    manifest_path = ROOT / config["manifest"]
    raw_dir = ROOT / config["raw_dir"]
    rows = read_manifest(manifest_path)

    for row in rows:
        target = raw_dir / row["filename"]
        if target.exists() and md5(target.read_bytes()) == row["md5"]:
            print(f"ok        {row['doc_id']}")
            continue

        response = requests.get(row["url"], timeout=config["timeout_seconds"])
        response.raise_for_status()
        time.sleep(config["delay_seconds"])

        if md5(response.content) != row["md5"]:
            print(f"MISMATCH  {row['doc_id']}: checksum differs from the repository's, not saved")
            continue
        target.write_bytes(response.content)
        row["retrieved"] = date.today().isoformat()
        print(f"saved     {row['doc_id']}")

    write_manifest(manifest_path, rows)


if __name__ == "__main__":
    main()
