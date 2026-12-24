"""Download the documents listed in data/documents.csv.

Run from the project root:  python src/download_documents.py

The first download records each file's SHA-256 checksum and the retrieval date
in the manifest. Later runs compare against that checksum and warn if the
document has changed on the website; the local copy is then left untouched.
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


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def main():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["documents"]
    manifest_path = ROOT / config["manifest"]
    raw_dir = ROOT / config["raw_dir"]
    rows = read_manifest(manifest_path)

    for row in rows:
        target = raw_dir / row["filename"]
        if target.exists() and sha256(target.read_bytes()) == row["sha256"]:
            print(f"ok        {row['doc_id']}")
            continue

        response = requests.get(row["url"], timeout=config["timeout_seconds"])
        response.raise_for_status()
        checksum = sha256(response.content)
        time.sleep(config["delay_seconds"])

        if row["sha256"] and checksum != row["sha256"]:
            print(f"CHANGED   {row['doc_id']}: website differs from the recorded version")
            if target.exists():
                continue
        else:
            row["sha256"] = checksum
            row["retrieved"] = date.today().isoformat()
            print(f"saved     {row['doc_id']}")
        target.write_bytes(response.content)

    write_manifest(manifest_path, rows)


if __name__ == "__main__":
    main()
