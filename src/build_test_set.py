"""Step 3b: check the drafted questions, find their relevant passages, and split them.

Run from the project root:  python src/build_test_set.py

Input:
- data/qa/plan.csv: the random slots (document, type, language) from plan_questions.py
- data/qa/questions_draft.jsonl: one written question per slot
- data/processed/passages.jsonl: the passages from step 2

A question's evidence is an exact quote, not a passage id. A passage is relevant
if it contains one of the question's quotes, so the test set still works if we
change the passage length later (step 5): just run this script again.

Output:
- data/qa/dev.jsonl and data/qa/test.jsonl
- data/qa/review.csv: a sheet for a human to check every question
- results/test_set/stats.json: counts and checks
The script stops with a list of problems if any check fails.
"""
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
QA = ROOT / "data" / "qa"
WORD = re.compile(r"\w+")
STOP_WORDS = set("""a an and are as at be by does for from how in is it of on or that the this to
was were what when where which who why with did do according its their they than""".split())


def normalize(text):
    """Lower case and single spaces, so line breaks and case don't matter when matching quotes."""
    return re.sub(r"\s+", " ", text).strip().lower()


def passages_with(quote, passages):
    q = normalize(quote)
    return [p for p in passages if q in p["norm"]]


def content_words(text):
    return {w for w in WORD.findall(text.lower()) if w not in STOP_WORDS and len(w) > 2}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def group_questions(questions):
    """Questions that share a relevant passage end up in the same group (union-find).

    A group always goes to one split, so the same passage never serves as
    evidence in both the development and the test set.
    """
    parent = list(range(len(questions)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for i, q in enumerate(questions):
        for pid in q["relevant_passages"]:
            if pid in owner:
                parent[find(i)] = find(owner[pid])
            else:
                owner[pid] = i
    groups = defaultdict(list)
    for i in range(len(questions)):
        groups[find(i)].append(i)
    return list(groups.values())


def split_groups(questions, groups, dev_share, seed):
    """Stratified split by document, type and language at the same time.

    Groups are taken in a seeded random order. Each goes to the split that is
    furthest below its target share for the group's document, type and
    language (and overall), so every document, type and language ends up close
    to the dev/test ratio.
    """
    shares = {"dev": dev_share, "test": 1 - dev_share}
    keys = lambda q: [("doc", q["doc_id"]), ("type", q["type"]), ("language", q["language"]), ("all", "")]
    totals = Counter(k for q in questions for k in keys(q))
    counts = {name: Counter() for name in shares}
    order = list(groups)
    random.Random(seed).shuffle(order)
    split = {}
    for g in order:
        group_keys = [k for i in g for k in keys(questions[i])]

        def deficit(name):
            return sum(shares[name] * totals[k] - counts[name][k] for k in group_keys)

        name = max(shares, key=lambda s: (deficit(s), s == "test"))
        for i in g:
            split[i] = name
        counts[name].update(group_keys)
    return split


def check_and_link(draft, plan, passages, max_quote_words):
    """Attach relevant passages to each question and return (questions, problems)."""
    problems = []
    by_doc = defaultdict(list)
    for p in passages:
        by_doc[p["doc_id"]].append(p)
    questions = []
    for d in draft:
        slot = plan[d["slot"]]
        q = {"slot": d["slot"], "doc_id": slot["doc_id"], "type": slot["type"], "language": slot["language"],
             "question": d["question"], "answer": d["answer"]}
        if slot["type"] == "unanswerable":
            q["absent_terms"] = d["absent_terms"]
            q["near_miss"] = d["near_miss"]
            for term in d["absent_terms"]:
                hits = [p["id"] for p in by_doc[slot["doc_id"]] if re.search(term, p["text"], re.IGNORECASE)]
                if hits:
                    problems.append(f"{d['slot']}: absent term {term!r} found in {hits[:3]}")
            q["relevant_passages"] = []
            q["evidence"] = []
        else:
            q["evidence"] = d["evidence"]
            q["also_answered_by"] = d.get("also_answered_by", [])
            relevant, pieces = set(), []
            if slot["type"] == "multi" and len(d["evidence"]) < 2:
                problems.append(f"{d['slot']}: a multi-passage question needs at least 2 quotes")
            for e in q["evidence"] + q["also_answered_by"]:
                if e["doc_id"] != slot["doc_id"]:
                    problems.append(f"{d['slot']}: quote from {e['doc_id']}, slot is {slot['doc_id']}")
                if len(e["quote"].split()) > max_quote_words:
                    problems.append(f"{d['slot']}: quote longer than {max_quote_words} words")
                hits = passages_with(e["quote"], by_doc[e["doc_id"]])
                if not hits:
                    problems.append(f"{d['slot']}: quote not found: {e['quote'][:60]!r}")
                elif not any(p["page_start"] <= e["page"] <= p["page_end"] for p in hits):
                    problems.append(f"{d['slot']}: page {e['page']} is not in any passage with the quote")
                relevant |= {p["id"] for p in hits}
                if e in q["evidence"]:
                    pieces.append(sorted(p["id"] for p in hits))
            if slot["passage_id"] and slot["passage_id"] not in relevant:
                problems.append(f"{d['slot']}: the drawn passage {slot['passage_id']} contains none of the quotes")
            q["relevant_passages"] = sorted(relevant)
            # For multi-passage questions, each quote is a piece that retrieval must find.
            q["evidence_pieces"] = pieces
        questions.append(q)

    if sorted(plan) != sorted(d["slot"] for d in draft):
        problems.append("the draft does not cover each slot of the plan exactly once")
    return questions, problems


def add_pooled_labels(questions, judgements, passages):
    """Add the relevant passages found by judging every method's top results (step 5).

    Done after the split, which depends only on the evidence written in step 3,
    so new labels never move a question between dev and test.
    """
    problems = []
    by_slot = {q["slot"]: q for q in questions}
    for j in judgements:
        if j["relevant"] != "1":
            continue
        q = by_slot[j["slot"]]
        hits = [p["id"] for p in passages_with(j["quote"], passages) if p["doc_id"] == j["passage_id"].rsplit("-", 1)[0]]
        if not hits:
            problems.append(f"{j['slot']}: pooled quote not found: {j['quote'][:60]!r}")
        new = set(hits) - set(q["relevant_passages"])
        q["pooled_passages"] = sorted(set(q.get("pooled_passages", [])) | new)
        q["relevant_passages"] = sorted(set(q["relevant_passages"]) | set(hits))
        piece = q["evidence_pieces"][int(j["piece"])]
        piece[:] = sorted(set(piece) | set(hits))
    return problems


def find_near_duplicates(questions, threshold=0.6):
    pairs = []
    words = [content_words(q["question"]) for q in questions]
    for i in range(len(questions)):
        for j in range(i + 1, len(questions)):
            if jaccard(words[i], words[j]) >= threshold:
                pairs.append((questions[i]["id"], questions[j]["id"], round(jaccard(words[i], words[j]), 2)))
    return pairs


def overlap_with_evidence(q, passage_text):
    """Share of the question's content words that also appear in its evidence passage.

    High overlap makes keyword search (BM25) look better than it would on real
    user questions, so we report it (English questions only: French questions
    share almost no words with English passages, by design).
    """
    qw = content_words(q["question"])
    return len(qw & content_words(passage_text)) / len(qw) if qw else 0.0


def main():
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    settings = config["questions"]
    with open(ROOT / config["processing"]["passages_file"], encoding="utf-8") as f:
        passages = [json.loads(line) for line in f]
    for p in passages:
        p["norm"] = normalize(p["text"])
    text_of = {p["id"]: p["text"] for p in passages}
    with open(QA / "plan.csv", encoding="utf-8") as f:
        plan = {row["slot"]: row for row in csv.DictReader(f)}
    with open(QA / "questions_draft.jsonl", encoding="utf-8") as f:
        draft = [json.loads(line) for line in f]

    questions, problems = check_and_link(draft, plan, passages, settings["max_quote_words"])
    for i, q in enumerate(questions, start=1):
        q["id"] = f"q{i:03d}"

    texts = [normalize(q["question"]) for q in questions]
    problems += [f"duplicate question: {t[:60]!r}" for t, n in Counter(texts).items() if n > 1]
    near = find_near_duplicates(questions)

    groups = group_questions(questions)
    split = split_groups(questions, groups, settings["dev_share"], config["seed"])
    for i, q in enumerate(questions):
        q["split"] = split[i]

    # Leakage checks: no passage and no near-duplicate question on both sides.
    dev_passages = {pid for q in questions if q["split"] == "dev" for pid in q["relevant_passages"]}
    test_passages = {pid for q in questions if q["split"] == "test" for pid in q["relevant_passages"]}
    if dev_passages & test_passages:
        problems.append(f"passages in both splits: {sorted(dev_passages & test_passages)[:5]}")
    by_id = {q["id"]: q for q in questions}
    cross = [pair for pair in near if by_id[pair[0]]["split"] != by_id[pair[1]]["split"]]
    if cross:
        problems.append(f"near-duplicate questions across splits: {cross}")

    pool_path = QA / "pool_judgements.csv"
    if pool_path.exists():
        with open(pool_path, encoding="utf-8") as f:
            problems += add_pooled_labels(questions, list(csv.DictReader(f)), passages)

    if problems:
        print("\n".join(problems))
        raise SystemExit(f"{len(problems)} problem(s): nothing written")

    order = ["id", "split", "doc_id", "type", "language", "question", "answer", "evidence", "evidence_pieces",
             "also_answered_by", "relevant_passages", "pooled_passages", "absent_terms", "near_miss", "slot"]
    for name in ("dev", "test"):
        with open(QA / f"{name}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for q in questions:
                if q["split"] == name:
                    f.write(json.dumps({k: q[k] for k in order if k in q}, ensure_ascii=False) + "\n")

    # Review verdicts live in review_log.csv (one row per checked question, by slot),
    # so rebuilding never erases them; review.csv shows them next to each question.
    log_path = QA / "review_log.csv"
    reviews = {}
    if log_path.exists():
        with open(log_path, encoding="utf-8") as f:
            reviews = {row["slot"]: row for row in csv.DictReader(f)}
    with open(QA / "review.csv", "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "split", "doc_id", "type", "language", "question", "answer",
                         "evidence (page: quote)", "reviewer", "verdict (correct / wrong / unclear)", "comment"])
        for q in sorted(questions, key=lambda q: (q["split"] != "test", q["id"])):
            evidence = " | ".join(f"p{e['page']}: {e['quote']}" for e in q["evidence"]) or f"none ({q['near_miss']})"
            r = reviews.get(q["slot"], {})
            comment = " -> ".join(x for x in (r.get("comment", ""), r.get("action", "")) if x)
            writer.writerow([q["id"], q["split"], q["doc_id"], q["type"], q["language"], q["question"],
                             q["answer"] or "(not in the documents)", evidence,
                             r.get("reviewer", ""), r.get("verdict", ""), comment])

    english = [q for q in questions if q["language"] == "en" and q["evidence"]]
    overlaps = [overlap_with_evidence(q, " ".join(text_of[pid] for pid in q["relevant_passages"])) for q in english]
    count = lambda key: {s: dict(sorted(Counter(key(q) for q in questions if q["split"] == s).items())) for s in ("dev", "test")}
    stats = {
        "questions": len(questions),
        "by_split": dict(Counter(q["split"] for q in questions)),
        "by_type": count(lambda q: q["type"]),
        "by_language": count(lambda q: q["language"]),
        "by_document": count(lambda q: q["doc_id"]),
        "groups": len(groups),
        "largest_group": max(len(g) for g in groups),
        "relevant_passages_per_answerable_question": dict(sorted(Counter(
            len(q["relevant_passages"]) for q in questions if q["relevant_passages"]).items())),
        "pooled_passages_added": {s: sum(len(q.get("pooled_passages", [])) for q in questions if q["split"] == s)
                                  for s in ("dev", "test")},
        "near_duplicate_pairs_same_split": near,
        "english_question_word_overlap_with_evidence": {
            "mean": round(sum(overlaps) / len(overlaps), 3),
            "min": round(min(overlaps), 3), "max": round(max(overlaps), 3), "n": len(overlaps)},
        "review": {split: dict(Counter(reviews[q["slot"]]["verdict"] for q in questions
                                       if q["split"] == split and q["slot"] in reviews))
                   for split in ("dev", "test")},
        "seed": config["seed"],
        "settings": settings,
    }
    out = ROOT / "results" / "test_set"
    out.mkdir(parents=True, exist_ok=True)
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
