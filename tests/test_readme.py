"""Every score in the README must be the one in the results files, and every link must lead somewhere."""
import csv
import json
import re
import sys

from generate import ROOT

README = (ROOT / "README.md").read_text(encoding="utf-8")


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def test_retrieval_scores_match_the_results():
    table = (ROOT / "results/retrieval/comparison.md").read_text(encoding="utf-8").split("## Development set")[0]
    for ours, theirs in [("BM25 (baseline)", "BM25"), ("Embeddings (multilingual-e5-base)", "Embeddings, e5-base"),
                         ("Hybrid (BM25 + embeddings)", "Hybrid (BM25 + e5-base)"), ("**Hybrid + re-ranker (used)**", "Hybrid + re-ranker")]:
        shown = next(line for line in README.splitlines() if line.startswith(f"| {ours} |")).replace("*", "").split("|")[2:6]
        cells = next(line for line in table.splitlines() if line.startswith(f"| {theirs} |")).split("|")
        expected = [cells[2], cells[5], cells[7], cells[9].split("/")[1]]
        assert [c.strip() for c in shown] == [c.strip() for c in expected]


def test_answer_and_checker_scores_match_the_results():
    results, checker = load("answers/answers_test.json"), load("answers/faithfulness_test.json")
    a, c = results["qwen3-4b, 3 passages"], checker["chosen"]["all"]
    n, s = a["all"], a["sentences"]["all"]
    for text in [f"{n['correct']} of {n['answerable']} ({n['partly']} partly correct, {n['wrong']} wrong)",
                 f"{n['rightly_refused']} of {n['unanswerable']} |", f"{s['supported']} of {s['n']} |",
                 f"{c['right_alarms']} of {c['unsupported']} |", f"{c['right_alarms']} of {c['alarms']} |",
                 f"accuracy ({c['accuracy']:.3f})", f"alarm ({checker['always_supported']['accuracy']:.3f})",
                 f"{results['retrieval_median_seconds']} s to search, {a['generation_seconds']['median']} s to write, "
                 f"{checker['seconds_per_sentence']} s per sentence"]:
        assert text in README, text


def test_checker_table_matches_the_results():
    c = load("answers/faithfulness_test.json")["chosen"]["all"]
    caught, false_alarms = c["right_alarms"], c["alarms"] - c["right_alarms"]
    supported = c["n"] - c["unsupported"]
    for text in [f"| **Unsupported ({c['unsupported']})** | {caught} caught | {c['unsupported'] - caught} missed |",
                 f"| **Supported ({supported})** | {false_alarms} false alarms | {supported - false_alarms} passed |",
                 f"| {c['precision']:.3f} ({caught} of {c['alarms']}) | {c['recall']:.3f} ({caught} of {c['unsupported']}) "
                 f"| {c['f1']:.3f} | {c['accuracy']:.3f} |"]:
        assert text in README, text


def test_development_and_test_columns_match_the_results():
    cells = {name: [] for name in ["Retrieval MRR, against BM25", "Fully correct answers", "Unanswerable questions refused",
                                   "Checker precision", "Checker recall"]}
    for split in ("dev", "test"):
        r = load(f"retrieval/comparison_{split}.json")["methods"]
        a = load(f"answers/answers_{split}.json")["qwen3-4b, 3 passages"]["all"]
        c = load(f"answers/faithfulness_{split}.json")["chosen"]["all"]
        for name, value in zip(cells, [f"{r['hybrid+rerank']['all']['mrr']:.3f}, against {r['bm25']['all']['mrr']:.3f}",
                                       f"{a['correct']} of {a['answerable']}", f"{a['rightly_refused']} of {a['unanswerable']}",
                                       f"{c['right_alarms']} of {c['alarms']}", f"{c['right_alarms']} of {c['unsupported']}"]):
            cells[name].append(value)
    for name, (dev, test) in cells.items():
        assert f"| {name} | {dev} | {test} |" in README, name


def test_charts_are_up_to_date():
    sys.path.insert(0, str(ROOT / "docs"))
    from make_chart import charts
    for theme, svg in charts().items():
        assert (ROOT / f"docs/images/retrieval-{theme}.svg").read_text(encoding="utf-8") == svg


def test_every_document_is_credited():
    credits = (ROOT / "docs/DOCUMENTS.md").read_text(encoding="utf-8")
    for d in csv.DictReader(open(ROOT / "data/documents.csv", encoding="utf-8")):
        assert d["title"] in credits and d["item_url"] in credits and d["licence_url"] in credits, d["doc_id"]


def test_local_links_exist():
    for page in ["README.md", "docs/DOCUMENTS.md"]:
        text = (ROOT / page).read_text(encoding="utf-8")
        links = re.findall(r"\]\(([^)#]+)\)", text) + re.findall(r'(?:src|srcset)="([^"]+)"', text)
        for link in links:
            assert link.startswith("https://") or ((ROOT / page).parent / link).exists(), f"{page}: {link}"


def test_section_links_exist():
    titles = re.findall(r"^#+ (.+)$", README, re.MULTILINE)
    slugs = {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles}
    assert set(re.findall(r"\]\(#([^)]+)\)", README)) <= slugs
