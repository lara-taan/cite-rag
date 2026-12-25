"""Every score in the README must be the one in the results files, and every link must lead somewhere."""
import json
import re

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


def test_local_links_exist():
    for link in re.findall(r"\]\(([^)#]+)\)", README):
        assert link.startswith("https://") or (ROOT / link).exists(), link
