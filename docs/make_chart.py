"""Draw the README's retrieval chart from the saved test-set results.

Run from the project root:  python docs/make_chart.py
Writes a light and a dark SVG to docs/images/; GitHub shows the one that fits the reader's theme.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
METHODS = [("bm25", "BM25 (baseline)"), ("e5-base", "Embeddings (e5-base)"),
           ("hybrid", "Hybrid"), ("hybrid+rerank", "Hybrid + re-ranker (used)")]
PANELS = [("mrr", "MRR", 210), ("recall@10", "Recall@10", 510)]  # measure, title, left edge
THEMES = {"light": {"text": "#191919", "soft": "#666666", "grid": "#e4e4e4", "other": "#b4b9c0", "used": "#257de0"},
          "dark": {"text": "#efefef", "soft": "#9c9c9c", "grid": "#33383f", "other": "#5f666f", "used": "#338ced"}}
WIDTH, TOP, ROW, BAR, FULL = 760, 84, 38, 20, 200  # FULL: pixels for a score of 1


def bar(x, y, length):
    """A bar with a square start and a rounded end."""
    return f"M{x} {y}h{length - 4:.1f}a4 4 0 0 1 4 4v{BAR - 8}a4 4 0 0 1 -4 4h-{length - 4:.1f}z"


def draw(scores, n, theme):
    c, bottom = THEMES[theme], TOP + ROW * len(METHODS)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {bottom + 34}" role="img" '
           'font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif">',
           '<title>Retrieval on the held-out test set</title>',
           f'<text x="0" y="18" font-size="15" font-weight="600" fill="{c["text"]}">Retrieval on the held-out test set</text>',
           f'<text x="0" y="38" font-size="12" fill="{c["soft"]}">{n} answerable questions, 1,405 passages. Higher is better.</text>']
    for measure, title, left in PANELS:
        out.append(f'<text x="{left}" y="{TOP - 14}" font-size="13" font-weight="600" fill="{c["text"]}">{title}</text>')
        for tick in (0, 0.5, 1):
            x = left + tick * FULL
            out.append(f'<path d="M{x} {TOP - 4}V{bottom}" stroke="{c["grid"]}"/>'
                       f'<text x="{x}" y="{bottom + 18}" font-size="11" text-anchor="middle" fill="{c["soft"]}">{tick:g}</text>')
        for i, (key, _) in enumerate(METHODS):
            score, y = scores[key][measure], TOP + 6 + i * ROW
            colour = c["used"] if key == METHODS[-1][0] else c["other"]
            out.append(f'<path d="{bar(left, y, score * FULL)}" fill="{colour}"/>'
                       f'<text x="{left + score * FULL + 6:.1f}" y="{y + 14}" font-size="12" font-weight="600" '
                       f'fill="{c["text"]}">{score:.3f}</text>')
    for i, (key, label) in enumerate(METHODS):
        weight = 600 if key == METHODS[-1][0] else 400
        out.append(f'<text x="196" y="{TOP + 20 + i * ROW}" font-size="12.5" font-weight="{weight}" '
                   f'text-anchor="end" fill="{c["text"]}">{label}</text>')
    return "\n".join(out + ["</svg>"]) + "\n"


def charts():
    results = json.loads((ROOT / "results/retrieval/comparison_test.json").read_text(encoding="utf-8"))
    scores = {key: results["methods"][key]["all"] for key, _ in METHODS}
    return {theme: draw(scores, results["n_questions"], theme) for theme in THEMES}


if __name__ == "__main__":
    for theme, svg in charts().items():
        (ROOT / f"docs/images/retrieval-{theme}.svg").write_text(svg, encoding="utf-8", newline="\n")
