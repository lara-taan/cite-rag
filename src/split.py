"""Split cleaned text into overlapping passages of about the same length.

A passage is built from whole sentences, up to `target_words` words. The next
passage repeats the last sentences of the previous one (up to `overlap_words`
words), so an answer that falls on a boundary is still found in one piece.
Passages never cross a section heading, so each passage is about one topic.

Tested in tests/test_split.py.
"""
import re

# "2.1 Text Classification", "3 Approach", "A.2 Experiment 2": short, no final period.
# No dot right after the number: "4. Model Retraining: ..." is a list item, and
# "A. Sivasubramaniam, ..." is an author in a reference.
NUMBERED_HEADING = re.compile(r"^([A-Z]|\d{1,2})(\.\d{1,2}){0,3}\s+[A-Z][^.]{1,80}$")
CHAPTER_LINE = re.compile(r"^chapter\s+\d{1,2}\.?$", re.IGNORECASE)

ABBREVIATIONS = ("e.g.", "i.e.", "et al.", "fig.", "figs.", "eq.", "eqs.", "vs.", "etc.", "cf.", "sec.", "no.", "dr.", "approx.", "resp.")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"“])")


def is_heading(line):
    line = line.strip()
    return bool(NUMBERED_HEADING.match(line)) and len(line.split()) <= 12


def split_sentences(text):
    """Split on ". ", "! ", "? " before a capital, except after abbreviations."""
    pieces = SENTENCE_END.split(text.strip())
    sentences = []
    for piece in pieces:
        if sentences and sentences[-1].lower().endswith(ABBREVIATIONS):
            sentences[-1] += " " + piece
        else:
            sentences.append(piece)
    return [s for s in sentences if s]


def word_windows(sentence, size):
    """Cut a very long "sentence" (a list, a table, code) into pieces of `size` words."""
    words = sentence.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def make_passages(sentences, target_words=250, overlap_words=50, min_words=40):
    """Group sentences into passages.

    sentences: list of dicts {"text", "page", "section"} in reading order.
    Returns a list of dicts {"text", "page_start", "page_end", "section", "n_words"}.
    """
    # Very long sentences are cut first, so no passage is much longer than the target.
    units = []
    for s in sentences:
        for piece in word_windows(s["text"], target_words):
            units.append({**s, "text": piece, "n_words": len(piece.split())})

    groups = []  # each group: (units, number of units that are new, not overlap)
    current, n_overlap = [], 0

    for unit in units:
        new_section = current and unit["section"] != current[-1]["section"]
        too_long = current and sum(u["n_words"] for u in current) + unit["n_words"] > target_words
        if new_section:
            groups.append((current, len(current) - n_overlap))
            current, n_overlap = [], 0
        elif too_long:
            groups.append((current, len(current) - n_overlap))
            # Start the next passage with the last sentences of this one, up to overlap_words.
            overlap, size = [], 0
            for u in reversed(current):
                if size + u["n_words"] > overlap_words:
                    break
                overlap.insert(0, u)
                size += u["n_words"]
            current, n_overlap = overlap, len(overlap)
        current.append(unit)
    if current:
        groups.append((current, len(current) - n_overlap))

    # A passage that adds fewer than min_words new words (the end of a short
    # section) gives its new sentences to the passage before it instead, unless
    # that would make the previous passage too long.
    def size(group):
        return sum(u["n_words"] for u in group)

    merged = []
    for group, n_new in groups:
        new_units = group[len(group) - n_new:]
        fits = merged and size(merged[-1]) + size(new_units) <= target_words + min_words
        if fits and size(new_units) < min_words:
            merged[-1].extend(new_units)
        else:
            merged.append(list(group))
    # A short first passage (a title page) is joined to the next one.
    if len(merged) > 1 and size(merged[0]) < min_words:
        merged[1] = merged[0] + merged[1]
        merged.pop(0)

    return [
        {
            "text": " ".join(u["text"] for u in group),
            "page_start": group[0]["page"],
            "page_end": max(u["page"] for u in group),
            "section": group[0]["section"],
            "n_words": sum(u["n_words"] for u in group),
        }
        for group in merged
    ]
