"""Cleaning rules for extracted PDF text.

Each function does one thing and is tested on its own (tests/test_clean.py).
The order they are applied in is in process_documents.py.

A document is handled as a list of pages, each a list of lines, so that every
piece of text keeps its page number for citations.
"""
import re
from collections import Counter

# --- Characters -------------------------------------------------------------

LIGATURES = {"\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi", "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st"}
OTHER_CHARACTERS = {"\u00ad": "", "\u00a0": " ", "\u2009": " ", "\u200b": "", "\f": "\n"}


def fix_characters(text):
    """Replace ligatures ("ﬁ" -> "fi") and invisible or odd spaces."""
    for old, new in {**LIGATURES, **OTHER_CHARACTERS}.items():
        text = text.replace(old, new)
    return text


# --- Headers, footers and page numbers --------------------------------------

PAGE_NUMBER = re.compile(r"^(page\s+)?(\d{1,4}|[ivxlc]{1,7})$", re.IGNORECASE)


def line_signature(line):
    """A line with its digits hidden, so "Page 12" and "Page 13" look the same."""
    return re.sub(r"\d+", "#", line.strip().lower())


def find_repeated_lines(pages, edge=3, min_fraction=0.3):
    """Signatures of lines that appear near the top or bottom of many pages.

    Running headers and footers ("OPC Contributions Program") repeat on most
    pages; real text almost never does.
    """
    counts = Counter()
    for lines in pages:
        edge_lines = lines[:edge] + lines[-edge:]
        counts.update({line_signature(line) for line in edge_lines})
    threshold = max(3, min_fraction * len(pages))
    return {signature for signature, count in counts.items() if count >= threshold}


def remove_headers_and_footers(pages, edge=3, min_fraction=0.3):
    repeated = find_repeated_lines(pages, edge, min_fraction)
    cleaned = []
    for lines in pages:
        kept = []
        for i, line in enumerate(lines):
            near_edge = i < edge or i >= len(lines) - edge
            if near_edge and (line_signature(line) in repeated or PAGE_NUMBER.match(line.strip())):
                continue
            kept.append(line)
        cleaned.append(kept)
    return cleaned


# --- Front matter, references and appendices --------------------------------

LIST_TITLE = re.compile(
    r"^(table of contents|contents|list of (tables|figures|abbreviations|acronyms|symbols|algorithms|listings)"
    r"|abbreviations|acronyms|glossary)$",
    re.IGNORECASE,
)
# A table-of-contents line: ends with dot leaders (". . . ." or "....", with or
# without the page number), or is only a page number. pdfminer.six often puts the
# page numbers, and sometimes each leader dot, of a contents page on lines of their own.
TOC_ENTRY = re.compile(r"(\.\s*){3,}([\divx]{1,4})?$|^[\divx]{1,4}$|^[.\s]+$", re.IGNORECASE)
# An abbreviation entry: "NLP: Natural Language Processing" or "RQ Research Question".
ABBREVIATION_ENTRY = re.compile(r"^[A-Z][A-Za-z0-9\-]{0,9}:?\s+[A-Z][A-Za-z]")

REFERENCES_TITLE = re.compile(r"^(references|bibliography|works cited)(\s*\(.*\))?$", re.IGNORECASE)
# "Appendix", "Appendices", "Appendix A", "Appendix B: Survey"; not "Appendix 129" (a contents entry).
APPENDIX_TITLE = re.compile(r"^(appendices|appendix(\s+[A-Z0-9])?)(\s*[:.\-–].*)?$", re.IGNORECASE)
YEAR = re.compile(r"\b(19|20)\d{2}[a-z]?\b")
CITATION_HINT = re.compile(r"^\[\d+\]|doi|https?://|arxiv|proceedings|\bpp\.|\bvol\.|journal|conference", re.IGNORECASE)


def is_listing_page(lines, min_toc_share=0.35):
    """True for a table of contents, list of figures/tables or abbreviations page."""
    if not lines:
        return False
    if any(LIST_TITLE.match(line.strip()) for line in lines[:3]):
        return True
    toc_share = sum(bool(TOC_ENTRY.search(line.strip())) for line in lines) / len(lines)
    short_lines = [line for line in lines if len(line) < 70]
    abbreviation_share = sum(bool(ABBREVIATION_ENTRY.match(line.strip())) for line in short_lines) / len(lines)
    # 0.35 because long captions in a list of figures wrap onto several lines.
    # This is only applied to pages right after a "Contents"/"List of..." page,
    # so a results table in the body is never removed by it.
    return toc_share >= min_toc_share or abbreviation_share >= 0.6


def front_matter_pages(pages, search_share=0.25):
    """Indexes of the contents and list pages that follow the abstract.

    We start at the first page titled "Contents", "List of Figures" etc. in the
    first quarter of the document, and stop at the first page that is not a
    listing page. The title page, abstract and acknowledgements come before it
    and are kept.
    """
    search = range(max(1, int(len(pages) * search_share)))
    start = next((i for i in search if any(LIST_TITLE.match(line) for line in pages[i][:3])), None)
    if start is None:
        return set()
    end = start
    while end < len(pages) and is_listing_page(pages[end]):
        end += 1
    return set(range(start, end))


def reference_share(lines):
    """Share of lines that look like bibliography entries."""
    if not lines:
        return 0.0
    return sum(bool(YEAR.search(line) or CITATION_HINT.search(line)) for line in lines) / len(lines)


def remove_back_matter(pages, body_start, min_reference_share=0.3):
    """Remove reference lists and appendices; return (pages, removed page numbers).

    - From an "Appendix"/"Appendices" title line to the end of the document.
    - From a "References"/"Bibliography" title line, the rest of that page and
      the following pages while they look like a bibliography. This also
      handles bibliographies in the middle of a report.
    Only pages from body_start on are searched, so the table of contents
    (which also says "References" and "Appendix") is never mistaken for them.
    """
    cleaned = [list(lines) for lines in pages]
    removed = set()
    i = body_start
    while i < len(cleaned):
        lines = cleaned[i]
        title_at = next((j for j, line in enumerate(lines[:4]) if APPENDIX_TITLE.match(line.strip())), None)
        if title_at is not None:
            for k in range(i, len(cleaned)):
                cleaned[k] = cleaned[k][:title_at] if k == i else []
                removed.add(k)
            break
        title_at = next((j for j, line in enumerate(lines) if REFERENCES_TITLE.match(line.strip())), None)
        if title_at is not None:
            cleaned[i] = lines[:title_at]
            removed.add(i)
            i += 1
            while i < len(cleaned) and reference_share(cleaned[i]) >= min_reference_share:
                if any(APPENDIX_TITLE.match(line.strip()) for line in cleaned[i][:4]):
                    break
                cleaned[i] = []
                removed.add(i)
                i += 1
            continue
        i += 1
    return cleaned, removed


# --- Lines inside the body ---------------------------------------------------


def is_noise_line(line):
    """True for table rows, axis labels and other lines that aren't prose.

    We keep a line only if at least half of its tokens contain two letters in a
    row. "Dataset Model SARI BLEU" is kept (it may be a table header, but it is
    words); "0.81 0.77 0.79 12 %" is dropped.
    """
    tokens = line.split()
    if not tokens:
        return True
    wordlike = sum(bool(re.search(r"[A-Za-z]{2}", token)) for token in tokens)
    return wordlike / len(tokens) < 0.5


def join_lines(lines, vocabulary):
    """Join a page's lines into one string, repairing words split at line ends.

    When a line ends with "-":
    - if the hyphenated word appears unbroken elsewhere in the document
      (vocabulary), keep the hyphen: "state-of-" + "the-art", "GPT-" + "3.5",
      "Human-in-the-" + "Loop";
    - otherwise, if the next line starts in lower case, it was split by
      hyphenation: "learn-" + "ing" becomes "learning";
    - otherwise keep the text as it is, with a space.
    """
    text = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        before = re.search(r"([\w-]*\w)-$", text)  # the whole word before the final "-"
        after = re.match(r"[\w-]+", line)
        if before and after and f"{before.group(1)}-{after.group(0)}".lower() in vocabulary:
            text = text + line
        elif before and re.match(r"[a-z]", line):
            text = text[:-1] + line
        else:
            text = f"{text} {line}" if text else line
    return re.sub(r"\s+", " ", text).strip()


def hyphenated_vocabulary(pages):
    """Lower-cased hyphenated words that appear unbroken in the document."""
    words = set()
    for lines in pages:
        for line in lines:
            words.update(w.lower().strip(".,;:()") for w in re.findall(r"\b\w+(?:-\w+)+\b", line))
    return words
