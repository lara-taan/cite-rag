# Inspection of 20 random passages (step 2)

Sample: 20 passages drawn with `python src/sample_passages.py 20` (seed 42) from
the run before the last two fixes (1,413 passages). The text itself is in
`data/processed/inspection_sample.txt`, which is not in Git.

## Result

10 of 20 passages were clean. The other 10 had problems, all minor (the passage
is still readable and on one topic):

| Passage | Problem | Status |
|---|---|---|
| wu-2024-0029 | A numbered list item ("4. Model Retraining: ...") was taken as a section heading | Fixed: a dot right after the number now means a list item |
| wu-2024-0086 | "Human-in-the- Loop": hyphen at a line end before a capital letter | Fixed: the hyphenated word is looked up in the document's vocabulary |
| stilwell-2024-0051 | "GPT- 3.5": same problem before a digit | Fixed (same fix) |
| hadadi-2025-0174 | Footnote marker glued to the next word ("4Overall"), and leftover words from a table header at the end | Known failure |
| alkaldi-2022-0043 | Footnote URLs at the end of the passage | Known failure |
| pathak-2025-0060 | Words from a table (row and column labels) inside the text | Known failure |
| hadadi-2025-0092 | Two figure captions in the middle of a sentence | Known failure |
| stilwell-2024-0061 | Reading order broken near an indented quotation: text and a split word out of order | Known failure |
| sayers-2021-0037 | URL broken by a line join ("gourmet-project. eu/") | Known failure |
| saboor-yaraghi-2025-0017 | Section label cut short, because the chapter title spans two lines | Known failure (label only) |

## Known failures, overall

- **Footnotes, figure captions and table labels** stay in the text where the
  PDF puts them. They add some noise words but rarely remove information.
- **Kulik's report** has no numbered headings, so its passages have no section
  label, and one passage (kulik-2024-0024) is a list of references that has no
  "Bibliography" title above it.
- **Figure text** (chart labels, diagram boxes) is not extracted by pdfminer.six.
  This is intended: it is mostly noise.
- **Rotated tables** are read with pypdf instead (10 pages).
