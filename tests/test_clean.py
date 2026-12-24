import clean


def test_ligatures_and_odd_spaces_are_fixed():
    assert clean.fix_characters("e\ufb03cient \ufb01ne-tuning\u00a0done") == "efficient fine-tuning done"
    assert clean.fix_characters("soft\u00adhyphen") == "softhyphen"


def test_repeated_headers_and_page_numbers_are_removed():
    topics = "abcdefghij"
    bodies = [[f"Real text about topic {t}.", f"More text on page {t}{t}."] for t in topics]
    pages = [["OPC Contributions Program", *body, str(n)] for n, body in enumerate(bodies, start=1)]
    cleaned = clean.remove_headers_and_footers(pages)
    assert cleaned == bodies


def test_a_line_repeated_in_the_middle_of_pages_is_kept():
    pages = [["Top", "a", "b", "c", "Repeated sentence in the body.", "d", "e", "f", "Bottom"] for _ in range(10)]
    cleaned = clean.remove_headers_and_footers(pages)
    assert all("Repeated sentence in the body." in lines for lines in cleaned)


def test_contents_and_abbreviation_pages_are_listing_pages():
    toc = ["Table of Contents", "1 Introduction . . . . . . .", "1", "2 Background . . . . . .", "5"]
    toc_continued = ["2.2 Prompt Learning . . . . . .", "2.3 Explainable AI", ". . . . . . . .", "19", "21"]
    abbreviations = ["NLP: Natural Language Processing", "ML: Machine Learning", "RQ Research Question"]
    prose = ["This chapter introduces the problem of test labelling.", "It is costly, so we study cheaper methods."]
    assert clean.is_listing_page(toc)
    assert clean.is_listing_page(toc_continued)
    assert clean.is_listing_page(abbreviations)
    assert not clean.is_listing_page(prose)


def test_front_matter_keeps_the_abstract_and_stops_at_the_body():
    pages = [
        ["Title of the thesis"],
        ["Abstract", "We study things in detail."],
        ["Contents", "1 Introduction . . . .", "1"],
        ["List of Figures", "1.1 A figure . . . .", "3"],
        ["Chapter 1", "Introduction", "This thesis starts here with prose."],
        ["List of Figures", "a page that looks like a list but is in the body . . . ."],
    ]
    assert clean.front_matter_pages(pages, search_share=0.6) == {2, 3}


def test_references_and_appendices_are_removed_but_not_from_the_contents():
    pages = [
        ["Contents", "References", "Appendix 129"],  # contents page: before body_start
        ["Chapter 1", "Some body text that we keep."],
        ["Final body text.", "References", "[1] A. Author. A paper. In Proceedings of ICSE, 2021."],
        ["[2] B. Author. Another. Journal of AI, 2020.", "[3] C. Author. doi:10.1/x 2019."],
        ["Appendix A: Extra results", "Table A.1 more details"],
        ["More appendix text."],
    ]
    cleaned, removed = clean.remove_back_matter(pages, body_start=1)
    assert cleaned[0] == pages[0]
    assert cleaned[1] == pages[1]
    assert cleaned[2] == ["Final body text."]
    assert cleaned[3] == cleaned[4] == cleaned[5] == []
    assert removed == {2, 3, 4, 5}


def test_a_bibliography_in_the_middle_stops_at_the_next_section():
    pages = [
        ["Phase 1 text."],
        ["Bibliography (Phase 1)", "1. Report, 2017. Available from https://x.org"],
        ["2. Royal Society, 2023. https://royalsociety.org", "3. ISO, 2017."],
        ["Project Phase 2", "We now describe the experiments in plain prose.", "Nothing here is a citation."],
    ]
    cleaned, removed = clean.remove_back_matter(pages, body_start=0)
    assert cleaned[3] == pages[3]
    assert removed == {1, 2}


def test_table_rows_are_noise_but_words_are_not():
    assert clean.is_noise_line("0.81 0.77 0.79 12 %")
    assert clean.is_noise_line("(a) (b) (c) (d)")  # sub-figure labels
    assert not clean.is_noise_line("Dataset Model SARI BLEU")
    assert not clean.is_noise_line("Figure 2.1: The model has 12 layers.")


def test_words_split_at_line_ends_are_rejoined():
    vocabulary = {"state-of-the-art"}
    assert clean.join_lines(["deep learn-", "ing models"], vocabulary) == "deep learning models"
    assert clean.join_lines(["a state-of-", "the-art model"], vocabulary) == "a state-of-the-art model"
    assert clean.join_lines(["ends with a dash -", "Next line"], vocabulary) == "ends with a dash - Next line"
    vocabulary = {"human-in-the-loop", "gpt-3"}
    assert clean.join_lines(["the Human-in-the-", "Loop method"], vocabulary) == "the Human-in-the-Loop method"
    assert clean.join_lines(["using GPT-", "3.5 models"], vocabulary) == "using GPT-3.5 models"


def test_hyphenated_vocabulary_collects_unbroken_words():
    pages = [["We use a state-of-the-art model.", "It is pre-trained."]]
    assert clean.hyphenated_vocabulary(pages) == {"state-of-the-art", "pre-trained"}
