import split


def sentences(n, words_each=20, section="1 Intro", page=1):
    return [{"text": " ".join(f"w{i}_{j}" for j in range(words_each)) + ".", "page": page, "section": section} for i in range(n)]


def test_headings():
    assert split.is_heading("2.1 Text Classification")
    assert split.is_heading("3 Approach")
    assert split.is_heading("A.2 Experiment 2")
    assert not split.is_heading("3 models were trained on the data.")
    assert not split.is_heading("We use 3 models")
    assert not split.is_heading("4. Model Retraining: Retrain the model using the newly labeled data combined")
    assert not split.is_heading("A. Sivasubramaniam, “Critical event prediction for proactive management")
    assert split.is_heading("2.6.1 RQ1: DL Encoders")


def test_sentences_are_not_split_after_abbreviations():
    text = "We follow Smith et al. This works, e.g. In tests. Fig. 2 shows it. Done!"
    assert split.split_sentences(text) == ["We follow Smith et al. This works, e.g. In tests.", "Fig. 2 shows it.", "Done!"]


def test_passages_respect_the_target_and_overlap():
    passages = split.make_passages(sentences(40), target_words=100, overlap_words=40, min_words=10)
    assert all(p["n_words"] <= 100 for p in passages)
    for a, b in zip(passages, passages[1:]):
        last_sentences_of_a = a["text"].split(". ")[-2:]
        assert b["text"].startswith(last_sentences_of_a[0])  # b repeats the end of a


def test_every_sentence_is_in_some_passage():
    sents = sentences(40)
    passages = split.make_passages(sents, target_words=100, overlap_words=40, min_words=10)
    joined = " ".join(p["text"] for p in passages)
    assert all(s["text"] in joined for s in sents)


def test_passages_do_not_cross_sections():
    sents = sentences(6, section="1 Intro") + sentences(6, section="2 Method")
    passages = split.make_passages(sents, target_words=1000, overlap_words=0, min_words=10)
    assert [p["section"] for p in passages] == ["1 Intro", "2 Method"]


def test_a_short_section_end_is_merged_without_repeating_text():
    sents = sentences(5) + [{"text": "Tiny end.", "page": 2, "section": "1 Intro"}]
    passages = split.make_passages(sents, target_words=100, overlap_words=40, min_words=10)
    assert len(passages) == 1
    assert passages[0]["text"].endswith("Tiny end.")
    assert passages[0]["page_end"] == 2
    assert passages[0]["text"].count("w0_0 ") == 1


def test_a_short_first_passage_joins_the_next():
    sents = [{"text": "THE TITLE", "page": 1, "section": ""}] + sentences(3, section="1 Intro", page=2)
    passages = split.make_passages(sents, target_words=100, overlap_words=0, min_words=10)
    assert len(passages) == 1
    assert passages[0]["text"].startswith("THE TITLE")
    assert passages[0]["page_start"] == 1


def test_a_very_long_sentence_is_cut():
    long = [{"text": " ".join(["word"] * 520), "page": 1, "section": ""}]
    passages = split.make_passages(long, target_words=250, overlap_words=0, min_words=10)
    assert [p["n_words"] for p in passages] == [250, 250, 20]
