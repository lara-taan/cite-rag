from faithfulness import is_supported, missing_numbers, windows


def test_windows_cover_every_sentence():
    text = "One is here. Two is here. Three is here. Four is here. Five is here."
    parts = windows(text, 2)
    assert parts[0] == text
    assert all(any(s in p for p in parts[1:]) for s in ["One", "Two", "Three", "Four", "Five"])


def test_short_text_is_one_window():
    assert windows("Only one sentence.", 3) == ["Only one sentence."]


def test_numbers_are_compared_across_english_and_french_formats():
    source = ["It obtained 702,574 pairs with a rate of 0.5 and 40 documents."]
    assert missing_numbers("Il y a 702 574 paires, un taux de 0,5 et 40 documents.", source) == []
    assert missing_numbers("There are 41 documents.", source) == ["41"]


def test_a_missing_number_overrides_a_high_score():
    assert is_supported(0.9, [], 0.5, True)
    assert not is_supported(0.9, ["41"], 0.5, True)
    assert is_supported(0.9, ["41"], 0.5, False)
    assert not is_supported(0.4, [], 0.5, True)


def test_measure_counts_unsupported_as_positive():
    from evaluate_faithfulness import measure
    m = measure([True, True, False, False], [True, False, True, False])
    assert (m["precision"], m["recall"], m["accuracy"]) == (0.5, 0.5, 0.5)


def test_changed_number_differs_and_no_number_gives_none():
    import random
    from evaluate_faithfulness import change_a_number
    assert change_a_number("It has 350 logs.", random.Random(1)) != "It has 350 logs."
    assert change_a_number("It has logs.", random.Random(1)) is None
