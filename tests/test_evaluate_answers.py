from evaluate_answers import summarize


def test_refusals_count_as_right_only_for_unanswerable_questions():
    questions = [{"id": "a", "language": "en", "type": "single"}, {"id": "b", "language": "fr", "type": "unanswerable"}]
    s = summarize({"a": "refused", "b": "refused"}, questions)
    assert s["all"]["refused"] == 1 and s["all"]["rightly_refused"] == 1
    assert s["en"]["unanswerable"] == 0 and s["fr"]["answerable"] == 0
