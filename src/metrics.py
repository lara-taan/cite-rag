"""Retrieval metrics. `ranked` is a list of passage ids, best first."""
import random


def recall_at_k(ranked, question, k):
    """Single-passage question: 1 if any relevant passage is in the top k, else 0.
    Two-passage question: the share of its evidence pieces found in the top k."""
    top = set(ranked[:k])
    if question["type"] == "multi":
        pieces = question["evidence_pieces"]
        return sum(bool(top & set(piece)) for piece in pieces) / len(pieces)
    return float(bool(top & set(question["relevant_passages"])))


def first_relevant_rank(ranked, question):
    relevant = set(question["relevant_passages"])
    return next((rank for rank, pid in enumerate(ranked, start=1) if pid in relevant), None)


def reciprocal_rank(ranked, question):
    """1 / rank of the first relevant passage; 0 if it was never found."""
    rank = first_relevant_rank(ranked, question)
    return 1 / rank if rank else 0.0


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def summarize(rows, recall_at):
    """Average metrics over rows of {"ranked": [...], "question": {...}}."""
    result = {"n": len(rows)}
    for k in recall_at:
        result[f"recall@{k}"] = round(mean(recall_at_k(r["ranked"], r["question"], k) for r in rows), 3)
    result["mrr"] = round(mean(reciprocal_rank(r["ranked"], r["question"]) for r in rows), 3)
    return result


def bootstrap_interval(values, seed, samples=2000):
    """95% interval for a mean: redraw the questions with replacement many times
    and see how much the average moves. Wide interval = too few questions."""
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(values, k=len(values))) for _ in range(samples))
    return [round(means[int(0.025 * samples)], 3), round(means[int(0.975 * samples) - 1], 3)]
