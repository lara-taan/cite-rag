"""Step 6: does the cited passage support each sentence of the answer?

An entailment model (NLI) reads a passage and a sentence, and gives the
probability that the passage implies the sentence. It is multilingual, so it can
compare a French sentence with an English passage.

A long passage hides the one sentence that matters, so the score is the best one
over the whole passage and short windows of consecutive sentences.
"""
import re

from split import split_sentences

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def windows(text, size):
    """The whole passage, then every run of `size` consecutive sentences (half overlapping)."""
    sentences = split_sentences(text)
    if len(sentences) <= size:
        return [text]
    step = max(1, size // 2)
    starts = [*range(0, len(sentences) - size, step), len(sentences) - size]
    return [text] + [" ".join(sentences[i:i + size]) for i in starts]


def plain_number(number):
    """1,000 and 1000 are the same number, and French writes 0,5 for 0.5."""
    if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", number):
        return number.replace(",", "")
    return number.replace(",", ".")


def missing_numbers(sentence, sources):
    """Numbers in the sentence that no cited passage contains: a cheap sign of an invented figure."""
    # French also separates thousands with a space: 702 574.
    joined = re.sub(r"(?<=\d)[\u00a0\u202f ](?=\d{3}\b)", "", sentence)
    known = {plain_number(n) for source in sources for n in NUMBER.findall(source)}
    return [n for n in NUMBER.findall(joined) if plain_number(n) not in known]


class EntailmentModel:
    def __init__(self, model, revision, window_sentences):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.size = torch, window_sentences
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(model, revision=revision).float().eval()
        self.entailment = {name.lower(): i for i, name in self.model.config.id2label.items()}["entailment"]

    def support(self, sentence, sources):
        """Highest entailment probability over every window of the cited passages (0 without a citation)."""
        # Sorted by length: texts in a batch are padded to the longest one, so mixing lengths wastes time.
        premises = sorted((w for source in sources for w in windows(source, self.size)), key=len)
        best = 0.0
        for i in range(0, len(premises), 8):
            batch = premises[i:i + 8]
            inputs = self.tokenizer(batch, [sentence] * len(batch), truncation="only_first", max_length=512,
                                    padding=True, return_tensors="pt")
            with self.torch.inference_mode():
                probabilities = self.model(**inputs).logits.softmax(-1)[:, self.entailment]
            best = max(best, float(probabilities.max()))
        return best


def is_supported(score, numbers_missing, threshold, check_numbers):
    return score >= threshold and not (check_numbers and numbers_missing)
