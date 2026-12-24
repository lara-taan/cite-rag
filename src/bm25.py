"""BM25 keyword search, written out so every line can be explained.

score(query, passage) = sum over query words of  idf(word) * tf_part(word, passage)

- idf: a word found in few passages is worth more than a common one.
- tf_part: more occurrences raise the score, but less and less (k1 sets how
  quickly it levels off), and long passages are penalised (b sets how much).
"""
import math
import re
from collections import Counter, defaultdict

import snowballstemmer

WORD = re.compile(r"\w+")
STEMMER = snowballstemmer.stemmer("english")

# Words too common to help. French ones are needed too: "la" or "de" are rare in
# English passages, so BM25 would treat them as very informative.
ENGLISH_STOP = set("""a about an and are as at be been but by can could did do does for from had has have
how i if in into is it its no not of on or s such than that the their them then there these they this to
was were what when where which while who whom whose why will with would""".split())
FRENCH_STOP = set("""a au aux avec c ce ces cet cette comment d dans de des du elle elles en est et eu il ils
j l la le les leur leurs lors m mais n ne non on ont ou où par pas plus pour pourquoi qu quand que quel
quelle quelles quels qui s sa se ses si son sont sur t un une y à été être""".split())
STOP_WORDS = ENGLISH_STOP | FRENCH_STOP


def tokenize(text, stem):
    words = [w for w in WORD.findall(text.lower()) if w not in STOP_WORDS]
    return STEMMER.stemWords(words) if stem else words


class BM25:
    def __init__(self, passages, k1, b, stem):
        """passages: list of dicts with "id" and "text"."""
        self.k1, self.b, self.stem = k1, b, stem
        self.ids = [p["id"] for p in passages]
        counts = [Counter(tokenize(p["text"], stem)) for p in passages]
        self.lengths = [sum(c.values()) for c in counts]
        self.mean_length = sum(self.lengths) / len(self.lengths)
        # Inverted index: word -> [(passage number, occurrences)].
        self.index = defaultdict(list)
        for i, c in enumerate(counts):
            for word, tf in c.items():
                self.index[word].append((i, tf))

    def idf(self, word):
        n = len(self.index.get(word, ()))
        return math.log(1 + (len(self.ids) - n + 0.5) / (n + 0.5))

    def search(self, query, k=None):
        """[(passage id, score)], best first. Passages sharing no word with the query are left out."""
        scores = defaultdict(float)
        for word in tokenize(query, self.stem):
            idf = self.idf(word)
            for i, tf in self.index.get(word, ()):
                length_penalty = 1 - self.b + self.b * self.lengths[i] / self.mean_length
                scores[i] += idf * tf * (self.k1 + 1) / (tf + self.k1 * length_penalty)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return [(self.ids[i], score) for i, score in ranked[:k]]
