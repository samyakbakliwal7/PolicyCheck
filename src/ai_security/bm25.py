"""Small in-memory BM25 keyword ranking (k1=1.5, b=0.75)."""
import re
from collections import Counter
from math import log


def words(text):
    return re.findall(r"\w+", text.casefold())


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.counts = [Counter(words(t)) for t in texts]
        lengths = [sum(c.values()) for c in self.counts]
        average = sum(lengths) / len(lengths)
        self.k1 = k1
        self.norms = [k1 * (1 - b + b * n / average) for n in lengths]
        seen = Counter(w for c in self.counts for w in c)
        self.idf = {w: log(1 + (len(texts) - n + 0.5) / (n + 0.5)) for w, n in seen.items()}

    def top(self, query, k):
        """Indices of the best k matching texts. Texts sharing no word with the query are left out."""
        terms = set(words(query)) & self.idf.keys()
        scores = [sum(self.idf[w] * c[w] * (self.k1 + 1) / (c[w] + norm) for w in terms if w in c)
                  for c, norm in zip(self.counts, self.norms)]
        ranked = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: (-scores[i], i))
        return ranked[:k]
