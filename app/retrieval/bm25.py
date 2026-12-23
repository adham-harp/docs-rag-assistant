"""A small, dependency-free BM25 scorer over a list of chunks.

Scoring (Okapi BM25 with the non-negative Lucene idf)::

    idf(t)      = ln(1 + (N - n_t + 0.5) / (n_t + 0.5))
    score(q, d) = sum over distinct query terms t of
                  idf(t) * f(t, d) * (k1 + 1) / (f(t, d) + k1 * (1 - b + b * |d| / avgdl))

``N`` is the number of chunks, ``n_t`` the number of chunks holding ``t``, ``f`` the term count in
the chunk and ``|d|`` its token count (stopwords removed). Tokens are lowercase letter/digit runs
that split on underscores (``response_model`` -> ``response``, ``model``), unlike the answer
backend, which keeps them whole.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from app.stopwords import STOPWORDS

K1 = 1.5
B = 0.75
_TOKEN_RE = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    """Lowercase letter/digit tokens without the project's stopwords, in order."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, texts: list[str], k1: float = K1, b: float = B) -> None:
        self.k1 = k1
        self.b = b
        vocab: dict[str, str] = {}  # one shared string object per distinct token
        self._tf = [Counter(vocab.setdefault(t, t) for t in tokenize(text)) for text in texts]
        self._len = [sum(tf.values()) for tf in self._tf]
        self.n = len(texts)
        self.avgdl = sum(self._len) / self.n if self.n else 0.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        self._idf = {t: math.log(1 + (self.n - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def scores(self, query: str) -> list[float]:
        """One score per text, in input order; 0.0 where no query term occurs."""
        terms = sorted(set(tokenize(query)) & self._idf.keys())
        if not terms or self.avgdl == 0:  # no query term, or a corpus that tokenizes to nothing
            return [0.0] * self.n
        out = [0.0] * self.n
        for i, tf in enumerate(self._tf):
            norm = self.k1 * (1 - self.b + self.b * self._len[i] / self.avgdl)
            total = 0.0
            for t in terms:
                f = tf.get(t, 0)
                if f:
                    total += self._idf[t] * f * (self.k1 + 1) / (f + norm)
            out[i] = round(total, 9)
        return out
