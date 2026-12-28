"""A word-level next-word model: trigram, backing off to bigram, then unigram.

Stupid backoff, not Kneser-Ney: the weights are fixed (0.4 per level) instead of
estimated. The difference between the two lands in the third decimal of
next-word accuracy, and this project is about what a suggestion costs the person
typing, so the simpler model is the one that ships. The README says so.

Everything seen only once is dropped before the model is built (min_count=2).
On 103,375 tweets that takes the trigram table from 1.18M distinct trigrams to
the ones that could plausibly be predicted again, and keeps the whole model
inside 2 GB of RAM on one core.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass, field

import normalize

BACKOFF = 0.4
TOP_UNIGRAM = 200
ROW_LIMIT = 200


@dataclass
class WordModel:
    tri: dict = field(default_factory=dict)
    tri_total: dict = field(default_factory=dict)
    bi: dict = field(default_factory=dict)
    bi_total: dict = field(default_factory=dict)
    uni: collections.Counter = field(default_factory=collections.Counter)
    top_uni: list = field(default_factory=list)
    tokens: int = 0
    vocabulary: int = 0
    _cache: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, sentences: list[str], min_count: int = 2) -> "WordModel":
        """Two passes: count words, keep the ones seen twice, then count context.

        The second pass drops the words that survived the first, so a context
        never contains a word the model cannot suggest. Without this the
        classical prose table alone needs more RAM than the box has.
        """
        uni = collections.Counter()
        for sentence in sentences:
            uni.update(normalize.words(sentence))
        keep = {w for w, n in uni.items() if n >= min_count}

        bi_c = collections.Counter()
        tri_c = collections.Counter()
        kept_tokens = 0
        for sentence in sentences:
            ws = [w for w in normalize.words(sentence) if w in keep]
            kept_tokens += len(ws)
            for i, w in enumerate(ws):
                if i >= 1:
                    bi_c[(ws[i - 1], w)] += 1
                if i >= 2:
                    tri_c[(ws[i - 2], ws[i - 1], w)] += 1

        m = cls()
        m.uni = collections.Counter({w: n for w, n in uni.items() if w in keep})
        m.tokens = kept_tokens
        m.vocabulary = len(keep)
        tri, tri_total = {}, {}
        for (a, b, w), n in tri_c.items():
            if n < 2:
                continue
            key = (a, b)
            row = tri.get(key)
            if row is None:
                row = tri[key] = {}
            row[w] = n
            tri_total[key] = tri_total.get(key, 0) + n
        bi, bi_total = {}, {}
        for (a, w), n in bi_c.items():
            if n < 2:
                continue
            row = bi.get(a)
            if row is None:
                row = bi[a] = {}
            row[w] = n
            bi_total[a] = bi_total.get(a, 0) + n
        tri_c.clear()
        bi_c.clear()
        # Keep each context's most likely continuations only. A row that lists
        # every word ever seen after it costs memory and changes nothing: the
        # suggestion box shows three.
        for row in tri.values():
            if len(row) > ROW_LIMIT:
                top = sorted(row.items(), key=lambda kv: -kv[1])[:ROW_LIMIT]
                row.clear()
                row.update(top)
        for row in bi.values():
            if len(row) > ROW_LIMIT:
                top = sorted(row.items(), key=lambda kv: -kv[1])[:ROW_LIMIT]
                row.clear()
                row.update(top)
        m.tri, m.tri_total, m.bi, m.bi_total = tri, tri_total, bi, bi_total
        m.top_uni = [(w, 0.16 * n / m.tokens) for w, n in m.uni.most_common(TOP_UNIGRAM)]
        return m

    def candidates(self, context: tuple[str, ...], k: int = 20) -> list[tuple[str, float]]:
        """Words ranked for this context, best first."""
        cached = self._cache.get(context)
        if cached is None:
            scores: dict[str, float] = {}
            if len(context) >= 2:
                key = (context[-2], context[-1])
                total = self.tri_total.get(key)
                if total:
                    for w, n in self.tri[key].items():
                        scores[w] = n / total
            if context:
                last = context[-1]
                total = self.bi_total.get(last)
                if total:
                    for w, n in self.bi[last].items():
                        score = BACKOFF * n / total
                        if score > scores.get(w, 0.0):
                            scores[w] = score
            for w, score in self.top_uni:
                if score > scores.get(w, 0.0):
                    scores[w] = score
            cached = sorted(scores.items(), key=lambda item: -item[1])
            if len(self._cache) > 20_000:
                self._cache.clear()
            self._cache[context] = cached
        return cached[:k]
