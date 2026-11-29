"""Okapi BM25 over jieba-tokenized Chinese text.

score(q,d) = sum_t idf(t) * tf(t,d)*(k1+1) / (tf(t,d) + k1*(1-b+b*len(d)/avgdl))
idf(t) = ln(1 + (N - df(t) + 0.5)/(df(t) + 0.5))
"""

import math
import re
from collections import Counter

import jieba

_TOKEN_OK = re.compile(r"[\w\u4e00-\u9fff]", re.UNICODE)


def tokenize(text):
    return [
        token.lower()
        for token in jieba.lcut(text)
        if _TOKEN_OK.search(token)
    ]


class BM25Index:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.term_freqs = [Counter(tokenize(chunk["text"])) for chunk in chunks]
        self.lengths = [sum(freq.values()) for freq in self.term_freqs]
        self.avgdl = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        self.df = Counter()
        for freq in self.term_freqs:
            self.df.update(freq.keys())
        self.n = len(chunks)

    def search(self, query, top_k=10, source_ids=None):
        terms = tokenize(query)
        scores = []
        for index, freq in enumerate(self.term_freqs):
            if source_ids is not None and self.chunks[index]["source_id"] not in source_ids:
                continue
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * self.lengths[index] / (self.avgdl or 1.0))
            for term in terms:
                tf = freq.get(term, 0)
                if not tf:
                    continue
                idf = math.log(1 + (self.n - self.df[term] + 0.5) / (self.df[term] + 0.5))
                score += idf * tf * (self.k1 + 1) / (tf + norm)
            if score > 0:
                scores.append((score, index))
        scores.sort(key=lambda item: (-item[0], item[1]))
        return [
            {"chunk": self.chunks[index], "score": score, "rank": rank}
            for rank, (score, index) in enumerate(scores[:top_k], 1)
        ]
