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
        # [P2] 假设全库只有甲乙两段含“杭州”，分别出现三次和一次。各段词频是 3 和 1，全库 df 是 2。
        # 建库时保存这些统计量，提问时只需分词问题，再遍历已有词表。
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
            # [P2] b 控制长度惩罚。平均长度时 norm=k1，长段的 norm 更大，相同词频得分更低。
            # 以平均段长和 k1=1.5 为例，出现 1 次贡献 1 倍 IDF，出现 3 次约 1.67 倍，收益逐渐变小。
            norm = self.k1 * (1 - self.b + self.b * self.lengths[index] / (self.avgdl or 1.0))
            for term in terms:
                tf = freq.get(term, 0)
                if not tf:
                    continue
                # df 越小，词越少见，IDF 越大。没有共同词的片段得零分，不会入榜。
                idf = math.log(1 + (self.n - self.df[term] + 0.5) / (self.df[term] + 0.5))
                score += idf * tf * (self.k1 + 1) / (tf + norm)
            if score > 0:
                scores.append((score, index))
        scores.sort(key=lambda item: (-item[0], item[1]))
        return [
            {"chunk": self.chunks[index], "score": score, "rank": rank}
            for rank, (score, index) in enumerate(scores[:top_k], 1)
        ]
