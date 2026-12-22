"""[P2] 通过矩阵点积检索语义相近的片段，再按各路排名计算倒数排名融合分数（RRF）。融合逻辑参考课程 RerankUtil.rrfFusion。"""

import numpy as np


# 将 rankings 中的多份排名按 chunk_id 合并。每份列表都应按相关性从高到低排列。
# k 是平滑常数，top_k 是融合后最多返回的片段数。两者用途不同。
def rrf_fuse(rankings, top_k=4, k=60):
    """接受普通片段或带向量分数的检索记录。每路从第 1 名起，按片段编号累加 1 / (k + 名次)。"""
    scores = {}
    contents = {}
    vector_scores = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, 1):
            chunk_id = chunk["chunk_id"]
            # [P2] 两路返回 [甲,乙] 和 [丙,乙]。乙两次排第二得 2/62，超过只在一路排第一的甲或丙（1/61）。
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            # 同一片段可能已被关键词检索命中，后到的向量结果还要补上余弦分数。
            if "vector_score" in chunk:
                score = chunk["vector_score"]
                vector_scores[chunk_id] = max(score, vector_scores.get(chunk_id, score))
                chunk = chunk.get("chunk", chunk)
            contents.setdefault(chunk_id, chunk)
    # item 是（片段编号，融合分数）。负号让高分在前，同分时按编号排序，重复运行顺序一致。
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [
        {"chunk": contents[chunk_id], "rrf_score": score,
         "vector_score": vector_scores.get(chunk_id, 0.0)}
        for chunk_id, score in ordered[:top_k]
    ]


class VectorIndex:
    """保存文档向量与片段行号的对应关系，按余弦相似度搜索。"""

    # 将片段列表 chunks 与文档矩阵 matrix 逐行对应。行数检查只能发现数量错误，调用方还须保证顺序。
    # positions 允许通过片段编号直接查向量，后续可为仅被 BM25 召回的片段补算相似度。
    def __init__(self, chunks, matrix):
        if len(chunks) != matrix.shape[0]:
            raise ValueError("Chunk/matrix size mismatch")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.chunks = chunks
        self.positions = {chunk["chunk_id"]: i for i, chunk in enumerate(chunks)}
        self.matrix = matrix / norms

    # 用一维问题向量 query_vector 与全部片段计算余弦相似度，按分数从高到低取最多 top_k 条。
    # source_ids 为 None 时允许全部来源，否则只收集指定文档的片段。返回原片段和相似度。
    def search(self, query_vector, top_k=10, source_ids=None):
        query = np.asarray(query_vector, dtype=np.float32)
        norm = np.linalg.norm(query)
        if norm:
            query = query / norm
        # 每行对应一个片段。全量库中 (5824, 384) 与 (384,) 相乘得到 5824 个相似度。
        # [P2] (N,384) @ (384,) 得到 N 个分数。余弦相似度是点积除以两边模长。
        # E5 的非零向量已归一化，直接点积即可。这里逐行精确比较，行号用于取回原文。
        scores = self.matrix @ query
        # argsort 返回行号。对分数取负再升序排，便能从最高相似度开始取回原片段。
        order = np.argsort(-scores)
        results = []
        for index in order:
            chunk = self.chunks[int(index)]
            if source_ids is not None and chunk["source_id"] not in source_ids:
                continue
            results.append({"chunk": chunk, "score": float(scores[index])})
            if len(results) >= top_k:
                break
        return results
