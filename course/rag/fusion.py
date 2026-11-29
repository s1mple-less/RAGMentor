"""Retrieval fusion: RRF (course RerankUtil.rrfFusion port) and vector search."""

import numpy as np


def rrf_fuse(rankings, top_k=4, k=60):
    """rankings: list of ranked lists of chunk dicts (each with chunk_id).
    RRF score = sum over lists of 1/(k + rank), rank starts at 1.
    """
    scores = {}
    contents = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, 1):
            chunk_id = chunk["chunk_id"]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            contents.setdefault(chunk_id, chunk)
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [
        {"chunk": contents[chunk_id], "rrf_score": score}
        for chunk_id, score in ordered[:top_k]
    ]


class VectorIndex:
    """Cosine similarity over L2-normalized e5 embeddings."""

    def __init__(self, chunks, matrix):
        if len(chunks) != matrix.shape[0]:
            raise ValueError("Chunk/matrix size mismatch")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.chunks = chunks
        self.matrix = matrix / norms

    def search(self, query_vector, top_k=10, source_ids=None):
        query = np.asarray(query_vector, dtype=np.float32)
        norm = np.linalg.norm(query)
        if norm:
            query = query / norm
        scores = self.matrix @ query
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
