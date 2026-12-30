"""Interactive-only index. Never mix generated passages into CMRC or evaluation."""
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import numpy as np
from p2.bm25 import BM25Index
from p2.fusion import VectorIndex, rrf_fuse
from p2.pipeline import embed_query
from p3.chunking import chunk_document
from p6.prompts import NO_CONTEXT_ANSWER
from p6.qa_engine import _format_citation

DB = Path(__file__).resolve().parents[3] / "RAGAssets/runtime/generated-passages.sqlite3"


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def store(encoder, question, background):
    title, body = background["title"], background["text"]
    source_id = "ds_" + digest(title + "\n" + body)[:16]
    chunks = chunk_document(dict(source_id=source_id, title=title, body=body), 400, 80)
    vectors = encoder.embed([c["text"] for c in chunks]).astype(np.float32)
    DB.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS passages (
            id TEXT PRIMARY KEY, question_hash TEXT, chunk TEXT, vector BLOB,
            provider TEXT, created INTEGER)""")
        db.executemany("INSERT OR IGNORE INTO passages VALUES (?,?,?,?,?,?)", [
            (c["chunk_id"], digest(question.strip()), json.dumps(c, ensure_ascii=False),
             vector.tobytes(), "deepseek-flash", int(time.time()))
            for c, vector in zip(chunks, vectors)])
    return source_id


def search(encoder, question):
    if not DB.is_file():
        return []
    with closing(sqlite3.connect(DB)) as db:
        rows = db.execute("SELECT question_hash,chunk,vector FROM passages ORDER BY id").fetchall()
    if not rows:
        return []
    chunks = [json.loads(row[1]) for row in rows]
    exact = {c["chunk_id"] for c, row in zip(chunks, rows)
             if row[0] == digest(question.strip())}
    matrix = np.stack([np.frombuffer(row[2], dtype=np.float32) for row in rows])
    lexical = [h["chunk"] for h in BM25Index(chunks).search(question, 12)]
    dense = VectorIndex(chunks, matrix).search(embed_query(encoder, question), 12)
    fused = rrf_fuse([lexical, [h["chunk"] for h in dense]], top_k=12)
    # With one document even an unrelated vector ranks first. Require an exact
    # previous query or an explicit topic match in addition to retrieval.
    return [hit for hit in fused if hit["chunk"]["chunk_id"] in exact or
            (len(hit["chunk"]["title"]) >= 2 and
             hit["chunk"]["title"].casefold() in question.casefold()
             and hit["chunk"] in lexical)]


def answer_from_index(engine, question, result, background=None, streaming=False):
    encoder = engine.pipeline.embedder
    added = store(encoder, question, background) if background else None
    hits = search(encoder, question)
    if not hits:
        return None
    hit = hits[0]
    chunk = hit["chunk"]
    prompt = engine._build_prompt(question, result["strategy"], [hit])
    if streaming:
        answer = ""
        committed = False
        refusal = NO_CONTEXT_ANSWER.rstrip("。")
        for token in engine._stream_llm(prompt):
            answer += token
            if committed:
                yield token
            elif not (refusal.startswith(answer.strip()) or answer.strip().startswith(refusal)):
                committed = True
                yield answer
        answer = answer.strip()
    else:
        answer = engine._call_llm(prompt).strip()
    if not answer or answer.startswith(NO_CONTEXT_ANSWER.rstrip("。")):
        return None
    citation = _format_citation(1, chunk, hit["rrf_score"], question, answer)
    citation["origin"] = "deepseek-flash"
    return dict(result, answer=answer, citations=[citation], strategy_label="混合检索 Top-1",
                generated_source=True, added_source=added == chunk["source_id"])
