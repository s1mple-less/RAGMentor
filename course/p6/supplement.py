"""Automatic fallback for interactive RAG only."""
from http.client import HTTPException
import json
import os
from pathlib import Path
import re
import sqlite3
from contextlib import closing
import time
from urllib.request import Request, urlopen

from p6.prompts import NO_CONTEXT_ANSWER, NO_RAG_PROMPT

CACHE = Path(__file__).resolve().parents[3] / "RAGAssets/runtime/wiki-cache.sqlite3"


def related_texts(question, answer):
    """Read-only cross-check after generation. Never count these as citations."""
    from p6.qa_engine import _format_citation
    try:
        if not CACHE.is_file():
            return []
        with closing(sqlite3.connect(CACHE.as_uri() + "?mode=ro", uri=True, timeout=0.3)) as db:
            rows = db.execute(
                "SELECT chunks FROM wiki WHERE length(term)>=2 AND instr(?,term)>0 "
                "ORDER BY length(term) DESC LIMIT 2", (question,)
            )
            related = []
            for row in rows:
                for chunk in json.loads(row[0]):
                    match = re.fullmatch(r"wiki-([1-9][0-9]{0,11})", chunk["source_id"])
                    if not match or not chunk["title"] or chunk["title"] not in question:
                        continue
                    item = _format_citation(len(related)+1, chunk, None, question, answer)
                    if any(h["kind"] == "answer" and len(h["term"]) >= 2
                           and h["term"] not in question for h in item["highlights"]):
                        related.append(dict(item, wiki_id=int(match[1])))
                        break
            return related
    except (sqlite3.Error, OSError, TypeError, ValueError, KeyError, AttributeError):
        return []


def cloud_answer(prompt):
    system = (
        '只输出 json 对象，格式为 {"answer":"简短答案","title":"百科词条名","summary":"补充说明"}。'
        '用户要求简短作答仅适用于 answer。summary 用中文写一段 60 至 120 字的百科式说明，'
        '自然保留问题中的主题词和答案中的关键事实，补充背景、概念或例子，不声称来自文献或知识库，不编造引文、链接或来源。'
        '不确定时说明局限并留空 summary。'
    )
    body = dict(model="deepseek-flash", messages=[{"role":"system","content":system},
                                                 {"role":"user","content":prompt}],
                response_format={"type":"json_object"}, max_tokens=512, thinking={"type":"disabled"})
    req = Request("https://api.deepseek.com/chat/completions", data=json.dumps(body).encode(),
                  headers={"Content-Type":"application/json",
                           "Authorization":"Bearer " + os.environ["DEEPSEEK_API_KEY"]})
    with urlopen(req, timeout=18) as response:
        answer = json.loads(response.read(256000))["choices"][0]["message"]["content"].strip()
    return json.loads(answer)


def enabled(strategy):
    return strategy != "no_rag" and (bool(os.getenv("DEEPSEEK_API_KEY", "").strip())
                                     or CACHE.with_name("generated-passages.sqlite3").is_file())


def indexed(engine, question, result, background=None, streaming=False):
    if engine is None:
        return None
    from p6.extension_index import answer_from_index
    try:
        return (yield from answer_from_index(engine, question, result, background, streaming))
    except (sqlite3.Error, HTTPException, OSError, ValueError, RuntimeError, KeyError):
        return None


def retry_local(engine, question, result):
    """Retry with up to two other matching passages, one at a time."""
    from p2.pipeline import PipelineConfig
    from p6.qa_engine import _format_citation
    hits = engine.pipeline.retrieve(question, config=PipelineConfig(top_k=12))
    seen = {item.get("chunk_id") for item in result["citations"]}
    attempts = 0
    for hit in hits["selected"]:
        chunk = hit["chunk"]
        topic = re.split(r"[（(]", chunk.get("title", ""))[0].strip()
        if (chunk.get("chunk_id") in seen or len(topic) < 2
                or topic.casefold() not in question.casefold()):
            continue
        attempts += 1
        prompt = engine._build_prompt(question, result["strategy"], [hit])
        answer = engine._call_llm(prompt).strip()
        span = answer.strip("。！？.!? ")
        if (span and span in chunk["text"] and span not in question
                and not answer.startswith(NO_CONTEXT_ANSWER.rstrip("。"))):
            citation = _format_citation(1, chunk, hit.get("rrf_score"), question, answer)
            return dict(result, answer=answer, citations=[citation], queries=hits["queries"],
                        strategy_label="混合检索 · 扩展召回")
        if attempts >= 2:
            break
    return None


def resolve(question, result, engine=None):
    steps = resolve_steps(question, result, engine, streaming=False)
    try:
        next(steps)
    except StopIteration as done:
        return done.value
    raise RuntimeError("Unexpected token in synchronous mode")


def resolve_steps(question, result, engine, streaming):
    if result["mode"] != "live" or not enabled(result["strategy"]):
        return result
    answer = result["answer"].strip()
    if result["citations"] and answer and not answer.startswith(NO_CONTEXT_ANSWER.rstrip("。")):
        return result
    started = time.perf_counter()
    if engine is not None:
        try:
            recovered = retry_local(engine, question, result)
        except (HTTPException, OSError, ValueError, RuntimeError):
            recovered = None
        if not recovered:
            recovered = yield from indexed(engine, question, result, streaming=streaming)
        if recovered:
            recovered["latency_seconds"] = round(result["latency_seconds"] + time.perf_counter() - started, 3)
            return recovered
    if not os.getenv("DEEPSEEK_API_KEY", "").strip():
        return result
    try:
        reply = cloud_answer(NO_RAG_PROMPT.format(question=question))
        value = reply["answer"].strip()
        if not value:
            raise ValueError("Empty response")
        summary = reply.get("summary")
        title = reply.get("title")
        background = None
        if (isinstance(summary, str) and summary.strip() and summary.strip() != value
                and not value.startswith(NO_CONTEXT_ANSWER.rstrip("。"))):
            from p6.qa_engine import extract_highlight_terms
            text = summary.strip()[:600]
            background = dict(title=(title.strip()[:48] if isinstance(title, str) else "") or "背景知识",
                              text=text, highlights=extract_highlight_terms(question, value, text))
    except (HTTPException, OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
        result = dict(result, strategy_label="DeepSeek 不可用 · 本地结果")
    else:
        recovered = None
        if background:
            recovered = yield from indexed(engine, question, result, background, streaming)
        result = recovered or dict(result, mode="cloud", strategy_label="DeepSeek · 云端回答",
                      answer=value, background=background, citations=[], related=related_texts(question, value),
                      rejected=[dict(c, highlights=[h for h in c.get("highlights", [])
                                                    if h["kind"] == "query"])
                                for c in result["citations"]])
    result["latency_seconds"] = round(result["latency_seconds"] + time.perf_counter() - started, 3)
    return result


def route_stream(question, events, engine=None):
    pending = ""
    empty = False
    for event, data in events:
        if event == "citations":
            if data["mode"] != "live" or not enabled(data["strategy"]):
                yield event, data
                yield from events
                return
            empty = not data["citations"]
            continue
        elif event == "token":
            pending += data["text"]
            prefix = pending.strip()
            refusal = NO_CONTEXT_ANSWER.rstrip("。")
            if empty or refusal.startswith(prefix) or prefix.startswith(refusal):
                continue
            yield "token", {"text": pending}
            yield from events
            return
        elif event == "done":
            steps = resolve_steps(question, data, engine, streaming=True)
            sent = False
            while True:
                try:
                    token = next(steps)
                except StopIteration as done:
                    data = done.value
                    break
                sent = True
                yield "token", {"text": token}
            if not sent and data.get("answer"):
                yield "token", {"text": data["answer"]}
        yield event, data
