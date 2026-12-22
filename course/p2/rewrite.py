"""Query rewriting against the local llama-server, adapted from the course
QueryRewriteService (decompose / enrich / diversify / step-back), Chinese prompts.
"""

import json
import urllib.request

BASE_URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "qwen2.5-3b"

PROMPTS = {
    "decompose": (
        "你是查询逻辑分析专家。把用户原始问题分解为相互独立、可单独检索的子查询列表。"
        "只输出JSON数组，不要解释。至少保留1个。\n用户原始问题：{question}"
    ),
    "enrich": (
        "你是问题重写优化器。根据对话历史和用户原始问题，重写为一个独立完整、"
        "包含必要背景信息的新查询，用于检索。只输出新问题。\n"
        "对话历史：{history}\n原始问题：{question}"
    ),
    "diversify": (
        "你是语义扩展专家。为原始问题生成3个语义相同但措辞完全不同、利于检索的查询变体。"
        "只输出JSON数组，不要解释。\n原始问题：{question}"
    ),
    "step_back": (
        "你擅长抽象思维。把用户的具体问题后退一步，转化为更通用、聚焦概念或一般性知识的问题。"
        "只输出改写后的问题，不要回答。\n原始问题：{question}"
    ),
}


def _call(prompt, max_tokens=128, temperature=0.1, timeout=120):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    request = urllib.request.Request(
        BASE_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    return result["choices"][0]["message"]["content"].strip()


def _parse_array(text, fallback):
    start, end = text.find("["), text.rfind("]")
    if start != -1 and end > start:
        try:
            values = json.loads(text[start:end + 1])
            if isinstance(values, list):
                cleaned = [str(v).strip() for v in values if str(v).strip()]
                if cleaned:
                    return cleaned
        except json.JSONDecodeError:
            pass
    return [fallback]


def rewrite(question, mode, history=""):
    if mode not in PROMPTS:
        raise ValueError("Unknown rewrite mode: " + mode)
    prompt = PROMPTS[mode].format(question=question, history=history or "无")
    output = _call(prompt)
    if mode in ("decompose", "diversify"):
        return _parse_array(output, question)
    return [output or question]


def expand_queries(question, modes):
    queries = [question]
    for mode in modes:
        for variant in rewrite(question, mode):
            if variant not in queries:
                queries.append(variant)
    return queries
