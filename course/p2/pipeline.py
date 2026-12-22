"""在固定的 CMRC 知识库上执行检索增强问答。

可分别切换以下环节，比较各环节对结果的影响。
  retrieval：向量检索、BM25 或混合检索（用 RRF 融合）。
  rewrite_modes：默认不改写，也可组合问题分解、补充信息、多样化和上位提问。
  rerank：是否启用本地交叉编码器重排。
有检索的各组使用相同的提示词模板，交给本地 Qwen2.5-3B 生成答案。
"""

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import time
import urllib.request

import numpy as np

from .bm25 import BM25Index
from p3.chunking import chunk_document, parse_knowledge_document
from p3.embedder import E5Embedder
from .fusion import VectorIndex, rrf_fuse
from .reranker import Reranker
from .rewrite import expand_queries
from .selector import select_adaptive_candidates

from p6.prompts import GENERATION_PROMPT, NO_RAG_PROMPT

LLM_URL = "http://127.0.0.1:8080/v1/chat/completions"
MODEL = "qwen2.5-3b"


def embed_query(encoder, question):
    """[P2] 使用与文档相同的 E5 编码器，把问题转换为一条检索向量。"""
    # [P2] query 前缀标明这是提问。批量接口返回 (1, 384)，第 0 行与每段的 384 维向量做点积。
    return encoder.embed([question], prefix="query: ")[0]


@dataclass
class PipelineConfig:
    retrieval: str = "hybrid"  # bm25 只匹配词语，vector 只比较语义，hybrid 同时使用两路排名。
    rewrite_modes: list = field(default_factory=list)  # 空列表只检索原问题。每份配置单独创建列表。
    rerank: bool = False  # 开启后由交叉编码器对融合候选重新打分，需要加载重排模型。
    top_k: int = 4  # 交给后续选段策略的片段数上限。
    candidates: int = 12  # 每路召回上限，也是 RRF 融合后保留的候选数上限。
    chunk_size: int = 400  # 按字符控制片段的目标长度。
    overlap: int = 80  # 从上一段末尾带入下一段的完整句子合计最多 80 个字符。
    max_tokens: int = 64  # 生成答案的词元上限，与文档切块的字符数分开计算。
    temperature: float = 0.1  # 采样时温度越低，输出越偏向高概率词元。
    context_score_ratio: float = None  # None 关闭比例筛选。0.72 是 P1 原始基线，0.98 和 1.0 是验证集选出的两档。

    # 用第一段与第四段的余弦分差决定保留一段还是四段。设为 0 时关闭此策略。
    adaptive_gap_delta: float = 0.0

    # 用配置生成可复现的短标识，供续跑时检查参数是否改变。未启用的可选字段按旧版规则省略。
    def signature(self):
        fields = {key: value for key, value in vars(self).items()
                  if not (key == "context_score_ratio" and value is None)
                  and not (key == "adaptive_gap_delta" and value == 0.0)}
        return hashlib.sha256(
            json.dumps(fields, sort_keys=True).encode()
        ).hexdigest()[:16]


# 把填好的提示词 prompt 发给本地生成服务，返回第一条回复的正文。
# max_tokens 限制输出词元数，temperature 控制采样随机性，timeout 是请求超时秒数。
def _generate(prompt, max_tokens, temperature, timeout=180):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    request = urllib.request.Request(
        LLM_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    return result["choices"][0]["message"]["content"]


class RagPipeline:
    # 初始化问答流程。knowledge_dir 存放知识库 TXT，embedder_dir 存放 E5，reranker_dir 可选，用于加载重排模型。
    # config 提供切块和检索参数。index_dir 指定按内容校验的向量缓存目录，优先于单文件缓存 embedding_cache。
    # 初始化后可重复处理不同问题，文档向量无需逐题重算。
    def __init__(self, knowledge_dir, embedder_dir, reranker_dir=None, config=None,
                 embedding_cache=None, index_dir=None):
        self.config = config or PipelineConfig()
        # [P3] 从知识库目录按文件名排序读入文本。每篇文章可拆成多段，因此文档数量与向量矩阵行数不同。
        # 保留来源用于展示引用，真正送进 E5 的是各段 text。
        documents = [
            parse_knowledge_document(path.read_text(encoding="utf-8"))
            for path in sorted(Path(knowledge_dir).glob("*.txt"))
        ]
        self.chunks = []
        for document in documents:
            self.chunks.extend(
                chunk_document(document, self.config.chunk_size, self.config.overlap)
            )
        # [P2] 建索引在初始化时完成。关键词索引保存词频，语义索引保存向量，两者共用有序片段。
        # 例如向量行号 7（从 0 开始）命中，用 chunks[7] 找回原文，再用 chunk_id 和关键词结果对齐。
        self.bm25 = BM25Index(self.chunks)  # 两路共用片段列表，矩阵第 i 行对应第 i 个片段。
        self.embedder = E5Embedder(embedder_dir)
        # [P3] index_dir 路径按内容计算缓存键。下方直接读 embedding_cache 的分支依赖调用者提供匹配文件，
        # 若更换知识库或切块参数，不能只看旧文件是否存在就断定可复用。
        if index_dir:
            matrix = self.embedder.index([chunk["text"] for chunk in self.chunks], index_dir)
        elif embedding_cache and embedding_cache.is_file():
            matrix = np.load(embedding_cache, allow_pickle=False)
        else:
            matrix = self.embedder.embed([chunk["text"] for chunk in self.chunks])
            if embedding_cache:
                temporary = embedding_cache.with_suffix(".tmp")
                with temporary.open("wb") as output:
                    np.save(output, matrix, allow_pickle=False)
                temporary.replace(embedding_cache)
        self.vector = VectorIndex(self.chunks, matrix)
        self.reranker = Reranker(reranker_dir) if reranker_dir else None

    # 检索阶段只选证据。question 是原始问题，source_ids 可限制来源，config 可临时覆盖本次检索设置。
    # 默认不改写问题。混合检索时每路最多取 12 段，经 RRF 合并后取前 4 段，再按配置决定是否缩减。
    # 返回实际查询 queries、选中的片段 selected 和对应的向量分数 vector_scores。
    def retrieve(self, question, source_ids=None, config=None):
        config = config or self.config
        # 两种选段策略的输入不同。比例法只看 RRF 排名融合分，分差法要读取同一排名下首末段的 E5 余弦值。
        # 若先过滤后再求差，第四段可能已经被删掉，因此不允许同时启用。
        if config.context_score_ratio is not None and config.adaptive_gap_delta > 0:
            raise ValueError("Choose either RRF context filtering or adaptive vector gap selection")
        queries = (
            expand_queries(question, config.rewrite_modes)
            if config.rewrite_modes else [question]
        )
        rankings = []  # 混合检索会执行下面两个独立的条件分支，每一路贡献一份排名。
        for query in queries:
            # [P2] 两个 if 相互独立。混合模式让同一个问题先按关键词查找，再按语义查找。改成 elif 就会漏掉第二路。
            if config.retrieval in ("bm25", "hybrid"):
                rankings.append([
                    hit["chunk"] for hit in
                    self.bm25.search(query, config.candidates, source_ids)
                ])
            if config.retrieval in ("vector", "hybrid"):
                vector = embed_query(self.embedder, query)
                # 复用已建好的文档索引。问题向量形状为 (384,)，每个命中记录保留原片段和相似度，后续按编号融合。
                vector_hits = self.vector.search(vector, config.candidates, source_ids)
                rankings.append([
                    {"chunk_id": hit["chunk"]["chunk_id"],
                     "vector_score": hit.get("score", 0.0),
                     "chunk": hit["chunk"],
                     }
                    for hit in vector_hits
                ])
        # [P2] candidates 控制候选池，top_k 控制后续选段。例如两路各取 12 段，按片段 ID 合并后最多保留 12 段，
        # 再从中选 4 段。两路可能重合，所以不能把两路数量相加当成不同片段数。
        fused = rrf_fuse(rankings, top_k=config.candidates)
        if config.rerank:
            if self.reranker is None:
                raise RuntimeError("Rerank enabled but no reranker model loaded")
            selected = self.reranker.rerank(question, fused, config.top_k)
        else:
            selected = fused[:config.top_k]
        if config.context_score_ratio is not None and selected:
            # cutoff 是首段得分乘以比例。>= 会保留并列第一，100% 在 3,219 题中仍有 233 题取两段。
            cutoff = selected[0]["rrf_score"] * config.context_score_ratio
            selected = [item for item in selected if item["rrf_score"] >= cutoff]
        # 仅由 BM25 召回的片段可能没有向量分数。按编号找回矩阵行，补算真实余弦值，避免把缺失值当成零。
        if config.adaptive_gap_delta > 0:
            if config.retrieval != "hybrid" or config.rewrite_modes or config.rerank or config.top_k != 4:
                raise ValueError("Calibrated E5 gap requires plain hybrid Top4")
            for item in selected:
                # 只在 BM25 榜上的段也可能进入融合前四。按 ID 找回矩阵行，补算真实余弦分，避免用缺省 0 拉大分差。
                idx = self.vector.positions[item["chunk"]["chunk_id"]]
                item["vector_score"] = float(self.vector.matrix[idx] @ vector)
        vector_scores = [entry.get("vector_score", 0.0) for entry in selected]
        if config.adaptive_gap_delta > 0:
            # 只接收片段列表和对应分数。*_ 接住其余诊断信息，例如分差和选择原因。
            selected, vector_scores, *_ = select_adaptive_candidates(
                selected, vector_scores, config.top_k, config.adaptive_gap_delta
            )
        return {"queries": queries, "selected": selected, "vector_scores": vector_scores}

    # 对 question 先检索后生成。source_ids 为可选的来源范围，传 None 时从全库检索。
    # 返回答案、原始回答、模型看到的上下文、来源及片段编号、查询、相似度和总耗时。
    def answer(self, question, source_ids=None):
        started = time.perf_counter()
        retrieval = self.retrieve(question, source_ids)
        context = "\n\n".join(
            "[{}] {}".format(item["chunk"]["source_id"], item["chunk"]["text"])
            for item in retrieval["selected"]
        )
        context = context or "（无检索结果）"
        prompt = GENERATION_PROMPT.format(context=context, question=question)
        answer = _generate(prompt, self.config.max_tokens, self.config.temperature)
        return {
            "answer": answer.strip(),
            "raw_answer": answer,
            "context": context,
            "retrieved_source_ids": list(dict.fromkeys(
                item["chunk"]["source_id"] for item in retrieval["selected"]
            )),
            "retrieved_chunk_ids": [item["chunk"]["chunk_id"] for item in retrieval["selected"]],
            "queries": retrieval["queries"],
            "vector_scores": retrieval.get("vector_scores", []),
            "latency_seconds": round(time.perf_counter() - started, 3),
        }

    # 无检索对照组只把 question 填入提示词，不读取知识片段。保留同样的输出结构以便统一评分。
    def answer_without_rag(self, question):
        started = time.perf_counter()
        prompt = NO_RAG_PROMPT.format(question=question)
        answer = _generate(prompt, self.config.max_tokens, self.config.temperature)
        return {
            "answer": answer.strip(),
            "raw_answer": answer,
            "context": "",
            "retrieved_source_ids": [],
            "retrieved_chunk_ids": [],
            "latency_seconds": round(time.perf_counter() - started, 3),
        }
