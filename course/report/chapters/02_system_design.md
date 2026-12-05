# 2 系统设计

**负责人：P3 主笔，P6 补充前端与部署部分　页数预算：2 页　状态：待写**

必须包含：

1. 总体架构图：知识库 → 切块 → 双路检索（BM25 + e5 向量）→ RRF 融合 →
   可选重排 → 提示词拼装 → Qwen2.5-3B 生成 → 引用回填。
2. 组件与版本表：AnythingLLM v1.20.0、llama.cpp b11425 Vulkan、
   multilingual-e5-small（384 维）、bge-reranker-base（ONNX 量化）、
   jieba + Okapi BM25（k1=1.5，b=0.75）、RRF（k=60）。
3. 切块策略：句界累积 + 重叠回带，默认 400/80，对比 200/40 与 800/160。
4. 查询重写四种模式：decompose / enrich / diversify / step_back。
5. 生成与拒答：固定提示词模板，`NO_CONTEXT_ANSWER` 拒答串。
6. 前端与部署形态（P6 补）：问答页、引用展开、实验看板、公开访问方式。

证据来源：`course/rag/*.py`、`course/run_experiments.py`、`course/app.env.example`。
