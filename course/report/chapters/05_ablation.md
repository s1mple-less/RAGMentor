# 5 检索与生成消融

**负责人：P3　页数预算：1.5 页　状态：待写**

必须包含：

1. 50 题 11 配置消融总表（EM / 字符 F1 / Hit@4 / 平均延迟）。
   已有结果在 `RAGAssets/experiments/smoke50-ablation-v1/summary.json`。
2. 单变量原则说明：每个配置只改一个变量，配置签名由 `PipelineConfig.signature()` 冻结。
3. 关键发现的解释：
   - RAG 显著有效（no_rag EM 0.0 / F1 7.7 对 vector_top4 EM 26.0 / F1 60.7）。
   - 上下文越少越准（hybrid_top1 EM 42.0 / F1 73.4 优于 hybrid_top4 EM 26.0 / F1 62.2）。
   - 切块越小越准（chunk200 EM 40.0 对 chunk800 EM 20.0）。
   - 重排与查询重写在 3B 模型上收益小、延迟翻倍。
4. 补充变量（待补）：RRF k、候选数、重写模式单因子。
5. 上下文精选策略：把「Top1 优于 Top4」的方法化结论与实现写清楚。

证据来源：`course/run_experiments.py`、`course/rag/*.py`、各配置 `predictions.jsonl`。
