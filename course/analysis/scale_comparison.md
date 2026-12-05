# 知识库扩容对比（同一批 50 题、相同检索设置）

- 基线：`smoke50-ablation-v1`，148 篇文档，279 个 chunk（400/80）
- 扩容：`smoke50-fullkb-v1`，3251 篇文档，5824 个 chunk（400/80）
- 唯一变量：知识库规模。测试集、检索配置签名、模型与提示词完全一致。

| 配置 | 知识库 | Hit@1 | Hit@2 | Hit@4 | EM | 字符F1 | 平均延迟(s) |
|---|---|---|---|---|---|---|---|
| bm25_top4 | 148 篇 | 100.0 | 100.0 | 100.0 | 28.0 | 64.2 | 0.40 |
| bm25_top4 | 3251 篇 | 94.0 | 98.0 | 100.0 | 26.0 | 63.2 | 0.59 |
| hybrid_top1 | 148 篇 | 100.0 | 100.0 | 100.0 | 42.0 | 73.4 | 0.19 |
| hybrid_top1 | 3251 篇 | 98.0 | 98.0 | 98.0 | 42.0 | 73.5 | 0.29 |
| hybrid_top4 | 148 篇 | 100.0 | 100.0 | 100.0 | 26.0 | 62.2 | 0.36 |
| hybrid_top4 | 3251 篇 | 98.0 | 100.0 | 100.0 | 26.0 | 60.0 | 0.54 |
| vector_top4 | 148 篇 | 100.0 | 100.0 | 100.0 | 26.0 | 60.7 | 0.45 |
| vector_top4 | 3251 篇 | 96.0 | 98.0 | 98.0 | 28.0 | 60.6 | 0.68 |

未纳入对比的配置：

- `full_pipeline`：missing in scaled run
- `hybrid_chunk200`：missing in scaled run
- `hybrid_chunk800`：missing in scaled run
- `hybrid_diversify`：missing in scaled run
- `hybrid_rerank`：missing in scaled run
- `hybrid_top8`：missing in scaled run
- `no_rag`：missing in scaled run

注：Hit@K 按各配置实际返回的来源列表截断计算。`hybrid_top1` 只返回 1 个来源，因此其 Hit@2 与 Hit@4 必然等于 Hit@1，不代表检索上限。

扩容后 Hit@4 下降的题目合计：2 条（逐题明细见 `scale_comparison.json`）。
