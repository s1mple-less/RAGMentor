# 6 全量测试集评测

**负责人：P1　页数预算：1 页　状态：待写**

必须包含：

1. 3219 题全量跑批结果表：no_rag、vector_top4、hybrid_top4、hybrid_top1、hybrid_rerank。
2. 与 50 题消融结论的一致性检验：Top1 优势在全量下是否成立。
3. 全库下 Hit@K 的真实区分度（冒烟库 Hit@4 恒为 100%，全库才有区分度）。
4. 跑批方式：逐题落盘、断点续跑、配置签名变更拒绝覆盖。
5. 干净环境复现步骤与实际耗时。

注意：`RAGAssets/experiments/full3219-ablation-v1/` 当前只有 `no_rag` 的 1246/3219 条记录，
该运行已中断，需要重跑或说明中断原因。

证据来源：`course/run_full_driver.py`、`RAGAssets/runtime/logs/full-ablation.log`。
