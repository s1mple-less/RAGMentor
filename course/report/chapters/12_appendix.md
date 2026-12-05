# 12 附录

## 12.1 复现步骤

```powershell
python course/bootstrap.py
python course/download_models.mjs
python course/download_reranker.py
python course/prepare_cmrc.py
python course/data_stats.py
python course/leakage_check.py
python course/run_experiments.py --knowledge smoke --test-set smoke
python course/run_experiments.py --knowledge full --test-set smoke `
  --run-name smoke50-fullkb-v1 `
  --configs vector_top4 bm25_top4 hybrid_top4 hybrid_top1
python course/scale_compare.py
python course/report/build_report.py
```

## 12.2 AI 辅助披露

本项目的代码、实验脚本、报告文字均在 AI 辅助下完成，具体边界如下：

- AI 辅助完成：环境搭建与依赖排障、检索与重排模块实现、实验脚本、
  数据统计与泄漏核验脚本、报告初稿。
- 人工确认：数据集选型与适配口径、实验设计与单变量原则、
  结论解释、最终报告定稿。
- 全部实验结果均可由仓库脚本重跑复核，逐题预测落盘在
  `RAGAssets/experiments/<run>/<config>/predictions.jsonl`。

## 12.3 许可与署名

| 组件 | 许可 |
|---|---|
| CMRC 2018 数据 | CC-BY-SA-4.0 |
| Qwen2.5-3B-Instruct | Apache-2.0 |
| multilingual-e5-small | MIT |
| bge-reranker-base | MIT |
| AnythingLLM | MIT |
| llama.cpp | MIT |

派生数据保留 CMRC2018 署名并沿用 CC-BY-SA-4.0。
`RAGAssets/runtime/`（密钥、数据库、日志）不入库、不分发。
