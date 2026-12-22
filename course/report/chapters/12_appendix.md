# 12 复现与来源

## 12.1 本机复现

从项目的 cmrc2018-v1.0 发布页下载评测、知识库和训练集压缩包，合并解压至仓库同级的 RAGAssets。以下命令在仓库根目录执行，评测依赖见 course/requirements-eval.txt。实时模型与 LoRA 的权重要求见部署文档。

```powershell
python course/p3/data_stats.py
python course/p3/leakage_check.py
python course/p1/inspect_result.py DEV_49_QUERY_3 --assets-dir ../RAGAssets
python course/p1/step3_gap_analysis.py --scores course/p1/strategy/results/similarities.jsonl
python course/p4/lora_eval.py --prepare-only
python course/p4/lora_eval.py --score-only --dashboard
python -m unittest discover -s course/tests
python course/p6/local.py
```

本机预览无需推理模型。要生成新回答，先按 README 准备 llama.cpp、E5 与 Qwen，运行 node course/download_models.mjs 获取校验过的模型文件。报告由 python course/report/build_report.py 生成。

## 12.2 证据位置

| 内容 | 路径 |
|---|---|
| 统计、查重和扩库 | course/p3/analysis/ |
| 全量逐题记录和输入指纹 | course/p1/results/ |
| 选段校准和逐题选择 | course/p1/strategy/results/ |
| 训练曲线与训练集观察 | course/p4/results/ |
| 微调前后未见题对照 | course/p1/finetune/ |
| 拒答与证据替换 | course/p5/results/ |

## 12.3 来源、许可与 AI 辅助

CMRC2018 由 Cui 等及 CMRC2018 贡献者提供，项目以固定提交 c0eb1b6 为基础清洗、切分和抽样。衍生数据沿用 CC BY-SA 4.0。AnythingLLM 和模型组件的来源与版本见项目 README。运行时密钥、日志和模型权重均保存在仓库之外。

项目在环境搭建、代码实现、实验核验、报告编写与排版中使用了 AI 编程助手。文中区分了组员提交的实测记录、本地复算、离线回放以及不同量化推理后端的实验口径。
