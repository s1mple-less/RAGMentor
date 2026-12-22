# RAGMentor 小组分工

## 答辩顺序

[打开答辩代码工作区](答辩代码.code-workspace)后，左侧目录按下表排序。每人 160–180 秒。可在课程代码中搜索自己的编号（例如 `[P2]`），定位讲解注释。全组使用同一份[实验对比表](RAGMentor实验对比-白底黑字.xlsx)。

| 顺序 | 成员 | PPT 页码 | 讲解范围 | 代码入口 |
|---|---|---|---|---|
| 1 | [P3](../p3/) | 1–6 | 项目介绍、数据集划分、数据泄漏检测、知识库扩容、文件解析、文本切块、E5 文档向量化、平均池化、L2 归一化、向量缓存 | [划分](../p3/prepare_cmrc.py) · [查重](../p3/leakage_check.py) · [扩库](../p3/scale_compare.py) · [切块](../p3/chunking.py) · [文档编码](../p3/embedder.py) |
| 2 | [P2](../p2/) | 7–10 | 索引构建、BM25、问题向量化、余弦相似度、双路召回、Top-K、RRF 融合、自适应选段 | [检索流程](../p2/pipeline.py) · [BM25](../p2/bm25.py) · [向量与融合](../p2/fusion.py) · [选段](../p2/selector.py) |
| 3 | [P4](../p4/) | 11–15 | QLoRA、量化原理、训练超参数、网络结构改动、参数量计算、Loss 曲线、适配器加载 | [训练配置](../p4/train_full.yaml) · [损失曲线](../p4/plot_loss_curve.py) · [适配器加载](../p4/lora_eval.py) |
| 4 | [P5](../p5/) | 16–20 | EM、Precision、Recall、F1、官方评分复核、实际评分案例、错误归因、拒答测试 | [评分](../p5/evaluate.py) · [案例与拒答](../p5/run.py) |
| 5 | [P1](../p1/) | 21–25 | 批量评测、断点续跑、检索消融、全量实验、策略回放、微调效果对比 | [跑批](../p1/run_experiments.py) · [全量](../p1/step5_full_3219_run.py) · [回放](../p1/step3_gap_analysis.py) · [配对比较](../p1/lora_comparison.py) |
| 6 | [P6](../p6/) | 26–30 | Transformer、注意力机制、自回归生成、Prompt 构造、本地部署、流式推理、现场演示 | [启动](../p6/local.py) · [Prompt](../p6/prompts.py) · [问答](../p6/qa_engine.py) · [流式接口](../p6/server.py) |

## 开发分工与交付物

下表记录开发阶段的任务归属。现场讲解以上表为准。

评分结构：设计 25 / 实验 30 / 分析 15，另需报告（8–15 页 PDF）、可复现仓库、公开访问地址。
已有系统、数据管线与评测脚本为全组共享底座（含 AI 辅助，报告须披露）；每人负责一个动手模块＋报告对应章节。

| 成员 | 模块 | 任务 | 交付物 / 验收 |
|---|---|---|---|
| P1 | 全量评测执行 | 3219 题全测试集跑批（分批断点、监控、汇总）；干净环境部署复现 | 全量对比表；README 可让他人跑通；规模验证节 |
| P2 | 数据工程＋统稿 | 知识库 148→3251 篇重建索引并测命中率变化；统计图；数据卡；报告统稿＋答辩 PPT | 数据章＋库规模实验节；PDF 定稿 |
| P3 | 检索算法消融 | 复核 11 配置消融；补变量（RRF k、候选数、重写模式）；上下文精选策略（Top1>Top4 发现的方法化） | 实验章主力＋方法节；逐题证据可查 |
| P4 | LoRA 微调 | LLaMA-Factory QLoRA 微调 Qwen2.5-3B（[train_sft.jsonl，9,086 条](https://github.com/s1mple-less/RAGMentor/releases/download/cmrc2018-v1.0/CMRC2018-SFT.zip)）；与 RAG 对比；仅此一事，不摊杂务 | 训练曲线＋对比表；受阻则交失败分析（同样计分） |
| P5 | 评测口径与可靠性 | 自建评分 vs 官方口径差异量化；3 个错误案例归因实验；30 题库外拒答测试集 | 分析章＋可靠性节＋失败尝试汇编 |
| P6 | 演示与交付系统 | 问答页(SSE流式)；引用对齐高亮；有无RAG双栏对比；实验看板；跑批监控页；公开部署＋限流只读；GitHub CI；演示保活 | 可公开访问演示站＋看板＋仓库工程化 |

## [CMRC2018 数据下载](https://github.com/s1mple-less/RAGMentor/releases/tag/cmrc2018-v1.0)

将所需压缩包直接解压到与 `RAGMentor` 同级的 `RAGAssets` 目录。完整复现请合并解压三个包。

- [微调训练集](https://github.com/s1mple-less/RAGMentor/releases/download/cmrc2018-v1.0/CMRC2018-SFT.zip)（P4）含 9,086 条 Alpaca 样本，解压后位于 `RAGAssets/data/cmrc2018/eval/train_sft.jsonl`。
- [评测集与清单](https://github.com/s1mple-less/RAGMentor/releases/download/cmrc2018-v1.0/CMRC2018-Eval.zip) 含验证集 1,023 题、公开 dev 测试集 3,219 题、抽样 50 题及 `manifest.json`。验证集为问答评测格式。
- [知识库](https://github.com/s1mple-less/RAGMentor/releases/download/cmrc2018-v1.0/CMRC2018-Knowledge.zip) 含 148 篇抽样库与 3,251 篇全库。

数据改编自 [CMRC2018 contributors](https://github.com/ymcui/cmrc2018)，沿用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。

## 依赖与节奏

- P3 的 50 题消融结论（已出）→ P1 全量跑批 / P5 归因。
- P2 全量索引 → P1 全量实验；P3 对比表定稿 → P6 看板填数。
- 第 1–2 天各自读代码＋复现；第 3–6 天并行实验/开发；第 7–9 天章节初稿交 P2；最后 2 天互审＋排练。

## 红线

- 课程私有仓 LLMentor 的代码与密钥不得进入本公开仓库。
- `RAGAssets/runtime/`（密钥、数据库、日志）永不入库、不打包分发。
- CMRC2018 衍生数据发布须保留署名并沿用 CC-BY-SA-4.0。
- P4 开训练、P6 公开部署前先确认方案。