# 报告统稿规范（P2）

课程要求：PDF 报告 8–15 页，含 2–3 个错误案例、失败尝试分析、开源与 AI 辅助如实披露。

## 1. 章节与负责人

| 章 | 文件 | 标题 | 负责人 | 页数 | 状态 |
|---|---|---|---|---|---|
| 0 | `chapters/00_cover.md` | 封面与摘要 | P2 | 1 | 骨架 |
| 1 | `chapters/01_introduction.md` | 引言与任务定义 | P2 | 1 | 待写 |
| 2 | `chapters/02_system_design.md` | 系统设计 | P3 主笔，P6 补前端 | 2 | 待写 |
| 3 | `chapters/03_data.md` | 数据与实验设置 | P2 | 2 | **已完成** |
| 4 | `chapters/04_scale_experiment.md` | 知识库扩容实验 | P2 | 1 | **已完成** |
| 5 | `chapters/05_ablation.md` | 检索与生成消融 | P3 | 1.5 | 待写 |
| 6 | `chapters/06_full_eval.md` | 全量测试集评测 | P1 | 1 | 待写 |
| 7 | `chapters/07_finetune.md` | LoRA 微调对照 | P4 | 1 | 待写 |
| 8 | `chapters/08_analysis.md` | 错误分析与可靠性 | P5 | 1.5 | 待写 |
| 9 | `chapters/09_failures.md` | 失败尝试与经验 | P5 汇总 | 0.5 | 待写 |
| 10 | `chapters/10_demo.md` | 演示系统与公开访问 | P6 | 0.5 | 待写 |
| 11 | `chapters/11_conclusion.md` | 结论与展望 | P2 | 0.5 | 待写 |
| 12 | `chapters/12_appendix.md` | 附录 | P2 | 1 | 骨架 |

合计约 14 页。文件名即顺序，`build_report.py` 按文件名排序拼接，不要改名或加序号前缀。

## 2. 写作要求

1. **结论先行**：每章开头一句话给出结论，再给证据与推导。
2. **数字必须可复查**：任何指标都要能追到
   `RAGAssets/experiments/<run>/<config>/{config.json,predictions.jsonl,metrics.json}`
   或 `course/analysis/*.json`。禁止凭记忆写数字。
3. **单变量原则**：对照实验必须写清唯一变量，配置签名由
   `PipelineConfig.signature()` 冻结，签名不同的两组不能直接对比。
4. **区分口径**：本文的 EM / 字符 F1 / Hit@K 是自建口径，不是官方 CMRC scorer，
   涉及对比官方数字时必须标注。
5. **不粉饰**：失败、被中断的跑批、负面结果照实写，写清根因与处置。
6. **图表**：统计图在 `course/analysis/figures/`，用相对路径
   `../analysis/figures/xxx.svg` 引用，构建脚本会自动转成绝对 URI。

## 3. 交付节奏

1. 各成员在自己负责的 `chapters/*.md` 里直接写，不要新建文件。
2. 涉及 P2 数据的章节（3、4）已完成，其他章节引用数字时直接引用第 3 章，
   不要重复抄写。
3. 第 6 章若全量跑批未完成，如实写明中断点与原因，不要用 50 题结果代替。
4. 全部章节写完后由 P2 统稿：统一术语、统一表格样式、补摘要与结论，
   再执行第 4 节的构建命令。

## 4. 构建 PDF

```powershell
python course/report/build_report.py
```

产出 `course/report/report.html` 与 `course/report/report.pdf`。
构建脚本只用标准库，PDF 打印用本机 Edge 无头模式，不需要额外安装依赖。
只出 HTML 时加 `--no-pdf`。

## 5. 红线

- 课程私有仓 LLMentor 的代码与密钥不得进入本仓库与报告。
- `RAGAssets/runtime/`（密钥、数据库、日志）不入库、不进报告。
- CMRC2018 派生内容保留署名并沿用 CC-BY-SA-4.0。
