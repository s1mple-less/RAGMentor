# RAGMentor — 中文百科 RAG 问答（人工智能基础课程项目）

基于 [AnythingLLM v1.20.0](https://github.com/Mintplex-Labs/anything-llm)（MIT 许可）二次开发的本地化中文百科检索增强问答系统。全部推理在本机完成（RTX 4060 Laptop 8GB 可跑），零云端 API 成本，回答附原文引用。

> 上游平台文档见 [README.upstream.md](README.upstream.md)。本仓库的课程代码全部在 [`course/`](course/) 目录。

## 架构

```
浏览器 ── AnythingLLM 网页 (127.0.0.1:3001)
              │
              ├─ 文档处理 collector (127.0.0.1:8888)
              ├─ 向量库 LanceDB + SQLite（外置资产目录）
              ├─ 嵌入 multilingual-e5-small (ONNX, CPU)
              └─ 生成 Qwen2.5-3B-Instruct Q4_K_M
                    └─ llama-server Vulkan (127.0.0.1:8080)

course/rag 增强实验管线（独立于网页，用于消融实验）
  切块(可配) → BM25(jieba) + e5向量 → RRF融合 → bge-reranker重排 → Qwen生成
  查询重写：分解 / 富化 / 多样化 / 后退提问
```

## 快速开始（Windows / PowerShell）

前置：Node ≥ 18、Python ≥ 3.8、Git；NVIDIA 显卡（Vulkan 可用）。

```powershell
git clone https://github.com/s1mple-less/RAGMentor.git
cd RAGMentor

# 1. 安装依赖（三个子项目）
cd server;    yarn install --frozen-lockfile; cd ..
cd collector; yarn install --frozen-lockfile; cd ..
cd frontend;  yarn install --frozen-lockfile; cd ..

# 2. 下载模型（约 2.6GB，含 SHA256 校验；国内走魔搭/官方镜像）
node course\download_models.mjs
python course\download_reranker.py

# 3. 准备数据（CMRC2018，CC-BY-SA-4.0）
git clone https://github.com/ymcui/cmrc2018.git ..\RAGAssets\sources\cmrc2018
python course\prepare_cmrc.py

# 4. 生成数据库与前端
$env:DATABASE_URL="file:D:/Litter/Ai/RAGAssets/runtime/storage/anythingllm.db"
node server\node_modules\prisma\build\index.js generate --schema server\prisma\schema.prisma
node server\node_modules\prisma\build\index.js migrate deploy --schema server\prisma\schema.prisma
cd frontend; $env:VITE_API_BASE="/api"; yarn build; cd ..
Copy-Item frontend\dist\* server\public\ -Recurse -Force

# 5. 一键启动（模型 + 文档服务 + 网页）
python course\start.py
```

打开 `http://127.0.0.1:3001`，建工作区后导入 `RAGAssets\data\cmrc2018\knowledge\smoke\` 下的文档即可问答。批量导入：`python course\import_cmrc.py --workspace <slug>`。

注意：`RAGAssets/`（数据、模型、数据库、密钥、日志）与代码仓分离，**不入库不分发密钥**；`.env` 真实文件由 `course/bootstrap.py` 生成在资产目录。

## 实验复现

```powershell
python -m venv ..\RAGAssets\runtime\venv
..\RAGAssets\runtime\venv\Scripts\python.exe -m pip install onnxruntime transformers jieba numpy
cd course
..\..\RAGAssets\runtime\venv\Scripts\python.exe -X utf8 run_experiments.py
```

- 冻结 50 题冒烟集 × 11 配置消融（无RAG / 向量 / BM25 / 混合 / +重写 / +重排 / TopK 1·4·8 / 切块 200·400·800）。
- 断点续跑：重复执行跳过已完成题目。
- 评分：`course/evaluate.py`（归一化 EM、字符 F1、Hit@K）。**本项目自建口径，非 CMRC 官方评分器或榜单。**
- 单测：`python -m unittest discover -s course/tests`（含数据管线、RAG 模块与演示服务单测）。

## 在线演示前端与实验看板（P6）

仓库提供独立轻量只读演示站 [`course/demo/`](course/demo/)，直接调用 `course/rag` 混合检索管线与本地 `Qwen2.5-3B`（零额外 Web 框架依赖），集成**百科问答 + 原文引用高亮 + 有无 RAG 双栏对比 + 实验对比看板 + 逐题查看器**，内置只读保护与 IP 限流：

```powershell
# 预览模式（零依赖，直接体验界面与基线看板）
python course\demo\server.py --demo --port 7860

# 实时本地 RAG 模式（需先启动 python course\start.py --component model）
..\RAGAssets\runtime\venv\Scripts\python.exe -X utf8 course\demo\server.py --port 7860 --trust-proxy
```

打开 `http://127.0.0.1:7860` 即可使用。公网暴露（Cloudflare Tunnel / frp）、接入 P1 全量实验产物与保活检查见 [course/DEPLOY.md](course/DEPLOY.md)。

主要发现（50 题冒烟集）：RAG 使字符 F1 从 7.7 → 62+；对 3B 小模型，Top1 上下文（EM 42%）优于 Top4（26%）；重排/重写收益小、延迟翻倍。检索命中率在此集无区分度（知识库含全部证据文档），需全量库验证。

## 数据与模型（许可与来源）

| 资产 | 来源 | 许可 | 用途 |
|---|---|---|---|
| CMRC2018 | github.com/ymcui/cmrc2018（固定 commit c0eb1b6） | CC-BY-SA-4.0 | 知识库/训练/测试；衍生数据保留署名与相同许可 |
| Qwen2.5-3B-Instruct GGUF Q4_K_M | Qwen 官方（HF revision 7dabda4） | Apache-2.0 | 生成；预训练权重直接使用，未微调 |
| multilingual-e5-small | MintplexLabs 镜像（HF revision 4fd851a） | MIT | 嵌入 |
| bge-reranker-base 量化 ONNX | Xenova 转换（HF revision 280bcc2） | MIT | 重排 |
| AnythingLLM v1.20.0 | Mintplex-Labs（commit 160afa0） | MIT | 应用平台 |
| llama.cpp b11425 | ggml-org 官方 release | MIT | 推理运行时 |

所有下载均经发布方 SHA256/SHA512 校验，版本见 `course/download_models.mjs`、`course/download_reranker.py` 与资产目录 manifest。

## 声明

- 本项目为课程作业，使用 AI 编程助手辅助开发（环境搭建、数据处理与实验代码），全部实验结果为本机真实运行产物，逐题记录可复查。
- 测试集为 CMRC2018 公开 dev 集（本项目冻结口径），非官方隐藏 test。
- 团队分工见 [course/TEAM_TASKS.md](course/TEAM_TASKS.md)。