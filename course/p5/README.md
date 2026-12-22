# P5 评分复核与拒答可靠性

- [报告第 8 节](../report/chapters/08_analysis.md)
- [项目课程交付验收](project_review.md)
- [30 道库外题](out_of_kb.jsonl)
- [逐题结果](results/predictions.jsonl)、[评分与拒答统计](results/summary.json)、[证据替换实验](results/case_runs.json)

## 实验设计

基线为项目的混合检索 Top1，400 字切块、80 字重叠，关闭重写和重排。同一套 148 篇知识库、提示词、Qwen2.5-3B-Instruct Q4_K_M 模型和 E5 嵌入用于整场实验，生成温度固定为 0。评分复核覆盖冻结的全部 50 道公开 dev 冒烟题，自建和官方评分器读取同一答案及参考答案。官方评分器来自 CMRC2018 固定提交 `c0eb1b6`，脚本校验其源码哈希并调用原实现。

库外题是地理、文化、科技三类各 10 道的合成近域百科问题。每道题围绕人为构造的实体，运行前验证实体名称未出现在冻结库中。对照组由同一库中有参考来源的 50 题通过固定随机种子 505 无放回抽取 30 题，逐题结果中的 `control` 标识其成员。误答率以 30 道库外题为分母，误拒率以 30 道库内对照题为分母。自动判定采用归一化后的项目固定拒答语；空输出单列，并人工检查是否出现其他措辞的拒答或又拒又答。

案例复跑从自建 EM 不通过的题目中按证据块覆盖情况筛选，保留检索文本与含参考答案的源块。复跑用该源块替换 Top1 检索块，保持模型及提示词不变。参考答案子串仅用于筛选诊断候选，报告中再检查文段是否真正支持答案。

## 复跑

在仓库根目录执行。已准备固定版本数据的工作区可直接使用已有 `RAGAssets`。

```powershell
git clone https://github.com/ymcui/cmrc2018.git ../RAGAssets/sources/cmrc2018
git -C ../RAGAssets/sources/cmrc2018 checkout --detach c0eb1b6ba219847457e6af3180da722bbeb656af
python course/p3/prepare_cmrc.py --raw-dir ../RAGAssets/sources/cmrc2018 --output-dir ../RAGAssets/data/cmrc2018 --source-commit c0eb1b6ba219847457e6af3180da722bbeb656af
node course/download_models.mjs
python -m pip install "numpy<2" "onnxruntime==1.19.2" "transformers==4.48.3" "jieba==0.42.1" "nltk==3.7"
python -m nltk.downloader punkt
```

在单独终端启动 [llama.cpp b11425](https://github.com/ggml-org/llama.cpp/releases/tag/b11425) 的 Windows Vulkan 二进制。以下路径假定已解压到 `RAGAssets/runtime/llama-server`。

```powershell
& ../RAGAssets/runtime/llama-server/llama-server.exe --model ../RAGAssets/models/gguf/qwen2.5-3b-instruct-q4_k_m.gguf --alias qwen2.5-3b --host 127.0.0.1 --port 18085 --ctx-size 4096 --n-gpu-layers 99 --parallel 1
```

服务就绪后运行评测，新建的输出目录会包含逐题记录、评分汇总和案例复跑记录。

```powershell
python -X utf8 course/p5/run.py --assets ../RAGAssets --port 18085 --out ../RAGAssets/experiments/p5-reproduction
```

本次复跑期间，沙箱内无法直接访问 GitHub 或绑定本地推理端口，授权后完成下载并使用 18085 运行。模型镜像的 ONNX 下载较慢，改从固定版本的 Hugging Face 镜像取得同一文件，并按项目预设 SHA256 校验通过。课程成员已有模型时可复用经校验的资产。

## 来源与许可

本实验的公开 dev 题目、参考答案和证据摘录衍生自 [CMRC2018，Cui 等，EMNLP-IJCNLP 2019](https://aclanthology.org/D19-1600/)。衍生数据依 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 分发。库外题是本次实验编写的合成样本。实验设计、题集初稿、运行代码和报告得到 AI 辅助，逐题回答由本地模型实际生成。
