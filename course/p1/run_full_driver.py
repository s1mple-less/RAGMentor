"""[P1] 为全量评测预设题集、知识库和四组对照方案，把命令行附加参数交给统一的批量评测入口。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p1.run_experiments import main


if __name__ == "__main__":
    # 固定全库与完整题集，依次对比无检索、首段、前四段和按融合分数筛选。附加选项可限制本轮题数。
    main([
        "--knowledge", "full", "--test-set", "full", "--run-name", "p1-full3219",
        "--configs", "no_rag", "hybrid_top1", "hybrid_top4", "hybrid_selected",
        *sys.argv[1:],
    ])
