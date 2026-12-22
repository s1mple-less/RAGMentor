"""[P4] 在仓库外准备 LLaMA-Factory 的训练目录，写入数据集描述、全量样本和固定种子抽取的试跑样本。"""
from pathlib import Path
import json
import random
import shutil

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3] / "RAGAssets/data"
    data = (root / "cmrc2018/eval/train_sft.jsonl").read_text("utf-8").splitlines()
    # 同时检查冻结样本数与训练题号前缀，防止误用验证集或测试集；更细的重复检查由 P3 负责。
    if len(data) != 9086 or any(not json.loads(line)["question_id"].startswith("TRAIN_") for line in data):
        raise ValueError("Expected frozen CMRC2018 train_sft split")
    dest = root / "lora"
    dest.mkdir(exist_ok=True)
    shutil.copyfile(Path(__file__).with_name("dataset_info.json"), dest / "dataset_info.json")
    # train 使用全部训练样本。smoke 从训练样本固定抽取 200 条试跑，与评测用的 50 道题分开。
    for name, rows in [("train", data), ("smoke", random.Random(42).sample(data, 200))]:
        (dest / (name + "_sft.jsonl")).write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(name, len(rows))
