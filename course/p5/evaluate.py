"""评估逐题回答。先按方案区分是否使用检索，再分别看来源命中、完全匹配和字符 F1。

P1 全量结果的前 3,219 行为无检索对照组，分组说明见 results.jsonl 首条记录的 _comment 字段。
P1 第四组采用原比例 72%。在相同 3,219 题上对比 72%、98%、100%、固定 Top1 和余弦分差 0.01，
请看 p1/compare_test_ratios.py 及 p1/strategy/results/test_ratio_summary.json。比例按 RRF 融合分计算。
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import unicodedata


# 把 text 规范化后再比较。统一全半角和大小写，去掉空白、引号及句末标点，保留数字内部的分隔符。
def normalize(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    quote_marks = "\"'“”‘’《》「」『』"
    text = "".join(char for char in text if not char.isspace() and char not in quote_marks)
    return text.rstrip("。！？!?；;，,.")


# 计算预测 prediction 与一条参考答案 reference 的字符 F1。重复字符按两边较小的出现次数计。
# 分子是重合字符数的两倍，分母是两端长度之和。两端均为空时返回 1。
def character_f1(prediction, reference):
    prediction = normalize(prediction)
    reference = normalize(reference)
    if not prediction or not reference:
        return float(prediction == reference)
    # 同一个字符最多按两边出现次数的较小值计入重合量。
    # [P5] 假设预测“金华”，参考“金华市”。整串不同，EM=0，但重合 2 字，精确率 P=2/2，召回率 R=2/3。
    # 把 P、R 代入 2PR/(P+R)，约分得到下式，结果 4/5。这里的召回率是参考答案字符的覆盖比例。
    shared = sum((Counter(prediction) & Counter(reference)).values())
    return 2.0 * shared / (len(prediction) + len(reference))


# 将 path 中的 JSONL 按 question_id 建立字典。遇到重复题号即报错，避免后面的记录覆盖前面的回答。
def load_records(path):
    records = {}
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            question_id = record["question_id"]
            if question_id in records:
                raise ValueError("Duplicate question_id at line " + str(number))
            records[question_id] = record
    return records


# 按题号将参考集 gold 与预测 predictions 对齐。top_k 控制检查多少个来源，details 可传列表接收逐题得分。
# retrieval_available 表示是否统计检索命中，未指定时从预测字段推断。汇总百分比以全部应评题数为分母。
def evaluate(gold, predictions, top_k, *, details=None, retrieval_available=None):
    if not gold:
        raise ValueError("The evaluation set is empty")
    unknown = predictions.keys() - gold.keys()
    if unknown:
        raise ValueError("Predictions contain unknown question IDs")
    exact_matches = 0
    f1_total = 0.0
    retrieval_hits = 0
    # 无检索基线不具备召回结果，调用方可以显式关闭命中率。未指定时根据预测记录是否带来源字段判断。
    if retrieval_available is None:
        retrieval_available = any("retrieved_source_ids" in row for row in predictions.values())
    for question_id, target in gold.items():
        references = target["answers"]
        if not references or not all(isinstance(item, str) and item.strip() for item in references):
            raise ValueError("Invalid reference answers for " + question_id)
        prediction = predictions.get(question_id, {})
        answer = prediction.get("answer", "")
        if not isinstance(answer, str):
            raise ValueError("The predicted answer must be a string")
        scored = question_id in predictions
        em = int(any(normalize(answer) == normalize(item) for item in references)) if scored else None
        # 多条参考答案是可接受的不同说法，逐条比较取最高分。把参考答案拼接会人为增大分母。
        f1 = max(character_f1(answer, item) for item in references) if scored else None
        exact_matches += em or 0
        f1_total += f1 or 0.0
        sources = prediction.get("retrieved_source_ids", [])
        if not isinstance(sources, list) or not all(isinstance(item, str) for item in sources):
            raise ValueError("retrieved_source_ids must be a list of strings")
        # 这里只核对来源文档。命中文档时，选中的具体片段仍可能缺少答案。
        hit = bool(set(sources[:top_k]) & set(target["source_ids"]))
        retrieval_hits += int(hit)
        if details is not None:
            details.append({
                "question_id": question_id,
                "question": target["question"],
                "reference_answers": references,
                "reference_source_ids": target["source_ids"],
                "status": "scored" if scored else "pending",
                "exact_match": em,
                "character_f1": f1,
                "retrieval_hit": hit if scored and retrieval_available else None,
            })

    # 总分分母固定为参考题数。未完成的题不增加分子，因此读中途结果时要同时看 missing_predictions。
    count = len(gold)
    return {
        "total_questions": count,
        "prediction_records": len(predictions),
        "missing_predictions": count - len(predictions),
        "scored_questions": len(predictions),
        "exact_match_count": exact_matches,
        "exact_match_percent": 100.0 * exact_matches / count,
        "character_f1_percent": 100.0 * f1_total / count,
        "retrieval_hit_at_k_percent": 100.0 * retrieval_hits / count if retrieval_available else None,
        "top_k": top_k,
        "metric_note": "Project-level normalized EM and character-overlap F1; not the official CMRC scorer or leaderboard.",
        "normalization": "Unicode NFKC, casefold, whitespace/quote removal and terminal sentence punctuation removal; numeric separators and mathematical symbols are preserved",
    }


# 读取命令行指定的标准答案和预测文件，调用 evaluate 输出评测指标。
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--top-k", default=5, type=int)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    result = evaluate(load_records(args.gold), load_records(args.predictions), args.top_k)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
