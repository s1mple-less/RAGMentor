"""[P3] 在相同的 50 道题上对比 148 篇与 3,251 篇文档的检索表现。
核对题集和配置签名后，汇总命中率、回答质量与耗时，定位扩库后丢失的证据。"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from p5.evaluate import evaluate, load_records

HIT_KS = (1, 2, 4)


def read_config(directory):
    return json.loads((directory / "config.json").read_text(encoding="utf-8"))


# 按参考题 gold 汇总 run_dir 的实验结果，缺少必要输入时返回 None。
def summarize(run_dir, gold):
    predictions_path = run_dir / "predictions.jsonl"
    if not predictions_path.is_file():
        return None
    predictions = load_records(predictions_path)
    metrics = {top_k: evaluate(gold, predictions, top_k) for top_k in HIT_KS}
    latencies = [row.get("latency_seconds", 0.0) for row in predictions.values()]
    chunks = [len(row.get("retrieved_chunk_ids", [])) for row in predictions.values()]
    return {
        "predictions": len(predictions),
        "complete": len(predictions) == len(gold),
        "exact_match_percent": metrics[4]["exact_match_percent"],
        "character_f1_percent": metrics[4]["character_f1_percent"],
        "hit_at_k_percent": {str(top_k): metrics[top_k]["retrieval_hit_at_k_percent"]
                             for top_k in HIT_KS},
        "mean_latency_seconds": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "mean_retrieved_chunks": round(sum(chunks) / len(chunks), 2) if chunks else 0.0,
    }


# 按 gold 的来源比较 baseline_dir 和 scaled_dir，找出扩库后前四个来源从命中变为未命中的问题。
def regressions(baseline_dir, scaled_dir, gold):
    base = load_records(baseline_dir / "predictions.jsonl")
    scaled = load_records(scaled_dir / "predictions.jsonl")
    lost = []
    for question_id, target in gold.items():
        gold_sources = set(target["source_ids"])
        # [P3] 扩库对照固定题号和检索配置，只改变文章范围。用同一题的两个布尔值判断得失。
        # 原库命中而扩库未命中说明目标来源掉出了前四，不能据此断言模型答错。
        base_hit = bool(set(base.get(question_id, {}).get("retrieved_source_ids", [])[:4]) & gold_sources)
        # 两次命中只看前四个来源是否与标准来源相交。同一题从命中变成未命中时，再查扩库后哪些干扰段排到了前面。
        scaled_hit = bool(set(scaled.get(question_id, {}).get("retrieved_source_ids", [])[:4]) & gold_sources)
        if base_hit and not scaled_hit:
            lost.append({
                "question_id": question_id,
                "question": target["question"],
                "gold_source_ids": target["source_ids"],
                "scaled_retrieved_source_ids": scaled[question_id]["retrieved_source_ids"][:4],
            })
    return lost


# 核对两次实验的题集和参数，比较扩库前后的指标及丢失证据的题目。
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets-dir", type=Path)
    parser.add_argument("--baseline-run", default="smoke50-ablation-v1")
    parser.add_argument("--scaled-run", default="smoke50-fullkb-v1")
    parser.add_argument("--baseline-knowledge", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--scaled-knowledge", choices=("smoke", "full"), default="full")
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    assets = (args.assets_dir or project.parent / "RAGAssets").resolve()
    data = assets / "data" / "cmrc2018"
    output = (args.output_dir or Path(__file__).resolve().parent / "analysis").resolve()
    output.mkdir(parents=True, exist_ok=True)

    gold_path = args.gold or (data / "eval" / "smoke_test.jsonl")
    gold = load_records(gold_path)
    experiments = assets / "experiments"
    stats_path = output / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.is_file() else {}

    # 按知识库名称 name 统计目录中的 TXT 文档数。
    def knowledge_documents(name):
        return len(list((data / "knowledge" / name).glob("*.txt")))

    # 从统计文件读取知识库 name 在切块 400 字、重叠预算 80 字时的片段总数。
    def chunk_total(name):
        return stats.get("corpus", {}).get(name, {}).get("chunks", {}).get("400/80", {}).get("total")

    rows = []
    skipped = []
    for config_dir in sorted((experiments / args.baseline_run).iterdir()):
        if not config_dir.is_dir():
            continue
        scaled_dir = experiments / args.scaled_run / config_dir.name
        if not scaled_dir.is_dir():
            skipped.append({"config": config_dir.name, "reason": "missing in scaled run"})
            continue
        baseline = summarize(config_dir, gold)
        scaled = summarize(scaled_dir, gold)
        if not baseline or not scaled:
            skipped.append({"config": config_dir.name, "reason": "predictions missing"})
            continue
        if not (baseline["complete"] and scaled["complete"]):
            skipped.append({
                "config": config_dir.name,
                "reason": "incomplete predictions",
                "baseline": baseline["predictions"],
                "scaled": scaled["predictions"],
            })
            continue
        base_config = read_config(config_dir)
        scaled_config = read_config(scaled_dir)
        if base_config["signature"] != scaled_config["signature"]:
            skipped.append({"config": config_dir.name, "reason": "config signature differs"})
            continue
        rows.append({
            "config": config_dir.name,
            "signature": base_config["signature"],
            "baseline": baseline,
            "scaled": scaled,
            "hit_at_4_delta": round(
                scaled["hit_at_k_percent"]["4"] - baseline["hit_at_k_percent"]["4"], 2),
            "exact_match_delta": round(
                scaled["exact_match_percent"] - baseline["exact_match_percent"], 2),
            "f1_delta": round(
                scaled["character_f1_percent"] - baseline["character_f1_percent"], 2),
            "lost_questions": regressions(config_dir, scaled_dir, gold),
        })

    report = {
        "generated_by": "scale_compare.py",
        "gold": gold_path.name,
        "questions": len(gold),
        "baseline": {
            "run": args.baseline_run,
            "knowledge": args.baseline_knowledge,
            "documents": knowledge_documents(args.baseline_knowledge),
            "chunks_400_80": chunk_total(args.baseline_knowledge),
        },
        "scaled": {
            "run": args.scaled_run,
            "knowledge": args.scaled_knowledge,
            "documents": knowledge_documents(args.scaled_knowledge),
            "chunks_400_80": chunk_total(args.scaled_knowledge),
        },
        "rows": rows,
        "skipped": skipped,
    }
    (output / "scale_comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# 知识库扩容对比（同一批 50 题、相同检索设置）",
        "",
        "- 基线：`{}`，{} 篇文档，{} 个 chunk（400/80）".format(
            args.baseline_run, report["baseline"]["documents"], report["baseline"]["chunks_400_80"]),
        "- 扩容：`{}`，{} 篇文档，{} 个 chunk（400/80）".format(
            args.scaled_run, report["scaled"]["documents"], report["scaled"]["chunks_400_80"]),
        "- 唯一变量：知识库规模。测试集、检索配置签名、模型与提示词完全一致。",
        "",
        "| 配置 | 知识库 | Hit@1 | Hit@2 | Hit@4 | EM | 字符F1 | 平均延迟(s) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        for label, key in (("{} 篇".format(report["baseline"]["documents"]), "baseline"),
                           ("{} 篇".format(report["scaled"]["documents"]), "scaled")):
            block = row[key]
            lines.append("| {} | {} | {} | {} | {} | {:.1f} | {:.1f} | {:.2f} |".format(
                row["config"], label,
                block["hit_at_k_percent"]["1"], block["hit_at_k_percent"]["2"],
                block["hit_at_k_percent"]["4"], block["exact_match_percent"],
                block["character_f1_percent"], block["mean_latency_seconds"]))
    if skipped:
        lines += ["", "未纳入对比的配置：", ""]
        lines += ["- `{}`：{}".format(item["config"], item["reason"]) for item in skipped]
    lost_total = sum(len(row["lost_questions"]) for row in rows)
    lines += [
        "",
        "注：Hit@K 按各配置实际返回的来源列表截断计算。`hybrid_top1` 只返回 1 个来源，"
        "因此其 Hit@2 与 Hit@4 必然等于 Hit@1，不代表检索上限。",
        "",
        "扩容后 Hit@4 下降的题目合计：{} 条（逐题明细见 `scale_comparison.json`）。".format(lost_total),
    ]
    (output / "scale_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "rows": [{
            "config": row["config"],
            "hit4_baseline": row["baseline"]["hit_at_k_percent"]["4"],
            "hit4_scaled": row["scaled"]["hit_at_k_percent"]["4"],
            "em_baseline": round(row["baseline"]["exact_match_percent"], 1),
            "em_scaled": round(row["scaled"]["exact_match_percent"], 1),
            "lost": len(row["lost_questions"]),
        } for row in rows],
        "skipped": skipped,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
