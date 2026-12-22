"""P1 在相同问题与证据上比较基座和微调模型，导出逐题看板。"""
import json

from p5.evaluate import evaluate


def compare(rows, base, tuned):
    gold = {r["question_id"]: r for r in rows}
    # 先验证两组题号与参考集完全相同，再用字典长度检查原始行有没有重复题号。
    if set(base) != set(gold) or set(tuned) != set(gold) or len(gold) != len(rows):
        raise ValueError("Expected one answer from each model per question")
    details = {}
    result = {}
    for name, predictions in (("base", base), ("lora", tuned)):
        for qid, row in gold.items():
            # [P1] 题号相同还要核对证据内容和顺序。若两轮拿到的原文不同，分数变化就混入了检索差异。
            if predictions[qid]["context_sha256"] != row["context_sha256"]:
                raise ValueError("Context mismatch for " + qid)
        details[name] = []
        result[name] = evaluate(gold, predictions, 4, details=details[name], retrieval_available=False)
    result["changes_pp"] = {k: result["lora"][k] - result["base"][k]
                            for k in ("exact_match_percent", "character_f1_percent")}
    # [P1] 按同一 gold 顺序配对，微调后 EM 减微调前 EM。+1 是改对，-1 是改错，0 包括两次都错。
    # 例如改对 6 题又改错 4 题，100 题的净增幅只有 2 个百分点，单看平均分会漏掉退步的题。
    changes = [b["exact_match"] - a["exact_match"] for a, b in zip(details["base"], details["lora"])]
    result.update(improved=changes.count(1), regressed=changes.count(-1), unchanged=changes.count(0))
    return result


def export_dashboard(out, rows, left, right, result, strategy):
    suffix = "top1" if strategy == "hybrid_top1" else "top4"
    top_k = 1 if strategy == "hybrid_top1" else 4
    by_qid = {r["question_id"]: r for r in rows}
    hits = sum(
        1 for r in rows
        if set(r.get("retrieved_source_ids", [])[:top_k]) & set(r.get("source_ids", []))
    )
    # 同一题只判断一次来源是否命中。即使多个片段来自正确文章，也不能多计命中次数。
    hit_pct = 100.0 * hits / len(rows)
    top_label = "Top1" if top_k == 1 else "Top4"
    (out / "run_meta.json").write_text(
        json.dumps(
            {
                "title": f"微调前后同题对照 · 50 题未见集（{top_label}）",
                "description": (
                    f"CMRC2018 公开开发集 50 题（与训练集题号及参考文章均无交集），"
                    f"复用 P1 固定 {top_label} 检索原文，同一 4-bit NF4 基础模型贪心解码配对对照。"
                ),
                "dataset": "CMRC2018 dev smoke50 (held-out)",
            },
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    summary = {}
    for side, preds, cfg_name in (
        ("base", left, f"lora_base_{suffix}"),
        ("lora", right, f"lora_tuned_{suffix}"),
    ):
        metrics = dict(result[side])
        metrics["top_k"] = top_k
        metrics["retrieval_hit_at_k_percent"] = hit_pct
        summary[cfg_name] = metrics
        cfg_dir = out / cfg_name
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        lines = []
        for r in rows:
            qid = r["question_id"]
            rec = dict(preds[qid])
            rec.setdefault("question_id", qid)
            rec["retrieved_source_ids"] = by_qid[qid].get("retrieved_source_ids", [])
            lines.append(json.dumps(rec, ensure_ascii=False) + "\n")
        (cfg_dir / "predictions.jsonl").write_text("".join(lines), encoding="utf-8")
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
