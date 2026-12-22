"""用 1,023 道独立验证题锁定分差阈值，再逐题回放 3,219 道测试题的 P1 实测回答。"""
import argparse
import sys
import json
import statistics
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p5.evaluate import evaluate, load_records
from p1.replay import ASSETS, COURSE, records, digest
from p2.selector import compute_gap_delta
from p1.run_experiments import write_json

TOP1, TOP4 = "hybrid_top1", "hybrid_top4"
# 预先列出 9 个候选分差。每次只改变阈值，使用相同题目、相似度和已保存的两组回答。
GRID = (0.0025, 0.005, 0.01, 0.015, 0.0163, 0.02, 0.03, 0.04, 0.06)
DEFAULT_DIR = COURSE / "p1/strategy/results"


# assets 指向本地资源目录，gold 按题号保存参考题，chunks 按编号保存正文，four 保存 Top4 检索记录。
# 只对第一和第四段计算与原问题的余弦相似度，逐题返回片段编号与 s1、s4。
def calculate_scores(assets, gold, chunks, four):
    """计算第一段和第四段的真实相似度，包括仅通过 BM25 召回的片段。"""
    from p2.pipeline import embed_query
    from p3.embedder import E5Embedder
    model = E5Embedder(assets / "runtime/storage/models/MintplexLabs/multilingual-e5-small")
    matrix = model.index(list(chunks.values()), assets / "runtime/e5-cache")
    vectors = dict(zip(chunks, matrix))
    for qid, question in gold.items():
        ids = four[qid]["retrieved_chunk_ids"]
        query = embed_query(model, question["question"])
        yield {"question_id": qid, "first": ids[0], "fourth": ids[3],
               "s1": float(query @ vectors[ids[0]]), "s4": float(query @ vectors[ids[3]])}


# 用 questions 中的题号从 group 取出已保存的回答，按标准答案评分，并统计每题平均输入片段数。
def score(group, questions):
    predictions = {q: group[q] for q in questions}
    result = evaluate(questions, predictions, top_k=max(len(r["retrieved_chunk_ids"]) for r in predictions.values()))
    result["mean_chunks"] = statistics.mean(len(r["retrieved_chunk_ids"]) for r in predictions.values())
    return result


# groups 保存固定一段和四段的两套回答，gaps 保存各题分差，ids 指定本轮题号。
# 分差达到 threshold 就取一段，否则取四段。直接选用已有回答，避免重新生成带来的随机差异。
def choose(groups, gaps, threshold, ids):
    return {q: groups[TOP1 if gaps[q] >= threshold else TOP4][q] for q in ids}


# 只在校准题 questions 上尝试 GRID 的候选值。groups 提供两组回答，gaps 提供每题的余弦分差。
# 返回最佳阈值和所有试验记录。阈值越高，越多问题会保留四段。
def calibrate(questions, groups, gaps):
    # [P1] 每个候选阈值在相同题号上选答案。比较的是选段规则，循环内没有重新训练或调用生成模型。
    trials = []
    for threshold in GRID:
        chosen = choose(groups, gaps, threshold, questions)
        result = score(chosen, questions)
        trials.append({"threshold": threshold, "correct": result["exact_match_count"],
                       "top1_count": sum(gaps[q] >= threshold for q in questions),
                       "f1": result["character_f1_percent"], "mean_chunks": result["mean_chunks"]})
    # Python 从左到右比较元组。先看完全匹配题数，同分才看 F1，仍相同则优先选平均段数较少的方案。
    # 本次 1,023 题中，0.0025、0.005、0.01 均匹配 232 题。字符 F1 依次为 63.74%、63.86%、63.91%。
    # 因此 0.01 在第二项胜出。它是九个候选中的最佳分差，固定 Top1 单独匹配了 236 题。
    # 候选分差只在验证集上比较。固定 Top1、Top4 另作基线，不能把阈值 0 当成固定 Top1。
    # [P2] Python 从左到右比较元组。先选验证集答对题数最多的阈值，平局再比 F1，仍相同就取平均段数更少的。
    # 例如两个方案答对题数和 F1 都相同，平均 2 段的 -2 大于 3 段的 -3，因此 max 会选前者。
    best = max(trials, key=lambda r: (r["correct"], r["f1"], -r["mean_chunks"]))
    return best["threshold"], trials


# 每对回答对应同一题、同一份融合排名。核验首段、上下文摘要和来源，防止混用其他批次的预测。
def validation_inputs(validation, pairs, chunks):
    if pairs.keys() != validation.keys():
        raise ValueError("Validation IDs do not match paired predictions")
    groups = {TOP1: {}, TOP4: {}}
    gaps = {}
    for q, pair in pairs.items():
        ids = pair[TOP4]["retrieved_chunk_ids"]
        if len(ids) != 4 or pair[TOP1]["retrieved_chunk_ids"] != ids[:1]:
            raise ValueError("Incompatible validation ranks: " + q)
        for name in groups:
            record = pair[name]
            selected = record["retrieved_chunk_ids"]
            context = "\n\n".join(f"[{i.rsplit('#', 1)[0]}] {chunks[i]}" for i in selected)
            sources = list(dict.fromkeys(i.rsplit("#", 1)[0] for i in selected))
            if digest(context) != record["context_sha256"] or record["retrieved_source_ids"] != sources:
                raise ValueError("Validation context mismatch: " + q)
            groups[name][q] = dict(record, question_id=q, config=name)
        gaps[q] = get_gap(pair)
    return groups, gaps


# 融合排名由 BM25 和向量两路共同决定。s1、s4 为真实余弦相似度，允许分差为负。
def get_gap(row):
    if not all(-1.001 <= row[k] <= 1.001 for k in ("s1", "s4")):
        raise ValueError("Invalid cosine similarity")
    return compute_gap_delta({"vector_score": row["s1"]}, {"vector_score": row["s4"]})


# 先检查题号和参考来源是否独立。这里不比较模型在测试集上的得分。
def check_split(validation, test):
    val_sources = {s for r in validation.values() for s in r["source_ids"]}
    test_sources = {s for r in test.values() for s in r["source_ids"]}
    if validation.keys() & test.keys() or val_sources & test_sources:
        raise ValueError("Calibration and test overlap")


# 在同一批题上比较固定首段、固定四段和按阈值动态选择三种策略。
def compare(groups, adaptive, questions):
    return {k: score(g, questions) for k, g in {**groups, "hybrid_adaptive": adaptive}.items()}


# 只接收验证数据。选出九个阈值中的最佳值后，再与固定策略对照，分别记录两种结论。
def fit_policy(validation, pairs, chunks):
    groups, gaps = validation_inputs(validation, pairs, chunks)
    threshold, trials = calibrate(validation, groups, gaps)
    adaptive = choose(groups, gaps, threshold, validation)
    summary = compare(groups, adaptive, validation)
    best = max(summary, key=lambda name: (summary[name]["exact_match_count"],
                                          summary[name]["character_f1_percent"],
                                          -summary[name]["mean_chunks"]))
    policy = {"method": "validation E5 cosine first minus fourth; P1 test replay",
              "chosen_gap_delta": threshold, "best_validation_strategy": best,
              "grid": trials, "calibration_ids": sorted(validation),
              "validation_sha256": digest(json.dumps(validation, sort_keys=True)),
              "pairs_sha256": digest(json.dumps(pairs, sort_keys=True))}
    return policy, summary


# 将汇总 summary、固定策略 groups 和自适应结果 adaptive 写入看板目录 directory。
def export_dashboard(directory, summary, groups, adaptive):
    """只导出未参与校准的题目及回答，回放过程不填报实时推理耗时。"""
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {"title": "自适应分差选段（3,219 题）", "description":
                "独立验证集 1,023 题选阈值，回放 P1 实测回答。无新增模型推理，不比较耗时。"}
    for name, group in {**groups, "hybrid_adaptive": adaptive}.items():
        target = directory / name
        target.mkdir(exist_ok=True)
        path = target / "predictions.jsonl"
        with path.with_suffix(".tmp").open("w", encoding="utf-8") as f:
            for qid, row in group.items():
                record = {k: row[k] for k in ("question_id", "answer", "retrieved_source_ids",
                                           "retrieved_chunk_ids", "context_sha256")}
                record["selected"] = row["config"]
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        path.with_suffix(".tmp").replace(path)
    for name, payload in (("run_meta", metadata), ("summary", summary)):
        (directory / (name + ".json")).write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf-8")


# 将已经锁定的阈值应用于全量测试集。只按分差选取原回答，不读取答案得分来决定段数。
def replay(gold, groups, similarities, out, dashboard=None):
    policy = json.loads((out / "policy.json").read_text("utf8"))
    # [P1] 验证题负责选阈值，测试题只检验已确定的规则。题号集合必须分离，分数也要和测试题逐一对应。
    if set(policy["calibration_ids"]) & gold.keys() or similarities.keys() != gold.keys():
        raise ValueError("Invalid test split or similarity IDs")
    gaps = {}
    for q, row in similarities.items():
        ids = groups[TOP4][q]["retrieved_chunk_ids"]
        if (row["first"], row["fourth"]) != (ids[0], ids[3]):
            raise ValueError("Wrong ranking for " + q)
        gaps[q] = get_gap(row)
    # [P1] 每题按分差在已有的 Top1 和 Top4 答案中选一条。先核对首尾片段，防止把另一份排名的分差套进来。
    # 回放可以比较同批预测的得分，但没有重新调用生成模型，不能把脚本耗时报告为在线延迟。
    adaptive = choose(groups, gaps, policy["chosen_gap_delta"], gold)
    summary = compare(groups, adaptive, gold)
    with (out / "choices.jsonl").open("w", encoding="utf-8") as f:
        for q, r in adaptive.items():
            f.write(json.dumps({"question_id": q, "split": "holdout", "gap": gaps[q],
                                "selected": r["config"], "context_sha256": r["context_sha256"]}) + "\n")
    if dashboard:
        export_dashboard(dashboard, summary, groups, adaptive)
    return summary


# 解析命令行参数，校验 P1 记录，选择读取已有相似度或重新编码，然后执行阈值校准与回放。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=ASSETS)
    parser.add_argument("--output", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--dashboard", action="store_true", help="Write a local dashboard run under RAGAssets")
    parser.add_argument("--scores", type=Path, help="Replay previously computed E5 scores without model files")
    parser.add_argument("--pairs", type=Path, default=DEFAULT_DIR / "validation_pairs.jsonl",
                        help="Paired validation answers from generate_validation.py")
    args = parser.parse_args()
    validation = load_records(args.assets_dir / "data/cmrc2018/eval/validation.jsonl")
    gold, _, chunks, groups = records(args.assets_dir, (TOP1, TOP4))
    if len(validation) != 1023 or len(gold) != 3219:
        parser.error("Expected 1,023 validation questions and 3,219 test questions")
    check_split(validation, gold)
    pairs = load_records(args.pairs)
    # 策略只从验证题中选取。先把策略写入文件，再读测试分数，避免根据最终成绩反过来调阈值。
    policy, calibration = fit_policy(validation, pairs, chunks)
    args.output.mkdir(parents=True, exist_ok=True)
    # 先落盘锁定，再读取测试相似度。旧版从测试集抽出的 50 题现在也参与完整测试。
    write_json(args.output / "policy.json", policy)
    print("Locked validation threshold:", policy["chosen_gap_delta"], flush=True)
    path = args.scores or args.output / "similarities.jsonl"
    if not args.scores:
        temp = path.with_suffix(".tmp")
        with temp.open("w", encoding="utf-8") as f:
            for r in calculate_scores(args.assets_dir, gold, chunks, groups[TOP4]):
                f.write(json.dumps(r) + "\n")
        temp.replace(path)
    test = replay(gold, groups, load_records(path), args.output,
                  args.assets_dir / "experiments/p3-holdout" if args.dashboard else None)
    write_json(args.output / "summary.json", {"calibration": calibration, "holdout": test})
    print("Test EM:", test["hybrid_adaptive"]["exact_match_percent"])


if __name__ == "__main__":
    main()
