"""在独立验证集比较 RRF 分数比例。对相同题号、相同片段组合只推理一次。"""
import argparse
import sys
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p5.evaluate import load_records, normalize, character_f1
from p1.generate_validation import generate
from p1.replay import ASSETS, digest
from p2 import pipeline
from p1.run_experiments import run_lock, write_json
from p1.step3_gap_analysis import TOP1, TOP4, DEFAULT_DIR, validation_inputs, score

# 比例作用于 RRF 融合分，不是 E5 余弦值。0.72 是原系统的对照配置。
# 在 1,023 题中，0.98 的字符 F1 最高，1.0 的 EM 最高。两档都交给 compare_test_ratios.py 测试。
RATIOS = (.40, .45, .50, .55, .60, .65, .70, .72, .75, .80, .85, .90, .95, .98, 1.0)


def count_kept(scores, ratio):
    """scores 是按融合分降序的四个分数。保留等于边界的片段，首段并列时 100% 也能留下多段。"""
    return sum(s >= scores[0] * ratio for s in scores)


def extra_answers(engine, question, pair, pool):
    """按原问题重新检索，核对四段编号。仅为候选比例实际需要的两段、三段上下文补做生成。"""
    hits = engine.retrieve(question)["selected"]
    if [hit["chunk"]["chunk_id"] for hit in hits] != pair[TOP4]["retrieved_chunk_ids"]:
        raise ValueError("RRF order changed: " + pair["question_id"])
    scores = [hit["rrf_score"] for hit in hits]
    # 多个比例可能保留相同数量的片段，先用集合去重。已有首段和四段答案，只需补两段或三段。
    sizes = {count_kept(scores, r) for r in RATIOS} - {1, 4}
    jobs = {str(k): pool.submit(generate, question, hits, k, engine.config) for k in sorted(sizes)}
    return pair["question_id"], scores, jobs


def save(out, entry):
    """按题保存分数和新回答，补跑时能跳过已完成的记录。"""
    qid, scores, jobs = entry
    row = {"question_id": qid, "rrf": scores, "answers": {k: job.result() for k, job in jobs.items()}}
    out.write(json.dumps(row, ensure_ascii=False) + "\n")
    out.flush()


def summarize(gold, pairs, extra):
    """按相同题集复用已生成的回答，按题平均字符精确率、召回率与 F1，统计每种输入段数。"""
    if not gold.keys() == pairs.keys() == extra.keys():
        raise ValueError("Incomplete experiment")
    trials = []
    for ratio in RATIOS:
        group, counts = {}, Counter()
        precision = recall = 0.0
        for qid, target in gold.items():
            row = extra[qid]
            # 例如融合分为 [0.03, 0.03, 0.02, 0.01]，比例为 1 时两段并列最高，都会保留。
            k = count_kept(row["rrf"], ratio)
            counts[k] += 1
            pred = pairs[qid][{1: TOP1, 4: TOP4}[k]] if k in (1, 4) else row["answers"][str(k)]
            if pred["retrieved_chunk_ids"] != pairs[qid][TOP4]["retrieved_chunk_ids"][:k]:
                raise ValueError("Context mismatch: " + qid)
            group[qid] = pred
            answer = pred["answer"]
            ref = max(target["answers"], key=lambda x: character_f1(answer, x))
            p, r = normalize(answer), normalize(ref)
            shared = sum((Counter(p) & Counter(r)).values())
            precision += shared / len(p) if p else 0
            recall += shared / len(r) if r else 0
        trials.append({"ratio": ratio, "counts": [counts[i] for i in range(1, 5)],
                       "precision": precision / len(gold), "recall": recall / len(gold),
                       **score(group, gold)})
    return trials


def main():
    """--generate 开启真实检索与补充推理，默认只用已保存的验证集记录复算。"""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--output", type=Path, default=DEFAULT_DIR)
    args = ap.parse_args()
    data = ASSETS / "data/cmrc2018"
    gold = load_records(data / "eval/validation.jsonl")
    pairs = load_records(DEFAULT_DIR / "validation_pairs.jsonl")
    policy = json.loads((DEFAULT_DIR / "policy.json").read_text("utf8"))
    if (len(gold) != 1023 or digest(json.dumps(pairs, sort_keys=True)) != policy["pairs_sha256"]
            or digest(json.dumps(gold, sort_keys=True)) != policy["validation_sha256"]):
        raise ValueError("Wrong validation version")
    path = args.output / "ratio_answers.jsonl"
    if args.generate:
        pipeline.LLM_URL = f"http://127.0.0.1:{args.port}/v1/chat/completions"
        engine = pipeline.RagPipeline(data / "knowledge/full",
            ASSETS / "runtime/storage/models/MintplexLabs/multilingual-e5-small", index_dir=ASSETS / "runtime/e5-cache")
        validation_inputs(gold, pairs, {c["chunk_id"]: c["text"] for c in engine.chunks})
        with run_lock(ASSETS / "experiments/p3-ratio1023"):
            done = load_records(path) if path.exists() else {}
            pending = deque()
            with path.open("a", encoding="utf8") as out, ThreadPoolExecutor(args.workers) as pool:
                for qid, target in gold.items():
                    if qid not in done:
                        pending.append(extra_answers(engine, target["question"], pairs[qid], pool))
                        if len(pending) >= 4 * args.workers:
                            save(out, pending.popleft())
                for entry in pending:
                    save(out, entry)
    trials = summarize(gold, pairs, load_records(path))
    best = max(trials, key=lambda t: (t["exact_match_count"], t["character_f1_percent"], -t["mean_chunks"]))
    write_json(args.output / "ratio_summary.json", {"best_ratio": best["ratio"], "trials": trials})
    print("Best validation ratio", best["ratio"], "EM", best["exact_match_percent"])


if __name__ == "__main__":
    main()
