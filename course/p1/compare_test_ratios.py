"""复核 3,219 道测试题。先用 --retrieve 还原排名，再用 --generate 补齐回答，最后不带参数离线评分。

五组完全匹配题数及字符 F1（本次保存的回答，按项目口径逐题评分）：
原 72% 为 743 题、61.92%，98% 为 982 题、67.13%，100% 为 1,022 题、67.24%。
固定 Top1 为 1,008 题、66.40%，第一段减第四段余弦分差阈值 0.01 为 993 题、66.56%。
100% 仍有 233 题保留并列首段。相对固定 Top1，25 题由错变对，11 题由对变错。
同一题相同片段优先复用固定段数的回答，两档合计新增 893 次生成。不能据此比较在线时延。
"""
import argparse
import sys
import json
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p1.replay import ASSETS, RESULTS, records, digest
from p1.ratio_analysis import count_kept, save
from p1.generate_validation import generate
from p2 import pipeline
from p1.run_experiments import write_json, run_lock
from p5.evaluate import load_records, normalize, character_f1
from p1.step3_gap_analysis import TOP1, TOP4, DEFAULT_DIR, choose, get_gap, score

# 验证集 15 档里，98% 的字符 F1 最高，100% 的完全匹配率最高。72% 保留为原始对照。
RATIOS = (.98, 1.0)
BASE = "hybrid_selected"
RANKS = DEFAULT_DIR / "test_rrf.jsonl"
ANSWERS = DEFAULT_DIR / "test_ratio_answers.jsonl"


def retrieve(gold, groups):
    """用原始问题和全库复算融合分，逐题校验 P1 的前四段及 72% 所选片段。"""
    engine = pipeline.RagPipeline(ASSETS / "data/cmrc2018/knowledge/full",
        ASSETS / "runtime/storage/models/MintplexLabs/multilingual-e5-small",
        index_dir=ASSETS / "runtime/e5-cache")
    done = load_records(RANKS) if RANKS.exists() else {}
    with RANKS.open("a", encoding="utf8") as out:
        for qid, target in gold.items():
            if qid in done:
                continue
            hits = engine.retrieve(target["question"])["selected"]
            ids = [h["chunk"]["chunk_id"] for h in hits]
            scores = [h["rrf_score"] for h in hits]
            if (ids != groups[TOP4][qid]["retrieved_chunk_ids"] or
                    ids[:count_kept(scores, .72)] != groups[BASE][qid]["retrieved_chunk_ids"]):
                raise ValueError("P1 ranking mismatch " + qid)
            print(json.dumps(dict(question_id=qid, rrf=scores, ids=ids)), file=out, flush=True)


def compare(args, gold, chunks, groups):
    """按题号和段数复用历史输出。先取固定 Top1、Top4，再取 72% 已有的两段或三段回答。"""
    ranks = load_records(RANKS)
    if ranks.keys() != gold.keys():
        raise ValueError("Incomplete rankings")
    cache, pending = {}, {}
    for qid, rank in ranks.items():
        ids, scores = rank["ids"], rank["rrf"]
        if ids != groups[TOP4][qid]["retrieved_chunk_ids"] or len(scores) != 4:
            raise ValueError(qid)
        size = count_kept(scores, .72)
        cache[qid] = {size: groups[BASE][qid], 1: groups[TOP1][qid], 4: groups[TOP4][qid]}
        verify(groups[BASE][qid], ids[:size], chunks)
        needed = {count_kept(scores, r) for r in RATIOS} - cache[qid].keys()
        if needed:
            pending[qid] = sorted(needed)
    print("Additional prompts:", sum(map(len, pending.values())), flush=True)
    if args.generate:
        pipeline.LLM_URL = f"http://127.0.0.1:{args.port}/v1/chat/completions"
        with run_lock(ASSETS / "experiments/p3-ratio3219"):
            done = load_records(ANSWERS) if ANSWERS.exists() else {}
            with ANSWERS.open("a", encoding="utf8") as out, ThreadPoolExecutor(args.workers) as pool:
                jobs = []
                for qid, sizes in pending.items():
                    if qid in done:
                        continue
                    rank = ranks[qid]
                    hits = [{"chunk": {"chunk_id": i, "source_id": i.rsplit("#", 1)[0],
                                       "text": chunks[i]}} for i in rank["ids"]]
                    tasks = {str(k): pool.submit(generate, gold[qid]["question"], hits, k,
                                                pipeline.PipelineConfig()) for k in sizes}
                    jobs.append((qid, rank["rrf"], tasks))
                for job in jobs:
                    save(out, job)
        return
    summarize_test(gold, groups, ranks, cache, pending, chunks, args.question)


def verify(pred, ids, chunks):
    """核对片段顺序、来源及实际送给生成模型的文本，防止复用不同的上下文。"""
    # 片段号形如“来源#序号”。从右侧只切一次，避免原始来源名称含有相同符号时被截断。
    sources = [i.rsplit("#", 1)[0] for i in ids]
    context = "\n\n".join(f"[{s}] {chunks[i]}" for s, i in zip(sources, ids))
    if (pred["retrieved_chunk_ids"] != ids or pred["context_sha256"] != digest(context)
            or pred["retrieved_source_ids"] != list(dict.fromkeys(sources))):
        raise ValueError("Context mismatch " + str(ids))


def metrics(gold, group, baseline):
    """对所有策略使用相同分母。字符 P、R 分别按题平均，多参考答案取字符 F1 最高者。"""
    summary = score(group, gold)
    counts = Counter()
    precision = recall = 0.0
    gained = lost = refusals = hit = 0
    for qid, target in gold.items():
        pred = group[qid]
        answer = pred["answer"]
        ref = max(target["answers"], key=lambda x: character_f1(answer, x))
        p, r = normalize(answer), normalize(ref)
        # 先按每个字符在两边出现次数的较小值求和。例如“人人”和“人员”只重合一个“人”。
        common = sum((Counter(p) & Counter(r)).values())
        precision += common / len(p) if p else 0
        recall += common / len(r) if r else 0
        counts[len(pred["retrieved_chunk_ids"])] += 1
        hit += bool(set(pred["retrieved_source_ids"]) & set(target["source_ids"]))
        refusals += "知识库中没有足够资料" in answer
        # 每题和固定 Top1 比较，分别保留增加、减少的完全匹配题数。
        correct = any(p == normalize(x) for x in target["answers"])
        previous = baseline[qid]["exact_match"]
        gained += correct and not previous
        lost += previous and not correct
    # 把逐题得失与总分交叉核对。新方案答对数应等于基线答对数加上改对数，再减去改错数。
    if summary["exact_match_count"] != sum(x["exact_match"] for x in baseline.values()) + gained - lost:
        raise ValueError("EM reconciliation failed")
    summary.update(precision_sum=precision, recall_sum=recall, refusals=refusals, hits=hit,
                   counts=[counts[k] for k in range(1, 5)], gained=gained, lost=lost)
    return summary


def summarize_test(gold, groups, ranks, cache, pending, chunks, question):
    """只评估预先选定的两档比例。首段与第四段的余弦分差阈值沿用独立验证集锁定值。"""
    extra = load_records(ANSWERS)
    # 只补跑缺少对应答案的题。漏一题或混入其他批次的题都会破坏同题对照。
    if extra.keys() != pending.keys():
        raise ValueError("Missing or unexpected test answers")
    for qid, row in extra.items():
        if row["rrf"] != ranks[qid]["rrf"] or sorted(map(int, row["answers"])) != pending[qid]:
            raise ValueError(qid)
        for k, pred in row["answers"].items():
            verify(pred, ranks[qid]["ids"][:int(k)], chunks)
            cache[qid][int(k)] = pred

    policy = json.loads((DEFAULT_DIR / "policy.json").read_text("utf8"))
    delta = policy["chosen_gap_delta"]
    similarities = load_records(DEFAULT_DIR / "similarities.jsonl")
    choices = load_records(DEFAULT_DIR / "choices.jsonl")
    if delta != .01 or similarities.keys() != gold.keys() or choices.keys() != gold.keys():
        raise ValueError("Unexpected cosine policy or split")
    adaptive = choose(groups, {q: get_gap(x) for q, x in similarities.items()}, delta, gold)
    for qid, pred in adaptive.items():
        if choices[qid]["context_sha256"] != pred["context_sha256"]:
            raise ValueError("Cosine replay mismatch " + qid)

    strategies = {"ratio72": groups[BASE]}
    for ratio in RATIOS:
        strategies[f"ratio{round(100*ratio)}"] = {
            q: cache[q][count_kept(ranks[q]["rrf"], ratio)] for q in gold}
    strategies.update(top1=groups[TOP1], gap=adaptive)
    # 课堂演示可用 --question DEV_0_QUERY_0 核对同一道题的得分、选段和回答，无需启动模型。
    if question is not None:
        target = gold[question]
        print(target["question"], "参考答案", target["answers"])
        print("四段 RRF 得分", ranks[question]["rrf"], "余弦分差", get_gap(similarities[question]))
        for key, group in strategies.items():
            pred = group[question]
            print(key, len(pred["retrieved_chunk_ids"]), "段", pred["answer"])
        return
    results = {key: metrics(gold, group, groups[TOP1]) for key, group in strategies.items()}
    write_json(DEFAULT_DIR / "test_ratio_summary.json", {
        "method": "逐题重算 RRF 排名，固定 Top1、Top4 与原 72% 沿用 P1 记录。新策略复用相同上下文，缺失组合用 Qwen 补跑。",
        "gap_delta": delta, "new_prompts": sum(map(len, pending.values())), "results": results})
    for key, x in results.items():
        print(key, x["exact_match_count"], x["character_f1_percent"], x["counts"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", help="离线查看一个测试题号对应的五组回答")
    parser.add_argument("--retrieve", action="store_true", help="用全库重新检索并保存前四段的分数")
    parser.add_argument("--generate", action="store_true", help="只补跑已有记录未覆盖的片段组合")
    parser.add_argument("--port", type=int, default=8080, help="本机 llama-server 端口")
    parser.add_argument("--workers", type=int, default=8, help="最大并行生成请求数")
    args = parser.parse_args()
    gold, _, chunks, groups = records(ASSETS, [TOP1, TOP4])
    with (RESULTS / "results.jsonl").open(encoding="utf8") as f:
        rows = [x for x in map(json.loads, f) if x["config"] == BASE]
    groups[BASE] = {x["question_id"]: x for x in rows}
    if len(gold) != 3219 or len(rows) != len(gold) or groups[BASE].keys() != gold.keys():
        raise ValueError("Incomplete P1 test set")
    if args.retrieve:
        retrieve(gold, groups)
        return
    compare(args, gold, chunks, groups)


if __name__ == "__main__":
    main()
