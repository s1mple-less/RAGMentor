"""在固定题集上执行消融实验，按方案控制变量，支持逐题断点续跑。

各方案在 RAGAssets/experiments/<运行名称>/ 下分别保存配置 config.json、
模型回答 predictions.jsonl 和指标 metrics.json。再次运行时跳过已有记录的题号。
"""

import argparse
from contextlib import contextmanager
import csv
import hashlib
import json
import os
import sys
import time
from urllib.error import URLError
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from p5.evaluate import evaluate, load_records
from p2.pipeline import MODEL, PipelineConfig, RagPipeline
from p6.prompts import GENERATION_PROMPT, NO_RAG_PROMPT

# [P1] 做消融时成对选择只差一个设置的配置。例如 hybrid_top4 对 hybrid_rerank 观察重排，
# 对 hybrid_top1 观察选段数量。hybrid_top8 还改了候选池大小，不能把差异全归给段数。
CONFIGS = {
    "no_rag": None,
    "vector_top4": PipelineConfig(retrieval="vector", top_k=4),
    "bm25_top4": PipelineConfig(retrieval="bm25", top_k=4),
    "hybrid_top4": PipelineConfig(retrieval="hybrid", top_k=4),
    "hybrid_diversify": PipelineConfig(retrieval="hybrid", top_k=4, rewrite_modes=["diversify"]),
    "hybrid_rerank": PipelineConfig(retrieval="hybrid", top_k=4, rerank=True),
    "full_pipeline": PipelineConfig(retrieval="hybrid", top_k=4, rerank=True, rewrite_modes=["diversify"]),
    "hybrid_top1": PipelineConfig(retrieval="hybrid", top_k=1),
    # 此名称对应 P1 已归档的 72% 对照，保留原参数及签名。98%、100% 在 compare_test_ratios.py 单独评估。
    "hybrid_selected": PipelineConfig(retrieval="hybrid", top_k=4, context_score_ratio=0.72),
    "hybrid_top8": PipelineConfig(retrieval="hybrid", top_k=8, candidates=16),
    "hybrid_chunk200": PipelineConfig(retrieval="hybrid", top_k=4, chunk_size=200, overlap=40),
    "hybrid_chunk800": PipelineConfig(retrieval="hybrid", top_k=4, chunk_size=800, overlap=160),
}


LEGACY_CONFIGS = [name for name in CONFIGS if name != "hybrid_selected"]


# 将 data 以 JSON 格式写入 path，先写临时文件再替换目标，减少中断留下的半成品。
def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def pipeline_sources():
    """检索索引与文档编码共同决定结果，续跑时两处源码都要核验。"""
    course = Path(__file__).resolve().parents[1]
    return [*(course / "p2").glob("*.py"), course / "p3/chunking.py", course / "p3/embedder.py",
            course / "p6/prompts.py"]


# 按文件名和内容校验本次运行的输入是否一致。
def fingerprint(paths):
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.name.encode("utf-8") + b"\0")
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        digest.update(b"\0")
    return digest.hexdigest()


# 在输出目录 directory 持有运行锁，防止多个进程同时写入同一批结果。
@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".run.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            acquire = msvcrt.locking
            lock_args = (lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            acquire = fcntl.flock
            lock_args = (lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            acquire(*lock_args)
        except OSError as error:
            raise RuntimeError("Another process is using " + str(directory)) from error
        yield


# 读取 path 中已有预测。续跑时才启用 recover，补齐末行换行符或截去中断产生的残缺末行。
def load_predictions(path, recover=False):
    if not path.exists():
        return {}
    if recover:
        with path.open("r+b") as target:
            data = target.read()
            if data and not data.endswith(b"\n"):
                start = data.rfind(b"\n") + 1
                try:
                    json.loads(data[start:].decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    target.truncate(start)
                    print("Discarded interrupted final line in " + str(path), flush=True)
                else:
                    target.write(b"\n")
    return load_records(path)


# 按方案名 name 判断是否评估检索，将 gold 与 predictions 对齐评分。details 可接收逐题结果，同时汇总平均耗时和段数。
def score_predictions(name, gold, predictions, details=None):
    metrics = evaluate(gold, predictions, top_k=4, details=details,
                       retrieval_available=name != "no_rag")
    metrics["mean_latency_seconds"] = (
        sum(row["latency_seconds"] for row in predictions.values()) / len(predictions)
        if predictions else None
    )
    metrics["mean_context_chunks"] = (
        sum(len(row["retrieved_chunk_ids"]) for row in predictions.values()) / len(predictions)
        if predictions else None
    )
    return metrics


# 把方案 name 的逐题得分和指标写到 directory。对照 gold 评估 predictions，并按需对留出题集 holdout 单独计分。
def score_config(directory, name, gold, predictions, holdout):
    details = []
    metrics = score_predictions(name, gold, predictions, details)
    with (directory / "scores.tmp").open("w", encoding="utf-8") as output:
        for row in details:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
    (directory / "scores.tmp").replace(directory / "scores.jsonl")
    write_json(directory / "metrics.json", metrics)
    print("[{}] scored {}/{} EM {:.1f} F1 {:.1f}".format(
        name, metrics["scored_questions"], len(gold),
        metrics["exact_match_percent"], metrics["character_f1_percent"]), flush=True)
    return metrics, (score_predictions(
        name, holdout, {key: value for key, value in predictions.items() if key in holdout},
    ) if holdout else None)


# 运行方案 name。config 控制检索，pipeline_factory 按需创建推理流程，questions 为待评测题集。
# out_dir 保存断点，holdout 为单独评估的子集，args 控制每批题数和是否只评分。
def run_config(name, config, pipeline_factory, questions, out_dir, holdout, args):
    directory = out_dir / name
    directory.mkdir(parents=True, exist_ok=True)
    signature = config.signature() if config else "no-rag-fixed-prompt"
    config_path = directory / "config.json"
    record = {"name": name, "signature": signature,
              "config": config.__dict__ if config else None}
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        # 同一方案目录只能续跑同一配置。切块、候选数、提示词之外的检索开关等设置变化时应另开批次。
        if previous["signature"] != signature:
            raise RuntimeError("Config changed for existing run: " + name)
    elif args.score_only:
        raise ValueError("No saved configuration to score: " + name)
    else:
        write_json(config_path, record)
    predictions_path = directory / "predictions.jsonl"
    predictions = load_predictions(predictions_path, recover=not args.score_only)
    if predictions.keys() - questions.keys():
        raise ValueError("Predictions contain unknown question IDs in " + name)
    if not args.score_only:
        # [P1] 以题号为断点，先去掉预测文件中已完成的题，再截取本轮额度。若有 100 题、已做 60 题、
        # batch_size=25，这轮最多新增 25 题，下轮剩 15 题。这里按题调用模型，批量指单次运行的题数上限。
        remaining = [row for key, row in questions.items() if key not in predictions]
        remaining = remaining[:args.batch_size]
        if remaining:
            pipeline = pipeline_factory(config)
            answer = pipeline.answer_without_rag if config is None else pipeline.answer
            with predictions_path.open("a", encoding="utf-8", newline="\n") as out:
                for question in remaining:
                    question_id = question["question_id"]
                    try:
                        result = answer(question["question"])
                    except (URLError, TimeoutError, ConnectionError) as error:
                        raise RuntimeError(
                            "{} {} failed; run the same command to retry".format(name, question_id)
                        ) from error
                    entry = {"question_id": question_id, **result}
                    out.write(json.dumps(entry, ensure_ascii=False) + "\n")
                    # 每题写成独立一行后刷新 Python 缓冲区，中断后可读回完整行。flush 本身不保证断电后数据已落盘。
                    out.flush()
                    predictions[question_id] = entry
                    print("[{}] {}/{} {}".format(
                        name, len(predictions), len(questions), question_id), flush=True)
    return score_config(directory, name, questions, predictions, holdout)


# 将 summary 中各方案的指标按相同列顺序写入 path，便于并排对比。
def write_comparison(path, summary):
    columns = ("total_questions", "prediction_records", "scored_questions", "missing_predictions",
               "exact_match_count", "exact_match_percent", "character_f1_percent",
               "retrieval_hit_at_k_percent", "mean_context_chunks", "mean_latency_seconds")
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=("config", *columns))
        writer.writeheader()
        for name, metrics in summary.items():
            writer.writerow({"config": name, **{key: metrics.get(key) for key in columns}})
    temporary.replace(path)


# 解析 argv，检查输入和运行配置，依次执行指定方案并汇总对照结果。
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets-dir", type=Path)
    parser.add_argument("--run-name", default="smoke50-ablation-v1")
    parser.add_argument("--knowledge", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--test-set", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=LEGACY_CONFIGS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--exclude-ids", type=Path)
    args = parser.parse_args(argv)
    if any(value is not None and value < 1 for value in (args.limit, args.batch_size)):
        parser.error("--limit and --batch-size must be positive")
    if args.run_name in ("", ".", "..") or Path(args.run_name).name != args.run_name:
        parser.error("--run-name must be a single directory name")
    assets = (args.assets_dir or Path(__file__).resolve().parents[3] / "RAGAssets").resolve()
    data = assets / "data" / "cmrc2018"
    gold_path = data / "eval" / ("smoke_test.jsonl" if args.test_set == "smoke" else "test.jsonl")
    questions = dict(list(load_records(gold_path).items())[:args.limit])
    excluded = ({line.strip() for line in args.exclude_ids.read_text(encoding="utf-8-sig").splitlines()
                 if line.strip()} if args.exclude_ids else set())
    if args.exclude_ids and (not excluded or not excluded < questions.keys()):
        parser.error("--exclude-ids must contain a nonempty proper subset of the selected question IDs")
    holdout = {key: value for key, value in questions.items() if key not in excluded} if excluded else {}
    out_dir = assets / "experiments" / args.run_name
    knowledge = data / "knowledge" / args.knowledge
    embedder = assets / "runtime" / "storage" / "models" / "MintplexLabs" / "multilingual-e5-small"
    reranker = assets / "models" / "reranker" / "bge-reranker-base"
    weights = assets / "models" / "gguf" / "qwen2.5-3b-instruct-q4_k_m.gguf"

    knowledge_files = list(knowledge.glob("*.txt"))
    if not args.score_only and any(name != "no_rag" for name in args.configs) and not knowledge_files:
        parser.error("No knowledge files in " + str(knowledge))
    selection = {"test_set": args.test_set, "limit": args.limit, "knowledge": args.knowledge,
                 "questions_sha256": hashlib.sha256(
                     json.dumps(questions, sort_keys=True).encode("utf-8")).hexdigest()}
    inputs = dict(selection)
    if not args.score_only:
        model_files = [weights, *embedder.rglob("*")]
        if any(CONFIGS[name] and CONFIGS[name].rerank for name in args.configs):
            if not reranker.is_dir():
                parser.error("Missing reranker files in " + str(reranker))
        model_files.extend(reranker.rglob("*"))
        inputs.update(
            knowledge_sha256=fingerprint(knowledge_files),
            models_sha256=fingerprint(p for p in model_files if p.is_file()
                                      and not p.name.endswith((".part", ".segment"))),
            model=MODEL, generation_prompt=GENERATION_PROMPT, no_rag_prompt=NO_RAG_PROMPT,
            pipeline_sha256=fingerprint(pipeline_sources()),
        )
    pipeline_cache = {}

    # 根据 config 创建或复用检索流程，减少重复加载知识库及模型的开销。
    def factory(config):
        if config is None:
            pipeline = RagPipeline.__new__(RagPipeline)
            pipeline.config = PipelineConfig()
            return pipeline
        key = (config.chunk_size, config.overlap, config.rerank)
        if key not in pipeline_cache:
            embedding = out_dir / "embeddings-{}-{}.npy".format(*key[:2])
            print("Preparing {} chunks for {} (cache {}).".format(
                config.chunk_size, args.knowledge, "found" if embedding.exists() else "new"), flush=True)
            pipeline_cache[key] = RagPipeline(knowledge, embedder, reranker if config.rerank else None,
                                              config, embedding_cache=embedding)
        pipeline = pipeline_cache[key]
        pipeline.config = config
        return pipeline

    started = time.time()
    with run_lock(out_dir):
        manifest_path = out_dir / "run.json"
        if manifest_path.is_file():
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
            # [P1] 同名实验要核对输入清单。生成时 rag 下的 Python 源文件按字节参与指纹，注释变化也会触发保护。
            if any(previous.get(key) != value for key, value in inputs.items()):
                parser.error("Run inputs changed; choose a new --run-name")
        elif args.score_only or any(out_dir.glob("*/predictions.jsonl")):
            parser.error("A matching run.json is required; for a new run choose a new --run-name")
        else:
            write_json(manifest_path, inputs)
        summary = {}
        holdout_summary = {}
        for name in dict.fromkeys(args.configs):
            metrics, holdout_metrics = run_config(
                name, CONFIGS[name], factory, questions, out_dir, holdout, args
            )
            summary[name] = metrics
            if holdout_metrics is not None:
                holdout_summary[name] = holdout_metrics
        write_json(out_dir / "summary.json", summary)
        write_comparison(out_dir / "comparison.csv", summary)
        # 另存排除指定题号后的指标，保留完整题集的汇总，方便核对两张表各自的分母。
        if holdout_summary:
            write_json(out_dir / "holdout.json", {"excluded_question_ids": sorted(excluded)})
            write_comparison(out_dir / "comparison_holdout.csv", holdout_summary)
    print("Total minutes:", round((time.time() - started) / 60, 1))


if __name__ == "__main__":
    main()
