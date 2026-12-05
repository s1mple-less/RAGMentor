"""Frozen-set ablation runner: one variable per config, resumable per question.

Outputs per config: config.json, predictions.jsonl, metrics.json under
RAGAssets/experiments/<run-name>/. Re-running skips recorded question_ids.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from evaluate import evaluate, load_records
from rag.pipeline import PipelineConfig, RagPipeline

CONFIGS = {
    "no_rag": None,
    "vector_top4": PipelineConfig(retrieval="vector", top_k=4),
    "bm25_top4": PipelineConfig(retrieval="bm25", top_k=4),
    "hybrid_top4": PipelineConfig(retrieval="hybrid", top_k=4),
    "hybrid_diversify": PipelineConfig(retrieval="hybrid", top_k=4, rewrite_modes=["diversify"]),
    "hybrid_rerank": PipelineConfig(retrieval="hybrid", top_k=4, rerank=True),
    "full_pipeline": PipelineConfig(retrieval="hybrid", top_k=4, rerank=True, rewrite_modes=["diversify"]),
    "hybrid_top1": PipelineConfig(retrieval="hybrid", top_k=1),
    "hybrid_top8": PipelineConfig(retrieval="hybrid", top_k=8, candidates=16),
    "hybrid_chunk200": PipelineConfig(retrieval="hybrid", top_k=4, chunk_size=200, overlap=40),
    "hybrid_chunk800": PipelineConfig(retrieval="hybrid", top_k=4, chunk_size=800, overlap=160),
}


def run_config(name, config, pipeline_factory, questions, out_dir, gold_path):
    directory = out_dir / name
    directory.mkdir(parents=True, exist_ok=True)
    signature = config.signature() if config else "no-rag-fixed-prompt"
    config_path = directory / "config.json"
    record = {"name": name, "signature": signature,
              "config": config.__dict__ if config else None}
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        if previous["signature"] != signature:
            raise RuntimeError("Config changed for existing run: " + name)
    else:
        config_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    predictions_path = directory / "predictions.jsonl"
    done = set()
    if predictions_path.exists():
        done = {json.loads(line)["question_id"]
                for line in predictions_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    pipeline = None
    with predictions_path.open("a", encoding="utf-8") as out:
        for index, question in enumerate(questions, 1):
            if question["question_id"] in done:
                continue
            if name == "no_rag":
                if pipeline is None:
                    pipeline = RagPipeline.__new__(RagPipeline)
                    pipeline.config = PipelineConfig()
                result = pipeline.answer_without_rag(question["question"])
            else:
                if pipeline is None:
                    pipeline = pipeline_factory(config)
                result = pipeline.answer(question["question"])
            entry = {"question_id": question["question_id"], **result}
            out.write(json.dumps(entry, ensure_ascii=False) + "\n")
            out.flush()
            print("[{}] {}/{} {}".format(name, index, len(questions), question["question_id"]), flush=True)
    metrics = evaluate(load_records(gold_path), load_records(predictions_path), top_k=4)
    (directory / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[{}] EM {:.1f} F1 {:.1f} Hit@4 {}".format(
        name, metrics["exact_match_percent"], metrics["character_f1_percent"],
        metrics["retrieval_hit_at_k_percent"]), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets-dir", type=Path)
    parser.add_argument("--run-name", default="smoke50-ablation-v1")
    parser.add_argument("--knowledge", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--test-set", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--configs", nargs="*", choices=list(CONFIGS), default=list(CONFIGS))
    args = parser.parse_args()
    assets = (args.assets_dir or Path(__file__).resolve().parents[2] / "RAGAssets").resolve()
    data = assets / "data" / "cmrc2018"
    gold_path = data / "eval" / ("smoke_test.jsonl" if args.test_set == "smoke" else "test.jsonl")
    questions = [json.loads(line) for line in gold_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    out_dir = assets / "experiments" / args.run_name
    knowledge = data / "knowledge" / args.knowledge
    embedder = assets / "runtime" / "storage" / "models" / "MintplexLabs" / "multilingual-e5-small"
    reranker = assets / "models" / "reranker" / "bge-reranker-base"

    pipeline_cache = {}

    def factory(config):
        key = (config.chunk_size, config.overlap)
        if key not in pipeline_cache:
            pipeline_cache[key] = RagPipeline(knowledge, embedder, reranker, config)
        pipeline = pipeline_cache[key]
        pipeline.config = config
        return pipeline

    summary = {}
    started = time.time()
    for name in args.configs:
        summary[name] = run_config(name, CONFIGS[name], factory, questions, out_dir, gold_path)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Total minutes:", round((time.time() - started) / 60, 1))


if __name__ == "__main__":
    main()
