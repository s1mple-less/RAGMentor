"""[P1] 读取已校准的分差策略，调用模型重新生成回答。默认排除校准题号，独立验证集方案下保留全部测试题。"""
import argparse
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p5.evaluate import load_records
from p1.replay import ASSETS
from p2 import pipeline as pipeline_module
from p2.pipeline import PipelineConfig, RagPipeline
from p1.run_experiments import fingerprint, pipeline_sources, run_config, run_lock, write_comparison, write_json
from p1.step3_gap_analysis import DEFAULT_DIR, TOP1, TOP4


# 从 gold 排除校准题号 excluded。新策略的验证题与测试题无交集，include_smoke 仅用于兼容旧版划分。
def split_questions(gold, excluded, include_smoke=False):
    if not gold:
        raise ValueError("Empty question set")
    if include_smoke:
        return gold
    selected = {k: v for k, v in gold.items() if k not in excluded}
    if not selected:
        raise ValueError("No held-out questions")
    return selected


# 读取已锁定的阈值和实验参数，按选段策略实际调用生成模型并保存回答。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=ASSETS)
    parser.add_argument("--policy", type=Path, default=DEFAULT_DIR / "policy.json")
    parser.add_argument("--gold", type=Path)
    parser.add_argument("--model-port", type=int, default=8080, help="Loopback llama-server port")
    parser.add_argument("--include-smoke", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--configs", default="hybrid_adaptive")
    parser.add_argument("--batch-size", type=int, help="Maximum new answers per group this invocation")
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("Choose a positive batch size")
    if not 1 <= args.model_port <= 65535:
        parser.error("Invalid loopback model port")
    pipeline_module.LLM_URL = f"http://127.0.0.1:{args.model_port}/v1/chat/completions"
    args.score_only = False
    policy = json.loads(args.policy.read_text("utf-8"))
    # [P1] 全量生成沿用已锁定的阈值。固定 Top1、固定 Top4 与自适应策略共用题源和知识库，逐题真正生成。
    # 最终分母看筛选后的 questions 数量，并核实预测是否齐全，尤其要留意 include_smoke 和自定义题集。
    delta = policy["chosen_gap_delta"]
    configs = {TOP1: PipelineConfig(top_k=1), TOP4: PipelineConfig(top_k=4),
               "hybrid_adaptive": PipelineConfig(top_k=4, adaptive_gap_delta=delta)}
    names = list(dict.fromkeys(args.configs.split(",")))
    if not set(names) <= configs.keys() or not 0 < delta <= 2:
        parser.error("Invalid config or threshold")
    assets = args.assets_dir
    data = assets / "data/cmrc2018"
    gold_path = args.gold or data / "eval/test.jsonl"
    questions = split_questions(load_records(gold_path), set(policy["calibration_ids"]), args.include_smoke)
    out = args.output or assets / "experiments/p3-generation"
    kb = data / "knowledge/full"
    embedder = assets / "runtime/storage/models/MintplexLabs/multilingual-e5-small"
    manifest = {"gold": fingerprint([gold_path]), "policy": fingerprint([args.policy]),
                "knowledge": fingerprint(kb.glob("*.txt")), "configs": names,
                "include_smoke": args.include_smoke, "count": len(questions),
                "model_port": args.model_port, "pipeline": fingerprint(pipeline_sources())}
    pipeline = None

    # 按本次 config 创建问答流程，供批量生成函数调用。
    def factory(config):
        nonlocal pipeline
        if pipeline is None:
            pipeline = RagPipeline(kb, embedder, config=config, index_dir=assets / "runtime/e5-cache")
        pipeline.config = config
        return pipeline

    with run_lock(out):
        run = out / "run.json"
        if run.exists() and json.loads(run.read_text("utf-8")) != manifest:
            parser.error("Inputs changed. Use a different --output directory.")
        write_json(run, manifest)
        summary = {}
        for name in names:
            summary[name], _ = run_config(name, configs[name], factory, questions, out, {}, args)
        write_json(out / "summary.json", summary)
        write_comparison(out / "comparison.csv", summary)


if __name__ == "__main__":
    main()
