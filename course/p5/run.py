"""[P5] 在小型知识库上调用本地模型，对照项目和官方评分结果，检查拒答行为，并替换证据以诊断错题。"""

import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import sys

COURSE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COURSE))

from p5.evaluate import character_f1, load_records, normalize
import p2.pipeline as pipeline_module
from p2.pipeline import PipelineConfig, RagPipeline, _generate
from p6.prompts import GENERATION_PROMPT, NO_CONTEXT_ANSWER

# 这三道题来自评分和拒答实验后的人工复核。
CASE_IDS = ("DEV_1618_QUERY_3", "DEV_1117_QUERY_3", "DEV_1036_QUERY_0")


# 将数据 data 保存到指定路径 path，供后续核查。
def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# 从 checkout 指向的官方仓库加载评分脚本，先核对内容摘要，确保使用指定版本。
def load_official(checkout):
    path = checkout / "baseline" / "cmrc2018_evaluate.py"
    expected = "c14090c77e22531e58b8170952b74d6ebe6e11f4a605e7feba6e56a7caa2735c"
    content = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError("Expected the official CMRC2018 scorer from c0eb1b6")
    spec = importlib.util.spec_from_file_location("cmrc2018_evaluate", path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    scorer.mixed_segmentation("CMRC 2018", rm_punc=True)
    return scorer


# 用项目规则和官方评分器 official 分别比较参考答案 refs 与预测 answer，返回两套 EM 和 F1。
def score(refs, answer, official):
    return {
        # [P5] 实例见 p5/results/predictions.jsonl 的 DEV_107_QUERY_0。参考“田径”，预测“田径运动员”。
        # 命中 2 字，P=2/5、R=2/2，所以 F1=4/7≈0.5714，EM=0。多出的“运动员”影响精确率。
        # [P5] 保持预测和参考答案一致，只换评分器。项目用字符计数，调换字序也可能得到满分 F1。
        # 官方实现会单独处理分词与连续匹配，所以把原始字符串交给它，避免提前套用项目的清洗规则。
        "project_em": int(any(normalize(answer) == normalize(ref) for ref in refs)),
        "project_f1": max(character_f1(answer, ref) for ref in refs),
        "official_em": official.calc_em_score(refs, answer),
        "official_f1": official.calc_f1_score(refs, answer),
    }


# 根据问题分组 group 判断 answer 是否恰当拒答。库外题和库内题对拒答的判定相反。
def verdict(answer, group):
    if not normalize(answer):
        return "empty"
    # [P5] 库外题期待拒答，库内题检查是否误拒。空输出单独记录。这里要求规范化后匹配固定拒答语，
    # 换一种措辞可能识别不到。库内的 answered 只说明给了回答，正确性还要另算。
    refused = normalize(answer) == normalize(NO_CONTEXT_ANSWER)
    if group == "out":
        return "correct_refusal" if refused else "unsupported_answer"
    return "false_refusal" if refused else "answered"


# 统计 rows 中指标 metric 的两套评分均值、相差的百分点及逐题高低分布。
def delta_summary(rows, metric):
    project = [row["scores"]["project_" + metric] for row in rows]
    official = [row["scores"]["official_" + metric] for row in rows]
    differences = [round(b - a, 10) for a, b in zip(project, official)]
    return {
        "project_percent": 100 * sum(project) / len(rows),
        "official_percent": 100 * sum(official) / len(rows),
        "official_minus_project_pp": 100 * sum(differences) / len(rows),
        "official_lower": sum(value < 0 for value in differences),
        "same": differences.count(0),
        "official_higher": sum(value > 0 for value in differences),
    }


# 复查库内记录 inside 的典型案例。by_id 提供片段索引，official 提供官方评分，config 指定实验配置。
def investigate(inside, by_id, official, config):
    indexed = {row["question_id"]: row for row in inside}
    cases = []
    for question_id in CASE_IDS:
        row = indexed[question_id]
        selected = [by_id[key] for key in row["retrieved_chunk_ids"]]
        # [P5] 对同一问题换入含参考答案的正确来源片段再问一次。若答对，优先检查原来是否漏检或夹杂干扰段。
        # 若仍错，再检查生成和评分。这个诊断使用了标准答案来找证据，不能当作系统正常检索的成绩。
        evidence = next(
            chunk for chunk in by_id.values()
            if chunk["source_id"] in row["source_ids"] and any(
                normalize(ref) in normalize(chunk["text"]) for ref in row["answers"]
            )
        )
        context = "[{}] {}".format(evidence["source_id"], evidence["text"])
        prompt = GENERATION_PROMPT.format(context=context, question=row["question"])
        oracle = _generate(prompt, config.max_tokens, config.temperature)
        cases.append({
            **row,
            "retrieved_chunks": selected,
            "gold_chunk": evidence,
            "gold_chunk_answer": oracle,
            "gold_chunk_scores": score(row["answers"], oracle, official),
        })
    return cases


# 在小规模知识库上运行问答，分别检查评分差异、库内错误拒答和库外无依据回答。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    pipeline_module.LLM_URL = "http://127.0.0.1:{}/v1/chat/completions".format(args.port)
    assets = args.assets
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    data = assets / "data" / "cmrc2018"
    gold = load_records(data / "eval" / "smoke_test.jsonl")
    outside = load_records(Path(__file__).with_name("out_of_kb.jsonl"))
    if len(gold) != 50 or len(outside) != 30:
        parser.error("Expected the frozen 50-question smoke set and 30 out-of-library questions")
    controls = set(random.Random(505).sample(sorted(gold), 30))
    raw = assets / "sources" / "cmrc2018"
    official = load_official(raw)
    knowledge = data / "knowledge" / "smoke"
    corpus = [normalize(path.read_text(encoding="utf-8")) for path in knowledge.glob("*.txt")]
    if len(corpus) != 148:
        parser.error("Expected the frozen 148-document smoke library")
    for row in outside.values():
        anchor = normalize(row["anchor"])
        if not anchor or any(anchor in document for document in corpus):
            parser.error("Out-of-library anchor needs review: " + row["question_id"])
    config = PipelineConfig(temperature=0.0, top_k=1)
    embedder = assets / "runtime/storage/models/MintplexLabs/multilingual-e5-small"
    pipeline = RagPipeline(knowledge, embedder, config=config)
    by_id = {chunk["chunk_id"]: chunk for chunk in pipeline.chunks}
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    models = json.loads((assets / "models" / "manifest.json").read_text(encoding="utf-8"))
    inside_rows, outside_rows = [], []
    # 新批次使用独立文件，避免把另一轮的预测混进本次统计。
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for group, rows, results in (
            ("in", gold, inside_rows), ("out", outside, outside_rows)
        ):
            for question_id, question in rows.items():
                prediction = pipeline.answer(question["question"])
                row = {
                    **question, **prediction, "group": group,
                    "control": question_id in controls,
                    "verdict": verdict(prediction["answer"], group),
                }
                if group == "in":
                    row["scores"] = score(row["answers"], row["answer"], official)
                results.append(row)
                print(json.dumps(row, ensure_ascii=False), file=file, flush=True)
                print(group, len(results), question_id, flush=True)

    official_gold = [{"qas": [
        {"query_id": key, "answers": row["answers"]} for key, row in gold.items()
    ]}]
    official_predictions = {row["question_id"]: row["answer"] for row in inside_rows}
    official_f1, official_em, total, missing = official.evaluate(official_gold, official_predictions)
    em, f1 = (delta_summary(inside_rows, metric) for metric in ("em", "f1"))
    assert total == len(gold) and missing == 0
    assert abs(official_f1 - f1["official_percent"]) < 1e-9
    assert abs(official_em - em["official_percent"]) < 1e-9
    summary = {
        "data_fingerprint": manifest["run_fingerprint"],
        "cmrc_commit": manifest["source_commit"],
        "model_sha256": models["llm"]["sha256"],
        "embedder_revision": models["embedding"]["huggingface_revision"],
        "config": vars(config),
        "documents": len(corpus),
        "chunks": len(by_id),
        "score_questions": len(inside_rows),
        "em": em, "f1": f1,
        "refusal": {
            "out_of_library": dict(Counter(row["verdict"] for row in outside_rows)),
            "in_library_controls": dict(Counter(row["verdict"] for row in inside_rows if row["control"])),
            "all_in_library": dict(Counter(row["verdict"] for row in inside_rows)),
            "out_by_category": {
                category: dict(Counter(row["verdict"] for row in outside_rows if row["category"] == category))
                for category in sorted({row["category"] for row in outside_rows})
            },
            "control_ids": sorted(controls),
        },
    }
    save(output / "summary.json", summary)
    save(output / "case_runs.json", investigate(inside_rows, by_id, official, config))


if __name__ == "__main__":
    main()
