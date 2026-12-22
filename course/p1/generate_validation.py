"""在全量知识库检索 1,023 道验证题，分别让本地 Qwen 根据一段、四段证据作答。"""
import argparse
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p5.evaluate import load_records
from p1.replay import ASSETS, digest
from p2 import pipeline
from p1.run_experiments import run_lock, write_json, fingerprint
from p1.step3_gap_analysis import TOP1, TOP4


# 对同一份 RRF 排名取前 k 段，保留实际输入指纹和片段编号，便于逐题核对。
def generate(question, selected, k, config):
    chunks = [item["chunk"] for item in selected[:k]]
    context = "\n\n".join("[{}] {}".format(c["source_id"], c["text"]) for c in chunks)
    prompt = pipeline.GENERATION_PROMPT.format(question=question, context=context)
    answer = pipeline._generate(prompt, config.max_tokens, config.temperature)
    return {"answer": answer.strip(), "context_sha256": digest(context),
            "retrieved_chunk_ids": [c["chunk_id"] for c in chunks],
            "retrieved_source_ids": list(dict.fromkeys(c["source_id"] for c in chunks))}


# 每道题只检索一次。首末段分数从矩阵补算，即使片段没有进入向量前 12 名也有真实分数。
def submit(pool, engine, record):
    question = record["question"]
    # 同一道题的两组输入必须取自同一份排名，因此只召回一次，分别截取首段和前四段。
    hits = engine.retrieve(question)["selected"]
    if len(hits) != 4:
        raise ValueError("Expected four candidates")
    query = pipeline.embed_query(engine.embedder, question)

    # hit 中的片段编号对应文档矩阵的一行，两个向量经过 L2 归一化后，点积即为余弦值。
    def cosine(hit):
        index = engine.vector.positions[hit["chunk"]["chunk_id"]]
        return float(engine.vector.matrix[index] @ query)

    meta = {"question_id": record["question_id"], "s1": cosine(hits[0]), "s4": cosine(hits[3])}
    return meta, {key: pool.submit(generate, question, hits, k, engine.config)
                  for key, k in [(TOP1, 1), (TOP4, 4)]}


# 两个回答都成功才写一行，避免续跑时把缺半组的记录当作完整样本。
def save_pair(out, pair):
    meta, jobs = pair
    meta.update({key: job.result() for key, job in jobs.items()})
    out.write(json.dumps(meta, ensure_ascii=False) + "\n")
    out.flush()


# --port 对应本地 llama-server 端口，--workers 控制并发请求数，每两次生成组成一条完整记录。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=ASSETS)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    root = args.assets_dir.resolve()
    data = root / "data/cmrc2018"
    validation = data / "eval/validation.jsonl"
    gold = load_records(validation)
    if len(gold) != 1023 or args.workers < 1 or not 1 <= args.port <= 65535:
        parser.error("Check validation size, workers and port")
    pipeline.LLM_URL = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    kb = data / "knowledge/full"
    folder = root / "experiments/p3-val1023"
    config = pipeline.PipelineConfig()
    with run_lock(folder):
        path = folder / "pairs.jsonl"
        manifest = folder / "inputs.json"
        model = root / "models/gguf/qwen2.5-3b-instruct-q4_k_m.gguf"
        inputs = {"validation": fingerprint([validation]), "model": model.name,
                  "config": vars(config), "prompt": pipeline.GENERATION_PROMPT,
                  "knowledge": fingerprint(kb.glob("*.txt"))}
        if manifest.exists() and json.loads(manifest.read_text("utf8")) != inputs:
            raise ValueError("Validation inputs changed")
        write_json(manifest, inputs)
        done = load_records(path) if path.exists() else {}
        if done.keys() - gold.keys():
            raise ValueError("Unknown validation IDs")
        if len(done) == len(gold):
            return
        engine = pipeline.RagPipeline(kb, root / "runtime/storage/models/MintplexLabs/multilingual-e5-small",
                                      config=config, index_dir=root / "runtime/e5-cache")
        # 把尚未写出的任务按提交顺序排队。并发量由 workers 限制，队列满时等待最早一对，保持输出顺序稳定。
        pending = deque()
        with path.open("a", encoding="utf8") as out, ThreadPoolExecutor(args.workers) as pool:
            for qid, record in gold.items():
                if qid in done:
                    continue
                pending.append(submit(pool, engine, record))
                if len(pending) >= args.workers * 2:
                    save_pair(out, pending.popleft())
            for pair in pending:
                save_pair(out, pair)
        print("Completed", len(load_records(path)), "validation pairs")


if __name__ == "__main__":
    main()
