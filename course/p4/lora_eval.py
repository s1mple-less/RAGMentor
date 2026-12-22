"""[P4] 用同一批未参与训练的问题和同一份检索材料，依次生成基座与加载 LoRA 后的回答，交给 P1 配对评分。"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p5.evaluate import load_records
from p1.lora_comparison import compare, export_dashboard
from p1.replay import ASSETS, records, digest


# 从 assets 还原 strategy 对应的检索上下文，排除与训练题号或来源重合的样本，返回固定的 50 道配对题。
def prepare(assets, strategy):
    gold, smoke, _, groups = records(assets, (strategy,))
    training = load_records(assets / "data/cmrc2018/eval/train_sft.jsonl")
    seen = {r["source_id"] for r in training.values()}
    rows = []
    for qid in sorted(smoke):
        q = gold[qid]
        if qid in training or seen.intersection(q["source_ids"]):
            raise ValueError("Question or reference document overlaps training: " + qid)
        r = groups[strategy][qid]
        rows.append({"question_id": qid, "answers": q["answers"], "question": q["question"],
                     "context": r["context"], "context_sha256": r["context_sha256"],
                     "retrieved_chunk_ids": r["retrieved_chunk_ids"],
                     "retrieved_source_ids": r["retrieved_source_ids"], "source_ids": q["source_ids"]})
    if len(rows) != 50:
        raise ValueError("Expected the 50 frozen questions")
    return rows


def generate(rows, model_dir, adapter, output):
    from p6.prompts import GENERATION_PROMPT
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    if sys.platform == "win32":
        import transformers.modeling_utils as _mu
        if hasattr(_mu, "caching_allocator_warmup"):
            _mu.caching_allocator_warmup = lambda *a, **kw: None

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
             quantization_config=quant, device_map={"": 0}, torch_dtype=torch.bfloat16)
    # 先把同一批问题和证据编码一次，基座与适配器两轮复用完全相同的输入，隔离检索造成的差异。
    prompts = []
    for r in rows:
        text = GENERATION_PROMPT.format(**r)
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                               tokenize=False, add_generation_prompt=True)
        prompts.append(tokenizer(prompt, return_tensors="pt", add_special_tokens=False))
    for name in ("base", "lora"):
        if name == "lora":
            # [P4] 第一轮已经测完冻结基座。这里按适配器配置找到目标层并加载训练好的 A、B，复用同一基座。
            # 适配器只提供增量，单独加载它没有完整模型的词表和主干权重。
            model = PeftModel.from_pretrained(model, str(adapter), local_files_only=True)
        model.eval()
        path = output / ("predictions_" + name + ".jsonl")
        with torch.inference_mode(), path.open("w", encoding="utf-8") as f:
            for r, inputs in zip(rows, prompts):
                ids = inputs.to(model.device)
                # 禁用随机采样，最多生成 64 个新词元，减少抽样随机性对两组比较的影响。
                seq = model.generate(**ids, do_sample=False, max_new_tokens=64,
                                     pad_token_id=tokenizer.eos_token_id)
                # 输出序列也包含输入提示词。跳过输入长度后再解码，避免把问题和证据一起送去评分。
                answer = tokenizer.decode(seq[0, ids.input_ids.shape[1]:], skip_special_tokens=True)
                pred = {"question_id": r["question_id"], "answer": answer.strip(),
                        "context_sha256": r["context_sha256"],
                        "prompt_sha256": digest(str(ids.input_ids.tolist()))}
                f.write(json.dumps(pred, ensure_ascii=False) + "\n")
                f.flush()


# 组织同题对照实验，按参数生成或读取两组预测，并导出配对评测结果。
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--assets-dir", type=Path, default=ASSETS)
    ap.add_argument("--base", type=Path)
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--strategy", choices=["hybrid_top1", "hybrid_top4"], default="hybrid_top1")
    ap.add_argument("--dashboard", action="store_true")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--score-only", action="store_true")
    args = ap.parse_args()
    assets = args.assets_dir
    out = args.out_dir or assets / "experiments" / ("p4-paired-" + args.strategy)
    base = args.base or assets / "models/Qwen2.5-3B-Instruct"
    adapter = args.adapter or assets / "runtime/saves/ragmentor-qlora-full"
    rows = prepare(assets, args.strategy)
    out.mkdir(parents=True, exist_ok=True)
    inputs = out / "inputs.jsonl"
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    if inputs.exists() and inputs.read_text("utf-8") != payload:
        ap.error("Inputs changed. Select a new --out-dir.")
    inputs.write_text(payload, encoding="utf-8")
    print("Verified", len(rows), "held-out retrieval contexts:", inputs)
    if args.prepare_only:
        return
    # 只复评分时直接读取历史预测文件，省去加载权重与重新生成的成本。
    if not args.score_only:
        for path in (base / "config.json", adapter / "adapter_config.json", adapter / "adapter_model.safetensors"):
            if not path.is_file():
                ap.error("Missing local weights or config: " + str(path))
        if any(out.glob("predictions_*.jsonl")):
            ap.error("Existing predictions. Use --score-only or choose a new --out-dir.")
        generate(rows, base, adapter, out)
    left, right = [load_records(out / f"predictions_{name}.jsonl") for name in ("base", "lora")]
    result = compare(rows, left, right)
    if any(not left[q].get("prompt_sha256") or left[q]["prompt_sha256"] != right[q].get("prompt_sha256") for q in left):
        ap.error("Model input tokens differ")
    result.update(strategy=args.strategy, dataset="CMRC2018 dev smoke50", input_sha256=digest(payload))
    (out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.dashboard:
        export_dashboard(out, rows, left, right, result, args.strategy)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
