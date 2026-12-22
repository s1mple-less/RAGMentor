"""[P2] 将问题与每个候选片段配对，调用本地量化版 bge-reranker-base 联合打分，按新分数重排。"""

from pathlib import Path

import numpy as np


class Reranker:
    # 从 model_dir 加载交叉编码器和分词器，读取模型实际接受的输入字段。
    def __init__(self, model_dir):
        import onnxruntime as ort
        from transformers import AutoTokenizer

        model_dir = Path(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.session = ort.InferenceSession(
            str(model_dir / "onnx" / "model_quantized.onnx"),
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {item.name for item in self.session.get_inputs()}

    # 将 query 与 texts 中每段文字配成一对共同编码，按原顺序返回模型的原始相关性分数。
    # batch_size 是每批文本对数，max_length 限制一对输入的总词元数。这些分数不能直接当作概率。
    def score(self, query, texts, batch_size=8, max_length=512):
        scores = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            encoded = self.tokenizer(
                [query] * len(batch), batch, padding=True, truncation=True,
                max_length=max_length, return_tensors="np",
            )
            if "token_type_ids" in self.input_names and "token_type_ids" not in encoded:
                encoded["token_type_ids"] = np.zeros_like(encoded["input_ids"])
            feed = {
                name: encoded[name].astype(np.int64)
                for name in ("input_ids", "attention_mask", "token_type_ids")
                if name in self.input_names and name in encoded
            }
            logits = self.session.run(None, feed)[0].reshape(-1)
            scores.extend(float(value) for value in logits)
        return scores

    # 用原问题 query 对融合候选 candidates 重新打分，保留前 top_k 段并附加 rerank_score。
    # 分数相同时保持原候选顺序，空候选直接返回空列表。
    def rerank(self, query, candidates, top_k=4):
        if not candidates:
            return []
        texts = [item["chunk"]["text"] for item in candidates]
        scores = self.score(query, texts)
        # 排序键先比较模型得分，再比较原下标。新分数相同时保留融合排名，避免同分候选顺序漂移。
        order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))
        return [
            {**candidates[i], "rerank_score": scores[i]}
            for i in order[:top_k]
        ]
