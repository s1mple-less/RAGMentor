"""[P3] 用本地 multilingual-e5-small 的 ONNX 模型把每段文字编码成 384 维向量。
沿用 AnythingLLM 的掩码平均池化和 L2 归一化方式，批量编码结果可缓存并供检索复用。"""

from pathlib import Path
import hashlib
import os
import tempfile

import numpy as np

PASSAGE_PREFIX = "passage: "


class E5Embedder:
    # 从 model_dir 读取分词器和量化 ONNX 模型。初始化一次推理会话，供文档和问题共用。
    def __init__(self, model_dir):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        self.model_dir = Path(model_dir)
        self.tokenizer = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("<pad>"), pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(16, os.cpu_count() or 4)
        self.session = ort.InferenceSession(
            str(model_dir / "onnx" / "model_quantized.onnx"),
            sess_options=options, providers=["CPUExecutionProvider"],
        )
        self.input_names = {item.name for item in self.session.get_inputs()}

    # 将文本列表 texts 编码成二维矩阵，每行对应一条输入，顺序保持不变。
    # 例如一个问题得到形状 (1, 384)，完整知识库的 5,824 个片段得到 (5824, 384)。
    def embed(self, texts, prefix=PASSAGE_PREFIX, batch_size=8, max_length=512):
        vectors = []
        for start in range(0, len(texts), batch_size):
            # [P3] 入库时在每段前加 passage 前缀。batch_size 限制一次送几段，max_length 限制每段的词元数。
            # 切块按字符计数，分词后长度可能改变，前缀和特殊词元也占位置。
            batch = [prefix + text for text in texts[start:start + batch_size]]
            self.tokenizer.enable_truncation(max_length=max_length)
            rows = self.tokenizer.encode_batch(batch)
            encoded = {"input_ids": np.asarray([r.ids for r in rows]),
                       "attention_mask": np.asarray([r.attention_mask for r in rows])}
            if "token_type_ids" in self.input_names and "token_type_ids" not in encoded:
                encoded["token_type_ids"] = np.zeros_like(encoded["input_ids"])
            feed = {
                name: encoded[name].astype(np.int64)
                for name in ("input_ids", "attention_mask", "token_type_ids")
                if name in self.input_names and name in encoded
            }
            # 取模型第一个输出，形状为（批量大小，词元数，384）。每个词元对应一行语义表示。
            output = self.session.run(None, feed)[0]
            # 增加末尾维度，使每个词元的 0/1 标记作用到该词元的全部 384 个分量。
            # [P3] 掩码 [1,1,1,0,0] 表示每个维度只平均前三个位置。同批有长文本时，短文本补齐的零不会拉低平均值。
            mask = encoded["attention_mask"][..., None].astype(np.float32)
            # 沿词元维求和，只用有效位置的数量作分母。下限 1e-9 避免全是填充时除以零。
            pooled = (output * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
            # 保留长度为 1 的维度，便于每条文本的向量除以自己的模长，实现 L2 归一化。
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            # 例如 (3,4) 除以模长 5 变成 (0.6,0.8)，方向不变。零向量把分母换成 1 后仍为零。
            norms[norms == 0] = 1.0
            vectors.append(pooled / norms)
        if not vectors:
            return np.zeros((0, 384), dtype=np.float32)
        return np.concatenate(vectors, axis=0).astype(np.float32)

    # texts 要与片段列表顺序一致。cache_dir 存放 .npy 矩阵，命中且形状正确时直接读取。
    # 模型、分词器、文本内容或顺序改变时，缓存键也会改变，需要重新编码。
    def index(self, texts, cache_dir):
        """按模型、分词器和片段顺序校验缓存，使离线回放和实时检索使用同一份向量。"""
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256(b"e5-mean-passage-512-batch8-v1")
        for path in (self.model_dir / "tokenizer.json", self.model_dir / "onnx/model_quantized.onnx"):
            with path.open("rb") as f:
                for data in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(data)
        # [P3] 分隔符区分 ["甲乙","丙"] 和 ["甲","乙丙"]。即使形状相同，交换两段也要换缓存键，防止原文与行号错位。
        for text in texts:
            h.update(text.encode("utf-8") + b"\0")
        dest = cache_dir / (h.hexdigest() + ".npy")
        if dest.is_file():
            result = np.load(dest, allow_pickle=False)
            if result.shape == (len(texts), 384):
                return result
        parts = []
        # 每 256 段报告一次缓存构建进度。内层 embed 默认每次推理 8 段，这两个批次大小用途不同。
        for offset in range(0, len(texts), 256):
            print("Embedding", offset, "/", len(texts), flush=True)
            parts.append(self.embed(texts[offset:offset + 256]))
        result = np.concatenate(parts)
        with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as f:
            np.save(f, result, allow_pickle=False)
        Path(f.name).replace(dest)
        return result
