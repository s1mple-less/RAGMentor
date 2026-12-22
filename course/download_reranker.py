# 下载并验证可选的 BGE 重排模型及分词器。只有启用重排实验时才需要这些文件。

import hashlib
import json
from pathlib import Path
import sys
import urllib.request

REVISION = "280bcc27a84e0b898c251e06fddb25171bd9b101"
FILES = {
    "config.json": {"size": 782, "sha1": "ef36f7221740ddc57b6cfae14977840d1fc0fc95"},
    "tokenizer_config.json": {"size": 443, "sha1": "059214673d9d6d2ee319411e2ffec8c024b816d5"},
    "special_tokens_map.json": {"size": 279, "sha1": "68171d1ff68b731a33d119708476692c094a466b"},
    "sentencepiece.bpe.model": {"size": 5069051, "sha256": "cfc8146abe2a0488e9e2a0c56de7952f7c11ab059eca145a0a727afce0db2865"},
    "tokenizer.json": {"size": 17098079, "sha256": "48564c5c7d3fa64d85d95e65414a542385f88b0f128fd8d4163fd7a57f2be05c"},
    "onnx/model_quantized.onnx": {"size": 279301077, "sha256": "dd98f3e67837d23210a6b7550c08cced4f61845b940ac45be3565840a10f3244"},
}


# 下载固定版本的 bge-reranker-base 模型及分词器，并按文件清单核验大小和摘要。
def main():
    assets = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "RAGAssets"
    target = assets / "models" / "reranker" / "bge-reranker-base"
    target.mkdir(parents=True, exist_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for name, expected in FILES.items():
        destination = target / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        url = (
            "https://modelscope.cn/api/v1/models/Xenova/bge-reranker-base/repo"
            "?Revision=master&FilePath=" + urllib.request.quote(name)
        )
        temporary = destination.with_suffix(destination.suffix + ".part")
        if destination.exists():
            data = destination.read_bytes()
        else:
            print("Downloading", name, flush=True)
            with opener.open(url, timeout=120) as response, temporary.open("wb") as out:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            data = temporary.read_bytes()
        if len(data) != expected["size"]:
            raise RuntimeError("Size mismatch for " + name)
        # 大文件按清单校验原始内容，普通 Git 文件按包含类型和长度的对象格式计算摘要。
        if "sha256" in expected:
            digest = hashlib.sha256(data).hexdigest()
            if digest != expected["sha256"]:
                raise RuntimeError("SHA256 mismatch for " + name)
        else:
            blob = b"blob " + str(len(data)).encode() + b"\x00" + data
            if hashlib.sha1(blob).hexdigest() != expected["sha1"]:
                raise RuntimeError("Git blob SHA1 mismatch for " + name)
        if temporary.exists():
            temporary.replace(destination)
        print("Verified", name, flush=True)
    manifest = {
        "model": "Xenova/bge-reranker-base (quantized ONNX of BAAI/bge-reranker-base)",
        "hf_revision": REVISION,
        "download_host": "modelscope.cn",
        "license": "MIT",
        "purpose": "local cross-encoder reranking; pretrained weights, no project fine-tuning",
        "files": FILES,
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Reranker ready:", target)


if __name__ == "__main__":
    main()
