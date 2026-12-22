// 下载本地问答需要的 E5 编码器与 Qwen 量化模型，支持断点续传，并校验文件大小和摘要。
import { createReadStream, createWriteStream } from "node:fs";
import { mkdir, readFile, rename, stat, writeFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Readable, Transform } from "node:stream";
import { pipeline } from "node:stream/promises";

const project = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
// 第一个用户参数可指定资源目录，省略时使用与仓库同级的 RAGAssets。
const assets = path.resolve(process.argv[2] || path.join(project, "..", "RAGAssets"));
const embeddingBase = "https://cdn.anythingllm.com/support/models/MintplexLabs/multilingual-e5-small/";
const embeddingStage = path.join(assets, "models", "embedding-stage");
const embeddingTarget = path.join(assets, "runtime", "storage", "models", "MintplexLabs", "multilingual-e5-small");
const embeddingFiles = [
  { name: "config.json", size: 655, sha256: "69137736cab8b8903a07fe8afaafdda25aac55415a12a55d1bffa9f581abf959" },
  { name: "tokenizer_config.json", size: 443, sha256: "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b" },
  { name: "tokenizer.json", size: 17082730, sha256: "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39" },
  { name: "onnx/model_quantized.onnx", size: 470268510, sha256: "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665" },
];
const llm = {
  name: "qwen2.5-3b-instruct-q4_k_m.gguf",
  size: 2104932768,
  sha256: "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d",
  url: "https://modelscope.cn/api/v1/models/Qwen/Qwen2.5-3B-Instruct-GGUF/repo?Revision=4f524e37fc494cea95ce8868029df33b64b0f67b&FilePath=qwen2.5-3b-instruct-q4_k_m.gguf",
};

async function sizeOf(file) {
  try {
    return (await stat(file)).size;
  } catch (error) {
    if (error.code === "ENOENT") return null;
    throw error;
  }
}

async function digest(file) {
  const hash = createHash("sha256");
  for await (const chunk of createReadStream(file)) hash.update(chunk);
  return hash.digest("hex");
}

async function verify(file, expected) {
  if (await sizeOf(file) !== expected.size || await digest(file) !== expected.sha256)
    throw new Error(`Integrity check failed for ${expected.name}`);
}

async function download(url, target, expected) {
  if (await sizeOf(target) !== null) {
    await verify(target, expected);
    console.log(`Verified cached ${expected.name}`);
    return;
  }
  await mkdir(path.dirname(target), { recursive: true });
  const partial = `${target}.part`;
  // 临时文件已有多少字节，就从下一字节继续请求。服务端必须返回匹配的分段起点，避免把完整文件重复追加。
  const offset = await sizeOf(partial) || 0;
  if (offset > expected.size) throw new Error(`Oversized partial file: ${expected.name}`);
  if (offset < expected.size) {
    const headers = { "Accept-Encoding": "identity" };
    if (offset) headers.Range = `bytes=${offset}-`;
    const response = await fetch(url, { headers, signal: AbortSignal.timeout(3_600_000) });
    const contentRange = response.headers.get("content-range") || "";
    if (!response.ok || (offset && (response.status !== 206 || !contentRange.startsWith(`bytes ${offset}-`)))) {
      await response.body?.cancel();
      throw new Error(`Download rejected or resume unsupported: ${expected.name} (${response.status})`);
    }
    let received = offset;
    let lastLog = 0;
    const progress = new Transform({
      transform(chunk, encoding, callback) {
        received += chunk.length;
        if (received > expected.size) return callback(new Error(`Unexpected download size: ${expected.name}`));
        if (Date.now() - lastLog > 5_000) {
          console.log(JSON.stringify({ file: expected.name, bytes: received, total: expected.size }));
          lastLog = Date.now();
        }
        callback(null, chunk);
      },
    });
    await pipeline(Readable.fromWeb(response.body), progress, createWriteStream(partial, { flags: offset ? "a" : "w" }));
  }
  // 下载流结束不等于内容完整。先核验大小和摘要，再将临时文件改为正式文件名。
  await verify(partial, expected);
  await rename(partial, target);
  console.log(`Downloaded and SHA256 verified ${expected.name}`);
}

async function prepareEmbedding() {
  if (await sizeOf(embeddingTarget) !== null) {
    for (const file of embeddingFiles) await verify(path.join(embeddingTarget, file.name), file);
    return;
  }
  for (const file of embeddingFiles)
    await download(embeddingBase + file.name, path.join(embeddingStage, file.name), file);
  await mkdir(path.dirname(embeddingTarget), { recursive: true });
  await rename(embeddingStage, embeddingTarget);
}

async function main() {
  await Promise.all([
    prepareEmbedding(),
    download(llm.url, path.join(assets, "models", "gguf", llm.name), llm),
  ]);
  const metadata = {
    generator: "download_models.mjs",
    llm: { ...llm, huggingface_revision: "7dabda4d13d513e3e842b20f0d435c732f172cbe" },
    embedding: {
      model: "MintplexLabs/multilingual-e5-small",
      huggingface_revision: "4fd851a90ba06323d9428739c08ff91b09a1bfbe",
      mirror: embeddingBase,
      files: embeddingFiles,
    },
    note: "Pretrained inference weights; no project fine-tuning has been performed.",
  };
  const manifest = path.join(assets, "models", "manifest.json");
  if (await sizeOf(manifest) !== null) {
    const existing = JSON.parse(await readFile(manifest, "utf8"));
    if (JSON.stringify(existing) !== JSON.stringify(metadata)) throw new Error("Existing model manifest differs");
  } else {
    await writeFile(manifest, JSON.stringify(metadata, null, 2) + "\n", { flag: "wx" });
  }
  console.log("All model files verified and ready.");
}

main().catch((error) => {
  console.error(error.message);
  process.exitCode = 1;
});
