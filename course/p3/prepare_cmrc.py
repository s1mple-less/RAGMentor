# [P3] 将 CMRC2018 原始数据转换为知识库文本、微调样本、验证题和测试题。
# 先按文档关系隔离题集，再生成带有来源编号和校验信息的清单，便于复现实验。

import argparse
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path


SOURCE_COMMIT = "c0eb1b6ba219847457e6af3180da722bbeb656af"
SOURCE_URL = "https://github.com/ymcui/cmrc2018"
GENERATOR = "prepare_cmrc.py"
SCHEMA_VERSION = 1
DEFAULT_SEED = 20261129


# 把 value 序列化为带缩进和末尾换行的 JSON。固定键顺序，便于重复生成后逐字节比对。
def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


# 将 rows 中的每条记录写成一行 JSON，返回完整文本。
def _jsonl(rows):
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        for row in rows
    )


# 对字节串 data 计算 SHA256 摘要，用于核对数据版本和生成文件。
def _sha256(data):
    return hashlib.sha256(data).hexdigest()


# 统一 text 的 Unicode 形式并合并连续空白，生成标题和正文的查重键。
def _key(text):
    return " ".join(unicodedata.normalize("NFKC", text).split())


# 在规范化 text 后再忽略大小写，避免同一题因大小写不同而漏检。
def _question_key(text):
    return _key(text).casefold()


# 清理字段 value 两端的空白，非字符串按空值处理。
def _text(value):
    return value.strip() if isinstance(value, str) else ""


# 用 document 的原始分组、上下文编号和正文生成稳定的来源 ID，可用作知识文件名。
def _source_id(document):
    raw_id = document["context_id"]
    slug = re.sub(r"[^A-Za-z0-9_-]", "_", raw_id).strip("_")[:64]
    identity = "\0".join(
        (document["split"], raw_id, document["body_key"])
    )
    return "{}_{}_{}".format(
        document["split"], slug or "source", _sha256(identity.encode("utf-8"))[:16]
    )


# 从 raw_dir 读取 CMRC 原始文件，收集后续构建数据版本指纹所需的信息。
def _read_raw(raw_dir):
    files = {}
    datasets = {}
    for split in ("train", "dev", "trial"):
        name = "cmrc2018_{}.json".format(split)
        candidates = [raw_dir / name, raw_dir / "data" / name]
        present = [path for path in candidates if path.is_file()]
        if len(present) > 1:
            raise ValueError("Ambiguous raw file: {}".format(name))
        if not present:
            if split == "trial":
                continue
            raise ValueError("Missing raw file: {}".format(name))
        path = present[0]
        data = path.read_bytes()
        files[split] = {
            "path": path.relative_to(raw_dir).as_posix(),
            "sha256": _sha256(data),
            "bytes": len(data),
            "role": "provenance_only_not_independent_test" if split == "trial" else split,
        }
        if split != "trial":
            records = json.loads(data.decode("utf-8"))
            if not isinstance(records, list):
                raise ValueError("{} must contain a JSON list".format(name))
            datasets[split] = records
            files[split]["contexts"] = len(records)
    return datasets, files


# 把原始 records 转为文档及其问答记录，split 标识数据来源，便于后续去重和划分。
def _load_documents(records, split):
    documents = []
    counts = Counter(raw_contexts=len(records), raw_questions=0, valid_questions=0)
    removed = Counter()
    question_ids = set()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            removed["invalid_context_record"] += 1
            continue
        qas = record.get("qas", [])
        if not isinstance(qas, list):
            removed["invalid_qas"] += 1
            qas = []
        counts["raw_questions"] += len(qas)
        raw_id = _text(record.get("context_id"))
        body = record.get("context_text")
        if not raw_id or not _text(body):
            reason = "empty_context_id" if not raw_id else "empty_context_text"
            removed[reason] += 1
            removed["questions_in_invalid_context"] += len(qas)
            continue
        questions = []
        for qa in qas:
            if not isinstance(qa, dict):
                removed["invalid_qa_record"] += 1
                continue
            question = _text(qa.get("query_text"))
            if not question:
                removed["empty_question"] += 1
                continue
            raw_answers = qa.get("answers", [])
            if not isinstance(raw_answers, list):
                removed["invalid_answers"] += 1
                continue
            answers = [_text(answer) for answer in raw_answers]
            removed["empty_or_invalid_answer_values"] += sum(
                not answer for answer in answers
            )
            answers = [answer for answer in answers if answer]
            if not answers:
                removed["empty_answers"] += 1
                continue
            question_id = _text(qa.get("query_id"))
            if not question_id:
                removed["empty_question_id"] += 1
                continue
            if question_id in question_ids:
                raise ValueError("Duplicate question_id in {}: {}".format(split, question_id))
            question_ids.add(question_id)
            questions.append({
                "question_id": question_id,
                "question": question,
                "answers": answers,
            })
        title = _text(record.get("title"))
        documents.append({
            "split": split,
            "raw_index": index,
            "context_id": raw_id,
            "title": title,
            "context_text": body,
            "title_key": _key(title),
            "body_key": _key(body),
            "questions": questions,
        })
        counts["valid_questions"] += len(questions)
    counts["valid_contexts"] = len(documents)
    return documents, counts, removed


# 将 documents 中标题或正文相同的文档连成组，间接关联的文档也归到一起，避免跨集合泄漏。
def _group_documents(documents):
    parents = list(range(len(documents)))

    # 沿并查集的父指针查找文档下标 index 所属的根节点。
    def root(index):
        while parents[index] != index:
            # 并查集的路径压缩。查找代表节点时跳过一层父节点，减少同一文档被反复查询时的遍历次数。
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    titles = {}
    bodies = {}
    for index, document in enumerate(documents):
        for lookup, key in (
            (titles, document["title_key"]),
            (bodies, document["body_key"]),
        ):
            # 甲乙同标题、乙丙同正文时，三者要连成一组。分别合并两种关系，防止间接关联的样本跨集合。
            previous = lookup.setdefault(key, index)
            parents[root(index)] = root(previous)
    members = {}
    for index, document in enumerate(documents):
        members.setdefault(root(index), []).append(document)
    for group in members.values():
        signature = sorted({
            (document["title_key"], _sha256(document["body_key"].encode("utf-8")))
            for document in group
        })
        group_id = "group_" + _sha256(_json(signature).encode("utf-8"))[:16]
        for document in group:
            document["group_id"] = group_id


# 在 documents 中合并重复正文，保留标准来源与原始文档之间的映射。
def _canonicalize(documents):
    canonical = {}
    source_ids = set()
    for document in documents:
        body = document["body_key"]
        if body not in canonical:
            source_id = _source_id(document)
            if source_id in source_ids:
                raise ValueError("Canonical source ID collision")
            source_ids.add(source_id)
            canonical[body] = {
                "source_id": source_id,
                "title": document["title"],
                "context_text": document["context_text"],
                "group_id": document["group_id"],
                "split": document["split"],
            }
        document["source_id"] = canonical[body]["source_id"]
    return {source["source_id"]: source for source in canonical.values()}


# 把文档 document 和其中的一条 question 组合成评测记录，保留参考答案和证据来源。
def _eval_row(document, question):
    return dict(question, source_ids=[document["source_id"]], title=document["title"])


# 依据 datasets 和划分参数 parameters 构建知识库、题集及清单。
# raw_files 记录原始文件，fingerprint 标识本次输入与参数组合，便于验证重跑结果。
def _build_outputs(datasets, parameters, raw_files, fingerprint):
    dev, dev_counts, dev_removed = _load_documents(datasets["dev"], "dev")
    train, train_counts, train_removed = _load_documents(datasets["train"], "train")
    documents = dev + train
    # [P3] 项目用 CMRC 的 dev 做评测。检索时允许看原文，但要防止同篇文章的问答提前进入微调集。
    # 同标题或正文相同的文章可能有不同 ID，先把这些关系串成组，再按组隔离。
    _group_documents(documents)
    # 正文重复时优先保留公开开发集记录。标题与正文的关联分组可防止同一篇文章换名后跨集合。
    sources = _canonicalize(documents)
    dev_titles = {document["title_key"] for document in dev}
    dev_bodies = {document["body_key"] for document in dev}
    dev_groups = {document["group_id"] for document in dev}
    test_rows = [
        _eval_row(document, question)
        for document in dev for question in document["questions"]
    ]
    dev_questions = {_question_key(row["question"]) for row in test_rows}
    candidates = []
    seen_questions = set()
    for document in train:
        reason = None
        if document["title_key"] in dev_titles:
            reason = "dev_title_overlap"
        elif document["body_key"] in dev_bodies:
            reason = "dev_body_overlap"
        elif document["group_id"] in dev_groups:
            reason = "dev_connected_document_group"
        if reason:
            train_removed[reason] += len(document["questions"])
            train_counts[reason + "_contexts"] += 1
            continue
        for question in document["questions"]:
            key = _question_key(question["question"])
            if key in dev_questions:
                train_removed["dev_question_overlap"] += 1
            elif key in seen_questions:
                train_removed["duplicate_train_question"] += 1
            else:
                seen_questions.add(key)
                candidates.append((document, question))
    groups = sorted({document["group_id"] for document, _ in candidates})
    # 例如一篇文章有 8 道题，抽中该组就把保留的题一起分到验证集。约 10% 指组数，题数比例可能不同。
    shuffled_groups = list(groups)
    random.Random(parameters["seed"]).shuffle(shuffled_groups)
    # 候选组至少两个时，四舍五入后再限制上下界，让训练和验证各留一组。仅有一组时全部留给训练。
    validation_count = (
        min(len(groups) - 1, max(1, int(len(groups) * 0.1 + 0.5)))
        if len(groups) >= 2 else 0
    )
    validation_groups = set(shuffled_groups[:validation_count])
    train_rows = []
    validation_rows = []
    train_sources = set()
    final_train_groups = set()
    for document, question in candidates:
        if document["group_id"] in validation_groups:
            validation_rows.append(_eval_row(document, question))
        else:
            source = sources[document["source_id"]]
            train_rows.append({
                "instruction": "请根据提供的原文回答问题，仅输出原文支持的答案。",
                "input": "原文：\n{}\n\n问题：\n{}".format(
                    source["context_text"], question["question"]
                ),
                "output": question["answers"][0],
                "source_id": document["source_id"],
                "question_id": question["question_id"],
            })
            train_sources.add(document["source_id"])
            final_train_groups.add(document["group_id"])
    smoke_rows = random.Random(parameters["seed"]).sample(
        test_rows, min(parameters["smoke_questions"], len(test_rows))
    )
    smoke_rows.sort(key=lambda row: row["question_id"])
    evidence_sources = {
        source_id for row in smoke_rows for source_id in row["source_ids"]
    }
    distractor_candidates = sorted(train_sources - evidence_sources)
    distractor_sources = set(random.Random(parameters["seed"]).sample(
        distractor_candidates, min(parameters["distractors"], len(distractor_candidates))
    ))
    smoke_sources = evidence_sources | distractor_sources
    files = {
        "eval/test.jsonl": _jsonl(test_rows),
        "eval/validation.jsonl": _jsonl(validation_rows),
        "eval/train_sft.jsonl": _jsonl(train_rows),
        "eval/smoke_test.jsonl": _jsonl(smoke_rows),
    }
    file_mapping = {}
    for source_id, source in sorted(sources.items()):
        full_path = "knowledge/full/{}.txt".format(source_id)
        content = "标题：{}\n来源ID：{}\n\n{}\n".format(
            source["title"], source_id, source["context_text"]
        )
        files[full_path] = content
        mapping = {
            "full": full_path,
            "title": source["title"],
            "canonical_split": source["split"],
            "document_group": source["group_id"],
        }
        if source_id in smoke_sources:
            smoke_path = "knowledge/smoke/{}.txt".format(source_id)
            files[smoke_path] = content
            mapping["smoke"] = smoke_path
            mapping["smoke_role"] = (
                "evidence" if source_id in evidence_sources else "train_distractor"
            )
        file_mapping[source_id] = mapping
    aliases = [{
        "split": document["split"],
        "raw_index": document["raw_index"],
        "context_id": document["context_id"],
        "title": document["title"],
        "canonical_source_id": document["source_id"],
        "knowledge_file": file_mapping[document["source_id"]]["full"],
        "document_group": document["group_id"],
    } for document in documents]
    duplicate_bodies = Counter()
    seen_bodies = {}
    for document in documents:
        body = document["body_key"]
        if body in seen_bodies:
            duplicate_bodies["duplicate_contexts"] += 1
            if document["split"] != seen_bodies[body]:
                duplicate_bodies["cross_split_duplicate_contexts"] += 1
        else:
            seen_bodies[body] = document["split"]
    manifest = {
        "generator": GENERATOR,
        "schema_version": SCHEMA_VERSION,
        "source_commit": parameters["source_commit"],
        "source": {
            "url": SOURCE_URL,
            "commit": parameters["source_commit"],
            "license": "CC-BY-SA-4.0",
            "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        },
        "adaptation": {
            "description": "CMRC2018 adapted to context-only RAG knowledge and optional Alpaca SFT; no QA or gold-answer FAQ is added to knowledge.",
            "test_definition": "All valid public dev QAs frozen as this project's test, NOT the official hidden leaderboard test.",
            "trial_policy": "Raw provenance only; never an additional independent test or training source.",
            "group_policy": "Normalized article titles joined by duplicate normalized bodies; dev-connected groups excluded from training. Unique normalized train questions are grouped before validation selection.",
            "canonical_policy": "Dev-first context-body deduplication; original context text retained and all aliases mapped to emitted canonical files.",
            "normalization": "NFKC plus collapsed whitespace; question comparison also uses casefold.",
            "license_notice": "Derived knowledge and datasets retain source attribution and CC-BY-SA-4.0 ShareAlike obligations.",
        },
        "parameters": parameters,
        "run_fingerprint": fingerprint,
        "raw_files": raw_files,
        "counts": {
            "raw_and_valid": {"train": dict(train_counts), "dev": dict(dev_counts)},
            "train_sft_questions": len(train_rows),
            "validation_questions": len(validation_rows),
            "test_questions": len(test_rows),
            "smoke_questions": len(smoke_rows),
            "knowledge_full_documents": len(sources),
            "knowledge_smoke_documents": len(smoke_sources),
            "smoke_evidence_documents": len(evidence_sources),
            "smoke_distractor_documents": len(distractor_sources),
            "body_deduplication": dict(duplicate_bodies),
        },
        "removed": {"train": dict(train_removed), "dev": dict(dev_removed)},
        "split_groups": {
            "train": sorted(final_train_groups),
            "validation": sorted(validation_groups),
            "test": sorted(dev_groups),
            "validation_target_fraction": 0.1,
            "validation_actual_group_fraction": validation_count / len(groups) if groups else 0,
        },
        "warnings": ["Too few eligible document groups for nonempty validation."] if len(groups) < 2 else [],
        "file_mapping": file_mapping,
        "raw_source_mapping": aliases,
        "smoke_selection": {
            "evidence_source_ids": sorted(evidence_sources),
            "distractor_source_ids": sorted(distractor_sources),
        },
        "generated_files": {
            path: {"sha256": _sha256(content.encode("utf-8")), "bytes": len(content.encode("utf-8"))}
            for path, content in sorted(files.items())
        },
    }
    files["manifest.json"] = _json(manifest)
    return files, manifest


# 逐级检查 output_dir 下的相对目录 relative，避免通过符号链接写到其他位置。
def _check_directory(output_dir, relative):
    path = output_dir
    for part in Path(relative).parts:
        path = path / part
        if path.is_symlink() or (path.exists() and not path.is_dir()):
            raise ValueError("Unsafe output directory: {}".format(path))
    try:
        path.resolve().relative_to(output_dir)
    except ValueError:
        raise ValueError("Output directory escapes its root: {}".format(path))


# 核查 output_dir 下的相对文件路径 relative，确保父目录和目标文件类型符合预期。
def _check_path(output_dir, relative):
    _check_directory(output_dir, Path(relative).parent)
    target = output_dir / relative
    try:
        target.resolve().relative_to(output_dir)
    except ValueError:
        raise ValueError("Output path escapes its directory: {}".format(target))
    if target.is_symlink() or (target.exists() and not target.is_file()):
        raise ValueError("Unsafe output file: {}".format(target))


# 读取 raw_dir 的原始数据，在 output_dir 生成课程数据。source_commit 标明来源版本，seed 固定抽样顺序。
# smoke_questions 控制小规模试跑题数，distractors 控制额外加入的干扰文档数。
def prepare(raw_dir, output_dir, source_commit, seed=DEFAULT_SEED,
            smoke_questions=50, distractors=100):
    raw_dir = Path(raw_dir).resolve()
    output_path = Path(output_dir)
    if output_path.is_symlink():
        raise ValueError("Output directory must not be a symlink")
    output_dir = output_path.resolve()
    if not raw_dir.is_dir():
        raise ValueError("Raw directory does not exist")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError("Output path is not a directory")
    if raw_dir == output_dir or raw_dir in output_dir.parents or output_dir in raw_dir.parents:
        raise ValueError("Raw and output directories must not overlap")
    source_commit = source_commit.lower()
    if source_commit != SOURCE_COMMIT:
        raise ValueError("This frozen adapter requires source commit {}".format(SOURCE_COMMIT))
    for name, value in (("seed", seed), ("smoke_questions", smoke_questions), ("distractors", distractors)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise ValueError("{} must be an integer".format(name))
        if name != "seed" and value < 0:
            raise ValueError("{} must be nonnegative".format(name))
    for name, value, maximum in (("smoke_questions", smoke_questions, 50), ("distractors", distractors, 100)):
        if value > maximum:
            raise ValueError("{} must not exceed {}".format(name, maximum))
    datasets, raw_files = _read_raw(raw_dir)
    parameters = {
        "source_commit": source_commit,
        "seed": seed,
        "smoke_questions": smoke_questions,
        "distractors": distractors,
    }
    fingerprint = _sha256(_json({
        "schema_version": SCHEMA_VERSION,
        "generator": GENERATOR,
        "parameters": parameters,
        "raw_files": raw_files,
    }).encode("utf-8"))
    _check_path(output_dir, "manifest.json")
    manifest_path = output_dir / "manifest.json"
    previous = None
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (not isinstance(previous, dict)
                or previous.get("generator") != GENERATOR
                or previous.get("schema_version") != SCHEMA_VERSION
                or previous.get("run_fingerprint") != fingerprint):
            raise ValueError("Input or sampling parameters differ; use a new output directory")
    files, manifest = _build_outputs(datasets, parameters, raw_files, fingerprint)
    if previous is not None and previous.get("generated_files") != manifest["generated_files"]:
        raise ValueError("Generated file ownership or algorithm changed; use a new output directory")
    directories = ("knowledge/full", "knowledge/smoke", "eval")
    for relative in directories:
        _check_directory(output_dir, relative)
    for relative in files:
        _check_path(output_dir, relative)
        target = output_dir / relative
        if target.exists() and relative != "manifest.json":
            if previous is None or relative not in previous["generated_files"]:
                raise ValueError("Refusing to overwrite an unowned file: {}".format(target))
            expected = previous["generated_files"][relative]["sha256"]
            if _sha256(target.read_bytes()) != expected:
                raise ValueError("Generated file was externally modified; use a new output directory: {}".format(target))
    output_dir.mkdir(parents=True, exist_ok=True)
    for relative in directories:
        (output_dir / relative).mkdir(parents=True, exist_ok=True)
    for relative, content in files.items():
        target = output_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode("utf-8"))
    return manifest


# 解析命令行参数 argv 并调用 prepare。传入参数列表可在测试中直接验证命令行行为。
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Prepare frozen public-dev CMRC2018 RAG/SFT assets, not official hidden-test submissions."
    )
    parser.add_argument("--raw-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--smoke-questions", type=int, default=50)
    parser.add_argument("--distractors", type=int, default=100)
    args = parser.parse_args(argv)
    try:
        manifest = prepare(**vars(args))
    except (ValueError, OSError, UnicodeError) as error:
        parser.error(str(error))
    print(json.dumps({
        "train_sft_questions": manifest["counts"]["train_sft_questions"],
        "validation_questions": manifest["counts"]["validation_questions"],
        "project_public_dev_test_questions": manifest["counts"]["test_questions"],
        "smoke_questions": manifest["counts"]["smoke_questions"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
