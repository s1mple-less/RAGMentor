"""Train/validation versus test leakage audit for the CMRC2018 adaptation.

Reuses the normalization from prepare_cmrc.py so the audit matches the口径 that
produced the splits: NFKC plus collapsed whitespace, casefold for questions.
Checks exact overlap at source, title, body, document-group and question level,
then looks for near-duplicate questions with a character-bigram Jaccard scan.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from p3.prepare_cmrc import _key, _question_key
from p3.chunking import parse_knowledge_document


def load_corpus(data_root):
    corpus = {}
    for path in sorted((data_root / "knowledge" / "full").glob("*.txt")):
        document = parse_knowledge_document(path.read_text(encoding="utf-8"))
        corpus[document["source_id"]] = {
            "title": document["title"],
            "title_key": _key(document["title"]),
            "body": document["body"],
            "body_key": _key(document["body"]),
        }
    return corpus


def load_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sft_question(row):
    return row["input"].split("问题：\n", 1)[1]


def index_split(rows, corpus, question_of, sources_of, mapping):
    question_keys = []
    source_ids = set()
    for row in rows:
        question_keys.append(_question_key(question_of(row)))
        source_ids.update(sources_of(row))
    groups = {mapping[source_id]["document_group"] for source_id in source_ids if source_id in mapping}
    return {
        "rows": len(rows),
        "source_ids": source_ids,
        "title_keys": {corpus[source_id]["title_key"] for source_id in source_ids if source_id in corpus},
        "body_keys": {corpus[source_id]["body_key"] for source_id in source_ids if source_id in corpus},
        "groups": groups,
        "question_keys": set(question_keys),
        "question_list": question_keys,
    }


def bigrams(text):
    return {text[index:index + 2] for index in range(len(text) - 1)} or {text}


def near_duplicates(train_questions, test_questions, threshold, shortlist=3):
    postings = defaultdict(list)
    test_grams = []
    for index, question in enumerate(test_questions):
        grams = bigrams(question)
        test_grams.append(grams)
        for gram in grams:
            postings[gram].append(index)
    found = []
    for question in train_questions:
        grams = bigrams(question)
        shared = Counter()
        for gram in grams:
            for index in postings.get(gram, ()):
                shared[index] += 1
        for index, overlap in shared.most_common(shortlist):
            union = len(grams | test_grams[index])
            # [P3] 题目改几个字可能躲过完全匹配。把相邻两字组成集合，交集有 8 对、并集有 10 对，得分就是 0.8。
            # 达到阈值只表示需要复核。下方精确检查的五项也可能同时命中，不能相加当成泄漏题数。
            score = overlap / union if union else 0.0
            if score >= threshold:
                found.append({
                    "train_question": question,
                    "test_question": test_questions[index],
                    "jaccard": round(score, 4),
                })
    return found


def compare(name, left, right):
    return {
        "pair": name,
        "shared_source_ids": len(left["source_ids"] & right["source_ids"]),
        "shared_titles": len(left["title_keys"] & right["title_keys"]),
        "shared_bodies": len(left["body_keys"] & right["body_keys"]),
        "shared_document_groups": len(left["groups"] & right["groups"]),
        "shared_questions": len(left["question_keys"] & right["question_keys"]),
    }


def extractive_checks(test_rows, corpus):
    question_in_body = 0
    answer_in_body = 0
    answer_missing_examples = []
    for row in test_rows:
        source_id = row["source_ids"][0]
        body = corpus[source_id]["body_key"]
        if _key(row["question"]) in body:
            question_in_body += 1
        if any(_key(answer) in body for answer in row["answers"]):
            answer_in_body += 1
        elif len(answer_missing_examples) < 5:
            answer_missing_examples.append({
                "question_id": row["question_id"],
                "question": row["question"],
                "answers": row["answers"],
            })
    return {
        "questions": len(test_rows),
        "question_verbatim_in_evidence_body": question_in_body,
        "gold_answer_verbatim_in_evidence_body": answer_in_body,
        "gold_answer_not_found_examples": answer_missing_examples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.8)
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    assets = (args.assets_dir or project.parent / "RAGAssets").resolve()
    data = assets / "data" / "cmrc2018"
    output = (args.output_dir or Path(__file__).resolve().parent / "analysis").resolve()
    output.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    mapping = manifest["file_mapping"]
    corpus = load_corpus(data)
    eval_dir = data / "eval"

    test_rows = load_jsonl(eval_dir / "test.jsonl")
    validation_rows = load_jsonl(eval_dir / "validation.jsonl")
    train_rows = load_jsonl(eval_dir / "train_sft.jsonl")

    test = index_split(test_rows, corpus, lambda row: row["question"],
                       lambda row: row["source_ids"], mapping)
    validation = index_split(validation_rows, corpus, lambda row: row["question"],
                             lambda row: row["source_ids"], mapping)
    train = index_split(train_rows, corpus, sft_question,
                        lambda row: [row["source_id"]], mapping)

    pairs = [
        compare("train_sft vs test", train, test),
        compare("validation vs test", validation, test),
        compare("train_sft vs validation", train, validation),
    ]
    near = near_duplicates(train["question_list"], test["question_list"],
                           args.near_duplicate_threshold)
    validation_near = near_duplicates(validation["question_list"], test["question_list"],
                                      args.near_duplicate_threshold)

    report = {
        "generated_by": "leakage_check.py",
        "normalization": manifest["adaptation"]["normalization"],
        "corpus_documents": len(corpus),
        "splits": {
            name: {"rows": split["rows"], "source_documents": len(split["source_ids"]),
                   "document_groups": len(split["groups"]),
                   "unique_questions": len(split["question_keys"])}
            for name, split in (("train_sft", train), ("validation", validation), ("test", test))
        },
        "exact_overlap": pairs,
        "near_duplicate_questions": {
            "method": "character-bigram Jaccard over normalized questions",
            "threshold": args.near_duplicate_threshold,
            "train_sft_vs_test": len(near),
            "validation_vs_test": len(validation_near),
            "examples": near[:10] + validation_near[:10],
        },
        "extractive_sanity": extractive_checks(test_rows, corpus),
    }
    report["leak_free"] = all(
        value == 0 for pair in pairs for key, value in pair.items() if key != "pair")
    (output / "leakage_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "leak_free": report["leak_free"],
        "exact_overlap": pairs,
        "near_duplicates": {key: value for key, value in report["near_duplicate_questions"].items()
                            if key in ("train_sft_vs_test", "validation_vs_test")},
        "extractive_sanity": {key: value for key, value in report["extractive_sanity"].items()
                              if key != "gold_answer_not_found_examples"},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
