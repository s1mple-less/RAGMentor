# 用临时构造的阅读理解数据验证文档分组、去重、题集隔离、输出清单和重复执行时的文件保护。

import contextlib
import hashlib
import importlib.util
import io
import json
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


sys.dont_write_bytecode = True
MODULE_PATH = Path(__file__).resolve().parents[1] / "p3" / "prepare_cmrc.py"
SPEC = importlib.util.spec_from_file_location("prepare_cmrc", str(MODULE_PATH))
prepare_cmrc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prepare_cmrc)


# 用题号 question_id、题干 question 和参考答案 answers 构造原始问答样本。
def qa(question_id, question, answers=None):
    return {
        "query_id": question_id,
        "query_text": question,
        "answers": ["首个标准答案", "第二个参考答案"] if answers is None else answers,
    }


# 将上下文编号 context_id、标题 title、正文 body 和问题列表 questions 组合为测试文档。
def document(context_id, title, body, questions):
    return {
        "context_id": context_id,
        "title": title,
        "context_text": body,
        "qas": questions,
    }


# 把测试数据 value 序列化到 path，供预处理程序读取。
def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


# 读取 path 的逐行 JSON 结果，便于逐条断言。
def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class PrepareCMRCTests(unittest.TestCase):
    # 给测试类 cls 准备临时数据和包含边界情况的原始样本。
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="prepare-cmrc-test-")
        cls.root = Path(cls.temporary.name)
        cls.raw_dir = cls.root / "raw"
        cls.raw_dir.mkdir()
        cls.data_dir = cls.raw_dir / "data"
        cls.data_dir.mkdir()
        cls.output_dir = cls.root / "prepared"
        cls.dev = [
            document("DEV/unsafe:..\\CON", "冻结文章", "测试原文只陈述事实。", [
                qa("DEV_Q0", "测试问题不可拼入知识库", [" ", "独立金标不可拼入知识库", "多参考金标"]),
                qa("DEV_EMPTY_Q", " \t", ["答案"]),
                qa("DEV_EMPTY_A", "空答案问题", [" ", "", None]),
                qa("DEV_EMPTY_ID", "缺标识问题", ["答案"]),
            ]),
            document("DEV_ALIAS", "同正文另一标题", "  测试原文只陈述事实。\n", [
                qa("DEV_Q1", "测试问题不可拼入知识库", ["别的有效参考"]),
            ]),
        ]
        cls.dev[0]["qas"][-1]["query_id"] = " "
        cls.train = [
            document("TRAIN_TITLE", "冻结文章", "同标题但不同正文", [qa("DROP_TITLE", "标题泄漏问题")]),
            document("TRAIN_BODY", "另一个标题", "测试原文只陈述事实。", [qa("DROP_BODY", "正文泄漏问题")]),
            document("TRAIN_BRIDGE", "冻结文章", "桥接重复正文", [qa("DROP_BRIDGE", "桥接问题")]),
            document("TRAIN_TRANSITIVE", "桥接标题", "桥接重复正文", [qa("DROP_TRANSITIVE", "传递泄漏问题")]),
        ]
        for index in range(10):
            cls.train.append(document(
                "TRAIN_{}".format(index),
                "训练文章{}".format(index),
                "原文{}包含实际原文答案，不应额外生成FAQ。".format(index),
                [qa("TRAIN_Q{}".format(index), "训练问题{}".format(index), ["", "实际原文答案", "另一参考答案"])],
            ))
        cls.train[4]["qas"].extend([
            qa("DROP_DEV_Q", "  测试问题不可拼入知识库\n"),
            qa("TRAIN_DUP_FIRST", "Duplicate Question"),
            qa("TRAIN_BLANK_Q", " \n", ["答案"]),
            qa("TRAIN_BLANK_A", "无有效答案", ["", " "]),
        ])
        cls.train[5]["qas"].append(qa("DROP_TRAIN_DUP", "duplicate   question"))
        cls.train.append(document(
            "TRAIN_ALIAS", "训练别名标题", cls.train[4]["context_text"],
            [qa("TRAIN_ALIAS_Q", "别名正文的有效问题")],
        ))
        cls.train.append(document("EMPTY_CONTEXT", "空文章", "  \n", [qa("DROP_CONTEXT", "空正文问题")]))
        write_json(cls.data_dir / "cmrc2018_train.json", cls.train)
        write_json(cls.data_dir / "cmrc2018_dev.json", cls.dev)
        write_json(cls.data_dir / "cmrc2018_trial.json", [
            document("TRIAL_ONLY", "TRIAL专用文章", "TRIAL专用原文", [qa("TRIAL_Q", "TRIAL专用问题")]),
        ])
        cls.manifest = prepare_cmrc.prepare(
            cls.raw_dir, cls.output_dir, prepare_cmrc.SOURCE_COMMIT,
            smoke_questions=1, distractors=2,
        )

    # 清理测试类 cls 使用的临时资源。
    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    # 运行小规模数据准备流程，kwargs 可覆盖默认抽样参数。
    def run_prepare(self, **kwargs):
        parameters = {"smoke_questions": 1, "distractors": 2}
        parameters.update(kwargs)
        return prepare_cmrc.prepare(
            self.raw_dir, self.output_dir, prepare_cmrc.SOURCE_COMMIT, **parameters
        )

    # 记录输出目录各文件的字节内容，供重跑前后比较。
    def snapshot(self):
        return {
            path.relative_to(self.output_dir).as_posix(): path.read_bytes()
            for path in self.output_dir.rglob("*") if path.is_file()
        }

    # 按原始上下文编号索引清单中的来源映射，便于核对去重结果。
    def aliases(self):
        return {
            alias["context_id"]: alias for alias in self.manifest["raw_source_mapping"]
        }

    # 检查知识库仅含标题、来源和原始正文，不把题干或答案列表写入。
    def test_knowledge_contains_only_title_source_and_original_context(self):
        originals = {record["context_text"] for record in self.dev + self.train}
        for source_id, mapping in self.manifest["file_mapping"].items():
            content = (self.output_dir / mapping["full"]).read_text(encoding="utf-8")
            prefix = "标题：{}\n来源ID：{}\n\n".format(mapping["title"], source_id)
            self.assertTrue(content.startswith(prefix))
            self.assertIn(content[len(prefix):-1], originals)
            self.assertNotIn("测试问题不可拼入知识库", content)
            self.assertNotIn("独立金标不可拼入知识库", content)
            self.assertNotIn("多参考金标", content)
            self.assertNotIn("TRIAL专用", content)
            self.assertNotIn('"qas"', content)
            self.assertNotIn('"answers"', content)
            if "smoke" in mapping:
                self.assertEqual(
                    (self.output_dir / mapping["smoke"]).read_bytes(),
                    (self.output_dir / mapping["full"]).read_bytes(),
                )

    # 检查开发集中的有效问题保留多个参考答案。
    def test_all_valid_dev_qas_keep_multiple_references(self):
        rows = read_jsonl(self.output_dir / "eval/test.jsonl")
        self.assertEqual([row["question_id"] for row in rows], ["DEV_Q0", "DEV_Q1"])
        self.assertEqual(rows[0]["answers"], ["独立金标不可拼入知识库", "多参考金标"])
        self.assertEqual(rows[0]["question"], rows[1]["question"])
        for row in rows:
            self.assertEqual(set(row), {"question_id", "question", "answers", "source_ids", "title"})
        self.assertIn("NOT the official hidden", self.manifest["adaptation"]["test_definition"])
        self.assertEqual(self.manifest["counts"]["test_questions"], 2)
        removed = self.manifest["removed"]["dev"]
        self.assertEqual(removed["empty_question"], 1)
        self.assertEqual(removed["empty_answers"], 1)
        self.assertEqual(removed["empty_question_id"], 1)
        self.assertEqual(removed["empty_or_invalid_answer_values"], 4)

    # 检查标准来源引用可解析，生成的编号适合作文件名。
    def test_canonical_references_exist_and_ids_are_filename_safe(self):
        aliases = self.aliases()
        canonical = aliases["DEV/unsafe:..\\CON"]["canonical_source_id"]
        self.assertEqual(canonical, aliases["DEV_ALIAS"]["canonical_source_id"])
        self.assertEqual(canonical, aliases["TRAIN_BODY"]["canonical_source_id"])
        self.assertEqual(
            aliases["TRAIN_0"]["canonical_source_id"],
            aliases["TRAIN_ALIAS"]["canonical_source_id"],
        )
        for source_id, mapping in self.manifest["file_mapping"].items():
            self.assertRegex(source_id, r"^[A-Za-z0-9_-]+$")
            self.assertLess(len(source_id), 128)
            self.assertTrue((self.output_dir / mapping["full"]).is_file())
        for filename in ("test.jsonl", "validation.jsonl", "smoke_test.jsonl"):
            for row in read_jsonl(self.output_dir / "eval" / filename):
                for source_id in row["source_ids"]:
                    mapping = self.manifest["file_mapping"][source_id]
                    self.assertTrue((self.output_dir / mapping["full"]).is_file())
                    if filename == "smoke_test.jsonl":
                        self.assertTrue((self.output_dir / mapping["smoke"]).is_file())
        for row in read_jsonl(self.output_dir / "eval/train_sft.jsonl"):
            self.assertTrue((self.output_dir / self.manifest["file_mapping"][row["source_id"]]["full"]).is_file())
        dedup = self.manifest["counts"]["body_deduplication"]
        self.assertGreaterEqual(dedup["cross_split_duplicate_contexts"], 1)

    # 检查按标题、正文、题干以及间接关联关系查重的效果。
    def test_title_body_question_and_transitive_leakage_are_removed(self):
        train = read_jsonl(self.output_dir / "eval/train_sft.jsonl")
        validation = read_jsonl(self.output_dir / "eval/validation.jsonl")
        final_ids = {row["question_id"] for row in train + validation}
        self.assertFalse(any(question_id.startswith("DROP_") for question_id in final_ids))
        self.assertNotIn("TRAIN_BLANK_Q", final_ids)
        self.assertNotIn("TRAIN_BLANK_A", final_ids)
        self.assertIn("TRAIN_DUP_FIRST", final_ids)
        self.assertIn("TRAIN_ALIAS_Q", final_ids)
        removed = self.manifest["removed"]["train"]
        self.assertEqual(removed["dev_title_overlap"], 2)
        self.assertEqual(removed["dev_body_overlap"], 1)
        self.assertEqual(removed["dev_connected_document_group"], 1)
        self.assertEqual(removed["dev_question_overlap"], 1)
        self.assertEqual(removed["duplicate_train_question"], 1)
        self.assertEqual(removed["empty_context_text"], 1)
        self.assertEqual(removed["questions_in_invalid_context"], 1)
        self.assertEqual(removed["empty_question"], 1)
        self.assertEqual(removed["empty_answers"], 1)

    # 检查各数据划分之间不存在文档组或规范化问题交叉。
    def test_document_groups_and_questions_do_not_cross_splits(self):
        split_groups = self.manifest["split_groups"]
        for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
            self.assertTrue(set(split_groups[first]).isdisjoint(split_groups[second]))
        self.assertEqual(len(split_groups["train"]), 9)
        self.assertEqual(len(split_groups["validation"]), 1)
        self.assertEqual(split_groups["validation_actual_group_fraction"], 0.1)
        aliases = self.aliases()
        self.assertEqual(aliases["TRAIN_0"]["document_group"], aliases["TRAIN_ALIAS"]["document_group"])
        split_sources = {
            "train": {row["source_id"] for row in read_jsonl(self.output_dir / "eval/train_sft.jsonl")},
            "validation": {source for row in read_jsonl(self.output_dir / "eval/validation.jsonl") for source in row["source_ids"]},
            "test": {source for row in read_jsonl(self.output_dir / "eval/test.jsonl") for source in row["source_ids"]},
        }
        for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
            self.assertTrue(split_sources[first].isdisjoint(split_sources[second]))
        title_splits = {}
        for alias in self.manifest["raw_source_mapping"]:
            for split, sources in split_sources.items():
                if alias["canonical_source_id"] in sources:
                    title_splits.setdefault(alias["title"], set()).add(split)
        self.assertTrue(all(len(splits) == 1 for splits in title_splits.values()))
        rows = {
            "train": read_jsonl(self.output_dir / "eval/train_sft.jsonl"),
            "validation": read_jsonl(self.output_dir / "eval/validation.jsonl"),
            "test": read_jsonl(self.output_dir / "eval/test.jsonl"),
        }
        raw_questions = {
            item["query_id"]: prepare_cmrc._question_key(item["query_text"])
            for record in self.dev + self.train for item in record["qas"]
        }
        question_sets = {
            split: {raw_questions[row["question_id"]] for row in records}
            for split, records in rows.items()
        }
        self.assertTrue(question_sets["train"].isdisjoint(question_sets["validation"]))
        self.assertTrue(question_sets["train"].isdisjoint(question_sets["test"]))

    # 检查微调样本选取首个非空答案，验证集仍保留多份参考答案。
    def test_alpaca_uses_first_nonblank_answer_and_validation_keeps_references(self):
        rows = read_jsonl(self.output_dir / "eval/train_sft.jsonl")
        raw = {item["query_id"]: item for record in self.train for item in record["qas"]}
        for row in rows:
            self.assertEqual(set(row), {"instruction", "input", "output", "source_id", "question_id"})
            expected = next(answer.strip() for answer in raw[row["question_id"]]["answers"] if answer.strip())
            self.assertEqual(row["output"], expected)
            self.assertIn(raw[row["question_id"]]["query_text"], row["input"])
            full = (self.output_dir / self.manifest["file_mapping"][row["source_id"]]["full"]).read_text(encoding="utf-8")
            original = full.split("\n\n", 1)[1][:-1]
            self.assertIn(original, row["input"])
        validation = read_jsonl(self.output_dir / "eval/validation.jsonl")
        self.assertTrue(validation)
        self.assertTrue(all(len(row["answers"]) == 2 for row in validation))

    # 检查小规模知识库包含测试证据，干扰文档只来自最终训练划分。
    def test_smoke_uses_test_evidence_and_only_final_train_distractors(self):
        smoke = read_jsonl(self.output_dir / "eval/smoke_test.jsonl")
        test = read_jsonl(self.output_dir / "eval/test.jsonl")
        self.assertEqual(len(smoke), 1)
        self.assertTrue(all(row in test for row in smoke))
        selection = self.manifest["smoke_selection"]
        evidence = {source for row in smoke for source in row["source_ids"]}
        self.assertEqual(evidence, set(selection["evidence_source_ids"]))
        train_sources = {row["source_id"] for row in read_jsonl(self.output_dir / "eval/train_sft.jsonl")}
        self.assertEqual(len(selection["distractor_source_ids"]), 2)
        self.assertTrue(set(selection["distractor_source_ids"]).issubset(train_sources))
        self.assertTrue(evidence.isdisjoint(selection["distractor_source_ids"]))
        self.assertEqual(len(list((self.output_dir / "knowledge/smoke").glob("*.txt"))), 3)

    # 验证重跑输出逐字节一致，并保留不归程序管理的文件。
    def test_repeat_is_byte_deterministic_and_preserves_unowned_files(self):
        marker = self.output_dir / "user-owned.txt"
        marker.write_text("keep", encoding="utf-8")
        before = self.snapshot()
        global_state = random.getstate()
        repeated = self.run_prepare()
        self.assertEqual(before, self.snapshot())
        self.assertEqual(repeated, self.manifest)
        self.assertEqual(global_state, random.getstate())
        self.assertEqual(marker.read_text(encoding="utf-8"), "keep")

    # 检查变更已有生成参数时拒绝写入，避免混用不同版本。
    def test_parameter_changes_are_rejected_without_writes(self):
        before = self.snapshot()
        for parameters in (
            {"seed": prepare_cmrc.DEFAULT_SEED + 1},
            {"smoke_questions": 2},
            {"distractors": 3},
        ):
            with self.subTest(parameters=parameters):
                with self.assertRaisesRegex(ValueError, "new output directory"):
                    self.run_prepare(**parameters)
                self.assertEqual(before, self.snapshot())

    # 检查包括试验集在内的原始输入变更后，已有输出保持不变。
    def test_changed_raw_input_including_trial_is_rejected_without_writes(self):
        before = self.snapshot()
        for split in ("train", "dev", "trial"):
            path = self.data_dir / "cmrc2018_{}.json".format(split)
            original = path.read_bytes()
            try:
                path.write_bytes(original + b"\n")
                with self.subTest(split=split):
                    with self.assertRaisesRegex(ValueError, "new output directory"):
                        self.run_prepare()
                    self.assertEqual(before, self.snapshot())
            finally:
                path.write_bytes(original)

    # 核对清单中的来源、许可证、文件摘要和生成物。
    def test_manifest_hashes_provenance_license_and_generated_files(self):
        self.assertEqual(self.manifest["source_commit"], prepare_cmrc.SOURCE_COMMIT)
        self.assertEqual(self.manifest["source"]["url"], "https://github.com/ymcui/cmrc2018")
        self.assertEqual(self.manifest["source"]["license"], "CC-BY-SA-4.0")
        for info in self.manifest["raw_files"].values():
            data = (self.raw_dir / info["path"]).read_bytes()
            self.assertEqual(info["sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(info["bytes"], len(data))
        self.assertEqual(self.manifest["raw_files"]["trial"]["role"], "provenance_only_not_independent_test")
        self.assertFalse(any(alias["split"] == "trial" for alias in self.manifest["raw_source_mapping"]))
        for relative, info in self.manifest["generated_files"].items():
            data = (self.output_dir / relative).read_bytes()
            self.assertEqual(info["sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(info["bytes"], len(data))
            self.assertFalse(data.startswith(b"\xef\xbb\xbf"))
            data.decode("utf-8")

    # 确认已经过人工修改的生成文件不会被静默覆盖。
    def test_modified_generated_file_is_not_silently_overwritten(self):
        path = self.output_dir / "eval/test.jsonl"
        original = path.read_bytes()
        try:
            path.write_bytes(b"externally modified\n")
            before = self.snapshot()
            with self.assertRaisesRegex(ValueError, "externally modified"):
                self.run_prepare()
            self.assertEqual(before, self.snapshot())
        finally:
            path.write_bytes(original)

    # 检查程序能够补回清单中存在但磁盘上缺失的文件。
    def test_missing_owned_file_is_recreated(self):
        path = self.output_dir / "eval/smoke_test.jsonl"
        original = path.read_bytes()
        path.unlink()
        self.run_prepare()
        self.assertEqual(path.read_bytes(), original)

    # 验证参数无效或输入输出路径重叠时不会写入数据。
    def test_invalid_parameters_and_raw_overlap_do_not_write(self):
        before = self.snapshot()
        for parameters in (
            {"smoke_questions": -1}, {"distractors": -1}, {"seed": True},
            {"smoke_questions": 51}, {"distractors": 101},
        ):
            with self.subTest(parameters=parameters):
                with self.assertRaises(ValueError):
                    self.run_prepare(**parameters)
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            prepare_cmrc.prepare(self.raw_dir, self.data_dir, prepare_cmrc.SOURCE_COMMIT)
        with self.assertRaisesRegex(ValueError, "requires source commit"):
            prepare_cmrc.prepare(self.raw_dir, self.output_dir, "0" * 40)
        self.assertEqual(before, self.snapshot())

    # 检查命令行默认值与参数错误处理，不执行完整预处理。
    def test_cli_defaults_and_error_handling_without_processing(self):
        counts = {"train_sft_questions": 1, "validation_questions": 0, "test_questions": 1, "smoke_questions": 1}
        arguments = ["--raw-dir", str(self.raw_dir), "--output-dir", str(self.output_dir),
                     "--source-commit", prepare_cmrc.SOURCE_COMMIT]
        with mock.patch.object(prepare_cmrc, "prepare", return_value={"counts": counts}) as prepare:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(prepare_cmrc.main(arguments), 0)
            self.assertEqual(prepare.call_args.kwargs["seed"], 20261129)
            self.assertEqual(prepare.call_args.kwargs["smoke_questions"], 50)
            self.assertEqual(prepare.call_args.kwargs["distractors"], 100)
        with mock.patch.object(prepare_cmrc, "prepare", side_effect=ValueError("new output directory")):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    prepare_cmrc.main(arguments)
            self.assertEqual(error.exception.code, 2)

    # 检查空样本仍生成符合约定的空输出和知识库目录。
    def test_empty_fixture_emits_empty_outputs_and_knowledge_directories(self):
        raw_dir = self.root / "empty-raw"
        raw_dir.mkdir()
        write_json(raw_dir / "cmrc2018_train.json", [])
        write_json(raw_dir / "cmrc2018_dev.json", [])
        output = self.root / "empty-prepared"
        manifest = prepare_cmrc.prepare(
            raw_dir, output, prepare_cmrc.SOURCE_COMMIT,
            smoke_questions=0, distractors=0,
        )
        for relative in ("knowledge/full", "knowledge/smoke", "eval"):
            self.assertTrue((output / relative).is_dir())
        for filename in ("test.jsonl", "validation.jsonl", "train_sft.jsonl", "smoke_test.jsonl"):
            self.assertEqual((output / "eval" / filename).read_bytes(), b"")
        self.assertEqual(manifest["counts"]["knowledge_full_documents"], 0)
        self.assertEqual(manifest["counts"]["knowledge_smoke_documents"], 0)
        self.assertEqual(prepare_cmrc.prepare(
            raw_dir, output, prepare_cmrc.SOURCE_COMMIT,
            smoke_questions=0, distractors=0,
        ), manifest)

    # 确认小数据集的抽样量受可用记录数限制，并保护已有的外部文件。
    def test_tiny_direct_raw_fixture_caps_selection_and_protects_unowned_output(self):
        raw_dir = self.root / "tiny-raw"
        raw_dir.mkdir()
        train = [document("TINY_TRAIN", "小训练标题", "小训练原文", [qa("TINY_TRAIN_Q", "小训练问题")])]
        dev = [document("TINY_DEV", "小测试标题", "小测试原文", [qa("TINY_DEV_Q", "小测试问题")])]
        write_json(raw_dir / "cmrc2018_train.json", train)
        write_json(raw_dir / "cmrc2018_dev.json", dev)
        output = self.root / "tiny-prepared"
        output.mkdir()
        (output / "eval").mkdir()
        foreign = output / "eval/test.jsonl"
        foreign.write_text("user-owned", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "unowned"):
            prepare_cmrc.prepare(raw_dir, output, prepare_cmrc.SOURCE_COMMIT)
        self.assertEqual(foreign.read_text(encoding="utf-8"), "user-owned")
        self.assertFalse((output / "manifest.json").exists())
        foreign.unlink()
        result = prepare_cmrc.prepare(raw_dir, output, prepare_cmrc.SOURCE_COMMIT)
        self.assertEqual(result["counts"]["train_sft_questions"], 1)
        self.assertEqual(result["counts"]["validation_questions"], 0)
        self.assertEqual(result["counts"]["smoke_questions"], 1)
        self.assertEqual(result["counts"]["smoke_distractor_documents"], 1)
        self.assertTrue(result["warnings"])
        self.assertNotIn("trial", result["raw_files"])
        heldout_questions = {row["question"] for row in read_jsonl(output / "eval/test.jsonl")}
        self.assertEqual(heldout_questions, {"小测试问题"})
        with mock.patch.object(prepare_cmrc.random, "Random", wraps=random.Random):
            self.assertEqual(prepare_cmrc.prepare(raw_dir, output, prepare_cmrc.SOURCE_COMMIT), result)


if __name__ == "__main__":
    unittest.main()
