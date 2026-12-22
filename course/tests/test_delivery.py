# 用小型模拟记录验证校准和测试隔离、选段回放、断点续跑、微调对比和看板读取，防止旧答案混入新策略。

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

COURSE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(COURSE))

from p6.experiments import ExperimentRepository
from p1.lora_comparison import compare, export_dashboard
from p1.run_experiments import run_config, CONFIGS
from p1.step3_gap_analysis import TOP1, TOP4, calibrate, choose, score, check_split, get_gap, validation_inputs
from p1.step5_full_3219_run import split_questions
from p1.ratio_analysis import count_kept
from p1.compare_test_ratios import metrics


# 用回答 answer 和片段数 n 构造一条模拟预测，隔离真实模型和磁盘数据。
def prediction(answer, n=1):
    return {"answer": answer, "retrieved_chunk_ids": list(range(n)),
            "context_sha256": "same", "retrieved_source_ids": ["doc"], "latency_seconds": .12}


class RatioTests(unittest.TestCase):
    def test_inclusive_cutoff_and_ties(self):
        # 门槛包含等号。比例分别为 72%、98% 和 100% 时，例子中应依次留下四段、三段和两段。
        scores = [1.0, 1.0, .98, .72]
        self.assertEqual([count_kept(scores, r) for r in (.72, .98, 1.)], [4, 3, 2])
        self.assertEqual(count_kept([1., .99, .90, .8], 1.), 1)

    def test_paired_changes(self):
        gold = {q: {"answers": ["北京"], "source_ids": ["doc"]} for q in ("a", "b")}
        group = {"a": prediction("北京", 2), "b": prediction("知识库中没有足够资料。", 1)}
        reference = {"a": {"exact_match": 0}, "b": {"exact_match": 1}}
        result = metrics(gold, group, reference)
        self.assertEqual(result["counts"], [1, 1, 0, 0])
        self.assertEqual((result["gained"], result["lost"], result["refusals"]), (1, 1, 1))


class ReplayTests(unittest.TestCase):
    # 准备两道题及互补的 Top1、Top4 回答，便于判断选段逻辑是否选对。
    def setUp(self):
        self.gold = {q: {"question_id": q, "question": "真实题干" + q,
                         "answers": ["别名", "正确"], "source_ids": ["doc"],
                         "context_sha256": "same"} for q in ["q1", "q2"]}
        self.one = {"q1": prediction("正确"), "q2": prediction("错误")}
        self.four = {"q1": prediction("错误", 4), "q2": prediction("正确", 4)}
        self.groups = {TOP1: self.one, TOP4: self.four}

    # 检查评分使用了逐题选中的回答，交换分差后得分应随之变化。
    def test_score_selected_answers_instead_of_old_baseline(self):
        gaps = {"q1": .02, "q2": .001}
        threshold, _ = calibrate(self.gold, self.groups, gaps)
        selected = choose(self.groups, gaps, threshold, self.gold)
        self.assertEqual(score(self.four, self.gold)["exact_match_count"], 1)
        self.assertEqual(score(selected, self.gold)["exact_match_count"], 2)
        self.assertEqual(score(selected, self.gold)["character_f1_percent"], 100)
        reversed_gaps = {"q1": .001, "q2": .02}
        self.assertEqual(score(choose(self.groups, reversed_gaps, threshold, self.gold),
                               self.gold)["exact_match_count"], 0)

    # 验证校准题与留出题分开，并检查分差刚好等于阈值时取首段。
    def test_split_and_threshold(self):
        subset = split_questions(self.gold, {"q1"})
        self.assertEqual(set(subset), {"q2"})
        self.assertEqual(choose(self.groups, {"q2": .015}, .015, subset)["q2"], self.one["q2"])
        with self.assertRaises(ValueError):
            split_questions(self.gold, set(self.gold))

    # 校准题和测试题的题号不同还不够，同一篇参考文章也不能跨集合。
    def test_validation_disjoint_documents(self):
        left = {"q1": {"source_ids": ["article"]}}
        check_split(left, {"q2": {"source_ids": ["other"]}})
        with self.assertRaises(ValueError):
            check_split(left, {"q1": {"source_ids": ["other"]}})
        with self.assertRaises(ValueError):
            check_split(left, {"q2": {"source_ids": ["article"]}})

    # 分差有方向。缺少验证预测或出现非数值余弦时，禁止继续选阈值。
    def test_validation_integrity(self):
        self.assertAlmostEqual(get_gap({"s1": .81, "s4": .85}), -.04)
        with self.assertRaises(ValueError):
            get_gap({"s1": float("nan"), "s4": .85})
        with self.assertRaises(ValueError):
            validation_inputs(self.gold, {}, {})

    # EM 相同时才比较字符 F1。两者都相同时，倾向于较短的上下文。
    def test_validation_tie_breakers(self):
        gold = {"q": {"answers": ["北京大学"], "source_ids": ["doc"]}}
        groups = {TOP1: {"q": prediction("北")}, TOP4: {"q": prediction("北京", 4)}}
        delta, _ = calibrate(gold, groups, {"q": .003})
        self.assertEqual(delta, .005)
        groups[TOP1]["q"] = prediction("北京")
        delta, _ = calibrate(gold, groups, {"q": .003})
        self.assertEqual(delta, .0025)

    # 模拟每批只处理一道题的场景，检查续跑只补齐剩余题目。
    def test_resume_finished_subset(self):
        class Fake:
            # 模拟问答接口，检查传入的 question 是题干而非题号。
            def answer(self, question):
                if not question.startswith("真实题干"):
                    raise AssertionError("sent id")
                return prediction("正确")
        with tempfile.TemporaryDirectory() as tmp:
            # 用 factory 构造模拟引擎，在同一临时目录中运行一批预测。
            def run(factory):
                return run_config(TOP1, CONFIGS[TOP1], factory, self.gold, Path(tmp), {},
                                  SimpleNamespace(batch_size=1, score_only=False))[0]
            self.assertEqual(run(lambda _: Fake())["missing_predictions"], 1)
            completed = run(lambda _: Fake())
            self.assertEqual(run(None), completed)
            self.assertEqual(completed["mean_context_chunks"], 1)
            self.assertEqual(completed["exact_match_percent"], 100)

    # 核对两组模型预测是否按相同题号与输入上下文配对。
    def test_paired_lora(self):
        result = compare(list(self.gold.values()), self.one, self.four)
        self.assertEqual((result["improved"], result["regressed"]), (1, 1))
        self.four["q1"]["context_sha256"] = "different"
        with self.assertRaises(ValueError):
            compare(list(self.gold.values()), self.one, self.four)
        with self.assertRaises(ValueError):
            compare(list(self.gold.values()), self.one, {})

    # 检查配对评测导出的目录和指标能被实验看板读取。
    def test_paired_lora_dashboard_export(self):
        rows = list(self.gold.values())
        for r in rows:
            r["retrieved_source_ids"] = ["doc"]
        result = compare(rows, self.one, self.four)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "p4-paired-hybrid_top1"
            run_dir.mkdir()
            gold_path = Path(tmp) / "gold.jsonl"
            gold_path.write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                encoding="utf-8",
            )
            export_dashboard(run_dir, rows, self.one, self.four, result, "hybrid_top1")
            repo = ExperimentRepository([Path(tmp)], gold_files=[gold_path], include_sample=False)
            run, = repo.list_runs()
            self.assertEqual([c["name"] for c in run["configs"]], ["lora_base_top1", "lora_tuned_top1"])
            self.assertEqual(run["configs"][0]["retrieval_hit_at_k_percent"], 100.0)
            cases = repo.get_cases("p4-paired-hybrid_top1", "lora_tuned_top1")
            self.assertEqual(cases["stats"]["total"], 2)
            self.assertTrue(all(c["retrieval_hit"] for c in cases["cases"]))


class DashboardTests(unittest.TestCase):
    # 检查缺少参考题文件时也能查看已合并的逐题结果。
    def test_packed_results_without_gold(self):
        repo = ExperimentRepository([COURSE / "p1"], include_sample=False)
        run, = repo.list_runs()
        self.assertTrue(run["has_case_viewer"])
        self.assertEqual(run["total_questions"], 3219)
        for cfg in run["configs"]:
            self.assertIsNotNone(cfg["avg_latency_seconds"])
            cases = repo.get_cases(run["run_name"], cfg["name"], query="DEV_49_QUERY_3")
            self.assertEqual(cases["filtered_total"], 1)
            self.assertEqual(cases["stats"]["total"], 3219)
            if cfg["name"] == "no_rag":
                self.assertIsNone(cases["cases"][0]["retrieval_hit"])
            if cfg["name"] == "hybrid_selected":
                self.assertEqual(cases["stats"]["em"], 743)

    # 确认计算进度时跳过尚未写完的末行。
    def test_partial_progress_ignores_incomplete_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test-run" / TOP1
            path.mkdir(parents=True)
            (path.parent / "run.json").write_text(json.dumps({"count": 2}))
            (path / "config.json").write_text("{}")
            (path / "predictions.jsonl").write_bytes(b'{"question_id":"a"}\n{"question')
            item, = ExperimentRepository([Path(tmp)]).progress()
            self.assertEqual((item["done"], item["total"]), (1, 2))
