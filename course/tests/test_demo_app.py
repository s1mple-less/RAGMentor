# 用隔离的临时实验目录和本地服务测试页面接口、请求限流、流式消息、对比模式与错误响应。

import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from p6.experiments import ExperimentRepository
from p6.qa_engine import (
    PreviewQaEngine,
    extract_highlight_terms,
    select_adaptive_chunks,
)
from p6.rate_limit import ConcurrencyGuard, SlidingWindowRateLimiter
from p6.server import create_server


class RateLimitTests(unittest.TestCase):
    # 模拟时间推进，检查滑动窗口达到上限时拒绝请求，过期后恢复。
    def test_sliding_window_blocks_and_recovers(self):
        now = [100.0]
        limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=10.0, clock=lambda: now[0])

        ok1, meta1 = limiter.allow("1.2.3.4")
        ok2, meta2 = limiter.allow("1.2.3.4")
        ok3, meta3 = limiter.allow("1.2.3.4")
        self.assertTrue(ok1)
        self.assertEqual(meta1["remaining"], 1)
        self.assertTrue(ok2)
        self.assertEqual(meta2["remaining"], 0)
        self.assertFalse(ok3)
        self.assertGreaterEqual(meta3["retry_after_seconds"], 1.0)

        # 另一地址有独立的请求额度。
        ok_other, _ = limiter.allow("5.6.7.8")
        self.assertTrue(ok_other)

        # 将模拟时钟推进到窗口之外，验证额度恢复。
        now[0] += 11.0
        ok4, _ = limiter.allow("1.2.3.4")
        self.assertTrue(ok4)

    # 验证并发名额用尽和释放后的获取行为。
    def test_concurrency_guard(self):
        guard = ConcurrencyGuard(max_concurrent=1, acquire_timeout=0.05)
        self.assertTrue(guard.acquire())
        self.assertFalse(guard.acquire())
        guard.release()
        self.assertTrue(guard.acquire())
        guard.release()


class QaEngineTests(unittest.TestCase):
    # 检查分数比例筛选是否保留首段，并在后续片段分数过低时停止。
    def test_adaptive_context_selection_respects_score_ratio(self):
        candidates = [
            {"chunk": {"chunk_id": "a#0"}, "rrf_score": 1.0},
            {"chunk": {"chunk_id": "b#0"}, "rrf_score": 0.8},
            {"chunk": {"chunk_id": "c#0"}, "rrf_score": 0.4},
        ]
        selected = select_adaptive_chunks(candidates, max_k=4, score_ratio=0.72)
        self.assertEqual([s["chunk"]["chunk_id"] for s in selected], ["a#0", "b#0"])

    # 检查引用高亮优先保留答案原文，再补充问题关键词。
    def test_highlight_extraction_prioritizes_answer_spans(self):
        text = "罗店镇位于浙江省金华市婺城区北部，以花卉苗木著称。"
        terms = extract_highlight_terms("罗店镇在哪个区？", "金华市婺城区", text)
        self.assertTrue(any(t["kind"] == "answer" and "金华市婺城区" in t["term"] for t in terms))
        self.assertTrue(any(t["kind"] == "query" and "罗店镇" in t["term"] for t in terms))

    # 验证预览引擎的单次回答、对照回答和流式事件。
    def test_preview_engine_ask_compare_and_stream(self):
        engine = PreviewQaEngine()
        res = engine.ask("《战国无双3》主打哪两大游戏模式？", strategy="hybrid_top1")
        self.assertEqual(res["mode"], "preview")
        self.assertIn("战史演武", res["answer"])
        self.assertEqual(len(res["citations"]), 1)
        self.assertEqual(res["citations"][0]["source_id"], "demo_sw3")

        cmp_res = engine.compare("林俊贤在1991年出演了哪部电视剧？", rag_strategy="adaptive_context")
        self.assertEqual(cmp_res["no_rag"]["citations"], [])
        self.assertIn("人海骄阳", cmp_res["rag"]["answer"])
        self.assertGreaterEqual(len(cmp_res["rag"]["citations"]), 1)

        events = list(engine.ask_stream("CMRC2018 采用什么开源许可协议？", strategy="hybrid_top1"))
        event_names = [name for name, _ in events]
        self.assertEqual(event_names[0], "citations")
        self.assertIn("token", event_names)
        self.assertEqual(event_names[-1], "done")


class ExperimentRepositoryTests(unittest.TestCase):
    # 检查真实实验排在示例之前，逐题记录能按条件筛选。
    def test_loads_real_run_ahead_of_sample_and_filters_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "full3219-v1"
            (run_dir / "hybrid_top1").mkdir(parents=True)
            (run_dir / "no_rag").mkdir(parents=True)

            gold_path = root / "test.jsonl"
            gold_path.write_text(
                "\n".join([
                    json.dumps({"question_id": "Q1", "question": "问题一", "answers": ["甲"], "source_ids": ["s1"]}, ensure_ascii=False),
                    json.dumps({"question_id": "Q2", "question": "问题二", "answers": ["乙"], "source_ids": ["s2"]}, ensure_ascii=False),
                ]) + "\n",
                encoding="utf-8",
            )
            (run_dir / "summary.json").write_text(
                json.dumps({
                    "no_rag": {
                        "total_questions": 2,
                        "prediction_records": 2,
                        "missing_predictions": 0,
                        "exact_match_percent": 0.0,
                        "character_f1_percent": 10.0,
                        "retrieval_hit_at_k_percent": None,
                        "top_k": 4,
                    },
                    "hybrid_top1": {
                        "total_questions": 2,
                        "prediction_records": 2,
                        "missing_predictions": 0,
                        "exact_match_percent": 50.0,
                        "character_f1_percent": 75.0,
                        "retrieval_hit_at_k_percent": 50.0,
                        "top_k": 1,
                    },
                }),
                encoding="utf-8",
            )
            (run_dir / "hybrid_top1" / "predictions.jsonl").write_text(
                "\n".join([
                    json.dumps({"question_id": "Q1", "answer": "甲", "retrieved_source_ids": ["s1"], "latency_seconds": 1.0}, ensure_ascii=False),
                    json.dumps({"question_id": "Q2", "answer": "丙", "retrieved_source_ids": ["s9"], "latency_seconds": 2.0}, ensure_ascii=False),
                ]) + "\n",
                encoding="utf-8",
            )

            repo = ExperimentRepository(search_dirs=[root], gold_files=[gold_path], include_sample=True)
            runs = repo.list_runs()
            # 真实批次应排在预置样例之前。
            self.assertEqual(runs[0]["run_name"], "full3219-v1")
            self.assertFalse(runs[0]["is_sample"])
            self.assertEqual(runs[0]["highlights"]["f1_gain_over_no_rag"], 65.0)
            top1_cfg = next(c for c in runs[0]["configs"] if c["name"] == "hybrid_top1")
            self.assertAlmostEqual(top1_cfg["avg_latency_seconds"], 1.5)

            em_cases = repo.get_cases("full3219-v1", "hybrid_top1", status="em")
            self.assertEqual(em_cases["filtered_total"], 1)
            self.assertEqual(em_cases["cases"][0]["question_id"], "Q1")

            no_hit_cases = repo.get_cases("full3219-v1", "hybrid_top1", status="no_hit")
            self.assertEqual(no_hit_cases["filtered_total"], 1)
            self.assertEqual(no_hit_cases["cases"][0]["question_id"], "Q2")


class DemoServerHttpTests(unittest.TestCase):
    # 为测试类 cls 启动独立的本地 HTTP 服务，避免依赖真实模型。
    @classmethod
    def setUpClass(cls):
        cls.httpd = create_server(
            host="127.0.0.1",
            port=0,
            force_demo=True,
            rate_limit=5,
            rate_window=60.0,
            quiet=True,
        )
        cls.port = cls.httpd.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    # 关闭测试类 cls 使用的服务并释放端口。
    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    # 向测试路径 path 发送 method 指定的 HTTP 请求，body 为可选请求体。
    def _request(self, path, method="GET", body=None):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method)
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(req, timeout=5) as resp:
                return resp.status, dict(resp.headers), resp.read().decode("utf-8")
        except urllib.error.HTTPError as err:
            try:
                return err.code, dict(err.headers), err.read().decode("utf-8")
            finally:
                err.close()

    # 检查静态页面、服务状态与实验查询接口是否正常响应。
    def test_static_and_health_and_experiments(self):
        status, headers, html = self._request("/")
        self.assertEqual(status, 200)
        self.assertIn("RAGMentor", html)
        self.assertEqual(headers.get("X-Content-Type-Options"), "nosniff")

        status, _, body = self._request("/api/health")
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertTrue(payload["read_only"])
        self.assertEqual(payload["engine"]["mode"], "preview")

        status, _, exp_body = self._request("/api/experiments")
        self.assertEqual(status, 200)
        runs = json.loads(exp_body)["runs"]
        self.assertGreaterEqual(len(runs), 1)

        run_name = runs[0]["run_name"]
        status, _, cases_body = self._request(f"/api/experiments/{run_name}/cases?config=hybrid_top1")
        self.assertEqual(status, 200)
        self.assertGreaterEqual(json.loads(cases_body)["filtered_total"], 1)

    # 检查问答、流式、对比接口以及对非法路径与未开放写入请求的处理。
    def test_ask_stream_compare_and_readonly_security(self):
        # 拒绝访问静态目录以外的文件。
        status, _, _ = self._request("/../server.py")
        self.assertIn(status, (403, 404))

        # 未开放的写入请求应返回状态码 405。
        status, _, _ = self._request("/api/delete-all", method="POST", body={"x": 1})
        self.assertEqual(status, 405)

        # 验证合法问题的正常响应。
        status, _, body = self._request(
            "/api/ask",
            method="POST",
            body={"question": "罗店镇位于浙江省哪座城市的哪个区？", "strategy": "hybrid_top1"},
        )
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertIn("金华", data["answer"])
        self.assertEqual(len(data["citations"]), 1)

        # 检查流式事件接口。
        status, headers, sse_body = self._request(
            "/api/ask/stream",
            method="POST",
            body={"question": "《战国无双3》主打哪两大游戏模式？", "strategy": "hybrid_top1"},
        )
        self.assertEqual(status, 200)
        self.assertIn("text/event-stream", headers.get("Content-Type", ""))
        self.assertIn("event: citations", sse_body)
        self.assertIn("event: done", sse_body)

        # 检查两种策略的并排对照。
        status, _, cmp_body = self._request(
            "/api/compare",
            method="POST",
            body={"question": "林俊贤在1991年出演了哪部电视剧？", "strategy": "hybrid_top1"},
        )
        self.assertEqual(status, 200)
        cmp_data = json.loads(cmp_body)
        self.assertIn("no_rag", cmp_data)
        self.assertIn("rag", cmp_data)

    # 验证短时间内超过请求上限时服务返回 HTTP 429。
    def test_rate_limit_enforced_with_429(self):
        # 单独创建额度为 2 的测试服务，避免执行顺序改变剩余次数。
        limited = create_server(host="127.0.0.1", port=0, force_demo=True, rate_limit=2, quiet=True)
        port = limited.server_address[1]
        t = threading.Thread(target=limited.serve_forever, daemon=True)
        t.start()
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            codes = []
            for _ in range(3):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/ask",
                    data=json.dumps({"question": "测试问题"}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with opener.open(req, timeout=5) as resp:
                        codes.append(resp.status)
                except urllib.error.HTTPError as err:
                    codes.append(err.code)
                    err.close()
            self.assertEqual(codes, [200, 200, 429])
        finally:
            limited.shutdown()
            limited.server_close()


if __name__ == "__main__":
    unittest.main()
