from pathlib import Path
import sys
import sqlite3
import json
import tempfile
import unittest
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p6 import supplement as agent


class CrossCheckTests(unittest.TestCase):
    def test_generated_index_is_reused_without_cloud(self):
        import numpy as np
        from p6 import extension_index
        engine = Mock()
        engine.pipeline.retrieve.return_value = {"selected":[]}
        engine.pipeline.embedder.embed.return_value = np.array([[1., 0.]])
        engine._call_llm.return_value = "1968年"
        question = "南京长江大桥哪年通车？"
        local = dict(mode="live", strategy="hybrid_top1", citations=[],
                     answer=agent.NO_CONTEXT_ANSWER, latency_seconds=0)
        with tempfile.TemporaryDirectory() as tmp, patch.object(
                extension_index, "DB", Path(tmp)/"generated-passages.sqlite3"), patch.object(
                agent, "CACHE", Path(tmp)/"wiki.sqlite3"), patch.dict("os.environ", DEEPSEEK_API_KEY="mock-only"), patch.object(
                agent, "cloud_answer", return_value=dict(answer="1968年", title="南京长江大桥",
                summary="南京长江大桥于1968年通车。")) as cloud:
            first = agent.resolve(question, local, engine)
            with patch.dict("os.environ", DEEPSEEK_API_KEY=""):
                again = agent.resolve(question, local, engine)
                unrelated = agent.resolve("北京在哪儿？", local, engine)
            self.assertTrue(first["added_source"])
            self.assertFalse(again["added_source"])
            self.assertEqual(again["citations"], first["citations"])
            self.assertEqual(again["citations"][0]["score"], round(2/61, 4))
            self.assertEqual(unrelated["citations"], [])
            engine._stream_llm.return_value = iter(["1968", "年"])
            events = iter([("citations", dict(local, citations=[{"text":"未采纳"}])),
                           ("token", {"text": agent.NO_CONTEXT_ANSWER}), ("done", local)])
            frames = agent.route_stream(question, events, engine)
            self.assertEqual(next(frames), ("token", {"text": "1968"}))
            self.assertEqual(next(frames), ("token", {"text": "年"}))
            event, final = next(frames)
            self.assertEqual(event, "done")
            self.assertEqual(final["citations"], again["citations"])
            cloud.assert_called_once()

    def test_cache_is_separate_from_citations(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(agent, "CACHE", Path(temp)/"wiki.db"):
            self.assertFalse(agent.related_texts("南京长江大桥", "1968年"))
            db = sqlite3.connect(agent.CACHE)
            db.execute("CREATE TABLE wiki(term TEXT, chunks TEXT)")
            chunk = dict(title="南京长江大桥", source_id="wiki-146220", text="南京长江大桥建成于1968年。")
            db.execute("INSERT INTO wiki VALUES (?,?)", (chunk["title"], json.dumps([chunk])))
            db.commit()
            db.close()
            question = "南京长江大桥何时建成？"
            self.assertFalse(agent.related_texts(question, "1970年"))
            self.assertFalse(agent.related_texts("另一座桥", "1968年"))
            with patch.dict("os.environ", DEEPSEEK_API_KEY="mock-only"), patch.object(
                    agent, "cloud_answer", return_value={"answer":"1968年。"}) as cloud:
                result = agent.resolve(question, dict(mode="live", strategy="hybrid_top1",
                    answer=agent.NO_CONTEXT_ANSWER, citations=[{"text":"unused"}], latency_seconds=0))
            self.assertEqual(result["citations"], [])
            self.assertEqual(result["related"][0]["wiki_id"], 146220)
            self.assertEqual(result["rejected"][0]["text"], "unused")
            self.assertNotIn(chunk["text"], cloud.call_args.args[0])


@patch.dict("os.environ", DEEPSEEK_API_KEY="mock-only")
@patch.object(agent, "cloud_answer", return_value={"answer":"cloud result"})
class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.local = dict(answer=agent.NO_CONTEXT_ANSWER, mode="live", strategy="hybrid_top1",
                          citations=[{"text":"private"}], latency_seconds=1)

    def test_local(self, cloud):
        for changes in (dict(answer="yes"), dict(mode="preview"), dict(strategy="no_rag")):
            result = dict(self.local, **changes)
            self.assertIs(agent.resolve("q", result), result)
        cloud.assert_not_called()

    @patch.object(agent, "indexed", side_effect=lambda *a, **kw: iter(()))
    def test_retry_uses_actual_passage(self, index, cloud):
        engine = Mock()
        chunk = dict(chunk_id="c2", title="罗店镇（金华市）", text="罗店镇位于金华市婺城区。", source_id="s2")
        engine.pipeline.retrieve.return_value = dict(queries=["罗店镇"], selected=[
            dict(chunk=dict(chunk, chunk_id="c1", title="无关文档"), rrf_score=0.03),
            dict(chunk=chunk, rrf_score=0.0275)])
        engine._call_llm.return_value = "婺城区。"
        result = agent.resolve("罗店镇在金华市哪个区？", self.local, engine)
        self.assertEqual(result["mode"], "live")
        self.assertEqual(result["citations"][0]["source_id"], "s2")
        self.assertEqual(result["citations"][0]["score"], 0.0275)
        self.assertEqual(result["citations"][0]["text"], chunk["text"])
        engine._call_llm.assert_called_once()
        cloud.assert_not_called()
        engine._call_llm.return_value = "不在原文里的回答"
        result = agent.resolve("罗店镇在金华市哪个区？", self.local, engine)
        self.assertEqual(result["citations"], [])
        cloud.assert_called_once()

    @patch.dict("os.environ", DEEPSEEK_API_KEY="")
    def test_no_key(self, cloud):
        self.assertIs(agent.resolve("q", self.local), self.local)
        cloud.assert_not_called()

    def test_empty(self, cloud):
        result = agent.resolve("q", dict(self.local, citations=[], answer="guess"))
        self.assertEqual(result["mode"], "cloud")

    def test_stream(self, cloud):
        events = [("citations", self.local)]
        events.extend(("token", {"text": c}) for c in self.local["answer"])
        events.append(("done", self.local))
        output = list(agent.route_stream("q", iter(events)))
        self.assertEqual([e for e,d in output], ["token","done"])
        self.assertEqual(output[-1][1]["citations"], [])
        self.assertEqual(output[-1][1]["answer"], "cloud result")
        cloud.assert_called_once_with(agent.NO_RAG_PROMPT.format(question="q"))

    def test_timeout(self, cloud):
        cloud.side_effect = TimeoutError()
        self.assertEqual(agent.resolve("q",self.local)["answer"], self.local["answer"])

    def test_background_separate(self, cloud):
        cloud.return_value = dict(answer="A", title="T", summary="Explanation", citations=["invented"])
        result = agent.resolve("q", self.local)
        self.assertEqual(result["background"], dict(title="T", text="Explanation", highlights=[]))
        self.assertEqual(result["citations"], [])
        cloud.return_value = dict(answer="A", summary=None)
        self.assertIsNone(agent.resolve("q", self.local)["background"])

    def test_background_highlights(self, cloud):
        cloud.return_value = dict(answer="1968年。", title="南京长江大桥", summary="南京长江大桥建成于1968年。")
        result = agent.resolve("南京长江大桥何时建成？", self.local)
        terms = result["background"]["highlights"]
        self.assertIn(dict(term="南京长江大桥", kind="query"), terms)
        self.assertIn(dict(term="1968年", kind="answer"), terms)
        self.assertEqual(result["citations"], [])
