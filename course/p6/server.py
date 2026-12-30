"""[P6] 使用 Python 标准库提供静态网页、问答、流式事件和实验看板接口。
直接启动服务时可执行 python course/p6/server.py --host 127.0.0.1 --port 7860，加 --demo 强制使用预览模式。"""

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import sys
import urllib.error
from urllib.parse import parse_qs, unquote, urlparse

DEMO_DIR = Path(__file__).resolve().parent
COURSE_DIR = DEMO_DIR.parent
if str(COURSE_DIR) not in sys.path:
    sys.path.insert(0, str(COURSE_DIR))

from p6 import supplement
from p6.experiments import ExperimentRepository  # noqa: E402
from p6.qa_engine import STRATEGY_MAP, build_qa_engine  # noqa: E402
from p6.rate_limit import ConcurrencyGuard, SlidingWindowRateLimiter  # noqa: E402

STATIC_DIR = (DEMO_DIR / "static").resolve()
MAX_BODY_BYTES = 8192
MAX_QUESTION_CHARS = 300


class DemoAppState:
    # 保存服务共享对象。qa_engine 处理问答，experiment_repo 读取历史实验，rate_limiter 控制请求频率。
    # concurrency_guard 控制并发推理数，trust_proxy 决定是否采信代理提供的访问来源。
    def __init__(
        self,
        qa_engine,
        experiment_repo,
        rate_limiter=None,
        concurrency_guard=None,
        trust_proxy=False,
    ):
        self.qa_engine = qa_engine
        self.experiment_repo = experiment_repo
        self.rate_limiter = rate_limiter or SlidingWindowRateLimiter(
            max_requests=20, window_seconds=60.0
        )
        self.concurrency_guard = concurrency_guard or ConcurrencyGuard(
            max_concurrent=2, acquire_timeout=15.0
        )
        self.trust_proxy = bool(trust_proxy)


# 从请求处理器 handler 读取客户端地址。仅在 trust_proxy 已开启时读取代理转发的 IP。
def _client_ip(handler, trust_proxy):
    if trust_proxy:
        cf_ip = handler.headers.get("CF-Connecting-IP")
        if cf_ip:
            return cf_ip.strip()
        xff = handler.headers.get("X-Forwarded-For")
        if xff:
            return xff.split(",")[0].strip()
    return handler.client_address[0] if handler.client_address else "unknown"


class DemoRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    # format 是日志模板，args 是填入模板的值。服务开启 quiet 时跳过普通访问日志。
    def log_message(self, format, *args):  # noqa: A002
        if getattr(self.server, "quiet", False):
            return
        super().log_message(format, *args)

    # 取得当前 HTTP 服务的共享状态，供各请求访问同一个问答引擎和实验库。
    @property
    def app(self):
        return self.server.app_state

    # 写入浏览器安全相关的响应头。
    def _send_security_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        self.send_header("Referrer-Policy", "no-referrer")

    # 按状态码 status 返回 JSON 数据 payload，extra_headers 可补充限流等响应头。
    def _send_json(self, status, payload, extra_headers=None):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(int(status))
        self._send_security_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, str(v))
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    # 读走尚未消费的请求体，避免残留内容影响同一连接的后续请求。
    def _drain_request_body(self):
        raw_len = self.headers.get("Content-Length")
        if not raw_len:
            return
        try:
            length = int(raw_len)
        except ValueError:
            return
        if 0 < length <= MAX_BODY_BYTES:
            self.rfile.read(length)

    # 校验请求大小并解码 JSON，返回请求数据供后续检查。
    def _read_json_body(self):
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise ValueError("Missing Content-Length header")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length <= 0 or length > MAX_BODY_BYTES:
            raise ValueError(f"Request body must be 1..{MAX_BODY_BYTES} bytes")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError("Request body must be valid JSON") from exc
        if not isinstance(data, dict):
            raise ValueError("JSON payload must be an object")
        return data

    # 从请求对象 payload 中取出问题，验证类型、非空和长度限制。
    def _validate_question(self, payload):
        question = payload.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("请输入非空问题")
        question = question.strip()
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"问题长度不能超过 {MAX_QUESTION_CHARS} 字")
        return question

    # 按客户端地址检查频率限制，超限时返回 HTTP 429 及重试信息。
    def _check_rate_limit(self):
        ip = _client_ip(self, self.app.trust_proxy)
        allowed, meta = self.app.rate_limiter.allow(ip)
        if not allowed:
            self._drain_request_body()
            self._send_json(
                HTTPStatus.TOO_MANY_REQUESTS,
                {
                    "error": "请求过于频繁，请稍后再试（已启用公开演示限流保护）。",
                    "rate_limit": meta,
                },
                extra_headers={"Retry-After": int(meta["retry_after_seconds"])},
            )
            return None
        return meta

    # 将请求路径 raw_path 映射到静态资源目录，核对文件范围后返回页面或资源。
    def _serve_static(self, raw_path):
        rel = unquote(raw_path).lstrip("/")
        if not rel:
            rel = "index.html"
        # 先排除可疑路径，再解析文件的实际位置。
        if "\\" in rel or ".." in Path(rel).parts:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden path"})
            return
        candidate = (STATIC_DIR / rel).resolve()
        try:
            candidate.relative_to(STATIC_DIR)
        except ValueError:
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden path"})
            return
        if not candidate.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return
        mime, _ = mimetypes.guess_type(str(candidate))
        content_type = mime or "application/octet-stream"
        if content_type.startswith("text/") or content_type in (
            "application/javascript",
            "application/json",
            "image/svg+xml",
        ):
            content_type += "; charset=utf-8"
        data = candidate.read_bytes()
        self.send_response(int(HTTPStatus.OK))
        self._send_security_headers()
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    # 响应 HEAD 请求，只发送响应头。
    def do_HEAD(self):
        self.do_GET()

    # 按 GET 路径分发页面、服务状态、示例问题和只读实验查询。
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/api/health":
            runs = self.app.experiment_repo.list_runs()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "read_only": True,
                    "engine": self.app.qa_engine.status(),
                    "rate_limit": {
                        "max_requests": self.app.rate_limiter.max_requests,
                        "window_seconds": self.app.rate_limiter.window_seconds,
                        "max_concurrent": self.app.concurrency_guard.max_concurrent,
                    },
                    "experiment_runs": len(runs),
                    "has_real_experiments": any(not r["is_sample"] for r in runs),
                },
            )
            return

        if path == "/api/samples":
            self._send_json(
                HTTPStatus.OK,
                {"questions": self.app.qa_engine.sample_questions()},
            )
            return

        if path == "/api/progress":
            self._send_json(HTTPStatus.OK, {"jobs": self.app.experiment_repo.progress()})
            return
        if path == "/api/experiments":
            runs = self.app.experiment_repo.list_runs()
            self._send_json(HTTPStatus.OK, {"runs": runs})
            return

        if path.startswith("/api/experiments/") and path.endswith("/cases"):
            parts = path.strip("/").split("/")
            if len(parts) == 4:
                run_name = unquote(parts[2])
                qs = parse_qs(parsed.query)
                config_name = (qs.get("config") or [""])[0]
                status_filter = (qs.get("status") or ["all"])[0]
                search_q = (qs.get("q") or [""])[0]
                try:
                    page = int((qs.get("page") or ["1"])[0])
                    page_size = int((qs.get("page_size") or ["20"])[0])
                except ValueError:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid pagination params"})
                    return
                try:
                    payload = self.app.experiment_repo.get_cases(
                        run_name=run_name,
                        config_name=config_name,
                        status=status_filter,
                        query=search_q,
                        page=page,
                        page_size=page_size,
                    )
                except FileNotFoundError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                self._send_json(HTTPStatus.OK, payload)
                return

        if path.startswith("/api/"):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown API route"})
            return

        self._serve_static(path)

    # 检查 POST 请求的路径、限流和参数，再分发到普通问答、流式问答或对比接口。
    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path not in ("/api/ask", "/api/ask/stream", "/api/compare"):
            self._drain_request_body()
            self._send_json(
                HTTPStatus.METHOD_NOT_ALLOWED,
                {"error": "只读演示模式：仅允许问答查询接口。"},
            )
            return

        rate_meta = self._check_rate_limit()
        if rate_meta is None:
            return

        try:
            payload = self._read_json_body()
            question = self._validate_question(payload)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        strategy = str(payload.get("strategy") or "hybrid_top1")
        if strategy not in STRATEGY_MAP:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "不支持的检索策略: " + strategy},
            )
            return

        if not self.app.concurrency_guard.acquire():
            self._send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"error": "当前本地推理队列繁忙，请几秒后重试。"},
            )
            return

        try:
            if path == "/api/ask":
                result = self.app.qa_engine.ask(question, strategy=strategy)
                if self.client_address[0] in ("127.0.0.1", "::1"):
                    result = supplement.resolve(question, result, self.app.qa_engine)
                result["rate_limit"] = rate_meta
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/compare":
                result = self.app.qa_engine.compare(question, rag_strategy=strategy)
                result["rate_limit"] = rate_meta
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/ask/stream":
                self._handle_sse_ask(question, strategy)
                return
        except urllib.error.HTTPError as exc:
            self._send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"error": f"上游模型服务返回 HTTP {exc.code}：{exc.reason}"},
            )
        except urllib.error.URLError as exc:
            self._send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"error": f"模型服务暂不可达：{exc.reason}"},
            )
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": f"推理服务内部错误：{exc}"},
            )
        finally:
            self.app.concurrency_guard.release()

    # 把 question 在 strategy 下产生的问答事件编码成 SSE 消息，逐条发送给浏览器。
    def _handle_sse_ask(self, question, strategy):
        self.send_response(int(HTTPStatus.OK))
        self._send_security_headers()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True

        try:
            events = self.app.qa_engine.ask_stream(question, strategy=strategy)
            if self.client_address[0] in ("127.0.0.1", "::1"):
                events = supplement.route_stream(question, iter(events), self.app.qa_engine)
            for event_name, event_data in events:
                # [P6] SSE 用空行结束一个事件。每帧写完立即刷新，让浏览器能在整段答案完成前显示增量。
                frame = (
                    f"event: {event_name}\n"
                    f"data: {json.dumps(event_data, ensure_ascii=False)}\n\n"
                ).encode("utf-8")
                self.wfile.write(frame)
                self.wfile.flush()
        except urllib.error.HTTPError as exc:
            err = {"error": f"上游模型服务返回 HTTP {exc.code}：{exc.reason}"}
            frame = f"event: error\ndata: {json.dumps(err, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(frame)
            self.wfile.flush()
        except urllib.error.URLError as exc:
            err = {"error": f"模型服务不可达：{exc.reason}"}
            frame = f"event: error\ndata: {json.dumps(err, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(frame)
            self.wfile.flush()
        except BrokenPipeError:
            return


# 创建 HTTP 服务。host、port 为监听地址与端口，assets_dir 为资源根目录，experiments_dir 和 gold_file 指定实验数据与参考答案。
# knowledge_dir、embedder_dir、reranker_dir 分别指定知识库、向量模型和重排模型。llm_url、model 选择生成服务和模型。
# force_demo 强制预览。每个来源在 rate_window 秒内最多请求 rate_limit 次，max_concurrent 限制并发推理数。
# trust_proxy 决定是否信任转发地址，quiet 控制访问日志。返回服务对象，由调用方启动监听循环。
def create_server(
    host="127.0.0.1",
    port=7860,
    assets_dir=None,
    experiments_dir=None,
    knowledge_dir=None,
    embedder_dir=None,
    reranker_dir=None,
    gold_file=None,
    llm_url="http://127.0.0.1:8080/v1/chat/completions",
    model="qwen2.5-3b",
    llm_api_key=None,
    disable_thinking=None,
    force_demo=False,
    rate_limit=20,
    rate_window=60.0,
    max_concurrent=2,
    trust_proxy=False,
    quiet=False,
):
    project_root = COURSE_DIR.parent
    assets = Path(assets_dir).resolve() if assets_dir else (project_root.parent / "RAGAssets").resolve()

    search_dirs = []
    if experiments_dir:
        search_dirs.append(Path(experiments_dir).resolve())
    search_dirs.append(assets / "experiments")
    search_dirs.append(DEMO_DIR / "results")
    search_dirs.append(COURSE_DIR / "p1")

    gold_files = []
    if gold_file:
        gold_files.append(Path(gold_file).resolve())
    gold_files.extend([
        assets / "data" / "cmrc2018" / "eval" / "test.jsonl",
        assets / "data" / "cmrc2018" / "eval" / "smoke_test.jsonl",
    ])

    qa_engine = build_qa_engine(
        assets_dir=assets,
        knowledge_dir=knowledge_dir,
        embedder_dir=embedder_dir,
        reranker_dir=reranker_dir,
        llm_url=llm_url,
        model=model,
        llm_api_key=llm_api_key,
        disable_thinking=disable_thinking,
        force_demo=force_demo,
    )
    repo = ExperimentRepository(
        search_dirs=search_dirs,
        gold_files=gold_files,
        include_sample=True,
    )
    state = DemoAppState(
        qa_engine=qa_engine,
        experiment_repo=repo,
        rate_limiter=SlidingWindowRateLimiter(
            max_requests=rate_limit, window_seconds=rate_window
        ),
        concurrency_guard=ConcurrencyGuard(max_concurrent=max_concurrent),
        trust_proxy=trust_proxy,
    )

    httpd = ThreadingHTTPServer((host, int(port)), DemoRequestHandler)
    httpd.app_state = state
    httpd.quiet = quiet
    return httpd


# 解析命令行参数，创建问答服务并持续处理请求。
def main():
    parser = argparse.ArgumentParser(
        description="RAGMentor P6 lightweight demo & experiment dashboard server"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Bind port (default: 7860)")
    parser.add_argument("--assets-dir", type=Path, help="Path to external RAGAssets directory")
    parser.add_argument("--experiments-dir", type=Path, help="Extra directory containing experiment runs")
    parser.add_argument("--knowledge-dir", type=Path, help="Override knowledge/*.txt directory")
    parser.add_argument("--embedder-dir", type=Path, help="Override multilingual-e5-small model dir")
    parser.add_argument("--reranker-dir", type=Path, help="Override bge-reranker-base model dir")
    parser.add_argument("--gold-file", type=Path, help="Override gold JSONL file for case viewer")
    parser.add_argument(
        "--llm-url",
        default=os.environ.get("RAGMENTOR_LLM_URL", "http://127.0.0.1:8080/v1/chat/completions"),
        help="OpenAI-compatible LLM endpoint (or set RAGMENTOR_LLM_URL)",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("RAGMENTOR_LLM_MODEL", "qwen2.5-3b"),
        help="LLM model name (or set RAGMENTOR_LLM_MODEL)",
    )
    parser.add_argument(
        "--llm-api-key-env",
        default="RAGMENTOR_LLM_API_KEY",
        help="Environment variable name storing optional Bearer API key",
    )
    parser.add_argument("--demo", action="store_true", help="Force offline preview mode")
    parser.add_argument("--rate-limit", type=int, default=20, help="Max QA requests per IP per window")
    parser.add_argument("--rate-window", type=float, default=60.0, help="Rate limit window in seconds")
    parser.add_argument("--max-concurrent", type=int, default=2, help="Max concurrent inference calls")
    parser.add_argument(
        "--trust-proxy",
        action="store_true",
        help="Trust CF-Connecting-IP / X-Forwarded-For behind Cloudflare Tunnel or Nginx",
    )
    args = parser.parse_args()

    llm_api_key = (
        os.environ.get(args.llm_api_key_env)
        or os.environ.get("DASHSCOPE_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or None
    )

    disable_thinking_env = os.environ.get("RAGMENTOR_DISABLE_THINKING")
    disable_thinking = (
        disable_thinking_env.strip().lower() in ("1", "true", "yes", "on")
        if disable_thinking_env is not None and disable_thinking_env.strip() != ""
        else None
    )

    httpd = create_server(
        host=args.host,
        port=args.port,
        assets_dir=args.assets_dir,
        experiments_dir=args.experiments_dir,
        knowledge_dir=args.knowledge_dir,
        embedder_dir=args.embedder_dir,
        reranker_dir=args.reranker_dir,
        gold_file=args.gold_file,
        llm_url=args.llm_url,
        model=args.model,
        llm_api_key=llm_api_key,
        disable_thinking=disable_thinking,
        force_demo=args.demo,
        rate_limit=args.rate_limit,
        rate_window=args.rate_window,
        max_concurrent=args.max_concurrent,
        trust_proxy=args.trust_proxy,
    )
    status = httpd.app_state.qa_engine.status()
    print(f"RAGMentor Demo Server listening on http://{args.host}:{args.port}")
    print(f"Mode: {status['mode_label']} | Model: {status['model']} | Docs: {status['document_count']} | Read-Only: True")
    print(f"API Key: {'configured' if llm_api_key else 'none'} | Rate limit: {args.rate_limit} req / {int(args.rate_window)}s per IP")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down RAGMentor Demo Server...")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
