"""[P6] 启动仅本机可访问的问答站点。默认预览，--live 启动独立的本地模型服务，--stop 请求关闭指定端口上的演示。"""
import argparse
import getpass
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.request

from server import create_server
from p6.local_key import load_key

ROOT = Path(__file__).resolve().parents[3]


# 等待子进程 process 在本机 port 端口提供模型服务，启动失败时及时退出等待。
def wait_model(process, port):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(120):
        if process.poll() is not None:
            raise RuntimeError("llama-server exited. Check the model log.")
        try:
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if json.load(r)["status"] == "ok":
                    return
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError("llama-server is not ready")


# 解析本地演示参数，按需启动模型服务，再启动问答界面并管理子进程。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Start a private Qwen process")
    parser.add_argument("--deepseek", action="store_true", help="Restart with saved key or prompt for a session key")
    parser.add_argument("--stop", action="store_true", help="Stop a local demo on this port")
    parser.add_argument("--assets-dir", type=Path, default=ROOT / "RAGAssets")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--model-port", type=int, default=18080)
    args = parser.parse_args()
    assets = args.assets_dir.resolve()
    marker = assets / "runtime" / f"local-demo-{args.port}.running"
    if args.stop:
        if marker.is_file():
            marker.unlink()
            print("Requested local demo shutdown.")
        else:
            print("No local demo marker on this port.")
        return
    key = None
    if args.deepseek:
        if not args.live:
            parser.error("--deepseek requires --live")
        key = os.getenv("DEEPSEEK_API_KEY") or load_key()
        if not key:
            if not sys.stdin.isatty():
                parser.error("No saved key or interactive terminal")
            print("本地资料不足时会将问题发送至 DeepSeek，可能产生费用。留空取消。")
            key = getpass.getpass("DeepSeek API Key (hidden): ").strip()
        if not key:
            return
        if not re.fullmatch(r"sk-[A-Za-z0-9_-]+", key):
            parser.error("Invalid key format")
        if marker.is_file():
            marker.unlink()
            for _ in range(60):
                with socket.socket() as probe:
                    try:
                        probe.bind(("127.0.0.1", args.model_port))
                        break
                    except OSError:
                        time.sleep(0.5)
            else:
                parser.error("Previous local model is still running")
    process = server = None
    try:
        # [P6] 现场推理要带 --live。先启动本地模型并等待就绪，再检查问答服务能否连接。
        # 默认演示模式可以验证页面交互，但它的回答不能当作现场 Qwen 推理结果。
        if args.live:
            exe = assets / "runtime/llama-server/llama-server.exe"
            model = assets / "models/gguf/qwen2.5-3b-instruct-q4_k_m.gguf"
            if not exe.is_file() or not model.is_file():
                parser.error("Missing llama-server or Qwen GGUF. See course/p6/DEPLOY.md")
            with socket.socket() as probe:
                # 先探测模型端口是否空闲。问答网页的 port 与模型接口的 model_port 分开，两个进程分别监听。
                probe.bind(("127.0.0.1", args.model_port))
            log = assets / "runtime/logs/demo-model.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            with log.open("ab") as output:
                process = subprocess.Popen([
                    str(exe), "-m", str(model), "-c", "4096", "-ngl", "99",
                    "-t", "4", "--parallel", "1", "--alias", "qwen2.5-3b",
                    "--host", "127.0.0.1", "--port", str(args.model_port)
                ], stdout=output, stderr=subprocess.STDOUT, cwd=exe.parent,
                    env={k:v for k,v in os.environ.items() if k.upper() != "DEEPSEEK_API_KEY"},
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            wait_model(process, args.model_port)
        if args.live and not key and not os.getenv("DEEPSEEK_API_KEY"):
            key = load_key()
        if key:
            os.environ["DEEPSEEK_API_KEY"] = key
        server = create_server(host="127.0.0.1", port=args.port, assets_dir=assets,
                               force_demo=not args.live, max_concurrent=1,
                               llm_url=f"http://127.0.0.1:{args.model_port}/v1/chat/completions")
        status = server.app_state.qa_engine.status()
        if args.live and (status["mode"] != "live" or not status["llm_reachable"]):
            raise RuntimeError("Real retrieval unavailable. Check E5, Python packages and knowledge files.")
        print(status["mode_label"], f"http://127.0.0.1:{server.server_port}", flush=True)
        marker.parent.mkdir(parents=True, exist_ok=True)
        # 标记文件存在时持续处理请求。停止命令移除标记，循环退出后由 finally 关闭本次启动的服务。
        marker.touch()
        server.timeout = 1
        try:
            while marker.exists():
                server.handle_request()
        finally:
            marker.unlink(missing_ok=True)
    except KeyboardInterrupt:
        pass
    finally:
        if server:
            server.server_close()
        if process and process.poll() is None:
            process.terminate()
            process.wait(timeout=30)


if __name__ == "__main__":
    main()
