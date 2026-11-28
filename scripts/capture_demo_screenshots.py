"""使用本机 Chrome/Edge CDP 自动截取首页、财报问答双栏与评测报告 3 张高清演示图。"""

from __future__ import annotations

import argparse
import asyncio
import base64
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.parse import urlparse

import httpx
import websockets

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.core.config import get_settings
from app.retrieval.prompt_guard import SYSTEM_PROMPT

DEFAULT_QUERY = "比亚迪2025年第二季度和第四季度归属于上市公司股东的扣除非经常性损益的净利润分别是多少元？"
DEFAULT_COMPANY = "比亚迪"
DEFAULT_FISCAL_YEAR = 2025
DEFAULT_MODE = "config_d"

BROWSER_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)


@dataclass
class QAFetchBudget:
    """控制单次运行真实 /api/qa 调用上限，并持久化真实返回缓存。"""

    base_url: str
    cache_path: Path
    cache_key: str
    timeout_sec: float
    max_qa_calls: int
    max_retries: int = 1
    qa_calls: int = 0

    def _load_cache(self) -> dict[str, Any]:
        if not self.cache_path.exists():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _save_cache(self, entry: dict[str, Any]) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        store = self._load_cache()
        store[self.cache_key] = entry
        self.cache_path.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")

    def resolve(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any], bool]:
        """优先读取缓存；未命中时严格按调用上限执行真实 /api/qa 请求。"""
        cached = self._load_cache().get(self.cache_key)
        if isinstance(cached, dict) and cached.get("status_code") == 200 and isinstance(cached.get("body"), dict):
            return 200, cached["body"], True

        if self.qa_calls >= self.max_qa_calls:
            raise RuntimeError(f"超出单次运行 /api/qa 调用上限（max_qa_calls={self.max_qa_calls}）")

        self.qa_calls += 1
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = httpx.post(
                    f"{self.base_url}/api/qa",
                    json=payload,
                    timeout=self.timeout_sec,
                )
                body = resp.json()
                if resp.status_code == 200 and isinstance(body, dict) and not body.get("refused"):
                    self._save_cache({"status_code": 200, "body": body, "cached_at": int(time.time())})
                if resp.status_code < 500 or attempt == self.max_retries:
                    return resp.status_code, body if isinstance(body, dict) else {"detail": body}, False
            except (httpx.HTTPError, ValueError) as exc:
                last_exc = exc
                if attempt == self.max_retries:
                    break
            time.sleep(0.8)
        raise RuntimeError(f"调用 /api/qa 失败：{last_exc}")


class CDPClient:
    """基于 websockets 的轻量级 Chrome DevTools Protocol 客户端。"""

    def __init__(self, ws_url: str) -> None:
        self._ws_url = ws_url
        self._ws: Any = None
        self._next_id = 1
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._event_handlers: dict[str, Any] = {}
        self._reader_task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> CDPClient:
        self._ws = await websockets.connect(self._ws_url, max_size=32 * 1024 * 1024)
        self._reader_task = asyncio.create_task(self._read_loop())
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except asyncio.CancelledError:
                pass
        if self._ws is not None:
            await self._ws.close()

    def on(self, event_name: str, handler: Any) -> None:
        self._event_handlers[event_name] = handler

    async def _read_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                msg = json.loads(raw)
                if "id" in msg:
                    fut = self._pending.pop(msg["id"], None)
                    if fut is not None and not fut.done():
                        if "error" in msg:
                            fut.set_exception(RuntimeError(f"CDP error: {msg['error']}"))
                        else:
                            fut.set_result(msg.get("result", {}))
                elif "method" in msg:
                    handler = self._event_handlers.get(msg["method"])
                    if handler is not None:
                        asyncio.create_task(handler(msg.get("params", {})))
        except websockets.ConnectionClosed:
            pass

    async def call(self, method: str, params: dict[str, Any] | None = None, timeout: float = 30.0) -> dict[str, Any]:
        assert self._ws is not None
        req_id = self._next_id
        self._next_id += 1
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[req_id] = fut
        await self._ws.send(json.dumps({"id": req_id, "method": method, "params": params or {}}))
        return await asyncio.wait_for(fut, timeout=timeout)

    async def eval_js(self, expression: str, await_promise: bool = False) -> Any:
        res = await self.call(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": await_promise,
            },
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS 执行异常: {res['exceptionDetails']}")
        return res.get("result", {}).get("value")

    async def wait_for(self, predicate_js: str, timeout: float = 15.0, interval: float = 0.15) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if await self.eval_js(f"Boolean({predicate_js})"):
                return
            await asyncio.sleep(interval)
        raise TimeoutError(f"等待条件超时 ({timeout}s): {predicate_js}")

    async def screenshot(self, path: Path) -> None:
        res = await self.call("Page.captureScreenshot", {"format": "png", "fromSurface": True})
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(res["data"]))


def find_browser(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise FileNotFoundError(f"指定的浏览器不存在: {p}")
        return p
    for cand in BROWSER_CANDIDATES:
        p = Path(cand)
        if p.exists():
            return p
    for cmd in ("chrome", "msedge", "chromium"):
        hit = shutil.which(cmd)
        if hit:
            return Path(hit)
    raise FileNotFoundError("未找到 Chrome 或 Edge 可执行文件，请通过 --browser 指定。")


def build_cache_key() -> tuple[str, dict[str, Any]]:
    settings = get_settings()
    prompt_ver = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:12]
    meta = {
        "deepseek_model": settings.deepseek_model,
        "embedding_model": settings.embedding_model,
        "rerank_model": settings.rerank_model,
        "prompt_version": prompt_ver,
        "company": DEFAULT_COMPANY,
        "fiscal_year": DEFAULT_FISCAL_YEAR,
        "mode": DEFAULT_MODE,
        "query": DEFAULT_QUERY,
    }
    raw = json.dumps(meta, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16], meta


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def is_server_healthy(base_url: str) -> bool:
    try:
        r = httpx.get(f"{base_url}/health", timeout=2.0)
        return r.status_code == 200
    except httpx.HTTPError:
        return False


def ensure_server(base_url: str) -> subprocess.Popen[str] | None:
    if is_server_healthy(base_url):
        return None
    parsed = urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8001
    if host not in {"127.0.0.1", "localhost"}:
        raise RuntimeError(f"目标服务不可达且非本地地址，无法自动启动: {base_url}")

    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", host, "--port", str(port)],
        cwd=str(ROOT_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"uvicorn 提前退出 (code={proc.returncode}): {err[-500:]}")
        if is_server_healthy(base_url):
            return proc
        time.sleep(0.4)
    proc.terminate()
    raise TimeoutError(f"等待 {base_url}/health 就绪超时")


def launch_headless_browser(browser_path: Path, profile_dir: Path, width: int, height: int) -> tuple[subprocess.Popen[str], str]:
    debug_port = _free_port()
    proc = subprocess.Popen(
        [
            str(browser_path),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--mute-audio",
            f"--remote-debugging-port={debug_port}",
            f"--user-data-dir={profile_dir}",
            f"--window-size={width},{height}",
            "about:blank",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
    )
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"浏览器启动失败 (code={proc.returncode})")
        try:
            r = httpx.get(f"http://127.0.0.1:{debug_port}/json/list", timeout=1.5)
            if r.status_code == 200:
                targets = r.json()
                for t in targets:
                    if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                        return proc, str(t["webSocketDebuggerUrl"])
        except (httpx.HTTPError, ValueError):
            pass
        time.sleep(0.25)
    proc.terminate()
    raise TimeoutError("等待浏览器 CDP 调试端口就绪超时")


async def capture_all(
    ws_url: str,
    base_url: str,
    out_dir: Path,
    budget: QAFetchBudget,
    width: int,
    height: int,
    scale: float,
    timeout_sec: float,
) -> dict[str, Any]:
    qa_stats = {"cached": False, "selected_tab": "", "qa_calls": 0}
    async with CDPClient(ws_url) as cdp:
        await cdp.call("Page.enable")
        await cdp.call("Runtime.enable")
        await cdp.call(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": width,
                "height": height,
                "deviceScaleFactor": scale,
                "mobile": False,
            },
        )

        # 1. 首页首屏
        await cdp.call("Page.navigate", {"url": f"{base_url}/#home"})
        await cdp.wait_for("document.readyState === 'complete'", timeout=15.0)
        await cdp.eval_js("document.fonts ? document.fonts.ready : true", await_promise=True)
        await cdp.wait_for(
            "(document.getElementById('healthText')?.textContent || '').includes('已就绪') "
            "&& document.querySelectorAll('#corpusStrip .corpus-card').length >= 3",
            timeout=15.0,
        )
        await cdp.eval_js(
            """(() => {
                window.scrollTo(0, 0);
                const demo = document.getElementById('heroDemo');
                if (demo) demo.dispatchEvent(new MouseEvent('mouseenter', { bubbles: false }));
            })()"""
        )
        await asyncio.sleep(0.55)
        await cdp.screenshot(out_dir / "demo_home.png")

        # 2. 财报问答双栏（启用 Fetch 拦截以支持缓存与单次调用上限）
        async def handle_paused(params: dict[str, Any]) -> None:
            req_id = params["requestId"]
            req = params.get("request", {})
            post_data = req.get("postData") or "{}"
            try:
                payload = json.loads(post_data)
            except ValueError:
                payload = {"query": DEFAULT_QUERY, "company": DEFAULT_COMPANY, "fiscal_year": DEFAULT_FISCAL_YEAR, "mode": DEFAULT_MODE}

            try:
                status_code, body, from_cache = await asyncio.to_thread(budget.resolve, payload)
                qa_stats["cached"] = from_cache
                qa_stats["qa_calls"] = budget.qa_calls
                raw_json = json.dumps(body, ensure_ascii=False).encode("utf-8")
                await cdp.call(
                    "Fetch.fulfillRequest",
                    {
                        "requestId": req_id,
                        "responseCode": status_code,
                        "responseHeaders": [{"name": "Content-Type", "value": "application/json; charset=utf-8"}],
                        "body": base64.b64encode(raw_json).decode("ascii"),
                    },
                )
            except Exception as exc:
                err_json = json.dumps({"message": str(exc)}, ensure_ascii=False).encode("utf-8")
                await cdp.call(
                    "Fetch.fulfillRequest",
                    {
                        "requestId": req_id,
                        "responseCode": 500,
                        "responseHeaders": [{"name": "Content-Type", "value": "application/json; charset=utf-8"}],
                        "body": base64.b64encode(err_json).decode("ascii"),
                    },
                )

        cdp.on("Fetch.requestPaused", handle_paused)
        await cdp.call("Fetch.enable", {"patterns": [{"urlPattern": f"{base_url}/api/qa", "requestStage": "Request"}]})

        await cdp.eval_js("document.querySelector('.nav-pill[data-nav=\"workbench\"]').click()")
        await cdp.wait_for("!document.getElementById('view-workbench').hidden", timeout=5.0)
        await cdp.eval_js(
            """(() => {
                const chip = document.querySelector('.preset-chip[data-preset="0"]');
                if (chip) chip.click();
                document.getElementById('askBtn').click();
            })()"""
        )
        await cdp.wait_for(
            "!document.getElementById('qaResultGrid').hidden "
            "&& (document.getElementById('answerBody')?.textContent || '').trim().length > 10 "
            "&& document.querySelectorAll('#evidenceTabs button').length >= 1",
            timeout=timeout_sec,
        )
        await cdp.call("Fetch.disable")

        selected_tab = await cdp.eval_js(
            """(() => {
                const tabs = Array.from(document.querySelectorAll('#evidenceTabs button'));
                const target =
                    tabs.find((b) => (b.textContent || '').includes('11-12') && (b.textContent || '').includes('表'))
                    || tabs.find((b) => ((b.textContent || '').includes('P.11') || (b.textContent || '').includes('P.12')) && (b.textContent || '').includes('表'))
                    || tabs.find((b) => (b.textContent || '').includes('表'))
                    || tabs[0];
                if (!target) return '';
                if (!target.classList.contains('active')) target.click();
                return (target.textContent || '').trim();
            })()"""
        )
        qa_stats["selected_tab"] = str(selected_tab or "")
        await cdp.wait_for("document.querySelector('#evidenceStage table') !== null", timeout=5.0)
        await cdp.eval_js("window.scrollTo(0, 0)")
        await asyncio.sleep(0.75)
        await cdp.screenshot(out_dir / "demo_qa.png")

        # 3. 评测报告页（4 张 KPI 卡 + 紫金对比条形图）
        await cdp.eval_js("document.querySelector('.nav-pill[data-nav=\"eval\"]').click()")
        await cdp.wait_for("!document.getElementById('view-eval').hidden", timeout=5.0)
        await cdp.eval_js("window.scrollTo(0, 0)")
        await cdp.wait_for(
            "Array.from(document.querySelectorAll('#ablationBars [data-pct]')).length >= 8 "
            "&& Array.from(document.querySelectorAll('#ablationBars [data-pct]')).every((el) => el.style.width && el.style.width !== '0%')",
            timeout=8.0,
        )
        await asyncio.sleep(0.8)
        await cdp.screenshot(out_dir / "demo_eval.png")

    return qa_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="自动截取 FinReport RAG 三视图高清演示截图")
    parser.add_argument("--url", default="http://127.0.0.1:8001", help="本地服务地址")
    parser.add_argument("--out-dir", default="docs", help="截图输出目录（默认 docs）")
    parser.add_argument("--cache-file", default=".pytest_cache/demo_qa_cache.json", help="真实问答结果缓存路径")
    parser.add_argument("--browser", default=None, help="显式指定 Chrome 或 Edge 可执行文件路径")
    parser.add_argument("--width", type=int, default=1440, help="视口宽度（CSS px）")
    parser.add_argument("--height", type=int, default=900, help="视口高度（CSS px）")
    parser.add_argument("--scale", type=float, default=2.0, help="设备像素比（默认 2.0）")
    parser.add_argument("--timeout", type=float, default=60.0, help="单次 /api/qa 与页面等待超时秒数")
    parser.add_argument("--max-qa-calls", type=int, default=1, help="单次运行最多发起的真实 /api/qa 次数")
    parser.add_argument("--dry-run", action="store_true", help="仅检查浏览器、缓存与端口连通性，不落盘且不触发在线 API")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_url = args.url.rstrip("/")
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT_DIR / out_dir
    cache_path = Path(args.cache_file)
    if not cache_path.is_absolute():
        cache_path = ROOT_DIR / cache_path

    browser_path = find_browser(args.browser)
    cache_key, meta = build_cache_key()
    budget = QAFetchBudget(
        base_url=base_url,
        cache_path=cache_path,
        cache_key=cache_key,
        timeout_sec=args.timeout,
        max_qa_calls=args.max_qa_calls,
    )

    if args.dry_run:
        cache_hit = cache_key in budget._load_cache()
        summary = {
            "dry_run": True,
            "browser": str(browser_path),
            "url": base_url,
            "server_healthy_now": is_server_healthy(base_url),
            "out_dir": str(out_dir),
            "cache_file": str(cache_path),
            "cache_key": cache_key,
            "cache_hit": cache_hit,
            "estimated_qa_calls": 0 if cache_hit else 1,
            "models": {
                "deepseek": meta["deepseek_model"],
                "embedding": meta["embedding_model"],
                "rerank": meta["rerank_model"],
                "prompt_version": meta["prompt_version"],
            },
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    server_proc: subprocess.Popen[str] | None = None
    browser_proc: subprocess.Popen[str] | None = None
    try:
        server_proc = ensure_server(base_url)
        with tempfile.TemporaryDirectory(prefix="finreport_cdp_", ignore_cleanup_errors=True) as tmp_dir:
            try:
                browser_proc, ws_url = launch_headless_browser(browser_path, Path(tmp_dir), args.width, args.height)
                stats = asyncio.run(
                    capture_all(
                        ws_url=ws_url,
                        base_url=base_url,
                        out_dir=out_dir,
                        budget=budget,
                        width=args.width,
                        height=args.height,
                        scale=args.scale,
                        timeout_sec=args.timeout,
                    )
                )
            finally:
                if browser_proc is not None and browser_proc.poll() is None:
                    browser_proc.terminate()
                    try:
                        browser_proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        browser_proc.kill()
                        browser_proc.wait(timeout=2)
        files = {name: (out_dir / name).stat().st_size for name in ("demo_home.png", "demo_qa.png", "demo_eval.png")}
        print(json.dumps({"ok": True, "out_dir": str(out_dir), "files_bytes": files, **stats}, ensure_ascii=False, indent=2))
        return 0
    finally:
        if server_proc is not None and server_proc.poll() is None:
            server_proc.terminate()
            try:
                server_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server_proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
