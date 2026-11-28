"""第 3 周 Web 接口与限流熔断全离线单测（TestClient + Fake 管线，0 外部网络/API 费用）。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import re
from typing import Any

from fastapi.testclient import TestClient

from app.main import AppRuntime, create_app
from app.observability.traces import TraceRecord, insert_trace, utc_now_iso
from tests.conftest import PipelineEnv


def _make_client(env: PipelineEnv, **setting_updates: Any) -> TestClient:
    """将离线 PipelineEnv 包装为 FastAPI TestClient（禁用启动生命周期关闭测试 DB）。"""
    cfg = env.settings.model_copy(update=setting_updates) if setting_updates else env.settings
    env.pipeline.settings = cfg
    runtime = AppRuntime(
        settings=cfg,
        db=env.db,
        vector_store=env.store,
        bm25_indexes=env.indexes,
        pipeline=env.pipeline,
        startup_ms=12.5,
        credentials_ready=True,
        owns_db=False,
    )
    app = create_app(settings=cfg, runtime=runtime)
    return TestClient(app)


def test_health_counts_and_no_secret_leak(build_env: Any) -> None:
    env: PipelineEnv = build_env()
    with _make_client(
        env,
        deepseek_api_key="sk-secret-deepseek-999",
        embedding_api_key="sf-secret-embed-888",
        rerank_api_key="rr-secret-rerank-777",
    ) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["sqlite"]["parent_chunks"] == 12
    assert data["sqlite"]["child_chunks"] == 17
    assert data["chroma"] == {"fixed_chunks": 6, "child_chunks": 11}
    assert data["default_config_mode"] == "config_d"
    assert set(data["loaded_strategies"]) == {"fixed", "parent_child"}
    assert data["models"]["llm_model"] == env.settings.deepseek_model
    assert "sk-secret" not in resp.text
    assert "sf-secret" not in resp.text
    assert "rr-secret" not in resp.text


def test_documents_endpoint(build_env: Any) -> None:
    env: PipelineEnv = build_env()
    with _make_client(env) as client:
        resp = client.get("/api/documents")
    assert resp.status_code == 200
    data = resp.json()
    assert data["companies"] == ["比亚迪", "迈瑞医疗"]
    assert data["fiscal_years"] == [2025]
    doc_ids = {d["doc_id"] for d in data["documents"]}
    assert doc_ids == {"byd_2025_ar", "mindray_2025_ar"}


def test_qa_normal_mode_switch_and_trace_persisted(build_env: Any) -> None:
    env: PipelineEnv = build_env("ok")
    with _make_client(env) as client:
        r_d = client.post(
            "/api/qa",
            json={"query": "比亚迪营业收入是多少", "company": "比亚迪", "fiscal_year": 2025},
        )
        assert r_d.status_code == 200
        d = r_d.json()
        assert d["mode"] == "config_d"
        assert d["refused"] is False
        assert d["evidences"]
        first_ev = d["evidences"][0]
        assert {"doc_id", "page_no", "page_end", "section", "snippet", "score", "score_type"} <= first_ev.keys()
        assert first_ev["score_type"] == "rerank"
        assert d["timings"]["total_ms"] >= 0
        assert d["usage"]["estimated_cost_cny"] > 0
        row = env.trace_row(d["trace_id"])
        assert row["config_mode"] == "config_d"

        r_a = client.post("/api/qa", json={"query": "比亚迪营业收入", "mode": "config_a"})
        assert r_a.status_code == 200
        a = r_a.json()
        assert a["mode"] == "config_a"
        assert a["evidences"][0]["score_type"] == "rrf"
        assert a["evidences"][0]["rerank_score"] is None


def test_qa_low_rerank_refusal_and_validation(build_env: Any) -> None:
    env: PipelineEnv = build_env("low")
    with _make_client(env) as client:
        ok_resp = client.post("/api/qa", json={"query": "营业收入", "company": "", "mode": ""})
        assert ok_resp.status_code == 200
        assert ok_resp.json()["refused"] is True
        assert len(env.llm.calls) == 0

        for bad_payload in (
            {"query": "   "},
            {"query": "a" * 501},
            {"query": "营业收入", "mode": "config_z"},
            {"query": "营业收入", "fiscal_year": 1995},
        ):
            bad_resp = client.post("/api/qa", json=bad_payload)
            assert bad_resp.status_code == 422


def test_rate_limit_429_and_anti_spoof_headers(build_env: Any) -> None:
    env: PipelineEnv = build_env("ok")
    with _make_client(env, rate_limit_per_minute=2, trust_proxy_headers=False) as client:
        assert client.post("/api/qa", json={"query": "比亚迪营业收入"}).status_code == 200
        assert client.post("/api/qa", json={"query": "比亚迪研发投入"}).status_code == 200
        blocked = client.post(
            "/api/qa",
            json={"query": "比亚迪净利润"},
            headers={"X-Forwarded-For": "8.8.8.8", "X-Real-IP": "9.9.9.9"},
        )
        assert blocked.status_code == 429
        assert "Retry-After" in blocked.headers
        assert "上限" in blocked.json()["message"]

    with _make_client(env, rate_limit_per_minute=1, trust_proxy_headers=True) as trusted_client:
        r1 = trusted_client.post("/api/qa", json={"query": "比亚迪营业收入"}, headers={"X-Forwarded-For": "1.1.1.1"})
        r2 = trusted_client.post("/api/qa", json={"query": "比亚迪营业收入"}, headers={"X-Forwarded-For": "2.2.2.2"})
        assert r1.status_code == 200
        assert r2.status_code == 200


def test_daily_quota_limit_429(build_env: Any) -> None:
    env: PipelineEnv = build_env("ok")
    with _make_client(env, rate_limit_per_minute=20, daily_ip_qa_limit=2, daily_qa_limit=10) as client:
        assert client.post("/api/qa", json={"query": "比亚迪营业收入"}).status_code == 200
        assert client.post("/api/qa", json={"query": "比亚迪净利润"}).status_code == 200
        blocked = client.post("/api/qa", json={"query": "比亚迪现金流"})
        assert blocked.status_code == 429
        assert "今日" in blocked.json()["message"]


def test_daily_budget_circuit_breaker_503(build_env: Any) -> None:
    env: PipelineEnv = build_env("ok")
    yesterday_iso = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat(timespec="milliseconds")
    insert_trace(
        env.db,
        TraceRecord(
            trace_id="old-cost",
            created_at=yesterday_iso,
            query="历史请求",
            config_mode="config_d",
            estimated_cost_cny=5.0,
        ),
    )
    with _make_client(env, daily_budget_cny=0.05) as client:
        # 历史跨日费用不应触发今日熔断
        ok_resp = client.post("/api/qa", json={"query": "比亚迪营业收入"})
        assert ok_resp.status_code == 200

        # 写入当日累计达到预算红线的记录
        insert_trace(
            env.db,
            TraceRecord(
                trace_id="today-over-budget",
                created_at=utc_now_iso(),
                query="今日高消费请求",
                config_mode="config_d",
                estimated_cost_cny=0.06,
            ),
        )
        calls_before = len(env.llm.calls)
        tripped = client.post("/api/qa", json={"query": "比亚迪净利润"})
        assert tripped.status_code == 503
        assert "熔断" in tripped.json()["message"]
        assert len(env.llm.calls) == calls_before


def test_traces_pagination_filter_and_summary(build_env: Any) -> None:
    env: PipelineEnv = build_env("ok")
    with _make_client(env, daily_budget_cny=1.5) as client:
        client.post("/api/qa", json={"query": "比亚迪营业收入", "mode": "config_d"})
        client.post("/api/qa", json={"query": "迈瑞医疗营收", "mode": "config_d"})
        client.post("/api/qa", json={"query": "比亚迪研发投入", "mode": "config_a"})

        page1 = client.get("/api/traces?limit=2&offset=0")
        assert page1.status_code == 200
        p1 = page1.json()
        assert p1["total"] == 3
        assert len(p1["items"]) == 2
        assert p1["summary"]["count"] == 3
        assert p1["summary"]["today_count"] == 3
        assert p1["summary"]["daily_budget_cny"] == 1.5
        assert p1["summary"]["stages"]["total_ms"]["p95_ms"] >= p1["summary"]["stages"]["total_ms"]["avg_ms"]

        filtered = client.get("/api/traces?mode=config_a")
        assert filtered.status_code == 200
        f_data = filtered.json()
        assert f_data["total"] == 1
        assert f_data["items"][0]["config_mode"] == "config_a"


def test_static_frontend_served_and_constraints(build_env: Any) -> None:
    env: PipelineEnv = build_env()
    with _make_client(env) as client:
        r_html = client.get("/")
        r_css = client.get("/static/styles.css")
        r_js = client.get("/static/app.js")

    assert r_html.status_code == 200
    assert "text/html" in r_html.headers["content-type"]
    assert r_css.status_code == 200
    assert "text/css" in r_css.headers["content-type"]
    assert r_js.status_code == 200
    assert "javascript" in r_js.headers["content-type"]

    html_content = Path("static/index.html").read_text(encoding="utf-8")
    css_content = Path("static/styles.css").read_text(encoding="utf-8")
    js_content = Path("static/app.js").read_text(encoding="utf-8")
    repo_url = "https://github.com/chenhuaihao/finreport-rag"
    for name, body in (("styles.css", css_content), ("app.js", js_content)):
        assert "http://" not in body and "https://" not in body, f"{name} 禁止包含外部 CDN 或 URL"

    html_urls = re.findall(r"https?://[^\s\"'<>()]+", html_content)
    assert html_urls == [repo_url], f"index.html 仅允许包含项目仓库跳转链接：{html_urls}"
    assert not re.search(
        r"<(?:script|link|img|iframe)\b[^>]*\b(?:src|href)\s*=\s*[\"']https?://",
        html_content,
        flags=re.IGNORECASE,
    ), "index.html 禁止加载任何外部 CDN 资源"
    assert re.search(
        rf"<a\b(?=[^>]*\bhref=\"{re.escape(repo_url)}\")(?=[^>]*\btarget=\"_blank\")(?=[^>]*\brel=\"noopener noreferrer\")[^>]*>",
        html_content,
    ), "index.html 缺少安全的 GitHub 仓库跳转链接"

    assert all(v in html_content for v in ("view-home", "view-workbench", "view-eval"))
    assert "比亚迪2025年第二季度和第四季度归属于上市公司股东的扣除非经常性损益的净利润分别是多少元？" in js_content
    assert "汇川技术控股子公司“联合动力”2025年实现营业收入和净利润分别是多少元？" in js_content
    assert "迈瑞医疗2025年监护仪产品销售量和生产量同比减少超过30%的主要原因是什么？" in js_content
    assert "迈瑞医疗2025年第一大客户（客户一）的具体公司全称是什么？" in js_content
    assert "config_d" in html_content and "config_a" in html_content


def test_static_js_helper_calls_defined() -> None:
    """回归防线：确保 static/app.js 中被调用的内部函数均有定义，避免问答渲染 ReferenceError。"""
    js_content = Path("static/app.js").read_text(encoding="utf-8")
    defined = set(re.findall(r"\bfunction\s+([A-Za-z_$][\w$]*)\s*\(", js_content))
    defined |= set(re.findall(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=", js_content))
    required = {
        "cellMatchesHit",
        "renderSnippetHtml",
        "renderProseBlocks",
        "renderQAResult",
        "buildSortedEvidences",
        "renderActiveEvidence",
        "renderTracesTable",
        "renderWaterfallRow",
    }
    missing = required - defined
    assert not missing, f"static/app.js 缺少函数定义：{sorted(missing)}"
    assert "function cellMatchesHit(" in js_content
