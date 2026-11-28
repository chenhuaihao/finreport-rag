"""FastAPI 服务入口：应用工厂、索引生命周期管理、统一异常处理与极简前端托管。"""

from __future__ import annotations

import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.config import MODE_SPECS, Settings
from app.core.limiter import GuardSuite
from app.db.database import Database
from app.llm.client import BaseChatClient, ChatResult, DeepSeekChatClient
from app.llm.embedding import BaseEmbeddingClient, EmbeddingResult, SiliconFlowEmbeddingClient
from app.retrieval.bm25_index import BM25Index
from app.retrieval.pipeline import QAPipeline
from app.retrieval.reranker import BaseReranker, SiliconFlowReranker
from app.retrieval.vector_store import ChromaVectorStore
from app.routers.qa import router as qa_router
from app.routers.system import router as system_router

logger = logging.getLogger(__name__)
_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
_STATIC_INDEX = _STATIC_DIR / "index.html"


@dataclass
class AppRuntime:
    """Web 运行时上下文（生产启动构建，离线测试可整体注入 Fake 实例）。"""

    settings: Settings
    db: Database
    vector_store: ChromaVectorStore
    bm25_indexes: dict[str, BM25Index]
    pipeline: QAPipeline
    startup_ms: float = 0.0
    credentials_ready: bool = True
    owns_db: bool = True


class _UnconfiguredChatClient(BaseChatClient):
    def chat(self, messages: list[dict[str, str]], *, max_tokens: int, temperature: float) -> ChatResult:
        raise RuntimeError("未配置 DEEPSEEK_API_KEY，无法执行在线问答生成")


class _UnconfiguredEmbeddingClient(BaseEmbeddingClient):
    model_id = "unconfigured"

    def embed(self, texts: list[str]) -> EmbeddingResult:
        raise RuntimeError("未配置 EMBEDDING_API_KEY，无法生成查询向量")


def build_runtime(settings: Settings) -> AppRuntime:
    """加载 SQLite 索引、Chroma 集合、两套 BM25 索引与在线客户端。"""
    t0 = time.perf_counter()
    db_path = Path(settings.sqlite_db_path)
    if not db_path.exists():
        raise FileNotFoundError(f"SQLite 数据库不存在：{db_path}，请先运行 build_index")
    db = Database(db_path)
    try:
        db.init_schema()
        store = ChromaVectorStore(settings.chroma_persist_dir)
        strategies = sorted({spec.strategy for spec in MODE_SPECS.values()})
        indexes: dict[str, BM25Index] = {}
        for st in strategies:
            children = db.load_children(st)
            if children:
                indexes[st] = BM25Index(children)
        if not indexes:
            raise RuntimeError("SQLite 中尚无任何已入库子块数据，请先运行 build_index")

        creds_ready = True
        try:
            embedder: BaseEmbeddingClient = SiliconFlowEmbeddingClient.from_settings(settings)
            llm_client: BaseChatClient = DeepSeekChatClient.from_settings(settings)
            reranker: BaseReranker | None = SiliconFlowReranker.from_settings(settings)
        except EnvironmentError as exc:
            logger.warning("在线凭据未就绪，仅可提供只读接口：%s", exc)
            creds_ready = False
            embedder = _UnconfiguredEmbeddingClient()
            llm_client = _UnconfiguredChatClient()
            reranker = None

        pipeline = QAPipeline(settings, db, indexes, store, embedder, llm_client, reranker)
        startup_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AppRuntime(
            settings=settings,
            db=db,
            vector_store=store,
            bm25_indexes=indexes,
            pipeline=pipeline,
            startup_ms=startup_ms,
            credentials_ready=creds_ready,
            owns_db=True,
        )
    except Exception:
        db.close()
        raise


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(RequestValidationError)
    async def _validation_error_handler(_req: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "code": "validation_error",
                "message": "请求参数校验失败，请检查输入长度与字段格式。",
                "detail": jsonable_encoder(exc.errors()),
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http_error_handler(_req: Request, exc: StarletteHTTPException) -> JSONResponse:
        msg = exc.detail if isinstance(exc.detail, str) else "请求处理失败"
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": f"http_{exc.status_code}", "message": msg, "detail": exc.detail},
            headers=getattr(exc, "headers", None),
        )

    @app.exception_handler(Exception)
    async def _unhandled_error_handler(_req: Request, exc: Exception) -> JSONResponse:
        logger.exception("服务未捕获异常：%s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "code": "internal_error",
                "message": "服务内部处理异常，请稍后重试。",
                "detail": "服务内部处理异常，请稍后重试。",
            },
        )


def create_app(settings: Settings | None = None, runtime: AppRuntime | None = None) -> FastAPI:
    """FastAPI 应用工厂；测试可直接传入离线 AppRuntime，无需加载磁盘真实索引。"""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        cfg = settings or (runtime.settings if runtime is not None else Settings.from_env())
        rt = runtime if runtime is not None else build_runtime(cfg)
        application.state.runtime = rt
        application.state.guards = GuardSuite(cfg, rt.db)
        try:
            yield
        finally:
            if rt.owns_db:
                rt.db.close()

    application = FastAPI(
        title="finreport-rag",
        description="上市公司年报与财报附表高精度长文档 RAG 引擎",
        version="1.0.0",
        lifespan=lifespan,
    )
    _register_exception_handlers(application)
    application.include_router(system_router)
    application.include_router(qa_router)
    if _STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    def serve_index() -> Any:
        if not _STATIC_INDEX.exists():
            return JSONResponse(status_code=404, content={"detail": "前端页面不存在"})
        return FileResponse(_STATIC_INDEX, media_type="text/html; charset=utf-8")

    return application


app = create_app()
