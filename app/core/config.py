"""全局配置：从 .env / 环境变量加载；测试直接构造 Settings(...) 覆盖，互不污染。"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel

ConfigMode = Literal["config_a", "config_b", "config_c", "config_d"]
ChunkStrategy = Literal["fixed", "parent_child"]


@dataclass(frozen=True)
class ModeSpec:
    """单个消融模式：使用哪套切分集合、是否启用二阶段在线重排。"""

    strategy: ChunkStrategy
    use_rerank: bool


# 4 组消融矩阵：只切换数据集合与重排开关，走同一条编排代码
MODE_SPECS: dict[str, ModeSpec] = {
    "config_a": ModeSpec(strategy="fixed", use_rerank=False),
    "config_b": ModeSpec(strategy="parent_child", use_rerank=False),
    "config_c": ModeSpec(strategy="fixed", use_rerank=True),
    "config_d": ModeSpec(strategy="parent_child", use_rerank=True),
}


class Settings(BaseModel):
    """运行配置；字段名大写即对应环境变量名（如 rrf_k -> RRF_K）。"""

    # 对话大模型
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com/v1"
    deepseek_model: str = "deepseek-chat"
    llm_timeout_sec: float = 30.0
    llm_max_tokens: int = 600
    llm_temperature: float = 0.1

    # 在线向量
    embedding_api_key: str = ""
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_model: str = "BAAI/bge-m3"
    embedding_batch_size: int = 10
    embedding_timeout_sec: float = 30.0
    http_max_retries: int = 2

    # 二阶段在线重排（Dev 校准保守阈值：仅拦截远邻离题噪音，高分近邻不可答题由生成 Prompt 拒答兜底）
    rerank_api_key: str = ""
    rerank_base_url: str = "https://api.siliconflow.cn/v1/rerank"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_timeout_sec: float = 10.0
    rerank_score_threshold: float = 0.50

    # 本地持久化
    sqlite_db_path: str = "./data/finreport.db"
    chroma_persist_dir: str = "./data/chroma"
    index_manifest_path: str = "./data/index_manifest.json"

    # 检索参数
    default_config_mode: ConfigMode = "config_d"
    bm25_top_k: int = 15
    vector_top_k: int = 15
    rrf_top_k: int = 20
    final_top_k: int = 5
    rrf_k: int = 60
    # 财报完整表格天然较长，放宽至 12000 字确保 Top-5 父块完整送入生成
    max_context_chars: int = 12000

    # 成本单价（人民币）
    deepseek_input_price_per_1m_cny: float = 2.0
    deepseek_output_price_per_1m_cny: float = 3.0
    embedding_price_per_1m_cny: float = 0.0
    rerank_price_per_1k_req_cny: float = 0.0

    # 服务监听、公网防刷限流与预算熔断
    app_host: str = "0.0.0.0"
    app_port: int = 8001
    trust_proxy_headers: bool = False
    rate_limit_per_minute: int = 10
    api_read_rate_limit_per_minute: int = 60
    daily_qa_limit: int = 100
    daily_ip_qa_limit: int = 30
    daily_budget_cny: float = 1.0

    @classmethod
    def from_env(cls) -> Settings:
        """读取 .env 与系统环境变量；空字符串视为未配置，沿用默认值。"""
        load_dotenv()
        data: dict[str, str] = {}
        for name in cls.model_fields:
            raw = os.getenv(name.upper())
            if raw is not None and raw.strip() != "":
                data[name] = raw.strip()
        settings = cls.model_validate(data)
        # RERANK_API_KEY 留空时复用硅基流动 Embedding Key（同一账号）
        if not settings.rerank_api_key and settings.embedding_api_key:
            settings = settings.model_copy(update={"rerank_api_key": settings.embedding_api_key})
        return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """进程级缓存的配置单例（服务启动时调用）。"""
    return Settings.from_env()
