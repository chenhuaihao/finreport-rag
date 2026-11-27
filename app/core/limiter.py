"""公网防刷限流与日预算熔断（零外部 Redis 依赖，纯标准库 + SQLite 成本账本）。"""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from datetime import datetime

from fastapi import HTTPException, Request, status

from app.core.config import Settings
from app.db.database import Database
from app.observability.traces import BEIJING_TZ, get_daily_estimated_cost

_MAX_TRACKED_IPS = 5000


def get_client_ip(request: Request, *, trust_proxy_headers: bool = False) -> str:
    """解析客户端 IP；默认不信任可伪造的转发头，仅直连反代显式开启时读取。"""
    if trust_proxy_headers:
        forwarded = request.headers.get("X-Forwarded-For", "")
        for part in forwarded.split(","):
            cleaned = part.strip()
            if cleaned:
                return cleaned
        real_ip = request.headers.get("X-Real-IP", "").strip()
        if real_ip:
            return real_ip
    if request.client and request.client.host:
        return request.client.host
    return "127.0.0.1"


class SlidingWindowLimiter:
    """单机内存滑动窗口按 IP 限流器，超限抛 HTTP 429 并附 Retry-After。"""

    def __init__(self, window_seconds: int = 60, limit: int = 10) -> None:
        self.window_seconds = max(1, int(window_seconds))
        self.limit = max(1, int(limit))
        self._history: dict[str, list[float]] = defaultdict(list)
        self._lock = threading.Lock()

    def check(self, client_ip: str) -> None:
        now = time.time()
        window_start = now - self.window_seconds
        with self._lock:
            valid = [ts for ts in self._history[client_ip] if ts > window_start]
            if len(valid) >= self.limit:
                retry_after = max(1, int(self.window_seconds - (now - valid[0])) + 1)
                self._history[client_ip] = valid
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"请求过于频繁，请 {retry_after} 秒后再试（单 IP 每分钟上限 {self.limit} 次）。",
                    headers={"Retry-After": str(retry_after)},
                )
            valid.append(now)
            self._history[client_ip] = valid
            if len(self._history) > _MAX_TRACKED_IPS:
                self._cleanup_expired(window_start)

    def _cleanup_expired(self, window_start: float) -> None:
        stale = [ip for ip, ts_list in self._history.items() if not ts_list or ts_list[-1] <= window_start]
        for ip in stale:
            del self._history[ip]


class DailyQuotaLimiter:
    """北京时间自然日 00:00 重置的双层次数配额（单 IP 日上限 + 全站日上限）。"""

    def __init__(self, daily_limit: int = 100, daily_ip_limit: int = 30) -> None:
        self.daily_limit = max(1, int(daily_limit))
        self.daily_ip_limit = max(1, min(int(daily_ip_limit), self.daily_limit))
        self._date_str = ""
        self._total_count = 0
        self._ip_counts: dict[str, int] = defaultdict(int)
        self._lock = threading.Lock()

    def check_and_increment(self, client_ip: str) -> None:
        today = datetime.now(BEIJING_TZ).strftime("%Y-%m-%d")
        with self._lock:
            if today != self._date_str:
                self._date_str = today
                self._total_count = 0
                self._ip_counts.clear()
            if self._ip_counts[client_ip] >= self.daily_ip_limit:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"您今日的问答演示次数已达上限（单 IP 每日限 {self.daily_ip_limit} 次），请明日 0 点后再试。",
                )
            if self._total_count >= self.daily_limit:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"今日全站问答演示额度已用完（每日限 {self.daily_limit} 次），请明日 0 点后再试。",
                )
            self._total_count += 1
            self._ip_counts[client_ip] += 1


class DailyBudgetGuard:
    """基于 SQLite query_traces 的当日累计估算费用熔断器，超预算返回 HTTP 503。"""

    def __init__(self, db: Database, daily_budget_cny: float = 1.0) -> None:
        self.db = db
        self.daily_budget_cny = float(daily_budget_cny)

    def check(self) -> None:
        if self.daily_budget_cny <= 0:
            return
        today_cost, _ = get_daily_estimated_cost(self.db)
        if today_cost >= self.daily_budget_cny:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    f"今日公网演示估算费用已达熔断上限（¥{today_cost:.4f} / ¥{self.daily_budget_cny:.2f}），"
                    "服务已暂停在线问答，请明日北京时间 0 点后再试。"
                ),
            )


class GuardSuite:
    """挂载在 app.state.guards 的全套防刷与成本保护门禁，确保单测实例完全隔离。"""

    def __init__(self, settings: Settings, db: Database) -> None:
        self.trust_proxy_headers = settings.trust_proxy_headers
        self.qa_rate_limiter = SlidingWindowLimiter(window_seconds=60, limit=settings.rate_limit_per_minute)
        self.read_rate_limiter = SlidingWindowLimiter(
            window_seconds=60, limit=settings.api_read_rate_limit_per_minute
        )
        self.daily_quota = DailyQuotaLimiter(
            daily_limit=settings.daily_qa_limit, daily_ip_limit=settings.daily_ip_qa_limit
        )
        self.budget_guard = DailyBudgetGuard(db=db, daily_budget_cny=settings.daily_budget_cny)

    def check_qa(self, request: Request) -> None:
        """按「单 IP 滑动窗口 -> 日费用熔断 -> 日次数配额」顺序拦截。"""
        ip = get_client_ip(request, trust_proxy_headers=self.trust_proxy_headers)
        self.qa_rate_limiter.check(ip)
        self.budget_guard.check()
        self.daily_quota.check_and_increment(ip)

    def check_read(self, request: Request) -> None:
        ip = get_client_ip(request, trust_proxy_headers=self.trust_proxy_headers)
        self.read_rate_limiter.check(ip)
