FROM python:3.12-slim

# 禁写 .pyc、开启无缓冲日志并限制 glibc arena 数量以降低 2GB ECS 内存占用
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MALLOC_ARENA_MAX=2

WORKDIR /app

ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/

# 先装依赖以充分复用 Docker 层缓存
COPY requirements.txt .
RUN pip install --no-cache-dir -i "${PIP_INDEX_URL}" -r requirements.txt

# 仅复制在线服务所需的后端源码、静态前端与示例配置
COPY app ./app
COPY static ./static
COPY .env.example ./

RUN mkdir -p /app/data

EXPOSE 8001

# 使用 Python 标准库做容器健康检查，避免额外 apt-get 安装 curl 增大镜像体积
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=3)"

# 固定单 Worker：保证纯内存 IP 滑动窗口/日配额一致性，避免 BM25 内存翻倍与 SQLite 写锁竞争
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001", "--workers", "1"]
