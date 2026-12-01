# FinReport RAG · 上市公司年报与财报附表高精度长文档 RAG 引擎

> 面向上市公司数百页年报与复杂跨页财务附表的轻量级、可观测、可溯源长文档 RAG 系统——以零重型编排框架的极简 Python 技术栈，解决财报问答中「跨页表格被腰斩、单位与表头丢失、高仿真不可答题诱发幻觉」三大工程痛点。
>
> **在线演示（阿里云 ECS 公网直连）**：[http://8.166.124.35:8001](http://8.166.124.35:8001)（单 IP 限 10 次/分钟、每日 30 次，全站每日预算熔断 ¥1.0，支持随时查看 `/health` 与在线观测账本）

---

## 一、项目定位与成品预览

上市公司年报动辄 200~400 页，普通固定窗口切分（Fixed-Window）极易将跨页资产负债表、分季度财务指标截成残片，导致数值张冠李戴或因上下文残缺触发误拒；同时在面对高仿真的「年报未披露明细」（如前五大客户具体公司全称）时，常规 RAG 容易产生看似严谨的数字/实体幻觉。

本项目以 **3 家 A 股制造业/医疗龙头 2025 年年度报告（共 877 页原生数字 PDF）+ 3 份同源财务摘要 CSV（共 75 行）** 为真实语料，构建双切分策略索引（总计 **4,397** 父块 / **7,203** 子块）：
- **生产策略（`parent_child`）**：`1,965` 父块 / `4,771` 子块（表格原子保护 + 子块自带表头）
- **基线策略（`fixed`）**：`2,432` 父块 / `2,432` 子块（500 字固定滑窗对照）

### 1. 首页首屏与交互演示（`#home`）
首屏内置比亚迪真实季度扣非净利润演示卡与荧光笔黄高亮溯源，顶栏右侧提供全站直达 GitHub 仓库入口，下滑展示 3 家已入库公司卡片。

![FinReport RAG 首页首屏](docs/demo_home.png)

### 2. 财报问答双栏工作台（`#workbench`）
采用桌面端 40% / 60% 固定视口双栏布局：左栏常驻结论、亿元可读换算与 `[公司名 P.页码]` 核验胶囊（底栏默认折叠分段耗时与费用明细）；右栏为独立滚动的暗石板文档检视器，自动优先命中「被引用且含原页表格」的证据标签并高亮对应行与命中数字（如 `P.11-12` 比亚迪分季度表）。

![FinReport RAG 财报问答双栏页](docs/demo_qa.png)

### 3. 离线消融对比与在线观测看板（`#eval`）
三层宽屏数据看板集中展示冻结测试集（`N=40`）核心 KPI、Config A vs Config D 紫金双色对比条形图、4 组消融实测明细，并支持切换「实时观测账本」点击展开单次请求的 5 阶段耗时瀑布图（`BM25 / Embed / Vector / Rerank / LLM`）与当日预算熔断进度条。

![FinReport RAG 评测报告页](docs/demo_eval.png)

---

## 二、系统架构与核心工程取舍

### 1. 离线建库与在线混合检索架构

```mermaid
flowchart LR
    subgraph Ingest["离线解析与指纹建库 (SHA-256 防重跑)"]
        PDF["3 份 2025 年报 PDF (877 页)"] --> PParser["PyMuPDF 行级正文 + pdfplumber 表格合并"]
        CSV["3 份同源财务 CSV (75 行)"] --> TParser["tabular_parser 语义长表切分"]
        PParser --> Chunker["双策略切分: fixed 基线 vs parent_child 表格原子保护"]
        TParser --> Chunker
        Chunker --> SQLite[("SQLite WAL: parent_chunks / query_traces")]
        Chunker --> BM25["内存 BM25 索引 (jieba 分词)"]
        Chunker --> Chroma[("Chroma 持久化: BAAI/bge-m3 向量")]
    end

    subgraph Online["在线问答与公网三道防线 (FastAPI :8001, 单 Worker)"]
        UI["零构建暗黑原生单页 (static/)"] --> Guard["GuardSuite: IP 滑动窗口 + 日配额 + ¥1.0 日熔断"]
        Guard --> Filter["元数据过滤 (company / fiscal_year / doc_type)"]
        Filter --> Stage1["一阶段混合检索: BM25 Top-15 + Vector Top-15 -> RRF Top-20"]
        Stage1 --> Rerank["二阶段精排: bge-reranker-v2-m3 (阈值 0.50 / 超时降级 RRF)"]
        Rerank --> Dedup["parent_id 保序去重 + Top-5 回溯 (12,000 字预算)"]
        Dedup --> Fence["untrusted_document 围栏 + DeepSeek 生成 + 页码校验"]
        Fence --> Trace["Trace 落盘 + 返回结论 / 原页表格 / 成本明细"]
    end
```

### 2. 关键工程取舍说明

| 模块/维度 | 实际工程决策 | 取舍原因与解决的真实问题 |
| :--- | :--- | :--- |
| **PDF 表格与跨页合并** | `PyMuPDF`（行级坐标抽取 + 高频页眉页脚自动识别 + 目录页过滤）结合 `pdfplumber`（过滤纯填充底纹大矩形防止切出 `5.4pt` 空裂列） | 消除页码/页眉污染，实现无正文间隔的跨页续表合并与表头/人民币单位行继承（对应 [`app/ingest/pdf_parser.py`](app/ingest/pdf_parser.py)、[`app/ingest/table_extractor.py`](app/ingest/table_extractor.py)）。 |
| **表格原子保护与父子切分** | 正文父块 `1000` 字 / 子块 `300` 字；表格父块上限 `2400` 字 / 子块上限 `450` 字，严格按完整行边界分组，子块自动继承 `[公司 年报 \| 章节 \| P.页码]` 与 Markdown 表头 | 彻底避免 `FixedWindowChunker`（500 字）从单元格中间腰斩表格导致的数据丢失或误拒（对应 [`app/ingest/chunker.py`](app/ingest/chunker.py)）。 |
| **先去重再截断 Top-5** | `parent_child` 模式下先取 `RRF Top-20` 候选子块并保留全部重排候选，进入 `backtrack_parents()` 先按 `parent_id` 保序去重再凑满 `5` 个不同父块（上下文上限 `12,000` 字符） | 修复重排前多个高分切片来自同一长表格而互相挤占 Top-5 槽位的问题，确保跨章节多证据可共同入榜（对应 [`app/retrieval/fusion.py`](app/retrieval/fusion.py)、[`app/retrieval/pipeline.py`](app/retrieval/pipeline.py)）。 |
| **极简零黑盒技术栈** | 纯 Python 3.12 + FastAPI + 标准库 `sqlite3`（WAL 模式）+ `jieba` / `rank-bm25` + `chromadb`（禁用默认 ONNX 模型下载）+ 原生 HTML/CSS/JS | **零 LangChain / LlamaIndex、零 ORM、零 Redis、零本地 `torch`、零 Node.js 构建、零外部静态 CDN**，单容器即可直接部署至低配 2GB ECS。 |
| **固定 `--workers 1`** | Docker 容器启动强制 `--workers 1` | 确保纯内存 IP 滑动窗口与日次数配额全局一致，同时避免多进程加载多份 BM25 索引使内存翻倍及 SQLite 写锁竞争。 |
| **公网三道防刷与隔离围栏** | 1. `TRUST_PROXY_HEADERS=false` 拒绝伪造 `X-Forwarded-For`；<br>2. 内存滑动窗口限流（问答 `10 req/min`、只读 `60 req/min`）与北京时间自然日配额（单 IP `30/天`、全站 `100/天`，超限返回 HTTP `429`）；<br>3. SQLite 当日累计估算费用达 `¥1.0` 触发 HTTP `503` 熔断 | 在不引入 Redis 的前提下保护 API 额度与公网稳定性；检索上下文包裹转义后的 `<untrusted_document>` 围栏并在生成后逐条核验 `[公司名 P.页码]` 是否落在召回父块页码范围（对应 [`app/core/limiter.py`](app/core/limiter.py)、[`app/retrieval/prompt_guard.py`](app/retrieval/prompt_guard.py)）。 |
| **双层故障降级** | 向量库或 Embedding 异常时自动降级为纯 BM25 检索；在线 Rerank 超时（`10s`）或报错时自动降级回 RRF 排序并记录 `rerank_degraded` 标记 | 保证外网模型API偶发抖动时服务仍维持基本可用，且全链路可观测不静默吞错。 |

### 3. 服务接口一览

| 方法与路径 | 用途说明 | 安全门禁 |
| :--- | :--- | :--- |
| `GET /` | 托管单页应用 `static/index.html` | 静态托管，无外部 CDN |
| `GET /health` | 返回 SQLite/Chroma 索引计数、默认策略、模型名、限流配置及凭证就绪状态（绝不输出密钥） | 只读自检 |
| `GET /api/documents` | 返回已入库公司、报告期与 6 份源文档元数据明细 | 只读 IP 滑动窗口（`60/min`） |
| `POST /api/qa` | 执行混合检索、重排、父块回溯、围栏生成与 Trace 落盘 | IP 滑动窗口（`10/min`）→ 日预算熔断（`¥1.0` / `503`）→ 日次数配额（`429`） |
| `GET /api/traces` | 分页返回历史请求记录、5 阶段 Avg/P95 延迟汇总、当日请求数与累计费用 | 只读 IP 滑动窗口（`60/min`） |

---

## 三、冻结基准、盲评校准与消融战绩

> 以下全部评测数字严格核对自 [`eval/test_ablation_report.md`](eval/test_ablation_report.md) 与 [`eval/judge_calibration.md`](eval/judge_calibration.md)，无任何事后篡改或重跑调整。

### 1. 防泄漏流程与裁判盲评校准
- **数据集切分（共 60 题）**：开发集 `dev.json`（`N=20`，用于阈值 `rerank_score_threshold=0.50` 与 `max_context_chars=12000` 校准）与留出测试集 `test.json`（`N=40`，SHA-256 锁定于 [`eval/datasets/TEST_SET_LOCK.sha256`](eval/datasets/TEST_SET_LOCK.sha256)：`2d6a238bea75550651e027c4d5da4315aef380fd3b0c07d13ba5af34a409e78b`）。
- **测试集题型分布**：可回答 `34` 题（`fact_text=12`、`table_numeric=14`［含纯 PDF 复杂表 `12` 题］、`cross_section=8`）+ 不可回答 `unanswerable=6` 题。
- **LLM-as-a-Judge 人工盲评校准**（随机种子 `42`，Prompt `judge_v1`，门禁要求一致率 `>= 85%`）：

| 维度 | 样本数 | 人工一致率 (p_o) | 期望一致率 (p_e) | Cohen's κ | 混淆矩阵 (TP / TN / FP / FN) |
| :--- | ---: | ---: | ---: | ---: | :---: |
| Faithfulness | 30 | **100.0%** | 60.9% | **1.0000** | 22 / 8 / 0 / 0 |
| Correctness | 30 | **100.0%** | 58.0% | **1.0000** | 21 / 9 / 0 / 0 |
| Overall (2N) | 60 | **100.0%** | 59.4% | **1.0000** | 43 / 17 / 0 / 0 |

### 2. 冻结 TEST 集（N=40）Config A~D 主消融对比

运行配置：`DeepSeek deepseek-chat` + `BAAI/bge-m3` + `BAAI/bge-reranker-v2-m3`（`threshold=0.50`, `rrf_k=60`, `top_k=15/15->20->5`, `max_ctx=12000`, `seed=42`, `budget_mode=True`）。

| 配置 | 切分策略 | 重排 | Page Hit@5 | MRR@5 | Table Hit@5 (纯PDF表) | Refusal Acc | 误拒率 (False Refusal) | Faithfulness | Correctness | 费用 (CNY) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `config_a` | `fixed` | ✗ | 67.7% (23/34) | 0.5132 | 57.1% (50.0%) | 100.0% (6/6) | 32.4% (11/34) | 64.7% (22/34) | 58.8% (20/34) | ¥0.2653 |
| `config_b` | `parent_child` | ✗ | 97.1% (33/34) | **0.8971** | 100.0% (100.0%) | N/A (budget) | N/A (budget) | N/A (budget) | N/A (budget) | ¥0.0000 |
| `config_c` | `fixed` | ✓ | 67.7% (23/34) | 0.5711 | 50.0% (41.7%) | 0.0% (0/6) | 0.0% (0/34) | N/A (budget) | N/A (budget) | ¥0.0000 |
| **`config_d`** | `parent_child` | ✓ | **100.0% (34/34)** | 0.8284 | **100.0% (100.0%)** | **100.0% (6/6)** | **2.9% (1/34)** | **97.1% (33/34)** | **94.1% (32/34)** | ¥0.4243 |

> **口径说明**：
> - `Faithfulness` 与 `Correctness` 按全部可回答题（`34` 题）为分母，误拒直接记 `0`；若按**实际作答子集**统计，`config_a` 忠实度为 `95.7%`（22/23），`config_d` 为 **`100.0%`（33/33，零幻觉）**。
> - `config_b` / `config_c` 在 `--budget-mode` 下跳过 LLM 生成与 Judge，仅测检索指标；其中 `config_c` 未运行 LLM，`6` 道 `unanswerable` 题 `top1_rerank_score` 均位于 `0.5454~0.9934`（高于 `0.50` 阈值），因此纯检索阶段 `Refusal Acc` 为 `0.0%`，而完整生成组（`config_a` / `config_d`）由 LLM 依据上下文围栏实现 `100.0%` 安全拒答。

### 3. 按 4 种题型分层对比（Config A vs Config D）

| 题型 | 题数 | 配置 | Page Hit@5 | MRR@5 | Refusal Acc | 误拒率 | Faithfulness | Correctness |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fact_text` | 12 | `config_a` | 75.0% (9/12) | 0.5653 | N/A | 0.0% (0/12) | 100.0% (12/12) | **100.0% (12/12)** |
| `fact_text` | 12 | `config_d` | **100.0% (12/12)** | **0.9583** | N/A | 0.0% (0/12) | 100.0% (12/12) | 91.7% (11/12) |
| `table_numeric` | 14 | `config_a` | 57.1% (8/14) | 0.4345 | N/A | 57.1% (8/14) | 42.9% (6/14) | 35.7% (5/14) |
| `table_numeric` | 14 | `config_d` | **100.0% (14/14)** | **0.7738** | N/A | **0.0% (0/14)** | **100.0% (14/14)** | **100.0% (14/14)** |
| `cross_section` | 8 | `config_a` | 75.0% (6/8) | 0.5729 | N/A | 37.5% (3/8) | 50.0% (4/8) | 37.5% (3/8) |
| `cross_section` | 8 | `config_d` | **100.0% (8/8)** | **0.7292** | N/A | **12.5% (1/8)** | **87.5% (7/8)** | **87.5% (7/8)** |
| `unanswerable` | 6 | `config_a` | N/A | N/A | 100.0% (6/6) | N/A | N/A | N/A |
| `unanswerable` | 6 | `config_d` | N/A | N/A | 100.0% (6/6) | N/A | N/A | N/A |

### 4. 分段耗时 Avg / P95（ms）与可靠性统计

| 配置 | BM25 Avg/P95 | Embed Avg/P95 | Vector Avg/P95 | Rerank Avg/P95 | LLM Avg/P95 | Total Avg/P95 | 降级 (Rerank/Vec) | 引用缺失 / Judge 错误 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `config_a` | 28.2 / 41.7 | 143.2 / 214.8 | 29.7 / 33.9 | 0.0 / 0.0 | 808.2 / 1460.7 | 1010.5 / 1697.3 | 0 / 0 | 0 / 0 |
| `config_b` | 64.0 / 86.1 | 0.1 / 0.2 | 35.1 / 46.8 | 0.0 / 0.0 | 0.0 / 0.0 | 101.1 / 140.4 | 0 / 0 | 0 / 0 |
| `config_c` | 29.6 / 38.4 | 0.1 / 0.1 | 30.7 / 34.9 | 341.9 / 479.7 | 0.0 / 0.0 | 402.8 / 541.2 | 0 / 0 | 0 / 0 |
| `config_d` | 59.2 / 80.1 | 0.1 / 0.1 | 34.1 / 38.0 | 323.9 / 440.4 | 730.5 / 1078.9 | 1148.4 / 1531.3 | 0 / 0 | 0 / 0 |

> 评测器 `CachingEmbedder` 在首组 `config_a` 完成全部 Query 向量化（Avg `143.2ms`），`config_b/c/d` 命中内存缓存。线上单次冷启动调用 `config_d` 端到端均值约为 `1148.4ms + 143.2ms ≈ 1.29s`；全部 160 次检索、80 次生成与 68 次 Judge 中，Rerank/Vector 降级 `0` 次、引用缺失 `0` 次、最终 Judge 解析错误 `0` 次。

---

## 四、诚实的误差分析与已知局限

1. **小样本统计声明**：冻结 `test` 集样本量为 `N=40`（单题权重 `2.5%`，其中可回答 `34` 题），`dev` 集为 `N=20`（单题权重 `5.0%`）。上述指标仅反映当前 3 份 2025 年报与 4 类题型下的趋势性差异，**不主张大样本统计显著性**。
2. **重排对首命中位次（MRR）的权衡**：`config_d` 相比 `config_b` 将 `Page Hit@5` 从 `97.1%` 补全至 `100.0%`，但 `MRR@5` 从 `0.8971` 略降至 `0.8284`。Cross-Encoder 精排偶发将语义叙述更完整的长正文排在结构化表格之前，大多数情况下仍能共同保留在 Top-5 内，但在多跳场景会加剧槽位竞争。
3. **Config D 仅有的 2 道失分题真实归因**（38/40 全对，0 幻觉、0 漏拒）：
   - **`test_004`（比亚迪 · `fact_text` · 多证据口径并列遗漏）**：Top-1 已精准命中 P.32-P.39 研发投入表（`rerank_score=0.9997`），Top-2 命中 P.49 经营展望正文（`0.9994`），上下文仅 5,744 字符未触发截断。模型正确答出峰值功率 `1,500kW`，但后半句采纳了 P.49 的实测百分比描述，遗漏了 P.32-P.39 表格目标栏的并列要点“纯电续航里程超 1,000 公里”，属于**多证据共存时的回答粒度与要点抽取覆盖不全**。
   - **`test_031`（迈瑞医疗 · `cross_section` · 三跳槽位竞争触发局部误拒）**：三跳复合题分别问境外子公司净资产占比（P.115）、商誉占总资产比例（P.113-P.114）与商誉原值最大产品类别（P.271）。Top-1 与 Top-5 命中前两问，但 Top-2~4 被会计政策、行业分析等高语义分文本以 `0.976~0.984` 分数占据，导致 P.271「商誉注释」表未能挤入 `final_top_k=5`。模型准确回答前两问并在第 3 问诚实拒答，按评测口径整题计误拒。
4. **后续演进方向**：针对复合跨章节查询引入轻量 **Sub-query 拆解与独立配额**（避免单一 Top-5 槽位竞争）；在精排融合阶段对 `content_type == "table"` 增加轻量类型先验；细化局部缺失时的结构化分问输出策略。

---

## 五、真实成本核算与快速启动

### 1. 全生命周期实测费用账本

| 阶段 | 规模与模型配置 | 实际核算费用 (CNY) |
| :--- | :--- | ---: |
| 离线全量建库 | `fixed` 2,432 块 + `parent_child` 4,771 子块（共 7,203 条，`BAAI/bge-m3` 按 `.env.example` 配置单价 `¥0.0`） | ¥0.0000 |
| Dev 集端到端调参 | `N=20`（`config_a` ¥0.1130 + `config_d` ¥0.1687） | ¥0.2817 |
| Test 集唯一一次封版消融 | `N=40`（`config_a` ¥0.2653 + `config_d` ¥0.4243，含 1,592 Embed / 80 Rerank / QA 与 Judge 全量） | ¥0.6897 |
| **研发 + 建库 + 评测累计** | — | **约 ¥0.97**（`¥0.9714`） |
| 线上单次问答均值 | `config_d`（仅在线生成 `¥0.213244 / 40`） | **约 ¥0.0053 / 次** |

### 2. 本地运行与离线测试

```powershell
# 1. 准备虚拟环境与环境变量
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env  # 填入 DEEPSEEK_API_KEY 与 EMBEDDING_API_KEY

# 2. 运行全部 42 项离线单元测试（全 Mock 隔离，0 外部网络调用）
.\.venv\Scripts\pytest.exe -v

# 3. 本地启动 Web 服务（固定单 Worker）
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8001 --workers 1
```

### 3. Docker 单容器部署与免重跑 Embedding 迁移指南

项目已包含 [`Dockerfile`](Dockerfile)、[`docker-compose.yml`](docker-compose.yml) 与 [`.dockerignore`](.dockerignore)，专为低配 2GB 阿里云 ECS（监听 `:8001`）优化，容器启动后直接通过 `./data:/app/data` 挂载复用本地预构建好的索引文件，**零重复建库费用**。

#### Step 1：本地关闭服务并收口 SQLite WAL 后再传输索引

```powershell
# 先停止本地正在运行的服务，再执行 WAL checkpoint 合并 .db-wal/.db-shm
.\.venv\Scripts\python.exe -c "import sqlite3; c=sqlite3.connect('data/finreport.db'); print(c.execute('PRAGMA wal_checkpoint(TRUNCATE);').fetchall()); c.close()"

# 仅迁移运行期必需索引目录/文件到 ECS（无需上传几十 MB 的 data/raw/*.pdf）
scp -r data/finreport.db data/index_manifest.json data/chroma user@<ECS_HOST>:/opt/finreport-rag/data/
```

#### Step 2：在服务器启动单容器并验收

```bash
cd /opt/finreport-rag
git pull origin main
cp -n .env.example .env   # 填入密钥，并确认 TRUST_PROXY_HEADERS=false 与 DAILY_BUDGET_CNY=1.0

docker compose up -d --build
curl -fsS http://127.0.0.1:8001/health
docker stats --no-stream finreport-rag
```
