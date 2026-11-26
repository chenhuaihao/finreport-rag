# 语料数据清单与合规声明（DATA MANIFEST）

## 1. 数据来源与合规声明
- **公开来源**：巨潮资讯网（http://www.cninfo.com.cn）或深圳证券交易所官网（https://www.szse.cn）公开发布的上市公司年度报告。
- **使用范围**：仅用于个人学习与非商业性质的长文档 RAG 解析/检索评测，遵守来源网站使用条款。
- **仓库约束**：本 Git 仓库**不提交**任何真实原始 PDF 二进制文件（离线单测使用 `fitz` 动态合成极小测试 PDF）；仓库仅提交本清单（含公开链接与 SHA-256 校验值）及手动核对整理的 3 份精简财务摘要 CSV。

## 2. 上市公司 2025 年年度报告 PDF 清单（原生数字文本版，存放于 `data/raw/`）

| doc_id | 公司简称 | 证券代码 | 报告年度 | 公告全称 | 本地路径 | 总页数 | 原生文本校验 | SHA-256 | 公开链接 | 下载日期 |
| :--- | :--- | :--- | :---: | :--- | :--- | :---: | :---: | :--- | :--- | :---: |
| `byd_2025_ar` | 比亚迪 | 002594.SZ | `2025` | 2025年年度报告 | `data/raw/byd_2025_ar.pdf` | 268 | [x] 通过 | `710d8b2e08e37ba521f1c4071d2c3e2369d3cadabc21a45073215d9f72138b0b` | https://static.cninfo.com.cn/finalpage/2026-03-28/1225045351.PDF | 2026-11-26 |
| `mindray_2025_ar` | 迈瑞医疗 | 300760.SZ | `2025` | 2025年年度报告 | `data/raw/mindray_2025_ar.pdf` | 376 | [x] 通过 | `b740bc7c4c8839639cf1f86ad0ebac0405924c9b2b595958509e6d8659ba41c3` | https://static.cninfo.com.cn/finalpage/2026-03-31/1225059012.PDF | 2026-11-26 |
| `inovance_2025_ar` | 汇川技术 | 300124.SZ | `2025` | 2025年年度报告 | `data/raw/inovance_2025_ar.pdf` | 233 | [x] 通过 | `622e4c655a31d41eca5e18fde18be214aeddef7d8a29a51d429efa1f322f8f01` | https://static.cninfo.com.cn/finalpage/2026-04-28/1225208488.PDF | 2026-11-26 |

## 3. 配套同源财务摘要 CSV 清单（2023-2025 近三年，存放于 `data/tables/`）

### 3.1 文件清单
| doc_id | 对应公司 | 覆盖年度 | 数据来源（对应 2025 年报页码） | 本地路径 | 行数 | SHA-256 |
| :--- | :--- | :---: | :--- | :--- | :---: | :--- |
| `byd_fin_summary` | 比亚迪 | 2023-2025 | `P.11 主要会计数据 / P.30 分产品毛利率 / P.39 研发投入` | `data/tables/byd_fin_summary.csv` | 24 | `b8272118f144c1be50ec640b01337c41d204b8e9e6e9bfc2fa7a38fcb32f7db5` |
| `mindray_fin_summary` | 迈瑞医疗 | 2023-2025 | `P.20-21 主要会计数据 / P.96 医疗器械行业毛利率 / P.112 研发投入` | `data/tables/mindray_fin_summary.csv` | 25 | `6a453446b764686017711a5b4577e8851dbf2e5fe0cf013a4fa9b7bd38dece7a` |
| `inovance_fin_summary` | 汇川技术 | 2023-2025 | `P.9 主要会计数据 / P.30 综合毛利率 / P.37 研发投入` | `data/tables/inovance_fin_summary.csv` | 26 | `ff18e5538bf932aab8af5e88c94dd57789c701307ac9c32824acb5e6aeade7eb` |

### 3.2 统一长表字段规范（防丢失单位与溯源页码）
- 表头：`company,stock_code,fiscal_year,metric_name,value,unit,yoy_pct,source_doc_id,source_page`
- 必含核心指标（每家覆盖 2023、2024、2025 近 3 年，约 24~30 行/份）：
  - 营业收入
  - 归属于上市公司股东的净利润
  - 归属于上市公司股东的扣除非经常性损益的净利润
  - 研发投入金额
  - 研发投入占营业收入比例
  - 综合毛利率（或主营业务毛利率）
  - 经营活动产生的现金流量净额
  - 总资产
  - 归属于上市公司股东的净资产

## 4. 第 1 周调试样张记录（存放于 `data/sample/`，Git 忽略）
- 样张来源：`byd_2025_ar.pdf` 抽取 25 页（原始页码：P.1, P.8-19, P.29-33, P.123-129）-> `data/sample/byd_2025_sample.pdf`
- 目标：先在 25 页高密度样张上验证 10 张复杂表格解析零错列、不丢表头，再全量解析 3 份 2025 年报。

## 5. 本地 SHA-256 生成与校验命令（Windows PowerShell）
```powershell
Get-FileHash -Algorithm SHA256 data\raw\*.pdf, data\tables\*.csv | Format-Table Algorithm, Hash, Path -AutoSize
```
