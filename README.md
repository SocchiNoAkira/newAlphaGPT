<div align="center">

# newAlphaGPT

**面向个人投资者的多资产量化研究、模拟盘验证与可视化决策辅助平台**

[![Version](https://img.shields.io/badge/version-v0.2.4-2563eb.svg)](pyproject.toml)
[![License](https://img.shields.io/badge/license-Apache--2.0-0ea5e9.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776ab.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](requirements.txt)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-ff4b4b.svg)](core_platform/dashboard/app.py)
[![Training](https://img.shields.io/badge/Training-Colab%20CUDA%20GPU-f9ab00.svg)](colab/train_on_colab_gpu.ipynb)
[![Tests](https://img.shields.io/badge/tests-90%20passed-16a34a.svg)](tests/)

[核心特性](#核心特性) · [架构设计](#架构设计) · [量化专线与盲测参考](#量化专线与盲测参考) · [快速开始](#快速开始) · [Colab GPU 训练](#colab-gpu-训练) · [命令速查](#命令速查) · [文档导航](#文档导航) · [开源协议](#开源协议) · [风险提示](#风险提示)

</div>

---

`newAlphaGPT` 受开源项目 [AlphaGPT](https://github.com/imbue-bit/AlphaGPT)「公式生成与交易执行分层」思路启发，围绕个人多资产配置场景从零重构而成。项目将全球与行业 ETF、黄金宏观、A 股蓝筹、债券久期、可转债、场外公募基金与家庭全天候配置拆分为 **9 条物理隔离的独立量化专线**，并配套防偷看未来校验、模拟盘账本、自适应综合推荐与真实持仓体检大屏。

> [!IMPORTANT]
> - **安全边界**：本项目专注量化研究、离线推理与模拟盘验证，**默认绝不自动连接真实券商下单**。
> - **算力分离**：模型训练限定在 **Google Colab CUDA GPU**（推荐 L4 / A100）完成；本地电脑无需独立显卡，仅运行数据冻结、推理、模拟盘记账、中文日报、监控大屏与单元测试。

---

## 核心特性

- **9 条物理隔离专线**：覆盖大类 ETF、行业 ETF、黄金、A 股蓝筹、利率债、可转债、场外基金、海外 ETF 与家庭全天候资产；每条专线独立建模与评估，绝不跨线混训。
- **V2 三选手 + 数学裁判引擎**：每条专线均融合 **选手 A**（`<EOS>` 可变长短公式强化学习 + 嵌套 OOF + 跨种子 Bagging）、**选手 B**（多周期 Ridge + 浅层 GBDT，纯 JSON 序列化）与 **选手 C**（零自由度经典先验），由无神经网络的数学裁判按严格滚动样本外表现自动配权。
- **严苛防作弊与真实交易仿真**：
  - 全部滚动算子严格因果并通过未来篡改探测（`assert_no_lookahead` **9/9 通过**）；
  - 净化扩展窗口年度 Walk-Forward 验证，部署门控严格只评估 `≤ 2023` 验证期，绝不偷看盲测集；
  - 内置 `T+1` / 整手 / 印花税 / 最低佣金 / 涨跌停停牌 / QDII 溢价 `> +3.0%` 一票否决 / 场外基金暂停申购与 `< 7 天` 1.5% 罚费保护。
- **零基础友好的 Streamlit 监控指挥台**：
  - **自适应多专线推荐**：输入投入本金（`¥1,000 ~ ¥5,000,000`）、账户类型（股票/ETF 或仅支付宝）与风险偏好，自动按门控与回撤熔断状态动态配权、合并重复标的，并支持小资金低单价替代与全 C 类零申购费映射；
  - **真实持仓体检（买 / 卖 / 躺平）**：本地私密保存持仓，自动检查 `T+1`、7 天/30 天锁定期、A 类基金赎回费护栏与整手/免五磨损；
  - **内置 26 词条大白话金融词典**与离线零 CDN 的交互式 HTML 回测报告。
- **免费双源核验与可插拔扩展**：默认通过免费公开行情源（腾讯 / 天天基金 / Yahoo / AkShare / BaoStock）交叉核验并固化为 SHA-256 离线快照，同时预留 Tushare、自定义 HTTP API、外部 MCP 数据源以及企业微信 / 飞书 / 钉钉 / Server酱 / SMTP 邮件推送。

---

## 架构设计

项目采用 **上层策略专线（效果优先）+ 下层平台基座（接口统一）** 的双层解耦架构，两者仅通过标准契约 [`TrackSignal`](core_platform/contracts.py) 通信：

```mermaid
flowchart TB
    subgraph Tracks["上层：9 条物理隔离量化专线 (tracks/)"]
        T1["1A 全球大类ETF · 1B 行业ETF"]
        T2["2 黄金宏观 · 3 A股蓝筹"]
        T3["4A 债券久期 · 4B 可转债 · 4C 场外基金"]
        T4["5A 美股ETF(USD) · 5B 家庭全天候"]
    end

    Contract["标准跨层数据契约 TrackSignal (core_platform/contracts.py)"]

    subgraph Core["下层：统一通用平台基座 (core_platform/)"]
        DS["data_sources/ · 双源核验 / SHA-256 快照 / API 与 MCP 扩展"]
        V2["core_utils/ · 严格因果算子 / 语法掩码 RPN VM / V2 引擎"]
        OPS["运维与决策 · CLI / 调度器 / 模拟盘 / 自适应推荐 / 持仓体检"]
        UI["交互与输出 · Streamlit 指挥台 / 26 词条词典 / 中文日报 / HTML 报告"]
    end

    Colab["Google Colab CUDA GPU (colab/train_on_colab_gpu.ipynb)"]

    Tracks --> Contract
    Contract --> OPS
    DS --> Tracks
    V2 --> Tracks
    Colab -. "pack-colab / import-colab" .-> Core
    OPS --> UI
```

### 目录结构

```text
newAlphaGPT/
├── core_platform/              # 统一平台基座
│   ├── core_utils/             # 因果算子、RPN 虚拟机、神经网络模块、V2 引擎与滚动验证
│   ├── data_sources/           # 免费双源行情抓取、SHA-256 快照与可插拔数据源注册表
│   ├── dashboard/app.py        # Streamlit 本地可视化监控指挥台
│   ├── live_brokers/           # 预留实盘网关抽象基类与安全锁存根（默认关闭）
│   ├── beginner_advisor.py     # 自适应多专线推荐、实盘费率试算、熔断巡检与持仓体检
│   ├── cli.py                  # 统一命令行入口
│   ├── colab_sync.py           # Colab 代码/快照打包与带边界校验的结果导入
│   ├── contracts.py            # TrackSignal / MarketRules / PaperAccount 标准契约
│   ├── glossary.py             # 26 词条大白话金融词典
│   ├── notifier.py             # 中文日报与多渠道推送网关
│   ├── paper_broker.py         # 多账户模拟盘账本引擎
│   ├── report_builder.py       # 零 CDN 离线 SVG 交互式回测报告生成器
│   └── scheduler.py            # 每日离线/在线调度器
├── tracks/                     # 9 条独立量化专线（每条固定 7 个标准文件）
├── colab/                      # Google Colab CUDA GPU 一键并行训练 Notebook
├── docs/                       # 00 ~ 07 全套架构、策略、使用手册与演进文档
├── tests/                      # 15 个测试文件（90 passed, 1 skipped）
├── run_dashboard.sh            # macOS / Linux 一键启动大屏
├── run_dashboard.bat           # Windows 一键启动大屏
├── LICENSE                     # Apache-2.0 开源协议
├── .env.example                # 可选数据源与消息推送配置模板
└── requirements.txt            # 核心 Python 依赖
```

> 本地运行时会自动生成并忽略于 Git 之外的目录：`data_store/`（离线行情快照）与 `outputs/`（训练模型、档案袋报告、每日信号、模拟盘账本、日报与本地持仓存档）。

---

## 量化专线与盲测参考

下表展示当前 `v0.2.4` 版本（Colab Pro NVIDIA L4 `9/9` 并行 × 5 种子，单线最长耗时 **`9.94` 分钟**）在 `2024-01-01 ~ 2026-12-24` 样本外盲测期的参考结果（已扣除真实手续费与滑点，未来函数探测 **`9/9` 通过**）：

| 编号 | 专线 ID | 理财方向 | 标的池 | 部署门控 | 盲测总收益 | 盲测年化 | 盲测夏普 | 最大回撤 | 年化换手 |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1A** | `etf_global_macro` | 全球大类核心 ETF 轮动 | 9 只 ETF | ✅ 推荐运行 AI | **`+92.97%`** | `+25.83%` | **`1.573`** | `9.41%` | `10.4x` |
| **1B** | `etf_sector_cn` | A 股一级行业主题 ETF 轮动 | 15 只 ETF | 🛡️ 建议改用基线 | `+50.59%` | `+15.38%` | `0.670` | `22.16%` | `9.9x` |
| **2** | `gold_macro` | 黄金 ETF 跨市场宏观择时 | 1D 宏观择时 | ✅ 推荐运行 AI | `+47.43%` | `+14.51%` | `1.060` | `10.62%` | `5.9x` |
| **3** | `ashare_stocks` | A 股蓝筹多因子选股 | 36 只蓝筹 | 🛡️ 建议改用基线 | `+69.15%` | `+20.14%` | `1.016` | `17.84%` | `3.4x` |
| **4A** | `bond_duration` | 债券 ETF 久期轮动 | 8 只债/参考 ETF | ⚠️ 观察名单 | `+14.10%` | `+4.71%` | **`1.133`** | **`3.93%`** | `6.8x` |
| **4B** | `cb_enhance` | 可转债双低增强与强赎排雷 | 37 只转债 | 🔬 研究实验 | `+15.66%` | `+5.21%` | `0.349` | `10.35%` | `8.9x` |
| **4C** | `fund_dca` | 场外公募基金智能定投增强 | 6 只场外基金 | ✅ 推荐运行 AI | **`+42.47%`** | `+13.13%` | **`1.295`** | **`6.06%`** | **`0.6x`** |
| **5A** | `us_hk_etf` | 美股/海外核心 ETF 轮动 (USD) | 7 只美元 ETF | 🛡️ 建议改用基线 | `+41.35%` | `+12.35%` | `0.767` | `14.50%` | `10.9x` |
| **5B** | `all_weather` | 家庭全天候多资产动态配置 | 5 只核心 ETF | ✅ 推荐运行 AI | `+31.54%` | `+10.04%` | **`1.739`** | **`4.38%`** | `5.7x` |

- **9 线均值**：平均盲测总收益 **`+45.03%`**，平均盲测夏普 **`1.0669`**（较 `v0.2.3` 分别提升 `+2.27pp` / `+0.0603`）。
- **自动隔离机制**：仅 **4 条绿牌 `DEPLOY_AI` 专线**（`1A`、`2`、`4C`、`5B`）会进入首页自适应多专线推荐；其余 5 条（含严格 `≤ 2023` 验证期小幅落后经典先验 C 的 `4A` 观察名单）自动隔离，并在看板中透明展示原因。

<details>
<summary>查看各专线 V2 裁判配权（A / B / C）与集成规模明细</summary>

| 专线 | `ens` | 裁判权重 `(A / B / C)` | 说明 |
| :--- | :---: | :---: | :--- |
| `1A etf_global_macro` | `6` | `21.7% / 34.9% / 43.4%` | QDII 溢价 `> 3%` 拦截，60 日均线避险切换国债/货基 |
| `1B etf_sector_cn` | `5` | `0.0% / 44.1% / 55.9%` | 沪深 300 趋势、市场宽度与行业 60 日均线避险拦截，弱市自动空仓 |
| `2 gold_macro` | `6` | `31.2% / 32.3% / 36.5%` | 美盘到 A 股严格 `t-1` 时区滞后防泄漏 |
| `3 ashare_stocks` | `5` | `10.0% / 42.8% / 47.2%` | 含涨跌停/停牌/印花税仿真，实盘建议本金 `≥ ¥30万` |
| `4A bond_duration` | `6` | `41.4% / 28.6% / 30.0%` | 剥离纯现金标的并修复现金基线；盲测夏普 `1.133`，因 `≤2023` 略低 C 归为观察名单 |
| `4B cb_enhance` | `1` | `37.3% / 31.6% / 31.1%` | 强赎计数一票否决；受限于历史下修数据，仅作研究 |
| `4C fund_dca` | `3` | `30.6% / 26.1% / 43.3%` | `core_tilt` 低波倾斜 + 暂停申购顺延 + `<1年` 14% 护栏 |
| `5A us_hk_etf` | `4` | `45.0% / 23.6% / 31.4%` | 美元账户专用（含 10Y 美债利率急升护盾），默认关闭，可按需勾选 |
| `5B all_weather` | `1` | `22.9% / 26.0% / 51.1%` | 60 日风险平价 + AI 围栏微调 + `±5%` 漂移缓冲带 |

</details>

---

## 快速开始

### 1. 环境准备

需要 **Python 3.11 – 3.13**（推荐 `3.12`），支持 macOS、Linux 与 Windows，本地无需 GPU。

```bash
git clone https://github.com/SocchiNoAkira/newAlphaGPT.git
cd newAlphaGPT
```

**macOS / Linux：**

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
# 如果装有 uv，也可以用极速安装：
# uv pip install --python .venv/bin/python -r requirements.txt
```

**Windows (PowerShell)：**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. 首次运行完整工作流

由于仓库不附带体积较大的行情快照（`data_store/`）与模型产物（`outputs/`），全新克隆后按以下 4 步即可跑通全流程：

```bash
# Step 1：拉取并双源交叉核验真实行情，固化为 SHA-256 离线快照
.venv/bin/python -m core_platform.cli freeze-data --all

# Step 2：打包代码与快照，上传到 Google Colab CUDA GPU 完成训练并导回结果
.venv/bin/python -m core_platform.cli pack-colab
# （在 Colab 运行 colab/train_on_colab_gpu.ipynb 后下载 outputs_colab_results.zip）
.venv/bin/python -m core_platform.cli import-colab outputs/colab/outputs_colab_results.zip

# Step 3：离线生成全 9 线最新信号、更新模拟盘账本与统一中文日报
.venv/bin/python -m core_platform.cli run-daily --all --offline

# Step 4：启动本地可视化监控大屏（浏览器访问 http://localhost:8501）
.venv/bin/python -m core_platform.cli dashboard
```

也可以直接使用一键启动脚本：
- **macOS / Linux**：`./run_dashboard.sh`
- **Windows**：双击或运行 `.\run_dashboard.bat`

### 3. 运行单元测试

```bash
# macOS / Linux
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest -v

# Windows (PowerShell)
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
.\.venv\Scripts\python.exe -m pytest -v
```

在无 NVIDIA 显卡的本机环境下，预期结果为 **`90 passed, 1 skipped`**（仅跳过需要在 CUDA 显卡上执行的 GPU 冒烟测试）。

---

## Colab GPU 训练

本地仅用于轻量日常推理与看板，全量模型训练统一交由 Google Colab CUDA GPU 完成：

```mermaid
flowchart LR
    A["1. 本地打包 (freeze-data / pack-colab)"] --> B["2. 上传至 Colab 运行 Notebook"]
    B --> C["3. L4 / A100 9 线并行训练 (约 10 分钟)"]
    C --> D["4. 校验并回传 outputs_colab_results.zip"]
    D --> E["5. 本地导入并刷新日报与大屏 (import-colab)"]
```

核心训练命令（已内置在 [`colab/train_on_colab_gpu.ipynb`](colab/train_on_colab_gpu.ipynb) 中）：

```bash
python -m core_platform.cli train --all --seeds 5 --device cuda --parallel-tracks 0 --gpu-monitor
python -m core_platform.cli pack-results
```

Notebook 会在校验压缩包完整性（`testzip() is None`）并确认落盘后才释放 GPU 运行时，避免意外丢产物。

---

## 命令速查

所有日常操作均通过 `python -m core_platform.cli <子命令>` 统一调用：

| 命令 | 用途 |
| :--- | :--- |
| `list-tracks` | 按 `1A → 5B` 规范顺序列出全部 9 条已注册专线 |
| `freeze-data --all` | 拉取免费双源行情并冻结为 SHA-256 离线快照（支持 `--track <id>` / `--source <name>`） |
| `pack-colab` | 将源码、测试与离线快照打包为轻量压缩包，供 Colab 训练使用 |
| `train --all --device cuda` | 仅限 CUDA GPU 执行多专线并行训练（支持 `--seeds`、`--parallel-tracks`、`--gpu-monitor`） |
| `pack-results` | 在 Colab 端打包已生效模型与 6 件套回测档案袋 |
| `import-colab <zip>` | 带路径安全校验导入 Colab 结果包，并自动刷新本地信号与日报 |
| `run-daily --all --offline` | 纯离线生成信号、更新模拟盘与日报；加 `--online` 增量更新行情，加 `--push` 发送推送 |
| `dashboard --port 8501` | 启动本地 Streamlit 监控指挥台 |

### 可选配置（`.env`）

离线推理、模拟盘与本地大屏**无需配置任何密钥**即可直接运行。如需启用手机消息推送（企业微信 / Server酱 / 飞书 / 钉钉 / 邮件）或接入 Tushare / 自定义 API / 外部 MCP 数据源，复制模板文件并按需填写即可：

```bash
cp .env.example .env
```

---

## 文档导航

| 文档 | 内容说明 |
| :--- | :--- |
| [00 · 核心架构与平台基座](docs/00_core_engine_upgrade.md) | `core_platform/` 模块实现、`TrackSignal` 契约、Colab GPU 链路与 6 件套档案袋 |
| [01 · 宽基 / 行业 ETF 双专线 (1A & 1B)](docs/01_plan_etf_rotation.md) | 全球大类与 A 股行业 ETF 标的池、12 因子设计与避险开关 |
| [02 · 黄金宏观择时专线 (2)](docs/02_plan_gold_commodities.md) | 跨时区宏观 11 因子、波动率仓位管理与 4 类黄金渠道成本对比 |
| [03 · A 股蓝筹多因子选股专线 (3)](docs/03_plan_ashare_stocks.md) | 36 蓝筹池、涨跌停/停牌/印花税仿真与资金门槛说明 |
| [04 · 债 / 转债 / 场外基金专线 (4A / 4B / 4C)](docs/04_plan_fixed_income_cb_funds.md) | 久期轮动、可转债双低排雷与场外基金智能定投增强 |
| [05 · 海外 ETF 与家庭全天候 (5A & 5B)](docs/05_plan_overseas_and_multi_asset.md) | 美元核心 ETF 轮动与风险平价 + AI 围栏动态配置 |
| [06 · 使用手册与零基础决策指南](docs/06_roadmap_and_decision_guide.md) | 监控大屏用法、自适应推荐公式、持仓体检规则与 8 条风控铁律 |
| [07 · V2 算法演进与变更日志](docs/07_v2_accuracy_upgrade_plan.md) | V2 四大支柱设计回顾与 `v0.1.0 → v0.2.4` 版本演进记录 |

---

## 致谢与演进说明

本项目在最初构想阶段受到 [imbue-bit/AlphaGPT](https://github.com/imbue-bit/AlphaGPT)「自动生成可解释公式并与执行解耦」理念的启发；在此基础上，`newAlphaGPT` 面向普通个人多资产理财场景进行了完全独立的代码重写与工程重构，系统性解决了隐藏未来函数、非法公式生成、样本外过拟合、重型数据库依赖以及缺乏模拟盘风控等关键问题。

---

## 开源协议

本项目采用 **[Apache License 2.0](LICENSE)** 开源协议，详见根目录 [`LICENSE`](LICENSE) 文件。

---

## 风险提示

> [!WARNING]
> 本项目及全部历史回测、模拟盘数据仅用于量化方法研究与编程学习交流，**不构成任何形式的投资建议或收益承诺**。历史样本外表现不代表未来实际收益；金融市场存在本金亏损、流动性枯竭、溢价回落与规则变动风险，任何真实资金决策均需由投资者独立评估并自担风险。
