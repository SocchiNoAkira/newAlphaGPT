# newAlphaGPT — 多资产个人理财量化改造方案文档中心

> **项目定位**：基于对原版 `AlphaGPT`（偏向 Solana 链上 Meme 币）的完整源码剖析，在独立工作区 `newAlphaGPT` 下进行**干净重构与多资产扩展**，把“AI 自动写可解释公式 → 严格历史回测 → 模拟盘盲测 → 统一手机推送/看板/可选执行”这套核心能力，落地到 **宽基跨境 ETF、A 股行业 ETF、黄金、A 股个股、国债、可转债、场外基金、美股港股与全天候配置** 等各类个人理财赛道。
>
> **安全红线**：本阶段为研究与模拟盘验证，绝不修改上游原仓库 `AlphaGPT` 的任何源码；未来任何专线进入实盘前必须先通过零未来函数单测、三段式盲测与模拟盘验证。

---

## 一、顶层架构铁律：**上层专线彻底拆分（效果至上） + 下层平台统一接口（工具共用）**

经过深度讨论，我们确立了一套非常干净的**双层解耦架构**，彻底分清“什么必须独立做到极致、什么应该统一接口省心管理”：

1. **上层 `tracks/<专线名>/`（量化效果层 — 100% 彻底拆开、绝不混炖、效果绝对优先）**
   * 不同理财品种的赚钱规律天然不同甚至互相冲突，因此**每一条细分赛道都是物理隔离的独立专线**（连宽基跨境大类 ETF 和 A 股行业主题 ETF 都明确拆成两条独立精训专线！）。
   * 每条专线拥有**完全专属的**：标的池与数据字段、因子与算子集、回测考场与奖励函数、独立训练出的 Transformer 模型与 **Top 3~5 低相关冠军专家团（Alpha Ensemble）**、以及专属风控规则。
   * **专线的唯一对外职责**：只负责吐出一份标准 JSON 契约 **`TrackSignal`**（今日排名打分、风控结果、目标仓位配比、中文可读解释）。**专线代码里绝不掺杂模拟盘记账、发微信推送、画网页看板的逻辑！**

* **下层 `core_platform/`（统一通用基座层 — 命名避开 Python 标准库 `platform`，提供统一接口、零效果妥协）**
  * **`core_platform/data_sources/`**：可插拔数据源架构（免费 `tencent_em` 主力、`akshare`、`baostock`、`csv`、预留 `tushare`、`http_api`、以及 **外部理财 MCP 适配器 `mcp_source.py`**）+ **独立双源交叉核验防造假** + **SHA256 离线快照管理器**。
  * **`core_platform/core_utils/`**：严格因果滚动计算 + 未来函数自动探测、100% 合法掩码 RPN 栈机 + `decode()` + 中文解释器、修复版 QKNorm/LoRD Transformer、统一绩效指标库。
  * **`core_platform/scheduler.py` / `cli.py`**：统一命令行与定时调度入口。
  * **`core_platform/paper_broker.py`**：统一模拟盘多账户引擎（按真实收盘价估值，修复原版 `highest_price` 假盈亏 Bug）。
  * **`core_platform/notifier.py`**：统一推送中心（企业微信 / Server酱 / 飞书 / 钉钉 / 邮件 + 离线归档预览）。
  * **`core_platform/dashboard/app.py`**：统一多专线 Streamlit 监控大屏（根目录双击 `run_dashboard.bat` 即可启动）。
  * **`core_platform/live_brokers/`**：阶段 4 预留安全锁实盘网关。

```text
  ┌──────────────────────────────────────────────────────────────────────────────────┐
  │                 上层：独立量化效果专线 tracks/ （绝不跨线混训妥协！）               │
  │                                                                                  │
  │  [1A 大类ETF]  [1B 行业ETF]  [2 黄金宏观]  [3 A股选股]  [4A 债ETF]  [4B 可转债] ... │
  │  每条专线只含 6 件专属事：config · data_fetcher · factors_ops · backtest · train    │
  │                        · signal_generator（唯一出口）                             │
  └────────────────────────────────────────┬─────────────────────────────────────────┘
                                           │  全部输出统一标准契约 TrackSignal (JSON)
                                           ▼
  ┌──────────────────────────────────────────────────────────────────────────────────┐
  │                下层：统一通用平台基座 platform/ （统一接口·零效果妥协）              │
  │                                                                                  │
  │  统一调度器 (scheduler) ──▶ 统一模拟盘 (paper_broker) ──▶ 统一推送 (notifier)      │
  │  基础算法工具 (core_utils)   多专线独立虚拟子账本            统一大屏 (dashboard)   │
  │                              可选统一实盘网关 (live_brokers: QMT / IBKR / Alpaca)  │
  └──────────────────────────────────────────────────────────────────────────────────┘
```

---

## 二、全品类独立专线与文档总对照表

| 文档 | 对应独立专线目录（`tracks/...`） | 覆盖理财内容 | 零基础友好度 | 建议门槛 | 交易频率 | 推荐落地顺序 |
| :--- | :--- | :--- | :---: | :--- | :--- | :--- |
| **[00 · 架构总纲与平台规范](docs/00_core_engine_upgrade.md)** | `platform/`（统一基座） | 双层架构契约 `TrackSignal`、原版 6 大缺陷修复、统一模拟盘/推送/看板设计 | 必读总纲 | — | — | 第 0 步先立规矩 |
| **[01 · 宽基/行业/跨境 ETF 方案](docs/01_plan_etf_rotation.md)** | **`tracks/etf_global_macro/`** (1A)<br>**`tracks/etf_sector_cn/`** (1B) | 彻底拆分为两条专线：<br>**1A** 全球大类核心 ETF（8~10只）<br>**1B** A股一级行业主题 ETF（12~16只） | ⭐⭐⭐⭐⭐<br>**首推第一站** | 1 万元起 | 日频+缓冲 / 周频 | **先打磨 1A，再独立精训 1B** |
| **[02 · 黄金与大宗商品方案](docs/02_plan_gold_commodities.md)** | **`tracks/gold_macro/`** | 场内黄金 ETF 1 对 1 宏观精训（含美元/美债/汇率/内外价差）+ 积存金/期货渠道对比 | ⭐⭐⭐⭐⭐<br>避险核心 | 5 千元起 | 日频 / 波段 | 紧随 1A 之后 |
| **[03 · A 股个股多因子方案](docs/03_plan_ashare_stocks.md)** | **`tracks/ashare_stocks/`** | 沪深300 / 中证500 / 中证1000 成分股多因子选股（含涨跌停/停牌/整手/去幸存者偏差） | ⭐⭐⭐<br>进阶战场 | 5~10 万起 | 周频 / 双周频 | 阶段 3 扩展 |
| **[04 · 债券/可转债/场外基金](docs/04_plan_fixed_income_cb_funds.md)** | **`tracks/bond_duration/`** (4A)<br>**`tracks/cb_enhance/`** (4B)<br>**`tracks/fund_dca/`** (4C) | 三条独立稳健专线：<br>**4A** 国债久期轮动<br>**4B** 可转债双低+强赎排雷<br>**4C** 支付宝场外基金智能定投 | ⭐⭐⭐⭐<br>稳健理财 | 1~3 万起 | 债/基月频<br>转债周频 | 按个人理财习惯选开 |
| **[05 · 美股港股 & 全天候配置](docs/05_plan_overseas_and_multi_asset.md)** | **`tracks/us_hk_etf/`** (5A)<br>**`tracks/all_weather/`** (5B) | **5A** 海外美股/港股 ETF 直投专线<br>**5B** 家庭全天候风险平价 + AI 围栏动态配置专线 | ⭐⭐⭐⭐<br>终极组合 | 3 万元起 | 周频 / 月频 | 长期家庭资产配置 |
| **[06 · 决策指南与开发路线图](docs/06_roadmap_and_decision_guide.md)** | 工程落地总计划 | 按资金量与风险选第一站、4 阶段开发里程碑、8 条新手避坑铁律 | 必读指南 | — | — | 拍板开写代码前必看 |
| **[07 · V2 精准度升级蓝图](docs/07_v2_accuracy_upgrade_plan.md)** | V2 架构与算法演进 | 4 处已坐实漏洞修复、保留丰富因子+场景归一化、10 年滚动重训、A/B/C 三选手+轻量级数学裁判 | 进阶路线图 | — | — | 归档备查（先试点 1A & 3 再全推） |

---

## 二、本地与 Colab GPU 快速运行命令（P0/P1/P2 全套升级已完成！）

> 本机运行环境：推荐 Python 3.12 虚拟环境（例如 `%USERPROFILE%\.venvs\newAlphaGPT\Scripts\python.exe` 或项目内 `.venv`，在 NTFS 磁盘下速度更佳）。
> 云端加速支持：完整支持 **Google Colab Pro CUDA GPU (`--device auto|cuda|cpu`)** 与多专线并行训练（`--parallel-tracks 3`），一键笔记本位于 `colab/train_on_colab_gpu.ipynb`。

```powershell
# 假设 $PY 指向你的虚拟环境 Python（例如 $PY = "$env:USERPROFILE\.venvs\newAlphaGPT\Scripts\python.exe"）

# 1) 查看全部 9 条已注册独立专线
& $PY -m core_platform.cli list-tracks

# 2) 运行全套 48 项单元测试（零未来函数、零执行泄漏、P0防作弊、P1滚动验证、GPU向量化、P2小白试算与词典）
& $PY -m pytest -v

# 3) 拉取并双源交叉核验真实历史行情，冻结为 SHA256 离线快照
& $PY -m core_platform.cli freeze-data --all

# 4) 纯离线训练全部（或指定）专线（自动使用 GPU / 支持多种子 Walk-Forward）
& $PY -m core_platform.cli train --track etf_global_macro --seeds 3 --device auto
& $PY -m core_platform.cli train --all --seeds 3 --device auto

# 5) 打包全部代码与 9 份快照用于 Google Colab Pro GPU 训练 / 一键导入云端训练结果
& $PY -m core_platform.cli pack-colab
& $PY -m core_platform.cli import-colab outputs/colab/outputs_colab_results.zip

# 6) 生成全部 9 条专线最新标准 TrackSignal、更新独立模拟盘账本并生成统一中文日报（含新手极简清单与熔断巡检）
& $PY -m core_platform.cli run-daily --all --offline

# 7) 一键打开统一多专线 Streamlit 监控大屏（含「新手极简起步」「大白话词典」与「本金/免五实盘试算器」）
.\run_dashboard.bat
```

### P1 严格三折 Walk-Forward + 3 种子复训后全部 9 条独立专线盲测成绩（2024–至今 · 100% 样本外）

| 专线 ID | 理财方向 | 部署门控评级 | 3种子盲测均值 | 主运行盲测总收益 / 夏普 / 回撤 | 报告入口 |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `all_weather` (5B) | 家庭全天候多资产动态配置 | ✅ 推荐运行 AI (3/3) | `+27.1% ± 1.5%` | **+26.90%** / 夏普 `1.39` / 回撤 `5.17%` | `outputs/runs/20261225_111519_all_weather_s42/report.html` |
| `fund_dca` (4C) | 场外公募基金智能定投增强 | ✅ 推荐运行 AI (3/3) | `+37.6% ± 2.9%` | **+39.70%** / 夏普 `0.87` / 回撤 `14.04%` | `outputs/runs/20261225_112703_fund_dca_s42/report.html` |
| `etf_global_macro` (1A) | 全球大类核心 ETF 轮动 | ✅ 推荐运行 AI (3/3) | `+24.9% ± 13.6%` | **+21.94%** / 夏普 `0.72` / 回撤 `8.95%` | `outputs/runs/20261225_110006_etf_global_macro_s42/report.html` |
| `gold_macro` (2) | 黄金 ETF 跨市场宏观择时 | ✅ 推荐运行 AI (3/3) | `+47.8% ± 11.4%` | **+37.59%** / 夏普 `0.72` / 回撤 `24.37%` | `outputs/runs/20261225_110808_gold_macro_s42/report.html` |
| `etf_sector_cn` (1B) | A股一级行业主题 ETF 轮动 | ✅ 推荐运行 AI (3/3) | `+30.9% ± 15.1%` | **+43.32%** / 夏普 `0.61` / 回撤 `19.79%` | `outputs/runs/20261225_110748_etf_sector_cn_s42/report.html` |
| `us_hk_etf` (5A) | 美股/海外核心 ETF 轮动 (USD) | ✅ 推荐运行 AI (3/3) | `+47.5% ± 15.2%` | **+30.84%** / 夏普 `0.57` / 回撤 `9.65%` | `outputs/runs/20261225_112701_us_hk_etf_s42/report.html` |
| `bond_duration` (4A) | 债券 ETF 久期轮动 | ✅ 推荐运行 AI (3/3) | `+6.9% ± 1.0%` | **+5.80%** / 夏普 `0.29` / 回撤 `2.46%` | `outputs/runs/20261225_110424_bond_duration_s42/report.html` |
| `cb_enhance` (4B) | 可转债双低增强与强赎排雷 | 🔬 研究实验(数据受限) | `+8.9% ± 5.8%` | +6.02% / 夏普 `0.06` / 回撤 `15.26%` | `outputs/runs/20261225_111644_cb_enhance_s42/report.html` |
| `ashare_stocks` (3) | A股 36 蓝筹多因子选股 | 🛡️ 建议改用傻瓜基线 (1/3) | `-0.2% ± 35.8%` | -12.52% / 夏普 `-0.13`（门控已提前预警） | `outputs/runs/20261225_112241_ashare_stocks_s42/report.html` |

## 三、文档索引

* `README.md`（当前文件）—— 双层架构总览与全部独立专线总表
* `docs/00_core_engine_upgrade.md` —— 双层架构规范、`TrackSignal` 统一契约、原版 6 大缺陷修复与目录蓝图
* `docs/01_plan_etf_rotation.md` —— 方案一：拆分为 `1A 全球大类 ETF` 与 `1B A股行业主题 ETF` 两条独立精训专线
* `docs/02_plan_gold_commodities.md` —— 方案二：`gold_macro` 黄金宏观 1 对 1 精训专线与多渠道对比
* `docs/03_plan_ashare_stocks.md` —— 方案三：`ashare_stocks` A 股成分股多因子选股专线
* `docs/04_plan_fixed_income_cb_funds.md` —— 方案四：`bond_duration`、`cb_enhance`、`fund_dca` 三条独立稳健专线
* `docs/05_plan_overseas_and_multi_asset.md` —— 方案五：`us_hk_etf` 与 `all_weather` 两条独立专线
* `docs/06_roadmap_and_decision_guide.md` —— 零基础选型决策表、四阶段施工图与 8 条避坑铁律
* `docs/07_v2_accuracy_upgrade_plan.md` —— V2 量化精准度升级蓝图（4 大支柱：漏洞修补、保留丰富因子与场景归一化、10 年滚动重训、三选手+轻量级数学裁判）
