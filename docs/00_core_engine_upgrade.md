# 00 · 架构总纲与统一平台规范：上层彻底拆专线（效果至上）+ 下层统一基座（接口归一）

> **算力铁律更新**：自 V2.1 算力架构重构起，本项目已彻底删除本地 CPU 训练路径与回退逻辑，**Google Colab CUDA GPU** 是唯一训练后端（融合多策略 `BatchedAlphaGPTGenerator` + DAG 缓存批量 `RPNStackVM.execute_batch` + 9 条纯 PyTorch 批量 GPU 评分器 + 自动最高 9 线并行 `colab/train_on_colab_gpu.ipynb`）；本地机器仅负责数据冻结、打包同步、导入结果、每日推理、模拟盘与看板展示。

> **大白话定位**：把整个项目一刀切成两半——
> * **上半身 `tracks/`（量化大脑区）**：每条理财赛道完全独立、彻底拆开，绝不为了迁就别的品种而妥协哪怕 1% 的效果。它只关心一件事：**把该品种的规律学透、算准明天该买什么、买多少！**
> * **下半身 `platform/`（统一后勤平台）**：不管上面挂了 1 条专线还是 8 条专线，**定时跑任务、模拟盘记账、微信/飞书推送、网页看板显示、可选实盘下单** 全部通过同一套标准接口统一搞定，绝不在每条专线里重复造轮子！

---

## 一、原版 `AlphaGPT` 必须彻底修掉的 6 大硬伤

在开始写任何一条专线之前，以下 6 个我们在原版源码中核实出的硬伤，会直接由 `platform/` 统一堵死：

| # | 原版 `AlphaGPT` 现状 | 大白话后果 | `newAlphaGPT` 的根治方案 |
| :---: | :--- | :--- | :--- |
| 1 | `robust_norm` 与 `_op_jump` 对全序列统计；多处 `torch.roll` 首尾回绕 | **轻微“偷看未来答案”**，回测 2020 年时偷用了 2025 年的统计分布 | 全部收入 `platform/core_utils/causal.py`：强制严格因果滚动窗口（`rolling_mad` / `rolling_zscore`），位移首部补 `NaN/0`，并配套**未来函数自动化探测单测** |
| 2 | `model_core/engine.py` 无语法掩码且只存整数列表 | 算力大量浪费在非法公式上，产出 `[0,3,8,...]` 人看不懂 | 在 `platform/core_utils/vm_core.py` 移植 `times.py` 的 **`open_slots` 100% 合法语法掩码** + **`decode()` 人类公式翻译器** |
| 3 | `model_core/engine.py` 无样本外切分，只留单条第一名公式 | **背题高分、实战亏钱**，且押宝单公式极易失效 | 强制**三段式切分（训练 / 验证 / 盲测）** + **Walk-Forward 滚动验证** + 验证集筛选 **Top 3~5 低相关互补专家团（Alpha Ensemble）** |
| 4 | `alphagpt.py` 的 `qk_norm` 建了未调用；`StableRankMonitor` 恒报 `0.00`；`head_critic` 闲置 | 神经网络里“装了开关没接电线” | 在 `platform/core_utils/neural_blocks.py` 补全真正调用 QK-Norm 的自定义 Attention 与真实 `q_proj/k_proj` 秩监控，各专线可自由选用 Looped 或标准轻量 Transformer |
| 5 | 强绑 PostgreSQL 且 `COPY` 遇重复主键整批静默丢弃 | 装库麻烦，且增量更新一旦有 1 天重叠整批新数据全丢 | 默认用**本地 Parquet 文件**按专线独立存放，增量同步按日期去重合并，零数据库运维成本（如需接入数据库也强制 `UPSERT`） |
| 6 | 实盘无模拟盘直接真钱下单；看板用 `highest_price` 算盈亏永远报喜 | 新手一跑就真金白银亏钱；大屏看不到真实浮亏 | `platform/` 内置**统一模拟盘多账户 + 统一手机推送 + 真实净值多专线看板**，默认绝不直连真钱 |

---

## 二、核心边界：标准契约 `TrackSignal` 把“量化效果”与“平台运维”彻底解耦

为什么每条专线**不需要**各自写 `daily_run.py`、模拟盘代码、推送代码或看板页面？
因为每条专线只需实现一个极简标准出口：`signal_generator.py` 返回一份统一格式的 **`TrackSignal`（标准信号指令对象）**：

```json
{
  "track_id": "etf_global_macro",
  "track_name": "方案1A · 全球大类核心ETF轮动",
  "signal_date": "2026-12-24",
  "execute_timing": "next_open",
  "market_rules": {
    "t_plus": 1,
    "lot_size": 100,
    "buy_fee_rate": 0.0003,
    "sell_fee_rate": 0.0003,
    "min_hold_days": 0
  },
  "target_weights": {
    "518880.SH": 0.50,
    "513100.SH": 0.50
  },
  "candidate_scores": [
    {"code": "518880.SH", "name": "黄金ETF", "score": 0.91, "risk_status": "PASS", "note": "趋势平稳"},
    {"code": "513100.SH", "name": "纳指ETF", "score": 0.84, "risk_status": "PASS", "note": "溢价1.2%合格"},
    {"code": "513500.SH", "name": "标普ETF", "score": 0.88, "risk_status": "BLOCKED", "note": "溢价4.8%超3%红线"}
  ],
  "ensemble_formulas": [
    "SUB(CS_RANK(TREND_SCORE_20), MUL(0.5, CS_RANK(VOL_20)))",
    "GATE(MA_DEV_60, CS_RANK(SHARPE_20), NEG(CS_RANK(DD_20)))"
  ],
  "summary_text": "今日建议持有黄金ETF(50%)与纳指ETF(50%)；标普ETF因溢价4.8%被风控拦截。"
}
```

有了这份 `TrackSignal` 契约后，整个系统瞬间变得无比清爽：

### 1. 上层 `tracks/<track_id>/` 只管把本赛道量化效果做到极致（仅 6 个核心文件）
每条专线完全独立，**允许各自使用不同的数据字段、因子、算子、Transformer 规模、回测考场、奖励函数和风控规则**：
* `config.yaml` — 本专线专属标的池、训练日期段、风控红线、模型超参、触发时间（供平台调度读取）
* `data_fetcher.py` — 本专线专属原始数据抓取与清洗（如 ETF 溢价率、黄金宏观跨时区对齐、转债强赎表、A股成分股掩码）
* `factors_ops.py` — 本专线专属因子池 + 专属算子表（如 ETF 重点用 `TREND_SCORE_20`/`CS_RANK`，黄金重点用美元/美债相关性）
* `backtest.py` — 本专线专属高仿真回测考场 + 专属奖励函数 + 四重傻瓜基线对比
* `train.py` — 本专线独立训练专属 Transformer 模型 + 在验证集筛选 **Top 3~5 低相关冠军专家团**
* `signal_generator.py` — 每日/每周加载本专线最新数据与专家团公式，跑完专属风控，**输出标准 `TrackSignal`**！

> **独立训练粒度原则（科学防过拟合）**：
> * 独一无二的宏观单品（如黄金 ETF、国债久期）→ **1 对 1 单独精训专属模型**；
> * 同质化的多标的赛道（如 1A 全球大类 ETF、1B A股行业 ETF、4B 可转债、3 A股成分股）→ **赛道内联合专训**（扩大有效样本并学会横向排序），但**不同赛道之间 100% 物理隔离、绝不混训！**

### 2. 下层 `platform/` 统一接管所有“调度、模拟盘、推送、显示、执行”
不管你以后开了 1 条专线还是 9 条专线，以下 6 个模块**只写一套、全部统一接口自动兼容**：

1. **`platform/core_utils/`（基础算法工具库）**：因果滚动算子、未来函数自动体检、通用 RPN 栈机 + `open_slots` 掩码 + `decode()`、修复版 Transformer/QKNorm/LoRD 积木、统一绩效评估指标（年化、夏普、索提诺、卡玛、最大回撤、换手率、IC）。
2. **`platform/registry.py` & `platform/scheduler.py`（统一专线注册与定时调度）**：自动扫描注册所有已启用的专线，按每条专线 `config.yaml` 里写明的交易日历与时间点（如 15:35 / 14:00 / 09:15 / 05:30）统一调起 `signal_generator.py`。
3. **`platform/paper_broker.py`（统一多账户模拟盘引擎）**：收到任意专线的 `TrackSignal` 后，自动读取并更新对应子账本 `outputs/paper_accounts/<track_id>.json`——按该信号附带的 `market_rules`（T+0/T+1、整手 100 股、费率、滑点、最短持有天数）完成虚拟撮合、记录每日真实净值与每笔成交明细。
4. **`platform/notifier.py`（统一手机消息推送网关）**：一套统一接口支持 **企业微信 / Server酱 / 飞书 / 钉钉 / 邮件**。把每条专线的 `TrackSignal` + 模拟盘调仓结果统一排版发送，支持单线即时推送或收盘多线汇总成一张日报！
5. **`platform/dashboard/app.py`（统一多专线可视化监控大屏）**：**全项目只有一个 Streamlit 网页大屏！** 左侧栏一键切换查看“多专线总览”或任意单条专线的：真实净值曲线（vs 基准）、实时浮盈浮亏（彻底修掉原版 `highest_price` Bug）、回撤水下图、当前持仓饼图、当日信号排行榜与风控拦截详情、专家团公式可读解释。
6. **`platform/live_brokers/`（统一可选实盘执行网关）**：未来若某条专线经过长期模拟盘验证决定全自动实盘，直接实现消费 `TrackSignal` 的网关（MiniQMT / PTrade / IBKR / Alpaca）并加装硬熔断红线，无需改动任何专线策略代码！

---

> **命名说明**：统一基座目录在工程中命名为 **`core_platform/`**（避开 Python 内置标准库 `platform` 防止导入冲突），数据源层位于 `core_platform/data_sources/`，支持 `tencent_em`、`akshare`、`baostock`、`csv`、`tushare`、`http_api` 与 `mcp`（外部理财 MCP 协议）无缝插拔。

## 三、`newAlphaGPT` 最终目录结构蓝图（已落地版）

```text
newAlphaGPT/
├── README.md                              # 总导航与全品类专线总表
├── docs\                                  # 全系列方案文档（00 ~ 06）
│
├── platform\                              # 【下层：统一通用平台基座（一套接口服务全部专线）】
│   ├── contracts.py                       #   核心契约定义：TrackSignal、MarketRules、Position 等数据类
│   ├── registry.py                        #   专线注册表（统一发现与调用各条 tracks）
│   ├── scheduler.py                       #   统一命令行 & 定时调度器（替代零散的 daily_run.py！）
│   ├── paper_broker.py                    #   统一模拟盘多账户引擎（每专线独立虚拟子账户）
│   ├── notifier.py                        #   统一消息推送中心（微信 / 飞书 / 钉钉 / 邮件）
│   ├── core_utils\                        #   零妥协基础算法工具箱
│   │   ├── causal.py                      #     严格因果滚动工具 + 未来函数自动探测工具
│   │   ├── vm_core.py                     #     通用 RPN StackVM + open_slots 掩码 + decode()
│   │   ├── neural_blocks.py               #     修复版 Transformer / 真实 QKNorm / LoRD 积木
│   │   └── metrics.py                     #     统一绩效评估（年化/夏普/索提诺/卡玛/回撤/IC）
│   ├── dashboard\                         #   统一多专线 Streamlit 监控大屏（单入口看全部专线！）
│   │   ├── app.py                         #     总览 + 下拉切换各专线详情
│   │   └── charts.py                      #     净值曲线、回撤图、持仓饼图、基线对比图
│   └── live_brokers\                      #   （阶段4可选）统一实盘网关：MiniQMT / PTrade / IBKR / Alpaca
│
├── tracks\                                # 【上层：彻底拆分的独立量化专线（一切以单线最佳效果为先）】
│   ├── etf_global_macro\                  # ⭐ 方案1A：全球大类核心 ETF 轮动（8~10只，首期先做！）
│   │   ├── config.yaml                    #     标的池、溢价红线、Top-K、缓冲带、模型超参、触发时间
│   │   ├── data_fetcher.py                #     后复权价 + 原始价 + IOPV 溢价率抓取
│   │   ├── factors_ops.py                 #     12 个大类 ETF 专属因子 + 含 CS_RANK 算子集
│   │   ├── backtest.py                    #     相对选强 + 绝对躲雨 + 排名缓冲 + 4重傻瓜基线对比
│   │   ├── train.py                       #     独立训练专属模型 + 验证集选 Top 3~5 低相关专家团
│   │   └── signal_generator.py            #     唯一对外出口：generate_signal() -> TrackSignal
│   │
│   ├── etf_sector_cn\                     # ⭐ 方案1B：A 股一级行业主题 ETF 轮动（12~16只，独立精训！）
│   ├── gold_macro\                        # 方案2：黄金 ETF 跨市场宏观 1对1 精训专线
│   ├── ashare_stocks\                     # 方案3：A 股成分股多因子选股专线
│   ├── bond_duration\                     # 方案4A：国债/债券 ETF 久期轮动专线
│   ├── cb_enhance\                        # 方案4B：可转债双低+正股动量+强赎排雷专线
│   ├── fund_dca\                          # 方案4C：场外公募基金智能定投增强专线
│   ├── us_hk_etf\                         # 方案5A：美股/港股直投专线
│   └── all_weather\                       # 方案5B：家庭全天候风险平价 + AI 围栏动态配置专线
│
├── tests\                                 # 统一自动化防坑测试（未来函数探测、语法掩码、撮合单测）
├── data_store\snapshots\<track_id>_v1\    # （运行时生成，git忽略）冻结的本地离线快照 Parquet + manifest.json
├── outputs\                               # （运行时生成，git忽略）
│   ├── runs\<timestamp_track_runid>\      #   6 件套可溯源档案袋（meta/audit/formulas/trade_ledger/nav/report.html）
│   ├── models\<track_id>\                 #   验收通过后封存的专家团公式 JSON 与模型权重
│   └── paper_accounts\<track_id>.json     #   统一模拟盘为各专线维护的独立虚拟账本
├── .env.example                           # 敏感密钥模板（Tushare Token / 推送 Webhook / 邮件密码）
└── pyproject.toml / requirements.txt
```

---

## 四、平台强制执行的“三大防骗子自检红线”

无论哪一条专线，上线模拟盘前都必须自动通过 `tests/` 里的三道安检：

1. **未来函数自动化探测测试（Look-Ahead Test）**：拿前 500 天算第 500 天因子值，再往后拼接 300 天随机极端行情重算第 500 天因子值，**前后误差必须 `< 1e-6`**，有任何波动立刻报错拒测！
2. **扣费前后对照红线**：所有回测报告强制同时输出扣费前与扣除真实费用/滑点后的收益曲线，专杀频繁瞎折腾的“券商打工公式”。
3. **五重傻瓜基线强制照妖镜**：每条专线必须在盲测集里与对应的“小学生手工基线”（如沪深300、等权持有、纳指+黄金躺平、简单均线、纯手工动量）画在同一张图上，**打不赢傻瓜基线绝不上线！**

---

## 五、离线固化快照与“6 件套可溯源档案袋”规范（先离线验货，再切线上）

为了保证研究过程 **100% 可复现、可逐笔核对，且未来切到线上每日追加时零偏差（无 Train-Serving Skew）**，平台强制执行两套工程规范：

### 1. 离线固化快照（守住离线与线上 100% 同口径的 3 条铁律）
* **同源同代码开关**：每条专线的 `data_fetcher.py` 只有一套解析代码，通过参数切换两种模式：
  * `mode="snapshot_freeze"`：一次性连网拉取全量历史数据（或导入手工 CSV），写入 `data_store/snapshots/<track_id>_v1/`，并自动生成 **`manifest.json`**（记录每只标的起止日期、行数、来源和 **SHA256 哈希指纹**）。之后训练/验证/盲测强制开启 **`offline_only=True`**，彻底断网可复现！
  * `mode="online_append"`：等离线验货彻底满意后，才开启每日收盘后向同一个快照末尾追加最新 1 行数据。
* **强制存“原始不复权价 (`raw`) + 后复权价 (`hfq`)”双价**：绝不用前复权拼接增量（前复权遇到分红会篡改过去 10 年历史价导致假跳空）；**后复权价历史永不改变**，新一天顺着往后追加严丝合缝。同时一并冻结风控必需字段（如跨境 ETF 历史每日单位净值 NAV 用于还原历史折溢价率）。
* **上线前 30 天重叠比对校验**：首次从离线切线上时，自动用线上接口现拉最近 30 天数据与本地快照重叠段比对，**价格/成交额误差 > 0.01% 直接报错拦截**。

### 2. 每次离线训练自动生成“6 件套可溯源实验档案袋” (`outputs/runs/<run_id>/`)
| 文件名 | 里面装什么（大白话用途） |
| :--- | :--- |
| `run_meta.json` | 实验身份证：快照 SHA256 指纹、随机种子 `seed`、训练/验证/盲测起止日期与全部超参（随时 100% 复现） |
| `audit_checks.json` | 自动化安检单：未来函数探测通过状态、扣费前后对比、单标的霸榜占比检测结果 |
| `ensemble_formulas.json` | 专家团配方书：Top 3~5 条互补公式的人类可读表达式、大白话解释及三段独立成绩 |
| **`trade_ledger.csv`** | **逐笔交易流水账（Excel 直接打开）**：每一笔买卖的信号日期、排名得分、次日真实开盘成交价、股数、手续费与盈亏——可随便挑一天翻炒股软件 K 线核对真假！ |
| `daily_nav.csv` | 每日真实净值账本：每日持仓明细、现金、总净值、当日盈亏与实时回撤 |
| **`report.html`** | **离线交互式可视化体检报告**：双击浏览器直接看三段净值曲线 vs 傻瓜基线、回撤图、分年度收益柱状图，效果满不满意一眼拍板！ |

---

## 六、数据来源分级方案（从零成本免费源到进阶源）

| 优先级 | 数据源 | 费用与门槛 | 能拿到方案 1A 所需的哪些数据？ | 适用阶段与注意事项 |
| :---: | :--- | :--- | :--- | :--- |
| **1（主推）** | **`AkShare`**（东方财富 / 天天基金 / 新浪公开接口） | **完全免费、免注册**（`pip install akshare`） | ① ETF 日线原始价 & 后复权价（`fund_etf_hist_em`）<br>② ETF 每日历史单位净值 NAV 用于还原折溢价率（`fund_open_fund_info_em` / `fund_etf_fund_info_em`）<br>③ 中国历年股市交易日历（`tool_trade_date_hist_sina`） | **首期离线快照首选！** 抓取时加 1~2 秒限速防反爬，10 只 ETF 约 30 秒一次性拉完冻结到本地即可 |
| **2（免费备胎）** | **`BaoStock`** + 新浪 ETF 接口（`fund_etf_hist_sina`） | **完全免费** | 场内 ETF / A 股基础日线行情 | 当东财接口偶发限流或波动时的自动降级备胎（统一换算到相同字段和单位） |
| **3（进阶稳定）** | **`Tushare Pro`** | 注册按积分付费（约 200~500 元/年） | 极稳定的 ETF、全 A 股历史成分股、涨跌停价、每日估值、可转债全字段 | 方案 1A **暂不需要花钱买**；未来做方案 3（A 股 300~500 只个股）或方案 4B（可转债）时再按需启用 |
| **4（零联网兜底）** | **本地手工 CSV 导入** | 免费（自己导出） | 通达信 / 同花顺 / 东方财富客户端导出的标准 CSV 行情表 | 内置 `import_csv` 工具，完全断网环境也能直接导入生成标准快照 |
