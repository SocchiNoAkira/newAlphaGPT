# 00 · 核心架构与平台基座规范（`core_platform/` 实现参考）

> 本文档准确记录 **`v0.2.4`** 版本下 `core_platform/` 通用基座的真实模块结构、跨层数据契约、防作弊校验、Colab CUDA GPU 唯一训练链路以及日常运维引擎的实现细节。

---

## 一、修复原版 `AlphaGPT` 的 6 大核心缺陷

| # | 原版 `AlphaGPT` 缺陷 | 后果 | `newAlphaGPT` 落地根治位置 |
| :---: | :--- | :--- | :--- |
| 1 | 全局统计归一化与 `torch.roll` 首尾回绕 | 偷看未来分布（隐蔽未来函数） | `core_platform/core_utils/causal.py`：严格因果滚动窗口、`ts_delay`/`ts_delta` 头部安全填充、以及 `assert_no_lookahead()` 自动篡改未来探测单测 |
| 2 | 无语法掩码且只存整数 Token 列表 | 浪费算力在非法表达式上，人看不懂 | `core_platform/core_utils/vm_core.py`：`open_slots` **100% 合法语法掩码** + `<EOS>` 可变长短公式（2~7 步）+ DAG 子表达式缓存 + `decode_rpn()` + `explain_formula_cn()` |
| 3 | 无样本外切分，押宝单条冠军公式 | 过拟合严重，实盘易突然失效 | `core_platform/core_utils/validation.py` + `v2_engine.py`：净化扩展窗口年度 Walk-Forward + 嵌套留一折 OOF + 低相关专家团 + 部署门控 |
| 4 | `qk_norm` 建而未用、`StableRankMonitor` 恒为 0 | 注意力层与监控失真 | `core_platform/core_utils/neural_blocks.py`：真正生效的 QK-Norm Attention、LoRD 低秩正则、真实 `q_proj/k_proj` 稳定秩监控 + 多策略融合 `BatchedAlphaGPTGenerator` |
| 5 | 强绑 PostgreSQL，`COPY` 重键整批静默丢失 | 环境重且增量同步易丢数据 | `core_platform/data_sources/snapshot_manager.py`：本地按专线 Parquet 持久化 + SHA-256 校验 + 30 天在线重叠去重核验 |
| 6 | 无模拟盘直接实盘，看板用 `highest_price` 假报喜 | 易真金白银亏损且看不到真实浮亏 | `core_platform/paper_broker.py` + `notifier.py` + `dashboard/app.py`：真实市价估值多账户模拟盘、FIFO 批次锁定期、统一中文日报与零基础友好大屏 |

---

## 二、标准跨层契约（`core_platform/contracts.py`）

上层 9 条 `tracks/<track_id>/` 与下层 `core_platform/` 仅通过以下数据类通信，做到量化策略与运维工具彻底解耦：

- **`MarketRules`**：`t_plus`、`lot_size`、`buy_fee_rate`、`sell_fee_rate`、`slippage_rate`、`min_hold_days`、`min_commission`、`allow_short`、`limit_pct`、`buy_fee_by_code`、`sell_fee_by_code`（支持场外基金逐只区分 A/C 类费率）。
- **`CandidateScore`**：`code`、`name`、`category`、`score`、`rank`、`raw_close`（未复权真实成交价）、`premium_rate`（QDII 溢价率）、`risk_status`（`PASS` / `BLOCKED` / `UNTRADABLE`）、`note`。
- **`TrackSignal`**：专线唯一出口契约，含 `track_id`、`track_name`、`signal_date`、`execute_timing`、`market_rules`、`target_weights`、`candidate_scores`、`ensemble_formulas`、`ensemble_explanations`、`summary_text`、`regime_status`、`snapshot_id`、`snapshot_sha256`、`generated_at`、`metadata`（含 `deployment_status`、`currency`、`dca_plan`、`risk_parity_weights`、`channel_comparison` 等）。
- **`PaperPosition` / `PaperTrade` / `PaperAccountState`**：记录 `lots` FIFO 买入批次（精准执行 `T+1` 与 `min_hold_days`）、`pending_signal`（支持两阶段 `T 收盘挂单 → T+1 开盘成交`）、真实浮盈亏、累计手续费与最大回撤。
- **`BacktestMetrics`**：统一绩效对象（总收益、年化收益、年化波动、夏普、索提诺、最大回撤、卡尔玛、日胜率、年化换手、单品最高占比、成交笔数、分年收益）。

---

## 三、`core_platform/` 全模块职责速查

| 模块路径 | 核心职责与关键实现 |
| :--- | :--- |
| `paths.py` | 统一基于项目根目录解析绝对路径（`DATA_STORE_DIR`、`SNAPSHOTS_DIR`、`TRACKS_DIR`、`OUTPUTS_DIR`、`RUNS_DIR`、`MODELS_DIR`、`SIGNALS_DIR`、`PAPER_ACCOUNTS_DIR`、`NOTIFICATIONS_DIR`、`COLAB_OUT_DIR`、`USER_HOLDINGS_DIR`），从任意 CWD 调用均可运行 |
| `registry.py` | 自动发现 `tracks/*/config.yaml`；提供统一排序键 `track_sort_key()`，保证 CLI、日报、大屏全部严格按 **`1A → 1B → 2 → 3 → 4A → 4B → 4C → 5A → 5B`** 排列 |
| `data_sources/` | 可插拔注册表（`base.py`），内置：`tencent_em_source.py`（免费主力：腾讯前/后/不复权 + 天天基金净值 + 新浪交叉核验）、`akshare_source.py`、`baostock_source.py`、`yahoo_source.py`（美股/宏观）、`csv_source.py`、`tushare_source.py`、`http_api_source.py`、`mcp_source.py`（支持 Windows stdio 握手接入外部理财 MCP） |
| `data_sources/snapshot_manager.py` | SHA-256 完整性校验离线快照；在线增量模式自动做 30 天重叠核验与分红再锚定，防静默篡改或假数据 |
| `core_utils/causal.py` | 严格因果算子库（`ts_mean`/`ts_std`/`ts_delay`/`ts_delta`/`ts_rank`/`ts_decay_linear`/`rolling_slope_r2`/`rolling_drawdown`/`rolling_downside_vol`/`rolling_zscore`/`rolling_mad_norm`/`cs_rank`/`cs_zscore`）+ `assert_no_lookahead()` 未来篡改检测器 |
| `core_utils/vm_core.py` | `FormulaVocab` / `OperatorSpec` + `RPNStackVM`（`open_slots` 语法掩码、`<EOS>` 早停、DAG 缓存、`execute_batch()` GPU 批量张量执行）+ `decode_rpn()` + `explain_formula_cn()` |
| `core_utils/neural_blocks.py` | QK-Norm Transformer + LoRD 正则 + 真实秩监控 + `BatchedAlphaGPTGenerator`（单卡多策略融合生成） |
| `core_utils/v2_engine.py` | V2 核心引擎：净化扩展窗口年度调度（`build_expanding_oos_schedule`）、`ContestantBModel` / `ContestantB1DModel`（Ridge + 3-bag CUDA 浅层 GBDT，纯 JSON 序列化）、7+2 条赛道经典先验（选手 C）、超额 IR 与熊市存活感知且带单选手封顶的轻量级数学裁判（`compute_referee_weights`） |
| `core_utils/validation.py` | 净化 Walk-Forward 切折、嵌套留一折 OOF（`evaluate_nested_a_oof`）、零偏置排名平均（`rank_average_scores`）、低相关多元专家团筛选（`select_diverse_ensemble`）、部署门控（`evaluate_deployment_gate`：严格只看 `≤2023` 验证期） |
| `core_utils/metrics.py` | 统一回测指标计算与向量化年度评分 |
| `trainer_base.py` | Colab CUDA GPU 强制守卫（`require_cuda_device()`）、GPU 运行画像（`get_gpu_runtime_profile()` 自动按显存/内存决定并行专线数与 bf16）、`train_rl_population_gpu()`、`save_track_bundle()` |
| `cli.py` | 统一命令行入口：`list-tracks`、`freeze-data`、`train`（`_cuda_device_arg` 拒绝非 CUDA 参数；`TRACK_COST_ORDER` 重任务优先并行编排 + `--gpu-monitor` 10s 监控）、`run-daily`（默认 `--offline`，支持 `--online` 与 `--push`）、`dashboard`、`pack-colab`、`pack-results`、`import-colab` |
| `colab_sync.py` | 轻量代码+快照打包（跳过 `__pycache__`/`.git`）与带 zip-slip 边界防护的结果包导入，支持导入后自动刷新本地信号与日报 |
| `paper_broker.py` | 多账户模拟盘引擎：单调日期防回放、拦截 `BLOCKED`/`UNTRADABLE` 买入、FIFO 批次锁定期、最低佣金（如 `¥5`）、逐只费率（A/C 类）、两阶段挂单成交 |
| `scheduler.py` | 每日调度器：严格遵循 `winning_freq`、`winning_min_hold_days`、`rebal_needed` 与 `drift_threshold`（默认 `±5%`）缓冲带；无调仓日仅按真实价估值 |
| `beginner_advisor.py` | 面向普通投资者的产品化引擎：`get_track_compliance_alerts()`、`simulate_real_capital_plan()`、`evaluate_drawdown_circuit_breaker()`、`build_adaptive_portfolio()`（动态多专线综合推荐）、`load_user_holdings()`/`save_user_holdings()`、`evaluate_holdings_action_plan()`（真实持仓体检）；保留 `build_starter_portfolios()` 兼容既有接口 |
| `glossary.py` | 内置 **26 条**大白话金融与量化名词词典（分类检索 + 关键词模糊搜索 + 生活比喻 + 实操提醒） |
| `notifier.py` | 可插拔推送网关（企业微信 / Server酱 / 飞书 / 钉钉 / SMTP 邮件 + 始终可用的本地归档 `LocalArchiveNotifier`），`format_daily_brief()` 顶部输出自适应综合推荐与熔断巡检，下文严格按 `1A → 5B` 排列 |
| `report_builder.py` | 100% 离线、零外部 CDN 的内联 SVG 交互式 HTML 回测报告生成器 |
| `dashboard/app.py` | Streamlit 监控大屏：3 个 `@st.cache_data(ttl=60)` 缓存加载器、自动换行 HTML 表格（`render_clean_table`）、自适应首页、9 线体检总览、单线 7 页签详情、持仓体检面板与侧栏全局词典弹窗 |
| `live_brokers/base.py` | 阶段 4 预留实盘网关抽象基类与安全锁存根（`MiniQMTStubBroker`） |

---

## 四、Colab CUDA GPU 唯一训练流水线

```text
  本地电脑 (Windows)                             Google Colab (NVIDIA L4 / A100)
  ───────────────────                            ────────────────────────────────
  1. freeze-data --all                           3. 解压 bundle，校验 CUDA 环境
     (SHA-256 离线快照)                           4. cli train --all --seeds 5
  2. cli pack-colab                                 --device cuda --parallel-tracks 0
     -> newAlphaGPT_colab_bundle.zip                --gpu-monitor (自动 9/9 线并行)
                                                 5. cli pack-results
  6. cli import-colab results.zip  <──────────      -> outputs_colab_results_v024.zip
     (zip-slip 防护 + 自动刷新本地日报)              (校验 zip 完整并落盘后再断开 GPU)
```

- **实测基准（`v0.2.4`）**：Colab Pro **NVIDIA L4**（`22.0 GB` 显存，`9/9` 并行 × 5 种子，含第二阶段防泄漏新鲜重训）单线最长耗时 **`9.94 分钟`（`596.6s`）**，未来函数探测 **`9/9` 通过**，9 线平均盲测夏普 **`1.0669`**。

---

## 五、项目目录结构与可溯源 6 件套档案袋

```text
newAlphaGPT/
├── README.md
├── pyproject.toml              # version = "0.2.4"
├── requirements.txt
├── .env.example                # 外部推送与可选数据源密钥模板（绝不提交 .env）
├── .gitignore                  # 忽略 data_store/、outputs/、.env、*.zip 等
├── run_dashboard.sh            # macOS / Linux 一键启动监控大屏
├── run_dashboard.bat           # Windows 一键启动监控大屏
├── colab/
│   └── train_on_colab_gpu.ipynb
├── core_platform/              # 统一平台基座（见第三节）
├── tracks/                     # 9 条独立量化专线（每条含 7 个文件）
│   ├── etf_global_macro/       # 1A
│   ├── etf_sector_cn/          # 1B
│   ├── gold_macro/             # 2
│   ├── ashare_stocks/          # 3
│   ├── bond_duration/          # 4A
│   ├── cb_enhance/             # 4B
│   ├── fund_dca/               # 4C
│   ├── us_hk_etf/              # 5A
│   └── all_weather/            # 5B
├── tests/                      # 15 个测试文件（90 passed, 1 skipped）
├── docs/                       # 00 ~ 07 完整设计与使用文档
├── data_store/snapshots/       # [gitignored] 9 份 SHA-256 离线行情快照
└── outputs/                    # [gitignored] 本地运行产物
    ├── models/<track_id>/deployed_ensemble.json   # 当前生效模型与 run_id 指针
    ├── runs/<run_id>/                             # 仅保留 9 个生效档案袋
    │   ├── run_meta.json
    │   ├── metrics_summary.json
    │   ├── audit_checks.json                      # 含 lookahead/WF/门控/V2裁判权重
    │   ├── ensemble_formulas.json
    │   ├── daily_nav.csv
    │   ├── trade_ledger.csv
    │   └── report.html                            # 离线零 CDN 可视化报告
    ├── signals/<track_id>_latest.json
    ├── paper_accounts/<track_id>{.json,_nav.csv,_trades.csv}
    ├── notifications/latest_brief.md
    ├── user_holdings/<scope_key>.json             # 本地持仓体检私密存档
    └── colab/outputs_colab_results_v024.zip       # 当前 v0.2.4 本地备份
```
