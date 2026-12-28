"""Beginner-friendly plain-Chinese financial & quantitative glossary dictionary.

Designed for zero-experience individual investors: every term includes a one-line
plain summary, an everyday real-life analogy, and a concrete action tip.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GlossaryTerm:
    key: str
    term: str
    category: str
    short: str
    analogy: str
    action_tip: str
    aliases: tuple[str, ...] = ()


GLOSSARY_CATEGORIES: tuple[str, ...] = (
    "💰 交易与手续费",
    "📊 收益与体检指标",
    "🛡️ 风控与保命红线",
    "🧭 理财策略与配置",
)


GLOSSARY_TERMS: tuple[GlossaryTerm, ...] = (
    # ===== 💰 交易与手续费 =====
    GlossaryTerm(
        key="m5",
        term="免五（免除最低 5 元佣金）",
        category="💰 交易与手续费",
        short="取消券商「不管买多少钱，单笔最低收 5 元手续费」的起步价规定。",
        analogy="就像打出租车有起步价：平时券商 ETF 佣金大约是万分之二（买 1 万元只收 2 元），但**不免五**的普通账户只要下单，哪怕你只买 1000 块钱（按比例本来只收 2 毛钱），券商也硬收你 5 块钱——手续费直接贵了 25 倍！",
        action_tip="如果你有股票账户，先问你的券商客户经理能不能把 ETF 调成「免五」；如果不免五，单笔买入尽量凑满 1 万元以上，或者小资金直接用支付宝 C 类基金（没有 5 元起步价）。",
        aliases=("免5", "最低5元", "起步价", "佣金", "万二"),
    ),
    GlossaryTerm(
        key="lot_size",
        term="整手（1 手 = 100 股 / 100 份）",
        category="💰 交易与手续费",
        short="国内股票账户买股票或场内 ETF 不能买 1 股，必须按 100 份的整数倍买。",
        analogy="就像去批发市场买鸡蛋，老板规定最少按「一筐 100 个」整筐拿，不能散买 15 个。比如某只 ETF 单价 4 元，买 1 手就是 400 元；但如果像「十年国债 ETF」单价 135 元，买 1 手一口气就要 13,500 元！",
        action_tip="小资金最怕遇到“1 手就要上万元”的高价品种（如茅台 1 手 15 万、十年国债 ETF 1 手 1.35 万）。打开本系统的「低单价替代」开关，就能自动换成 1 元起购的等价基金。",
        aliases=("1手", "100股", "100份", "一手", "整手买入"),
    ),
    GlossaryTerm(
        key="leftover_cash",
        term="碎股余钱与资金利用率",
        category="💰 交易与手续费",
        short="因为必须按「整手」买，凑不够下一手而剩下没买进去的零头现金。",
        analogy="比如你打算拿 20,000 元买单手 13,500 元的国债 ETF，最多只能买 1 手（花 13,500 元），剩下 6,500 元买不了第 2 手只能闲着，资金利用率就只有 67.5%。",
        action_tip="资金利用率低于 80% 说明太多钱在睡大觉。勾上「高价债/货基 ETF 用低单价替代」，碎钱能直接压到 1% 以内。",
        aliases=("余钱", "资金利用率", "碎钱", "凑不够一手"),
    ),
    GlossaryTerm(
        key="low_price_sub",
        term="低单价等价替代",
        category="💰 交易与手续费",
        short="把每手要 1 万多元的高价场内债基/货基 ETF，换成 1 元就能买、走势几乎一样的场外 C 类基金或现金宝。",
        analogy="好比同一款矿泉水，批发店一箱卖 13,500 元（买不起第二箱），便利店一瓶卖 1 块钱、想买多少买多少，喝进肚子里是同一种水。",
        action_tip="本金在 5–20 万元的股票账户强烈建议打开此开关：股票/黄金 ETF 继续在场内买（一手只要几百元），十年国债/银华日利换成场外 7-10 年国开债 C 和券商现金宝。",
        aliases=("替代", "场外替代", "511260", "511880"),
    ),
    GlossaryTerm(
        key="fund_c_vs_a",
        term="场外基金 C 类 vs A 类",
        category="💰 交易与手续费",
        short="同一只基金的两种收费方式：C 类买的时候不收申购费，A 类买的时候收一次申购费。",
        analogy="C 类像「按天付租金的共享单车」（骑走 0 元、通常拿满 30 天还车也 0 元，只按天扣极少一点服务费）；A 类像「先交一笔进门费再骑」（适合打算死拿 1~2 年以上不动的人）。",
        action_tip="小白用支付宝做轮动或试水，一律优先选 **C 类**（买 0 元、满 30 天卖 0 元）；但切记**持有不足 7 天就卖出**，不管是 A 还是 C 都会被扣 1.5% 惩罚费！",
        aliases=("C类", "A类", "申购费", "赎回费", "惩罚费", "7天"),
    ),
    GlossaryTerm(
        key="fee_slippage",
        term="佣金、印花税与滑点",
        category="💰 交易与手续费",
        short="每次买进卖出不可避免的真实摩擦成本，系统全部提前帮你扣干净了。",
        analogy="就像卖二手房要交中介费（佣金）、税费（A 股卖股票要交 0.05% 印花税，ETF 免印花税），以及你挂 10 块买但实际成交在 10.01 块的一点点差价（滑点）。",
        action_tip="ETF 没有印花税，成本比买个股低得多；本系统所有回测收益都是**扣完真实手续费和滑点**后的净利润，绝不拿“零成本”画大饼。",
        aliases=("手续费", "滑点", "印花税", "摩擦成本", "费率"),
    ),
    GlossaryTerm(
        key="t_plus",
        term="T+0 / T+1 / T+2 交易制度",
        category="💰 交易与手续费",
        short="今天买的东西，最快什么时候能卖出去或确认份额。",
        analogy="**T+0**（如黄金 ETF、跨境美股/港股 ETF、国债 ETF、可转债）：今天上午买、下午就能卖；**T+1**（如 A 股股票、沪深300 ETF）：今天买、最早明天才能卖；**T+2**（场外支付宝基金）：今天 15:00 前下单，通常后天才能在账上看到份额和盈亏。",
        action_tip="咱们的理财方案都是每周或每月才动一次，属于慢节奏策略，按系统提示的「14:30 前（支付宝）」或「次日开盘（场内）」操作就行。",
        aliases=("T+0", "T+1", "T+2", "15:00", "截单"),
    ),
    GlossaryTerm(
        key="turnover",
        term="年化换手率",
        category="💰 交易与手续费",
        short="一年下来你的整套资金大约被“倒腾买卖”了几遍。",
        analogy="换手率 1 倍 = 一年大概把全部仓位换了一遍（很省心）；换手率 20 倍 = 一年把全部钱来回折腾 20 遍（不仅累，而且大半利润都被手续费吃掉了）。",
        action_tip="上班族和新手优先挑换手率低（1x~6x）的专线，比如全天候和场外基金；换手率高时，有没有「免五」会直接决定赚还是亏。",
        aliases=("换手", "调仓频率", "倒腾"),
    ),

    # ===== 📊 收益与体检指标 =====
    GlossaryTerm(
        key="ann_return",
        term="年化收益率",
        category="📊 收益与体检指标",
        short="把一段时间的总盈亏折算成「平均每年大概赚百分之多少」，方便和银行存款对比。",
        analogy="比如你投了 2 年一共赚了 21%，折算下来大概就是每年复利赚 10%（年化 +10%）。注意：它只是历史平均，不代表未来每年固定稳赚这么多。",
        action_tip="千万别只盯着年化高的策略看！一定要同时看旁边的「最大回撤」——年化 15% 但中途腰斩的策略，普通人根本拿不住。",
        aliases=("年化", "总收益", "收益率"),
    ),
    GlossaryTerm(
        key="sharpe",
        term="夏普比率（性价比得分）",
        category="📊 收益与体检指标",
        short="衡量「每承受 1 份提心吊胆的波动，能换回多少超额收益」——越高越稳、性价比越高。",
        analogy="两位司机都能带你 1 小时到终点：A 司机全程稳如高铁（夏普 1.5），B 司机一路急刹漂移吓掉半条命（夏普 0.4）。**普通理财看夏普 > 1.0 就算非常优秀，> 1.3 属于神仙级平稳。**",
        action_tip="挑策略时，把「夏普比率」当成第一把尺子：比如全天候夏普 1.57，虽然收益没黄金那么炸裂，但拿在手里睡觉最安稳。",
        aliases=("夏普", "Sharpe", "性价比", "风险收益比"),
    ),
    GlossaryTerm(
        key="max_dd",
        term="最大回撤（最惨时跌掉多少）",
        category="📊 收益与体检指标",
        short="从历史最高点一路跌到最低谷，账面最多曾缩水百分之多少（考验心理底线）。",
        analogy="你投入 10 万，涨到 12 万时开心坏了，结果遇到大跌跌回 10.8 万——从最高点 12 万算起跌了 10%，这就是 10% 的回撤。**回撤 5% 像感冒，回撤 15% 会睡不着，回撤 45% 基本让人想销户。**",
        action_tip="先问自己最多能接受亏多少：只接受亏 5%~8% 就老实选「全天候 / 国债」；千万别被高收益吸引去买最大回撤 40%+ 的个股策略。",
        aliases=("回撤", "最大亏损", "缩水", "水下回撤"),
    ),
    GlossaryTerm(
        key="blind_test",
        term="盲测 / 样本外（2024–至今）",
        category="📊 收益与体检指标",
        short="用 AI 在训练时「完全没偷看过」的未来真实行情做期末考试，检验是不是真本事。",
        analogy="平时给学生刷 2016–2023 年的题库（训练集），如果拿原题再考一次肯定人人 100 分（那叫作弊/过拟合）；只有拿一套全新的 2024–2026 真题闭卷考（盲测），考出来的分数才算真水平。",
        action_tip="看任何量化策略，只看「盲测 / 样本外」成绩，直接忽略训练集里吹上天的数字！",
        aliases=("样本外", "闭卷考", "过拟合", "未来函数"),
    ),
    GlossaryTerm(
        key="baseline",
        term="傻瓜基线（对照标杆）",
        category="📊 收益与体检指标",
        short="完全不用 AI、闭着眼就能做的最简单买法（比如一直拿着沪深300或风险平价躺平）。",
        analogy="请了个高薪大厨（AI），如果他做出来的菜还不如你自己煮的泡面（傻瓜基线）好吃，那何必费劲请大厨？",
        action_tip="每一条专线我们都强制和「最强的傻瓜基线」同场 PK。打不赢傻瓜基线的（如 A 股个股、美股直投），系统会直接坦白告诉你别硬用 AI。",
        aliases=("基线", "基准", "躺平", "最强基线"),
    ),
    GlossaryTerm(
        key="seed_stability",
        term="3 种子稳健性（均值 ± 波动）",
        category="📊 收益与体检指标",
        short="换 3 副完全不同的随机起手牌重训 3 遍，看成绩是每次都稳，还是全靠瞎猫碰死耗子。",
        analogy="一个射手打 3 枪分别是 9.5 环、9.3 环、9.6 环（`±0.1`），说明真准；如果 3 枪是 10 环、2 环、脱靶（`±25%`），那那次 10 环纯粹是蒙的！",
        action_tip="重点看 `±` 后面的数字越小越好：全天候是 `+29.1% ± 1.1%`（稳如泰山），而 A 股个股波动极大，说明规律不稳定。",
        aliases=("多种子", "种子", "Seed", "稳健性"),
    ),
    GlossaryTerm(
        key="walk_forward",
        term="三折滚动验证（Walk-Forward）",
        category="📊 收益与体检指标",
        short="在 2023 年底之前把历史切成 3 段不同牛熊年份轮流模拟考，防止只适应某一种行情。",
        analogy="不能只在顺风晴天练车就拿驾照，必须把晴天、雨天、山路 3 种路况全都考一遍都及格，才允许上路。",
        action_tip="全部选模与调参都在 2023 年底之前完成，2024–2026 盲测期从头到尾锁死不偷看，保证成绩真实。",
        aliases=("滚动验证", "WF", "Walk-Forward"),
    ),

    # ===== 🛡️ 风控与保命红线 =====
    GlossaryTerm(
        key="qdii_premium",
        term="QDII 溢价红线（> +3% 禁止追高）",
        category="🛡️ 风控与保命红线",
        short="国内买美股/港股 ETF 时，如果二级市场炒得比基金真实净值贵了超过 3%，系统一票否决不买。",
        analogy="一瓶实际值 100 元的进口红酒，因为大家疯抢炒到了 120 元（溢价 +20%）。等你花 120 块接盘，第二天热度一退跌回 100 元，就算美国股市没跌，你也凭空先亏掉 17%！",
        action_tip="只要看到本系统标红提示「QDII 溢价超红线」，哪怕朋友圈都在吹纳指暴涨，也**绝对不要手痒追高买入**。",
        aliases=("QDII", "溢价", "溢价率", "纳指溢价", "标普溢价"),
    ),
    GlossaryTerm(
        key="circuit_breaker",
        term="组合回撤熔断（绿灯 / 黄灯 / 红灯）",
        category="🛡️ 风控与保命红线",
        short="当策略从近期高点跌超预警线（黄灯）或止损线（红灯）时，强制亮灯刹车，防止越补越亏。",
        analogy="就像家里电路的空气开关：电流正常亮**绿灯**；略微过载亮**黄灯**（别再插新电器 = 停止加仓）；严重短路亮**红灯直接跳闸**（立刻减仓避险 + 冷静复盘）。",
        action_tip="左侧滑块可以按你自己的心理承受力调整黄灯/红灯线（默认防守型专线 -4%/-8%，进攻型 -8%/-15%）。红灯专线坚决不追加真钱！",
        aliases=("熔断", "黄灯", "红灯", "绿灯", "止损"),
    ),
    GlossaryTerm(
        key="ma60_shield",
        term="60 日均线避险开关（趋势护栏）",
        category="🛡️ 风控与保命红线",
        short="看资产现价是不是跌破了过去 3 个月（约 60 个交易日）的平均价，跌破说明走熊，自动切到国债或现金躲避。",
        analogy="就像出门看天气预报：天晴（站上 60 日均线）才出门逛街赚钱；刮台风下暴雨（跌破 60 日均线）就乖乖待在避风港（国债/货币基金）躲雨，等雨停再出去。",
        action_tip="很多专线能把回撤压得很低，靠的就是这条朴素的均线护栏，而不是复杂的预测。",
        aliases=("均线", "MA60", "避险", "大盘开关", "避风港"),
    ),
    GlossaryTerm(
        key="deploy_gate",
        term="部署门控评级",
        category="🛡️ 风控与保命红线",
        short="系统在闭卷考之前就给每条专线发的“准考证”：推荐运行 AI / 研究实验 / 建议改用傻瓜基线。",
        analogy="好比医院体检报告的总评：绿标「健康推荐」才能放心用；黄标「研究观察」只能看看别重仓；红标「不建议用」就直接绕开。",
        action_tip="新手实盘只考虑绿标「✅ 推荐运行 AI」且没有亮红灯熔断的主力专线（全天候、全球大类、场外基金）。",
        aliases=("门控", "评级", "准入", "研究实验"),
    ),
    GlossaryTerm(
        key="cb_rules",
        term="可转债门槛、双低与强赎",
        category="🛡️ 风控与保命红线",
        short="开通可转债必须满足「2 年交易经验 + 10 万资产」；“强赎”是上市公司强制按低价收走转债的大坑。",
        analogy="可转债原本是“下有保底、上不封顶”的债券，但一旦触发**强赎**且你忘了卖出或转股，上市公司会只按 100 块出头强行收走你 150 块买的债，一天就能亏掉 30%+！**双低**则是专挑「价格低 + 溢价低」的稳健转债。",
        action_tip="本系统的可转债专线已内置强赎一票否决，但因为公开历史数据受限仅标为「研究实验」，**新手请先当学习案例，不要直接买**。",
        aliases=("可转债", "强赎", "双低", "10万", "2年"),
    ),

    # ===== 🧭 理财策略与配置 =====
    GlossaryTerm(
        key="all_weather",
        term="全天候与风险平价（Risk Parity）",
        category="🧭 理财策略与配置",
        short="同时持有股票、长期国债、黄金和现金，按“谁波动小就多配、谁波动大就少配”自动平衡风险。",
        analogy="好比踢足球不能 11 个人全当前锋：经济好时股票涨，经济差时国债涨，通胀打仗时黄金涨，无论刮什么风总有一两样在赚钱，所以整体账户像坐游轮一样平稳。",
        action_tip="这是咱们整套系统里**最适合普通人打底仓**的策略（盲测夏普 1.57、最大回撤仅 4.91%），即使完全不用 AI，纯风险平价基线也很优秀。",
        aliases=("全天候", "风险平价", "五虎将", "股债平衡"),
    ),
    GlossaryTerm(
        key="etf_rotation",
        term="ETF 轮动策略",
        category="🧭 理财策略与配置",
        short="每隔一两周给池子里的核心 ETF 打分排名，只买排名前 2 的强势品种，弱的换掉。",
        analogy="就像种地轮作：哪个季节什么庄稼长得最旺就种什么；如果所有地都在闹旱灾（全跌破均线），干脆全换成国债或现金休息。",
        action_tip="轮动策略必须配合「低频调仓（双周/周频）+ 缓冲区排名」来防止频繁买卖交冤枉手续费。",
        aliases=("轮动", "全球大类", "行业轮动", "Top2"),
    ),
    GlossaryTerm(
        key="dca_multiplier",
        term="智能定投倍数与估值分位",
        category="🧭 理财策略与配置",
        short="看基金当前价格在过去 1 年里算便宜还是贵：便宜时多买点（如 1.8x），贵时少买点（如 0.6x）。",
        analogy="就像去超市买你常喝的牛奶：平时一箱 50 元买 1 箱（1.0x），打折卖 38 元（估值分位 5%，很便宜）就多囤快 2 箱（1.8x），涨价到 65 元（分位 95%，太贵）就少买半箱（0.6x），长期平均成本自然低一大截。",
        action_tip="非常契合每月发工资的上班族，用在支付宝 C 类宽基/黄金/红利基金上最省心。",
        aliases=("定投", "定投倍数", "估值分位", "年分位", "分位"),
    ),
    GlossaryTerm(
        key="ai_ensemble",
        term="AI 专家团公式（Transformer）",
        category="🧭 理财策略与配置",
        short="让神经网络从历史数据里自动组合出 1~5 条低相关数学打分公式，一起投票决定排名。",
        analogy="好比找了 3~5 位看盘角度不同的顾问一起打分取平均，避免听信单一指标走极端。但切记：**它只是辅助打分工具，不是预测未来的神仙，必须被外层风控和资产分散牢牢管住。**",
        action_tip="在每条专线的「V2 裁判配权与专家公式」页，都可以直接看到系统翻译好的大白话中文解读，不搞黑箱。",
        aliases=("专家团", "公式", "Transformer", "LoRD", "因子"),
    ),
    GlossaryTerm(
        key="v2_referee",
        term="三选手与数学裁判（V2 架构）",
        category="🧭 理财策略与配置",
        short="让「短公式 AI (A)」「稳健机器学习 Ridge+GBDT (B)」「零参数经典先验 (C)」同台打分，由不含神经网络的数学裁判按样本外成绩动态分配话语权。",
        analogy="就像医院会诊：A 是爱探索偏方的年轻研究员，B 是擅长统计表格的数据科主任，C 是经验老道的老中医。裁判只看过去 3 年谁真正治好了病人（样本外扣费夏普）来分投票权，**谁表现差就降权或踢出，而且单个医生最多占 65%（防押宝独断）**；如果全都不靠谱，自动 100% 退回老中医保守方案。",
        action_tip="切到每条专线的「V2 裁判配权与专家公式」页，一眼就能看出当前行情是 AI 更强，还是经典规律更稳。",
        aliases=("三选手", "裁判", "V2", "Ridge", "GBDT", "先验", "配权"),
    ),
    GlossaryTerm(
        key="staggered_rebal",
        term="交错分批调仓（防撞运气）",
        category="🧭 理财策略与配置",
        short="把本金拆成两半：批 A 单周换仓、批 B 双周换仓，消除“选错调仓日导致收益差一半”的运气成分。",
        analogy="同样是每两周买一次菜，万一全仓恰好挑在涨价那天换仓就吃大亏；把钱拆成两份隔周各换一半，买到的就是平滑后的平均好价格，既保持低手续费，又告别撞大运。",
        action_tip="在 1A、1B、3、4B、5A 等轮动专线中，如果「交错双周」在 2023 年底前胜出，系统会自动平滑两批相位，实盘分两次建仓也更稳。",
        aliases=("交错调仓", "分批", "相位", "双周", "staggered"),
    ),
)

GLOSSARY_BY_KEY: dict[str, GlossaryTerm] = {t.key: t for t in GLOSSARY_TERMS}


def lookup_term(key: str) -> GlossaryTerm | None:
    return GLOSSARY_BY_KEY.get(key)


def get_terms_by_keys(keys: list[str] | tuple[str, ...]) -> list[GlossaryTerm]:
    return [GLOSSARY_BY_KEY[k] for k in keys if k in GLOSSARY_BY_KEY]


def search_glossary(query: str = "", category: str | None = None) -> list[GlossaryTerm]:
    """Case-insensitive substring search across term title, aliases, short summary, and analogy."""
    q = (query or "").strip().lower()
    results: list[GlossaryTerm] = []
    for item in GLOSSARY_TERMS:
        if category and category != "全部" and item.category != category:
            continue
        if not q:
            results.append(item)
            continue
        haystack = " ".join([item.term, item.short, item.analogy, item.action_tip, *item.aliases]).lower()
        if q in haystack:
            results.append(item)
    return results
