# MyQuant 中国 A 股量化研究与回测框架

面向 **中国 A 股** 的模块化量化研究与向量化回测框架，核心引擎与 A 股策略彻底解耦。

## 目录结构

```text
D:\MyQuant
├── src/myquant/
│   ├── core/          # 通用核心：向量化回测引擎、MarketPanel、绩效指标、因子评估、通用数据加载
│   └── equities/      # 中国 A 股策略包：因果股票池、85 维特征、多模型滚动训练、日频缓冲持仓与宏观 ETF 护盾
├── scripts/
│   └── equities/      # A 股数据抓取、每日信号生成、gmtrade 模拟盘执行与回测入口
├── tests/             # 自动化单元测试 (共享引擎 + A 股因果防泄露与策略组件)
├── data/
│   ├── raw/           # 原始行情/估值/指数/宏观 ETF 数据 (本地忽略，不入 Git)
│   └── processed/     # 清洗对齐后的股票 (`equities/`) 研究面板
└── outputs/           # 回测导出的净值、年度收益与持仓权重 (`equities/`)
```

## 当前主力 A 股策略：因果小盘右尾 ExtraTrees 机器学习策略

- **100% 因果洁净池 (零未来函数)**：彻底移除历史静态 `is_st` 快照，改用过去 60 日主板 ±5% 涨跌幅监测 + 财务公告次日生效 (+1 交易日) 的 PIT 财务风险剔除 + 业绩预告地雷剔除；流动性下限为 20 日均成交额 >= 2000 万、收盘价 >= 2.5 元、剔除北交所与上市未满 1 年次新，取流通市值后 40%。
- **85 维扩展因果特征 + 行业残差右尾目标**：涵盖基础量价与趋势、PIT 财报/业绩预告/股东筹码、量价微观结构、财报/筹码加速以及行业内相对排序特征；预测目标为申万一级行业中性化 (保留市场高弹性 Beta)、不除以波动率、右尾截断放宽至 `[-25%, +60%]` 的次日开盘到开盘 (open-to-open) 多周期超额收益 (`10 / 20 / 40` 日，权重 `25% / 45% / 30%`)。
- **4 种子强正则随机分裂 ExtraTrees 右尾双头集成 (每 2 个月绝对月历对齐重训，480 日窗口 / 240 日半衰期)**：
  1. `extratrees_regression` (强正则随机分裂 ExtraTrees 纯 L2 回归：`max_depth=3`, `num_leaves=10`, `min_data_in_leaf=350`, `lambda_l2=300`, `n_rounds=110`, 4 种子)
  2. `extratrees_asymmetric_classifier` (同规格强正则非对称双头二分类：Top-15% 原始大涨赢家 vs Bottom-20% 暴雷股，`w_bot=0.35`, 4 种子)
  - 采用 Probit 正态分位融合 (权重 `55% / 45%`)，保留顶部高置信度与右尾大牛股捕获能力；同时通过 `SmallCapMLConfig.legacy_lowvol_baseline()` 完整保留旧版 2 种子低波三模型配置以便对照与回退。
- **全生命周期流动性自适应等权持仓 (`adaptive_equal_weight`)**：以 `min_k = 30` 为底盘、`max_k = 180` 为上限，结合策略资金与候选头部 `ADV20` 的 `25` 分位流动性 (`0.8%` 资金上限) 自动平滑扩缩容，默认采用无额外单票硬门禁模式 (`adaptive_stock_adv_gate_pct = 0.0` / `nogate`，依托基础池 `2000` 万日成交底线与执行层单日 `5% ADV` 限速实现 `100` 万至 `2` 亿+ 平滑容量；亦支持按需开启单票 `ADV20` 准入门槛与 `70%` 持有迟滞)、`6 * K_t` 卖出缓冲、单行业权重上限 `25%`、最短持有 `10` 个交易日、动态无交易阈值 (`0.40 / K_t`) 与科创板 `688/689` 最少 `200` 股交易规则；同时通过 `SmallCapMLConfig.cov_l1_convex_baseline()` 与 `SmallCapMLConfig.buffered_topk_baseline()` 完整保留协方差 L1 优化器与固定 Top-20 方案以便对照与回退。
- **风控与空窗期纯国内宏观 ETF 护盾 (每周五调仓 + 逆波动率加权)**：大盘/小盘双均线 + 小盘急跌熔断状态机 (熊市退出需连续 2 个交易日满足小盘 > 1.01 × MA20 且市场宽度 >= 50%，或站上 MA60)、因果融资流动性快退 + 连续 2 日融资冰点全切护盾 (0% / 100% 极简二元切换) 与 4 月财报季强制空仓，空仓现金自动切入纯国内宏观 ETF 护盾：
  - `domestic_plus_energy` (默认，6 只资产)：十年国债 `511260`、三十年国债 `511090`、黄金 `518880`、豆粕 `159985`、有色 `159980`、能源化工 `159981` + 货币基金 `511880` 兜底，每周调仓消除双周奇偶周相位偏差。
  - `domestic_core` (5 只核心资产)：不含能源化工 `159981`。
  - `bond_gold_trend` (2 只防御对比)：十年国债 `511260` + 黄金 `518880` 趋势切换。

## 常用命令 (严格使用 `uv`)

```powershell
# 运行全部单元测试
uv run python -m unittest discover -s tests -v

# 运行 A 股小盘机器学习策略完整历史回测 (2018-2026，默认 domestic_plus_energy 每周护盾 + market_open 真实开盘价)
uv run python scripts/equities/run_smallcap_ml_backtest.py

# 切换为不含能源化工的护盾池，或自定义初始资金
uv run python scripts/equities/run_smallcap_ml_backtest.py --shield domestic_core --exec market_open --capital 1000000

# 快速验证指定近期区间 (自动跳过早期无关滚动窗口)
uv run python scripts/equities/run_smallcap_ml_backtest.py --start 2025-01-01 --n-seeds 1 --no-save
```

## 云端工作区同步与全量数据还原

`data/` 目录已被 `.gitignore` 排除，避免大体积数据进入 Git 仓库。迁移至云端 Antigravity 工作区时，可使用 [sync_data_archive.py](scripts/sync_data_archive.py) 一键打包与还原全量数据：

```powershell
# 1. 本地将 data/raw 与 data/processed 压缩打包至 outputs/data_archives/
uv run python scripts/sync_data_archive.py pack

# 2. 云端方式一：从上传到云盘/本地的压缩包还原至 data/
uv run python scripts/sync_data_archive.py unpack myquant_raw_data.zip myquant_processed_data.zip

# 3. 云端方式二：从 GitHub 私有 Release 直接拉取并自动解压 (需先设置环境变量 GITHUB_TOKEN)
uv run python scripts/sync_data_archive.py download-release --repo PrinceOfZhejiang/MyQuant --tag data-snapshot
```
