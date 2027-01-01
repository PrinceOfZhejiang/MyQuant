# MyQuant 中国 A 股量化研究与实盘框架

面向 **中国 A 股** 的模块化量化研究、机构级防过拟合审计与向量化回测框架，核心引擎与 A 股策略彻底解耦。

## 目录结构

```text
MyQuant/
├── src/myquant/
│   ├── core/          # 通用核心：向量化回测引擎、MarketPanel、绩效指标、因子评估、机构级统计检验 (DSR/HAC/Bootstrap/CUSUM)
│   └── equities/      # 中国 A 股策略包：因果洁净池、84 维无量纲特征、FWL 风格中性化建模、自适应低换手组合、全天候 ERC 护盾与实盘监控
├── scripts/
│   └── equities/      # 数据抓取与增量更新、每日实盘信号生成、gmtrade 模拟盘执行、盘后账本、退市幸存者审计与 8 支柱研究实验室
├── notebooks/         # 零参数 Kaggle 瘦包装笔记本 (研究审计、每日实盘流水线、盘后账本与年度维护)
├── tests/             # 自动化单元测试 (引擎、统计检验、因果防泄露、风格中性化、实盘执行与监控)
├── data/              # 本地行情/估值/财报/宏观 ETF 数据 (已由 .gitignore 排除，不入 Git)
└── outputs/           # 回测报告、审计表格与实盘目标权重导出
```

## 当前封板生产架构 (`v1.0-all-weather-signoff`)：全天候风格中性小盘策略

通过机构级 **8 大支柱防过拟合可信度审计 + 248 只真实退市 A 股幸存者偏差审计** (`GO_ALL_WEATHER_SMALL_LIVE_PILOT`，预注册 5 项门槛全部 `PASS`)：

- **100% 因果洁净池 (零未来函数)**：不使用历史静态 `is_st` 快照，改用过去 60 日主板 ±5% 涨跌幅因果监测 + 财报公告次日生效 (`+1` 交易日) 的 PIT 财务困境过滤 + 业绩预告地雷剔除；流动性下限为 20 日均成交额 >= 2000 万、复权还原真实价代理 >= 2.5 元、剔除北交所与上市未满 1 年次新，取流通市值后 40%。
- **84 维 `qfq` 缩放不变因果特征 + FWL 风格中性化目标**：移除不具缩放不变性的旧特征；在申万一级行业去均值基础上，使用 Frisch-Waugh-Lovell (FWL) 逐日正交化剥离市值 (`log_mv`)、流动性 (`log_amt_20`) 与波动率 (`vol_20`) 风格收益，并引入停牌/跌停删失处理 (`target_censor_delay_days = 10` 天额外隔离期)，聚焦低换手 `20 / 40` 日开盘到开盘 (open-to-open) 目标。
- **4 种子强正则 ExtraTrees 双头集成 + 样本唯一性加权**：每 2 个月绝对月历对齐滚动重训 (480 日窗口 / 240 日半衰期)，引入 Lopez de Prado 样本唯一性权重 (`use_sample_uniqueness = True`) 消除重叠标签权重膨胀，并对推断分数做逐日风格中性化与 5 日平滑。
- **低换手自适应等权股票底仓 (`adaptive_equal_weight`)**：`min_k = 50`、`max_k = 180`、周频 (`rebalance_every_days = 5`) 调仓、最短持有 20 个交易日、行业上限 25%、科创板 `688/689` 最小 200 股规则，搭配滞后 1 日 `ADV` 与开盘深度平方根市场冲击模型 (`15 bps + 0.25 sqrt impact + 2% lagged ADV`)，年化换手压降至约 `5.9x`。
- **零事后择时的全天候风险预算与债金 ERC 底仓 (`all_weather_production`)**：彻底弃用高自由度二元择时状态机，采用 Moreira-Muir 连续目标波动率控制 (`equity_vol_target = 14%`，权益仓位连续落在 `[25%, 80%]`)，其余仓位永久配置无趋势判断的月频逆波动率风险平价防御池 (`all_weather_erc`：十年国债 ETF `511260.SH` + 黄金 ETF `518880.SH`)；同时保留零波动调仓的静态 60/40 备选预设 `static_all_weather_production()` 与纯股预设 `parsimonious_production()`。

### 8 大支柱审计与退市幸存者偏差核心结果 (2018-01-02 .. 2026-12-25)

| 审计维度 | 核心指标 (100 万真实摩擦：`15 bps` + `0.25` 冲击 + 滞后 `2% ADV`) |
| --- | --- |
| **全天候 (`all_weather_production`) 全周期 / Post-2022** | `CAGR = 17.08%` / `Sharpe = 1.15` / `MDD = -22.89%` / 换手 `5.87x`；Post-2022 `16.18%` / `Sharpe = 1.05` / `MDD = -22.89%` |
| **6 因子特质 Alpha (Newey-West HAC)** | 纯股 `12.08%` (`t = 4.33`)；全天候 `12.50%` (`t = 5.66`, `IR = 2.18`)，Post-2022 `+7.80%` (`t = 2.34`) |
| **多重检验惩罚 (DSR / Haircut SR)** | `DSR(N=50) = 0.872`、`BHY 折后夏普(N=50) = 0.725`、`MinBTL(N=50) = 3.94 年` |
| **双随机种子零泄露验证 (Pillar 5)** | 非重叠 `O1 RankIC = -0.00099` (`t = -0.99`)，`O20 RankIC = +0.00384` (lag-42 `t = +1.10`) -> `PASS_ZERO_LEAK_DETECTED` |
| **12 点参数高原稳定性 (Pillar 8)** | 跨 `min_k (35~70)` / 调仓 (`1d~10d`) / 持仓 (`10d~30d`) / 目标波动 (`12%~16%`) / 静态比例 (`50/50~70/30`) 全周期夏普稳居 `1.06 .. 1.25` (中位 `1.12`) |
| **极端摩擦与资金容量 (Pillar 6)** | `1M` 极端 40 bps + 0.50 冲击 `Sharpe = 1.03`；`20M` 真实摩擦 `14.90% / SR 1.03`；`50M` 真实摩擦 `13.50% / SR 0.96` (Post-2022 `1.01`) |
| **248 只退市股幸存者偏差审计** | 退市股合并后全天候 `17.05% / SR 1.14` vs 反事实 `17.01% / SR 1.13` (差值 `+0.04%`，Post-2022 `+0.19%`) |

> 科研披露：2023-2026 窗口在多轮研究迭代中已被观察，视为验证集而非盲测样本外 (True Blind OOS)；实盘阶段需通过 `live_monitor.py` 的开盘滑点审计与 `Page-CUSUM` 衰减监控做前瞻验证。

## 常用命令 (严格使用 `uv`)

```bash
# 运行全部自动化单元测试
uv run python -m unittest discover -s tests -v

# 运行 8 大支柱机构级可信度审计实验室
uv run python scripts/equities/run_strategy_research.py --suite full --print-handoff

# 运行全天候生产策略历史回测 (2018-2026)
uv run python scripts/equities/run_smallcap_ml_backtest.py --all-weather

# 每日盘后生成最新目标权重 (默认即 all_weather 生产预设，支持接入真实持仓 CSV)
uv run python scripts/equities/generate_daily_signals.py --account-state-csv outputs/equities/current_account_state.csv

# 运行退市股幸存者偏差双架构审计
uv run python scripts/equities/audit_delisted_survivorship.py --step full_right_tail --all-weather
```

## 敏感凭据与数据安全说明

- 本仓库严禁硬编码任何券商、模拟盘、通知或云端 Token，所有凭据均通过本地 `.env` (已被 `.gitignore` 忽略) 或 Kaggle Secrets 环境变量注入。
- `data/` 与 `outputs/` 已由 `.gitignore` 排除，可通过 [sync_data_archive.py](scripts/sync_data_archive.py) 进行本地或云端数据包的离线打包与还原。
