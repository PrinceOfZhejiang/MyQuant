# Futures Research Package (`myquant.futures`)

Dedicated namespace for futures quantitative research, fully isolated from `myquant.equities` while sharing the cross-asset backtesting engine and analytics in `myquant.core`.

## Target Markets
- **China Domestic Futures (`cn_domestic`)**: CFFEX (`IF`, `IC`, `IM`, `IH`, `T`, `TL`), SHFE (`AU`, `AG`, `CU`), DCE (`M`), INE (`SC`).
- **US Equity Index Futures (`us_cme`)**: CME (`ES`, `MES`, `NQ`, `MNQ`).

## Planned Module Layout
- `config.py`: Contract specifications (multiplier, tick size, margin rate, costs) and storage paths.
- `data.py` *(upcoming)*: Domestic main-contract + roll-adjusted continuous series ingestion and CME historical loaders.
- `continuous.py` *(upcoming)*: Back-adjusted continuous contract builder and term-structure / roll-yield extraction.
- `strategies.py` *(upcoming)*: Time-series momentum (CTA), carry / basis, and volatility-targeted multi-asset futures sleeves.

## Data & Output Paths
- Raw data: `data/raw/futures/`
- Processed panels: `data/processed/futures/`
- Research outputs: `outputs/futures/`
- Runner scripts: `scripts/futures/`
