# Trader performance vs market sentiment (Primetrade.ai — Data Science assignment)

Analysis of how **BTC Fear & Greed** relates to **Hyperliquid** trader behavior and PnL, using the provided CSVs.

## Setup

```bash
cd "Primetrade.ai Data Science Assessment"
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Place the assignment datasets in this folder (already included if you cloned this repo):

- `fear_greed_index.csv` — [Bitcoin Fear/Greed (Google Drive)](https://drive.google.com/file/d/1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf/view?usp=sharing)
- `historical_data.csv` — [Hyperliquid historical trader data (Google Drive)](https://drive.google.com/file/d/1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs/view?usp=sharing)

## How to run

**Notebook (recommended):** from this directory,

```bash
jupyter notebook analysis.ipynb
```

Run all cells. Figures and tables are written to `outputs/`.

**Script only (regenerate outputs without Jupyter):**

```bash
python analysis_core.py
```

## What’s inside

| File | Role |
|------|------|
| `analysis.ipynb` | Main deliverable: Parts A–C, narrative, charts via `outputs/` |
| `analysis_core.py` | Load/merge logic, metrics, plots, Mann–Whitney test, bonus RF model |
| `outputs/` | PNG charts, `table_*.csv`, `bonus_model_report.txt` |

## Methodology (short)

1. **Alignment:** Parse `Timestamp IST` (`DD-MM-YYYY HH:MM`, `dayfirst=True`), normalize to calendar date; join Fear/Greed on `date`. Overlap in this sample: **2023-05-01 → 2025-05-01** (479 calendar days with both series).
2. **Sentiment buckets:** Map `Extreme Fear`/`Fear` → **Fear**, `Extreme Greed`/`Greed` → **Greed**; **Neutral** kept in merged data but excluded from binary Fear-vs-Greed comparisons.
3. **Daily per-account metrics:** Sum `Closed PnL` → daily PnL; win rate on **non-zero** closed-PnL fills; fill counts; median `Size USD` as **notional / risk proxy** (there is **no leverage column** in the export).
4. **Long/short bias:** Count long-leaning vs short-leaning `Direction` labels per day (Open/Close Long vs Open/Close Short, etc.).
5. **Segments:** Median split on median trade USD (high/low notional), mean fills per day (frequent/infrequent), median split on std of daily PnL (stable vs volatile).
6. **Statistics:** Mann–Whitney U on daily PnL (Fear vs Greed); summary table in `outputs/table_summary_by_sentiment.csv`.

## Insights (summary)

- **Long bias on Fear days:** Aggregate `long_short_ratio` is higher on Fear than Greed in this cohort — consistent with more long-leaning activity when the index is fearful (descriptive only).
- **PnL is heavy-tailed:** Boxplots use a symlog scale; medians and robust tests matter more than means.
- **Segment × sentiment:** Mean daily PnL differs across **high vs low notional** segments under Fear vs Greed (`outputs/table_segment_pnl.csv`, `fig4_segment_notional_pnl.png`) — sizing regimes can dominate raw sentiment.

## Strategy ideas (Part C)

1. **Notional / risk:** For segments where mean daily PnL is worse under **Greed**, consider **capping trade notional or position** on high-greed days rather than increasing activity.
2. **Bias vs leverage:** If exploiting aggregate **long tilt on Fear** days, scale exposure **gradually** (e.g. staged entries); do not infer leverage from this dataset — use account-level risk limits validated out-of-sample.

## Bonus

A **Random Forest** classifies **next-day PnL tertile** from same-day Fear/Greed value, behavior features, and sentiment; see `outputs/bonus_model_report.txt` (performance near baseline — illustrative only).

## Submission checklist

- [x] Notebook or script  
- [x] README (setup + run + write-up)  
- [x] Charts/tables in `outputs/`  
- [x] Methodology, insights, strategy recommendations (this file + notebook)

Email contacts and subject line are specified in the assignment PDF from Primetrade.ai.
