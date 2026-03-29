"""
Core analysis for trader performance vs BTC Fear/Greed sentiment.
Used by analysis.ipynb; can also be run with: python analysis_core.py
"""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from scipy.stats import mannwhitneyu

BASE = Path(__file__).resolve().parent
OUTPUT = BASE / "outputs"
RNG = np.random.default_rng(42)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 120


def sentiment_bucket(classification: str) -> str:
    if classification in ("Extreme Fear", "Fear"):
        return "Fear"
    if classification in ("Extreme Greed", "Greed"):
        return "Greed"
    return "Neutral"


def load_fear_greed(path: Path) -> pd.DataFrame:
    fg = pd.read_csv(path)
    fg["date"] = pd.to_datetime(fg["date"])
    fg["sentiment"] = fg["classification"].map(sentiment_bucket)
    return fg


def engineer_trades(h: pd.DataFrame) -> pd.DataFrame:
    h = h.copy()
    h["ts"] = pd.to_datetime(h["Timestamp IST"], dayfirst=True, errors="coerce")
    h["date"] = h["ts"].dt.normalize()
    for col in ("Closed PnL", "Size USD", "Start Position", "Execution Price"):
        h[col] = pd.to_numeric(h[col], errors="coerce")
    h["is_longish"] = h["Direction"].isin(
        ["Open Long", "Close Long", "Buy", "Long > Short"]
    ).astype(int)
    h["is_shortish"] = h["Direction"].isin(
        ["Open Short", "Close Short", "Sell", "Short > Long"]
    ).astype(int)
    return h


def load_trades(path: Path) -> pd.DataFrame:
    return engineer_trades(pd.read_csv(path))


def dataset_profile(
    fg: pd.DataFrame, h_raw: pd.DataFrame, h_engineered: pd.DataFrame
) -> dict:
    """Document raw CSV shapes; dup/missing on engineered trade frame."""
    return {
        "fear_greed_rows_cols": (len(fg), fg.shape[1]),
        "historical_rows_cols": (len(h_raw), h_raw.shape[1]),
        "fg_missing": int(fg.isna().sum().sum()),
        "fg_dup_dates": int(fg["date"].duplicated().sum()),
        "hist_missing_engineered": int(h_engineered.isna().sum().sum()),
        "hist_dup_trade_id": int(h_engineered["Trade ID"].duplicated().sum()),
        "note_trade_id_dupes": "Multiple rows per Trade ID are partial fills of the same order.",
    }


def daily_trader_metrics(h: pd.DataFrame) -> pd.DataFrame:
    """One row per (Account, date) with behavioral and PnL aggregates."""
    g = h.groupby(["Account", "date"], as_index=False)
    realized = h[h["Closed PnL"].notna() & (h["Closed PnL"] != 0)].copy()

    def win_rate(s: pd.Series) -> float:
        s = s.dropna()
        if len(s) == 0:
            return np.nan
        return float((s > 0).mean())

    wr = (
        realized.groupby(["Account", "date"])["Closed PnL"]
        .apply(lambda s: win_rate(s))
        .rename("win_rate")
        .reset_index()
    )

    agg = g.agg(
        daily_pnl=("Closed PnL", "sum"),
        n_trades=("Closed PnL", "count"),
        avg_trade_usd=("Size USD", "mean"),
        median_trade_usd=("Size USD", "median"),
        total_notional_usd=("Size USD", "sum"),
        avg_abs_position=("Start Position", lambda s: np.nanmean(np.abs(s))),
        long_points=("is_longish", "sum"),
        short_points=("is_shortish", "sum"),
    ).reset_index()

    out = agg.merge(wr, on=["Account", "date"], how="left")

    ls = out["long_points"] + out["short_points"]
    out["long_short_ratio"] = np.where(
        ls > 0, out["long_points"] / ls, np.nan
    )
    return out


def merge_sentiment(daily: pd.DataFrame, fg: pd.DataFrame) -> pd.DataFrame:
    fg_day = fg[["date", "classification", "value", "sentiment"]].copy()
    fg_day["date"] = pd.to_datetime(fg_day["date"]).dt.normalize()
    m = daily.merge(fg_day, on="date", how="inner")
    return m


def drawdown_proxy(merged: pd.DataFrame) -> pd.DataFrame:
    """Per-account max drawdown of cumulative daily PnL (negative = worse)."""
    rows = []
    for acct, sub in merged.groupby("Account"):
        sub = sub.sort_values("date")
        cum = sub["daily_pnl"].cumsum()
        peak = cum.cummax()
        dd = float((cum - peak).min())
        rows.append({"Account": acct, "max_drawdown_proxy": dd})
    return pd.DataFrame(rows)


def segment_accounts(account_level: pd.DataFrame) -> pd.DataFrame:
    med_lev = account_level["median_trade_usd"].median()
    med_freq = account_level["trades_per_day"].median()
    pnl_std = account_level["std_daily_pnl"]
    pnl_std_med = pnl_std.median()

    def lev(x: float) -> str:
        return "high_notional" if x >= med_lev else "low_notional"

    def freq(x: float) -> str:
        return "frequent" if x >= med_freq else "infrequent"

    def consist(x: float) -> str:
        return "volatile_pnl" if x >= pnl_std_med else "stable_pnl"

    out = account_level.copy()
    out["segment_leverage_proxy"] = out["median_trade_usd"].map(lev)
    out["segment_frequency"] = out["trades_per_day"].map(freq)
    out["segment_consistency"] = out["std_daily_pnl"].map(consist)
    return out


def run_all(save_outputs: bool = True) -> dict:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fg_path = BASE / "fear_greed_index.csv"
    h_path = BASE / "historical_data.csv"

    fg_raw = pd.read_csv(fg_path)
    h_raw = pd.read_csv(h_path)
    h = engineer_trades(h_raw)
    fg_prof = fg_raw.copy()
    fg_prof["date"] = pd.to_datetime(fg_prof["date"])
    profile = dataset_profile(fg_prof, h_raw, h)
    fg = load_fear_greed(fg_path)

    daily = daily_trader_metrics(h)
    merged = merge_sentiment(daily, fg)

    # Account-level stats (for segments), restricted to overlapping dates
    acct_days = merged.groupby("Account").agg(
        total_pnl=("daily_pnl", "sum"),
        mean_daily_pnl=("daily_pnl", "mean"),
        std_daily_pnl=("daily_pnl", "std"),
        median_trade_usd=("median_trade_usd", "median"),
        mean_win_rate=("win_rate", "mean"),
        trades_per_day=("n_trades", "mean"),
        active_days=("date", "nunique"),
    )
    acct_days = acct_days.reset_index()
    dd = drawdown_proxy(merged)
    acct_days = acct_days.merge(dd, on="Account", how="left")
    acct_days = segment_accounts(acct_days)

    # Binary Fear vs Greed (exclude Neutral for headline tests)
    binary = merged[merged["sentiment"].isin(["Fear", "Greed"])].copy()

    f_pnl = binary.loc[binary["sentiment"] == "Fear", "daily_pnl"].dropna()
    g_pnl = binary.loc[binary["sentiment"] == "Greed", "daily_pnl"].dropna()
    try:
        u_stat, p_val = mannwhitneyu(f_pnl, g_pnl, alternative="two-sided")
    except ValueError:
        u_stat, p_val = np.nan, np.nan

    summary = (
        binary.groupby("sentiment")
        .agg(
            mean_daily_pnl=("daily_pnl", "mean"),
            median_daily_pnl=("daily_pnl", "median"),
            mean_win_rate=("win_rate", "mean"),
            mean_n_trades=("n_trades", "mean"),
            mean_median_trade_usd=("median_trade_usd", "mean"),
            mean_long_short_ratio=("long_short_ratio", "mean"),
        )
        .sort_index()
    )

    artifacts = {
        "profile": profile,
        "merged_rows": len(merged),
        "binary_rows": len(binary),
        "mannwhitney_daily_pnl": {"U": u_stat, "p_value": p_val},
        "summary_by_sentiment": summary,
    }

    # ---------- Plots ----------
    if save_outputs:
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.boxplot(
            data=binary,
            x="sentiment",
            y="daily_pnl",
            hue="sentiment",
            palette={"Fear": "#c44e52", "Greed": "#4c72b0"},
            dodge=False,
            legend=False,
            ax=ax,
        )
        ax.set_yscale("symlog", linthresh=1)
        ax.set_title("Daily PnL by sentiment (symlog scale)")
        ax.set_xlabel("Market sentiment (BTC index)")
        ax.set_ylabel("Daily PnL (USDC)")
        fig.tight_layout()
        fig.savefig(OUTPUT / "fig1_daily_pnl_by_sentiment.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4))
        sns.boxplot(
            data=binary,
            x="sentiment",
            y="win_rate",
            hue="sentiment",
            palette={"Fear": "#c44e52", "Greed": "#4c72b0"},
            dodge=False,
            legend=False,
            ax=ax,
        )
        ax.set_title("Per-account daily win rate by sentiment")
        ax.set_ylabel("Win rate (non-zero closed PnL fills)")
        fig.tight_layout()
        fig.savefig(OUTPUT / "fig2_win_rate_by_sentiment.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 4))
        sns.scatterplot(
            data=binary.sample(min(8000, len(binary)), random_state=42),
            x="n_trades",
            y="median_trade_usd",
            hue="sentiment",
            alpha=0.35,
            ax=ax,
        )
        ax.set_yscale("log")
        ax.set_title("Trade count vs median trade size (sample)")
        fig.tight_layout()
        fig.savefig(OUTPUT / "fig3_trades_vs_size_by_sentiment.png")
        plt.close(fig)

        # Segment comparison: mean daily PnL under Fear vs Greed
        seg = binary.merge(
            acct_days[
                [
                    "Account",
                    "segment_leverage_proxy",
                    "segment_frequency",
                    "segment_consistency",
                ]
            ],
            on="Account",
            how="left",
        )
        seg_summary = (
            seg.groupby(["segment_leverage_proxy", "sentiment"])["daily_pnl"]
            .mean()
            .unstack("sentiment")
        )
        seg_summary.to_csv(OUTPUT / "table_segment_pnl.csv")
        summary.to_csv(OUTPUT / "table_summary_by_sentiment.csv")

        fig, ax = plt.subplots(figsize=(7, 4))
        seg_summary.plot(kind="bar", ax=ax, color=["#c44e52", "#4c72b0"])
        ax.set_title("Mean daily PnL: notional segment × sentiment")
        ax.set_ylabel("Mean daily PnL")
        fig.tight_layout()
        fig.savefig(OUTPUT / "fig4_segment_notional_pnl.png")
        plt.close(fig)

    # ---------- Bonus: next-day profitability bucket ----------
    panel = merged.sort_values(["Account", "date"]).copy()
    panel["next_pnl"] = panel.groupby("Account")["daily_pnl"].shift(-1)
    rk = panel["next_pnl"].rank(method="first")
    panel["next_bucket"] = pd.qcut(
        rk, q=3, labels=["low", "mid", "high"], duplicates="drop"
    )
    feat = panel.dropna(subset=["next_bucket", "daily_pnl"]).copy()
    if len(feat) > 500:
        X = feat[
            [
                "value",
                "n_trades",
                "median_trade_usd",
                "long_short_ratio",
                "win_rate",
                "sentiment",
            ]
        ].copy()
        y = feat["next_bucket"].astype(str)
        num_cols = ["value", "n_trades", "median_trade_usd", "long_short_ratio", "win_rate"]
        cat_cols = ["sentiment"]
        pre = ColumnTransformer(
            [
                ("num", "passthrough", num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ]
        )
        pipe = Pipeline(
            [
                ("prep", pre),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=120,
                        max_depth=8,
                        random_state=42,
                        class_weight="balanced",
                    ),
                ),
            ]
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        report = classification_report(y_test, pred, zero_division=0)
        artifacts["bonus_model_report"] = report
        if save_outputs:
            with open(OUTPUT / "bonus_model_report.txt", "w") as f:
                f.write(report)

    return artifacts


if __name__ == "__main__":
    os.chdir(BASE)
    info = run_all(save_outputs=True)
    print(info)
