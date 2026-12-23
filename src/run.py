"""
Train and compare lead-scoring models, then turn the best one into a calling
plan: how many customers to phone, and what that earns versus calling everyone.

Run:  python src/run.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

import scoring as s

OUT = s.ROOT / "outputs"
COST_PER_CALL = 8.0      # GBP: agent time and dialling for one call (assumption)
VALUE_PER_SALE = 120.0   # GBP: margin from one term deposit sale (assumption)
INK, MUTED, GRID = "#191919", "#666666", "#d9d9d9"
BLUE, ORANGE = "#257de0", "#f47230"


def _clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)


def chart_gains(g, path):
    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=150)
    ax.plot(g["pct_called"], g["pct_called"], color=MUTED, ls="--", lw=1, label="Random order")
    ax.plot(g["pct_called"], g["pct_sales"], color=BLUE, lw=2.2, label="Ranked by the model")
    for pct in (20, 40):
        v = g.loc[g["pct_called"] == pct, "pct_sales"].iloc[0]
        ax.scatter([pct], [v], color=BLUE, s=55, zorder=3, edgecolor="white", linewidth=2)
        ax.annotate(f"Call the top {pct}%\n→ {v:.0f}% of all sales", (pct, v), xytext=(pct + 6, v - 14),
                    fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlabel("% of customers called (best-scored first)", color=MUTED)
    ax.set_ylabel("% of all sales captured", color=MUTED)
    ax.set_xlim(0, 100); ax.set_ylim(0, 102)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.set_title("Gains chart on 8,238 held-back calls the model never saw", loc="left", color=INK, fontsize=11)
    _clean(ax)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def chart_profit(p, best, everyone, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
    ax.plot(p["pct_called"], p["profit"] / 1e3, color=BLUE, lw=2.2)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.scatter([best["pct_called"]], [best["profit"] / 1e3], color=ORANGE, s=70, zorder=3, edgecolor="white", linewidth=2)
    ax.annotate(f"Best: call the top {best['pct_called']:.0f}%\n£{best['profit']/1e3:.0f}k profit",
                (best["pct_called"], best["profit"] / 1e3), xytext=(best["pct_called"] + 8, best["profit"] / 1e3 - 12),
                fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.annotate(f"Call everyone\n£{everyone/1e3:.0f}k", (100, everyone / 1e3), xytext=(80, everyone / 1e3 - 18),
                fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlabel("% of customers called (best-scored first)", color=MUTED)
    ax.set_ylabel("Campaign profit (£k)", color=MUTED)
    ax.set_title(f"Profit by how far down the list you call\n£{COST_PER_CALL:.0f} per call, £{VALUE_PER_SALE:.0f} margin per sale",
                 loc="left", color=INK, fontsize=11)
    _clean(ax)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def chart_calls(df, path):
    g = df.groupby(df["campaign"].clip(upper=8))["y"].agg(["mean", "size"]).reset_index()
    fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=150)
    ax.bar(g["campaign"], g["mean"] * 100, color=BLUE, width=0.62)
    for x, v, n in zip(g["campaign"], g["mean"] * 100, g["size"]):
        ax.text(x, v + 0.3, f"{v:.1f}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(g["campaign"], [str(i) if i < 8 else "8+" for i in g["campaign"]])
    ax.set_xlabel("Number of times this customer had been called in this campaign", color=MUTED)
    ax.set_ylabel("% who bought", color=MUTED)
    ax.set_title("Each extra call to the same customer converts worse", loc="left", color=INK, fontsize=11)
    _clean(ax)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def chart_drivers(imp, path):
    imp = imp.sort_values("importance").tail(10)
    fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=150)
    ax.barh(imp["label"], imp["importance"], color=BLUE, height=0.6)
    ax.set_xlabel("Drop in ranking quality (AUC) when this field is shuffled", color=MUTED)
    ax.set_title("What the model relies on most", loc="left", color=INK, fontsize=11)
    _clean(ax)
    ax.tick_params(axis="y", colors=INK)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = s.load()
    # Main evaluation: a random 20% of calls held back (same mix of customers and months).
    train, test = train_test_split(df, test_size=0.2, stratify=df["y"], random_state=0)
    # Stress test: train on the first 80% of calls in time, test on the last 20%,
    # when the economy and the campaign had changed.
    t_train, t_test = s.time_split(df)
    X_cols = s.CATEGORICAL + s.NUMERIC
    results, fitted = {}, {}
    for name, model in s.make_models().items():
        model.fit(t_train[X_cols], t_train["y"])
        auc_time = roc_auc_score(t_test["y"], model.predict_proba(t_test[X_cols])[:, 1])
        model.fit(train[X_cols], train["y"])
        score = model.predict_proba(test[X_cols])[:, 1]
        cv = cross_val_score(model, train[X_cols], train["y"], scoring="roc_auc",
                             cv=StratifiedKFold(5, shuffle=True, random_state=0))
        results[name] = {
            "auc_test": roc_auc_score(test["y"], score),
            "auc_cv_train": float(cv.mean()),
            "auc_later_period": auc_time,
            "lift_top10": s.lift_at(test["y"].to_numpy(), score, 10),
            "lift_top20": s.lift_at(test["y"].to_numpy(), score, 20),
        }
        fitted[name] = (model, score)
    best_name = max(results, key=lambda n: results[n]["auc_cv_train"])
    model, score = fitted[best_name]
    y = test["y"].to_numpy()

    g = s.gains(y, score)
    g.round(2).to_csv(OUT / "gains_table.csv", index=False)
    p = s.profit_curve(g, COST_PER_CALL, VALUE_PER_SALE)
    best = s.best_cutoff(p)
    everyone = float(p.iloc[-1]["profit"])
    chart_gains(g, OUT / "gains_chart.png")
    chart_profit(p, best, everyone, OUT / "profit_curve.png")
    chart_calls(df, OUT / "calls_vs_conversion.png")

    imp = permutation_importance(model, test[X_cols], y, scoring="roc_auc", n_repeats=5, random_state=0)
    drivers = pd.DataFrame({"field": X_cols, "importance": imp.importances_mean})
    drivers["label"] = drivers["field"].map(s.FRIENDLY)
    drivers.sort_values("importance", ascending=False).round(4).to_csv(OUT / "drivers.csv", index=False)
    chart_drivers(drivers, OUT / "drivers.png")

    # A scored call list for the test period, best first (no personal data in this dataset).
    call_list = test.assign(score=score).sort_values("score", ascending=False)
    call_list.head(500)[["age", "job", "contact", "poutcome", "campaign", "score", "y"]] \
        .round(3).to_csv(OUT / "call_list_top500.csv", index=False)

    rates = {
        "previous_success": float(df.loc[df["poutcome"] == "success", "y"].mean() * 100),
        "never_contacted": float(df.loc[df["poutcome"] == "nonexistent", "y"].mean() * 100),
        "mobile": float(df.loc[df["contact"] == "cellular", "y"].mean() * 100),
        "landline": float(df.loc[df["contact"] == "telephone", "y"].mean() * 100),
        "first_call": float(df.loc[df["campaign"] == 1, "y"].mean() * 100),
        "fifth_plus_call": float(df.loc[df["campaign"] >= 5, "y"].mean() * 100),
    }
    summary = {
        "calls": len(df), "sales": int(df["y"].sum()), "base_rate_pct": df["y"].mean() * 100,
        "train_calls": len(train), "test_calls": len(test),
        "later_period_train_rate_pct": t_train["y"].mean() * 100, "later_period_test_rate_pct": t_test["y"].mean() * 100,
        "models": results, "chosen_model": best_name,
        "top20_pct_sales": float(g.loc[g["pct_called"] == 20, "pct_sales"].iloc[0]),
        "top40_pct_sales": float(g.loc[g["pct_called"] == 40, "pct_sales"].iloc[0]),
        "best_cutoff_pct": float(best["pct_called"]), "best_profit": float(best["profit"]),
        "best_calls": int(best["calls"]), "best_sales": int(best["sales"]),
        "everyone_profit": everyone, "everyone_sales": int(p.iloc[-1]["sales"]),
        "cost_per_call": COST_PER_CALL, "value_per_sale": VALUE_PER_SALE,
        "conversion_rates_pct": rates,
    }
    (OUT / "results.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))
    print(drivers.sort_values("importance", ascending=False).head(8).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
