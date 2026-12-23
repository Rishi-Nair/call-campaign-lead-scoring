"""
Lead scoring for an outbound phone campaign.

A bank phones existing customers to sell a term deposit. Fewer than 1 in 8
calls ends in a sale. Can a model rank customers so the call centre phones the
likeliest buyers first, and how many calls should it make?

The functions here are reusable; run.py applies them to the UCI data.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "bank-additional-full.csv"
URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"

# `duration` (length of the call) is only known after the call has happened, and a
# long call almost always means a sale. Using it would make the model look great
# and be useless for deciding whom to call, so it is dropped.
LEAKY = ["duration"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
               "contact", "month", "day_of_week", "poutcome"]
NUMERIC = ["age", "campaign", "previous", "contacted_before", "emp.var.rate",
           "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"]

FRIENDLY = {
    "poutcome": "Result of the previous campaign", "contacted_before": "Contacted in a previous campaign",
    "previous": "Number of earlier contacts", "contact": "Mobile or landline",
    "month": "Month of the call", "day_of_week": "Day of the week", "campaign": "Calls so far this campaign",
    "age": "Age", "job": "Job", "marital": "Marital status", "education": "Education",
    "default": "Has a loan in default", "housing": "Has a mortgage", "loan": "Has a personal loan",
    "emp.var.rate": "Employment trend", "cons.price.idx": "Consumer prices", "cons.conf.idx": "Consumer confidence",
    "euribor3m": "Interest rate (Euribor)", "nr.employed": "Number employed (economy)",
}


def download() -> None:
    if RAW.exists():
        return
    RAW.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL) as r:
        outer = zipfile.ZipFile(io.BytesIO(r.read()))
    inner = zipfile.ZipFile(io.BytesIO(outer.read("bank-additional.zip")))
    RAW.write_bytes(inner.read("bank-additional/bank-additional-full.csv"))


def load() -> pd.DataFrame:
    download()
    df = pd.read_csv(RAW, sep=";")
    return prepare(df)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["y"] = (df["y"] == "yes").astype(int)
    # pdays = 999 means "never contacted before": turn it into a clear yes/no flag.
    df["contacted_before"] = (df["pdays"] != 999).astype(int)
    df = df.drop(columns=LEAKY + ["pdays"], errors="ignore")
    return df


def time_split(df: pd.DataFrame, test_share: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The rows are in date order (May 2008 to Nov 2010): train on the past, test on the future."""
    cut = int(len(df) * (1 - test_share))
    return df.iloc[:cut], df.iloc[cut:]


def make_models() -> dict[str, Pipeline]:
    pre_linear = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])
    pre_tree = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ])
    return {
        "Logistic regression": Pipeline([("pre", pre_linear),
                                         ("model", LogisticRegression(max_iter=2000))]),
        "Gradient boosting": Pipeline([("pre", pre_tree),
                                       ("model", HistGradientBoostingClassifier(
                                           learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                           min_samples_leaf=40, l2_regularization=1.0, random_state=0))]),
    }


def gains(y: np.ndarray, score: np.ndarray, steps: int = 100) -> pd.DataFrame:
    """Cumulative share of all sales captured when calling the top x% of customers by score."""
    order = np.argsort(-score, kind="stable")
    y_sorted = np.asarray(y)[order]
    n, total = len(y_sorted), y_sorted.sum()
    rows = []
    for k in range(steps + 1):
        m = int(round(n * k / steps))
        got = y_sorted[:m].sum()
        rows.append({"pct_called": k * 100 / steps, "calls": m, "sales": int(got),
                     "pct_sales": got / total * 100 if total else 0.0,
                     "conversion": got / m * 100 if m else np.nan})
    return pd.DataFrame(rows)


def lift_at(y: np.ndarray, score: np.ndarray, pct: float) -> float:
    """How many times better than random the top pct% of the list converts."""
    g = gains(y, score)
    row = g[g["pct_called"] == int(pct)].iloc[0]
    return row["conversion"] / (np.mean(y) * 100)


def profit_curve(g: pd.DataFrame, cost_per_call: float, value_per_sale: float) -> pd.DataFrame:
    g = g.copy()
    g["profit"] = g["sales"] * value_per_sale - g["calls"] * cost_per_call
    return g


def best_cutoff(g: pd.DataFrame) -> pd.Series:
    return g.loc[g["profit"].idxmax()]
