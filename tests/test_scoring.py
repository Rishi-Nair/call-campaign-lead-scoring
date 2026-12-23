import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import scoring as s  # noqa: E402


def raw_rows():
    return pd.DataFrame({
        "age": [30, 40], "job": ["admin.", "retired"], "marital": ["single", "married"],
        "education": ["university.degree", "basic.4y"], "default": ["no", "no"], "housing": ["yes", "no"],
        "loan": ["no", "no"], "contact": ["cellular", "telephone"], "month": ["may", "may"],
        "day_of_week": ["mon", "tue"], "duration": [900, 20], "campaign": [1, 3], "pdays": [999, 6],
        "previous": [0, 1], "poutcome": ["nonexistent", "success"], "emp.var.rate": [1.1, 1.1],
        "cons.price.idx": [93.9, 93.9], "cons.conf.idx": [-36.4, -36.4], "euribor3m": [4.8, 4.8],
        "nr.employed": [5191, 5191], "y": ["yes", "no"],
    })


def test_prepare_drops_leaky_call_duration_and_flags_previous_contact():
    df = s.prepare(raw_rows())
    assert "duration" not in df.columns and "pdays" not in df.columns
    assert df["contacted_before"].tolist() == [0, 1]
    assert df["y"].tolist() == [1, 0]
    assert set(s.CATEGORICAL + s.NUMERIC) <= set(df.columns)


def test_time_split_keeps_order():
    df = pd.DataFrame({"i": range(10), "y": 0})
    a, b = s.time_split(df, 0.2)
    assert a["i"].tolist() == list(range(8)) and b["i"].tolist() == [8, 9]


def test_gains_and_lift():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    perfect = np.arange(10)[::-1].astype(float)
    g = s.gains(y, perfect, steps=10)
    assert g.loc[g["pct_called"] == 20, "pct_sales"].iloc[0] == 100
    assert g.iloc[0]["calls"] == 0 and g.iloc[-1]["sales"] == 2
    assert s.lift_at(y, perfect, 20) == pytest.approx(5.0)   # 100% conversion vs 20% base


def test_profit_curve_and_cutoff():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    g = s.gains(y, np.arange(10)[::-1].astype(float), steps=10)
    p = s.profit_curve(g, cost_per_call=10, value_per_sale=100)
    best = s.best_cutoff(p)
    assert best["pct_called"] == 20 and best["profit"] == 2 * 100 - 2 * 10
    assert p.iloc[-1]["profit"] == 200 - 100


@pytest.mark.skipif(not s.RAW.exists(), reason="dataset not downloaded")
def test_models_beat_random_on_real_data():
    df = s.load().sample(12000, random_state=1)
    tr, te = train_test_split(df, test_size=0.25, stratify=df["y"], random_state=0)
    cols = s.CATEGORICAL + s.NUMERIC
    for model in s.make_models().values():
        model.fit(tr[cols], tr["y"])
        score = model.predict_proba(te[cols])[:, 1]
        assert roc_auc_score(te["y"], score) > 0.72
        assert s.lift_at(te["y"].to_numpy(), score, 10) > 2.5
