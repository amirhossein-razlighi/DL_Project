"""Run: uv run python tests/test_evaluate.py"""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts import make_results_table as mrt  # noqa: E402
from src.evaluate import (compute_metrics, evaluate_file, load_predictions, parse_filename,  # noqa: E402
                          price_bucket)


def make_preds(n=200, seed=42, offset_sd=0.2):
    rng = np.random.default_rng(seed)
    y = rng.normal(np.log(10000), 0.5, n)
    ids = [f"10_{i}$$1" for i in range(n)]
    return pd.DataFrame({"adv_id": ids, "y_true": y, "y_pred": y + rng.normal(0, offset_sd, n)})


def test_perfect():
    y = np.log([1000, 5000, 20000])
    m = compute_metrics(y, y)
    assert m["n"] == 3 and m["mae_log"] == 0 and m["mae_gbp"] == 0 and m["mape"] == 0 and m["r2_log"] == 1


def test_toy():
    m = compute_metrics(np.log([100.0, 200.0]), np.log([110.0, 180.0]))
    assert abs(m["mae_gbp"] - 15) < 1e-9  # (10 + 20) / 2
    assert abs(m["mape"] - 10) < 1e-9  # (10% + 10%) / 2
    assert abs(m["rmse_gbp"] - np.sqrt(250)) < 1e-9  # sqrt((100 + 400) / 2)
    assert abs(m["mae_log"] - (np.log(1.1) + abs(np.log(0.9))) / 2) < 1e-12


def test_offset():
    y = np.random.default_rng(42).normal(np.log(10000), 0.5, 500)
    m = compute_metrics(y, y + np.log(1.1))
    assert abs(m["mape"] - 10.0) < 1e-6 and abs(m["medape"] - 10.0) < 1e-6


def test_buckets():
    assert price_bucket(4999.99) == "<5k"
    assert price_bucket(5000) == "5-10k"
    assert price_bucket(9999) == "5-10k"
    assert price_bucket(10000) == "10-20k"
    assert price_bucket(39999) == "20-40k"
    assert price_bucket(40000) == ">=40k"
    assert list(price_bucket(np.array([100, 6000, 1e6]))) == ["<5k", "5-10k", ">=40k"]


def expect_error(df, tmp):
    p = os.path.join(tmp, "bad_by_ad.csv")
    df.to_csv(p, index=False)
    try:
        load_predictions(p)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_validation():
    good = make_preds(5)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "g_by_ad.csv")
        good.to_csv(p, index=False)
        assert len(load_predictions(p)) == 5
        expect_error(good.rename(columns={"y_pred": "pred"}), tmp)
        expect_error(good[["adv_id", "y_true"]], tmp)
        expect_error(pd.concat([good, good.iloc[:1]]), tmp)
        nan = good.copy()
        nan.loc[0, "y_pred"] = np.nan
        expect_error(nan, tmp)
        inf = good.copy()
        inf.loc[0, "y_pred"] = np.inf
        expect_error(inf, tmp)
    assert parse_filename("results/dinov2_s_probe_ridge_by_model.csv") == ("dinov2_s_probe_ridge", "by_model")
    try:
        parse_filename("foo.csv")
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        res = os.path.join(tmp, "results")
        os.makedirs(os.path.join(res, "val"))
        specs = [("xgboost_tabular", "by_ad", 0.15), ("xgboost_tabular", "by_model", 0.25),
                 ("mean_baseline", "by_ad", 0.5), ("mean_baseline", "by_model", 0.5),
                 ("aaa_unknown_model", "by_ad", 0.3)]
        for i, (m, s, sd) in enumerate(specs):
            make_preds(300, seed=42 + i, offset_sd=sd).to_csv(os.path.join(res, f"{m}_{s}.csv"), index=False)
        make_preds(10).to_csv(os.path.join(res, "val", "mean_baseline_by_ad.csv"), index=False)  # must be ignored

        # per-maker table with synthetic metadata (20 makers -> top 15 + Other)
        p = os.path.join(res, "xgboost_tabular_by_ad.csv")
        ids = pd.read_csv(p)["adv_id"]
        meta = pd.DataFrame({"adv_id": ids, "maker": [f"M{i % 20}" for i in range(len(ids))]})
        out = evaluate_file(p, meta=meta, out_dir=os.path.join(tmp, "m"))
        assert len(out["by_maker"]) == 16 and "Other" in set(out["by_maker"]["maker"])
        assert out["by_maker"]["n"].sum() == 300 and out["by_bucket"]["n"].sum() == 300
        assert os.path.exists(os.path.join(tmp, "m", "xgboost_tabular_by_ad_by_maker.csv"))
        assert os.path.exists(os.path.join(tmp, "m", "xgboost_tabular_by_ad_by_bucket.csv"))
        assert os.path.exists(os.path.join(tmp, "m", "xgboost_tabular_by_ad.json"))

        # missing metadata: no crash, no maker table
        out = evaluate_file(p, meta=os.path.join(tmp, "nope.parquet"), out_dir=os.path.join(tmp, "m2"))
        assert out["by_maker"] is None

        tables = os.path.join(res, "tables")
        df = mrt.main(["--results-dir", res, "--out-dir", tables, "--meta", os.path.join(tmp, "nope.parquet")])
        for ext in ("md", "tex", "csv"):
            assert os.path.exists(os.path.join(tables, f"main_table.{ext}"))
        assert list(df.index) == ["mean_baseline", "xgboost_tabular", "aaa_unknown_model"], list(df.index)
        assert np.isnan(df.loc["aaa_unknown_model", "by_model/mae_gbp"])  # missing split -> blank
        assert "**" in open(os.path.join(tables, "main_table.md")).read()
        assert "\\textbf{" in open(os.path.join(tables, "main_table.tex")).read()
        assert os.path.exists(os.path.join(res, "metrics", "mean_baseline_by_ad.json"))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
    print("all tests passed")
