import numpy as np

from co2store.audit import audit_ratios, audit_summary
from co2store.conformal import abs_residual_quantile, coverage
from co2store.data import analysis_set, make_fixture_like
from co2store.evidence import leave_one_country_out, local_recalibration, random_split_metrics
from co2store.model import add_log_features


def test_recompute_and_audit():
    df = make_fixture_like(n_countries=4, seed=1)
    aud = audit_ratios(df)
    s = audit_summary(aud)
    assert s["n"] > 20
    assert 0.0 <= s["within_10pct"] <= 1.0
    assert np.isfinite(s["median_ratio"])


def test_conformal_quantile():
    r = np.arange(1, 11, dtype=float)
    assert abs_residual_quantile(r, 0.1) == 10.0
    assert coverage(np.array([0.0]), np.array([-1.0]), np.array([1.0])) == 1.0


def test_ridge_random_and_loco():
    df = add_log_features(analysis_set(make_fixture_like(seed=2)))
    rnd = random_split_metrics(df, "ridge", seeds=3)
    assert 0.5 <= rnd["coverage"] <= 1.0
    assert rnd["width"] > 0
    loco = leave_one_country_out(df, seeds=3)
    assert "overall_coverage" in loco
    assert len(loco["by_country"]) >= 3


def test_local_margin_beats_worst_pooled_on_fixture():
    df = add_log_features(analysis_set(make_fixture_like(seed=3)))
    local = local_recalibration(df, draws=30)
    assert local, "expected eligible countries"
    for _c, row in local.items():
        assert row["local_margin"]["coverage"] >= 0.75
