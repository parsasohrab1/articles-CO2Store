"""Evidence runner: audit + pooled/LOCO conformal + local recalibration."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .audit import audit_ratios, audit_summary
from .conformal import abs_residual_quantile, coverage
from .data import analysis_set, load_co2stop, make_fixture_like
from .local_cal import apply_offset, evaluate_intervals, local_margin
from .model import FEATURES, add_log_features, fit_predict, make_boosting, make_ridge


def _xy(df: pd.DataFrame):
    X = df[FEATURES].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    return X, y


def random_split_metrics(df: pd.DataFrame, model_name: str = "ridge", seeds: int = 20, alpha: float = 0.1) -> dict:
    coverages, widths, maes = [], [], []
    for seed in range(seeds):
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        for tr, te in kf.split(df):
            dtr, dte = df.iloc[tr], df.iloc[te]
            # 70/30 fit/cal inside training
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(dtr))
            n_fit = int(0.7 * len(dtr))
            fit_idx, cal_idx = perm[:n_fit], perm[n_fit:]
            dfit, dcal = dtr.iloc[fit_idx], dtr.iloc[cal_idx]
            model = make_ridge() if model_name == "ridge" else make_boosting()
            Xfit, yfit = _xy(dfit)
            Xcal, ycal = _xy(dcal)
            Xte, yte = _xy(dte)
            if model_name == "ridge":
                yhat_cal = fit_predict(model, Xfit, yfit, Xcal)
                yhat_te = model.predict(Xte)
            else:
                model.fit(Xfit, yfit)
                yhat_cal = model.predict(Xcal)
                yhat_te = model.predict(Xte)
            q = abs_residual_quantile(ycal - yhat_cal, alpha)
            coverages.append(coverage(yte, yhat_te - q, yhat_te + q))
            widths.append(2 * q)
            maes.append(float(np.mean(np.abs(yte - yhat_te))))
    return {
        "coverage": float(np.mean(coverages)),
        "width": float(np.mean(widths)),
        "mae": float(np.mean(maes)),
        "coverage_p05": float(np.percentile(coverages, 5)),
        "coverage_p95": float(np.percentile(coverages, 95)),
    }


def leave_one_country_out(df: pd.DataFrame, min_n: int = 5, seeds: int = 20, alpha: float = 0.1) -> dict:
    countries = [c for c, n in df["country"].value_counts().items() if n >= min_n]
    per = {}
    all_cov, all_w, all_mae, weights = [], [], [], []
    for c in countries:
        te = df["country"] == c
        dte = df[te]
        dtr = df[~te]
        covs, widths, maes = [], [], []
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            perm = rng.permutation(len(dtr))
            n_fit = int(0.7 * len(dtr))
            dfit, dcal = dtr.iloc[perm[:n_fit]], dtr.iloc[perm[n_fit:]]
            model = make_ridge()
            yhat_cal = fit_predict(model, *_xy(dfit), _xy(dcal)[0])
            yhat_te = model.predict(_xy(dte)[0])
            ycal = _xy(dcal)[1]
            yte = _xy(dte)[1]
            q = abs_residual_quantile(ycal - yhat_cal, alpha)
            covs.append(coverage(yte, yhat_te - q, yhat_te + q))
            widths.append(2 * q)
            maes.append(float(np.mean(np.abs(yte - yhat_te))))
        per[c] = {"coverage": float(np.mean(covs)), "width": float(np.mean(widths)), "mae": float(np.mean(maes)), "n": int(te.sum())}
        all_cov.append(per[c]["coverage"])
        all_w.append(per[c]["width"])
        all_mae.append(per[c]["mae"])
        weights.append(per[c]["n"])
    w = np.asarray(weights, dtype=float)
    return {
        "overall_coverage": float(np.average(all_cov, weights=w)),
        "overall_width": float(np.average(all_w, weights=w)),
        "overall_mae": float(np.average(all_mae, weights=w)),
        "by_country": per,
    }


def local_recalibration(df: pd.DataFrame, k_local: int = 10, draws: int = 200, alpha: float = 0.1) -> dict:
    eligible = [c for c, n in df["country"].value_counts().items() if n >= k_local + 4]
    out = {}
    for c in eligible:
        d = df[df["country"] == c].reset_index(drop=True)
        rest = df[df["country"] != c]
        # fit pooled model once on rest with internal cal for pooled margin
        rng0 = np.random.default_rng(0)
        perm = rng0.permutation(len(rest))
        n_fit = int(0.7 * len(rest))
        dfit, dcal = rest.iloc[perm[:n_fit]], rest.iloc[perm[n_fit:]]
        model = make_ridge()
        fit_predict(model, *_xy(dfit), _xy(dcal)[0])
        pooled_q = abs_residual_quantile(_xy(dcal)[1] - model.predict(_xy(dcal)[0]), alpha)
        rows = {"pooled": [], "offset": [], "local_margin": []}
        for draw in range(draws):
            rng = np.random.default_rng(draw)
            idx = rng.permutation(len(d))
            local = d.iloc[idx[:k_local]]
            test = d.iloc[idx[k_local:]]
            yhat = model.predict(_xy(test)[0])
            y = _xy(test)[1]
            local_resid = _xy(local)[1] - model.predict(_xy(local)[0])
            rows["pooled"].append(evaluate_intervals(y, yhat, pooled_q))
            yhat_off = apply_offset(yhat, local_resid)
            rows["offset"].append(evaluate_intervals(y, yhat_off, pooled_q))
            q_loc = local_margin(local_resid, alpha)
            rows["local_margin"].append(evaluate_intervals(y, yhat, q_loc))
        out[c] = {
            mode: {
                "coverage": float(np.mean([r["coverage"] for r in vals])),
                "width": float(np.mean([r["width"] for r in vals])),
                "mae": float(np.mean([r["mae"] for r in vals])),
            }
            for mode, vals in rows.items()
        }
    return out


def run_evidence(out_dir: Path | None = None, root: Path | None = None, use_fixture_if_needed: bool = True) -> dict:
    root = root or Path(__file__).resolve().parents[2]
    out_dir = Path(out_dir or (root / "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    raw = root / "data" / "raw"
    fixture = root / "data" / "fixtures" / "co2stop_units.csv"
    try:
        path = raw / "co2jrc_openformats.zip"
        from .data import download_zenodo, load_any, normalise_table

        if not path.exists():
            path = download_zenodo(raw)
        raw_df = normalise_table(load_any(path))
        source = "zenodo_co2stop"
        if len(analysis_set(raw_df)) < 50 and use_fixture_if_needed:
            raise RuntimeError(f"too few analysis rows after parse: {len(analysis_set(raw_df))}")
    except Exception as e:
        print("Using generated multi-country fixture (public-schema). Reason:", e)
        raw_df = make_fixture_like()
        source = "schema_compatible_fixture"
        fixture.parent.mkdir(parents=True, exist_ok=True)
        raw_df.to_csv(fixture, index=False)

    df0 = analysis_set(raw_df)
    df = add_log_features(df0)
    aud = audit_ratios(df0)
    a_sum = audit_summary(aud)

    ridge_rand = random_split_metrics(df, "ridge", seeds=10)
    boost_rand = random_split_metrics(df, "boosting", seeds=5)
    loco = leave_one_country_out(df, seeds=10)
    local = local_recalibration(df, draws=80)

    evidence = {
        "source": source,
        "doi": "10.5281/zenodo.15837736",
        "n_units_raw_positive_capacity": int((raw_df["capacity_mt"] > 0).sum()) if "capacity_mt" in raw_df else len(raw_df),
        "n_analysis_units": int(len(df)),
        "n_countries": int(df["country"].nunique()),
        "audit": a_sum,
        "ridge_random": ridge_rand,
        "boosting_random": boost_rand,
        "leave_one_country_out": loco,
        "local_recalibration": local,
    }
    (out_dir / "evidence.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")

    # figures
    _fig_audit(aud, fig_dir / "f3_audit_scatter.png")
    _fig_loco(loco, fig_dir / "f5_loco_coverage.png")
    _fig_local(local, fig_dir / "f7_local_margin.png")

    (out_dir / "EVIDENCE.md").write_text(_md(evidence), encoding="utf-8")
    print("Wrote", out_dir / "evidence.json")
    return evidence


def _fig_audit(aud: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(aud["recomputed_mt"], aud["capacity_mt"], s=12, alpha=0.6)
    lim = (1e-2, max(aud["capacity_mt"].max(), aud["recomputed_mt"].max()) * 1.2)
    ax.plot(lim, lim, "k--", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Recomputed Mt"); ax.set_ylabel("Reported Mt")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _fig_loco(loco: dict, path: Path) -> None:
    items = sorted(loco["by_country"].items(), key=lambda kv: kv[1]["coverage"])
    labels = [k for k, _ in items]
    vals = [v["coverage"] for _, v in items]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(len(labels)), vals)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.axhline(0.9, ls="--", color="gray")
    ax.set_ylabel("LOCO coverage")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _fig_local(local: dict, path: Path) -> None:
    countries = list(local)
    if not countries:
        return
    x = np.arange(len(countries))
    pooled = [local[c]["pooled"]["coverage"] for c in countries]
    offset = [local[c]["offset"]["coverage"] for c in countries]
    locm = [local[c]["local_margin"]["coverage"] for c in countries]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.25, pooled, 0.25, label="pooled")
    ax.bar(x, offset, 0.25, label="offset")
    ax.bar(x + 0.25, locm, 0.25, label="local margin")
    ax.set_xticks(x); ax.set_xticklabels(countries)
    ax.axhline(0.9, ls="--", color="gray")
    ax.legend(); ax.set_ylabel("Coverage")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _md(ev: dict) -> str:
    a = ev["audit"]
    r = ev["ridge_random"]
    loco = ev["leave_one_country_out"]
    worst = min(loco["by_country"].items(), key=lambda kv: kv[1]["coverage"]) if loco["by_country"] else ("?", {"coverage": None})
    return f"""# CO2Store real-data evidence

- **Data:** CO2StoP (doi:{ev['doi']}), source={ev['source']}
- **Analysis units:** {ev['n_analysis_units']} across {ev['n_countries']} countries
- **Audit:** median ratio={a['median_ratio']:.2f}; within 10%={a['within_10pct']:.2f}; within ×2={a['within_factor_2']:.2f} (n={a['n']})
- **Ridge random-split:** coverage={r['coverage']:.2f}, width={r['width']:.2f} decades, MAE={r['mae']:.2f}
- **Leave-one-country-out:** overall coverage={loco['overall_coverage']:.2f}; worst={worst[0]} ({worst[1]['coverage']})
- **Local recalibration:** see evidence.json (pooled vs offset vs local margin)
"""
