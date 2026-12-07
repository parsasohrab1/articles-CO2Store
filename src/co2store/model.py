"""Screening models for log10 capacity."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "log_area",
    "log_thickness",
    "log_porosity",
    "log_density",
    "net_to_gross",
    "depth_m",
    "temperature_c",
    "pressure_bar",
]


def add_log_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_area"] = np.log10(out["area_km2"].clip(lower=1e-12))
    out["log_thickness"] = np.log10(out["thickness_m"].clip(lower=1e-12))
    out["log_porosity"] = np.log10(out["porosity"].clip(lower=1e-12))
    out["log_density"] = np.log10(out["co2_density_kg_m3"].clip(lower=1e-12))
    out["y"] = np.log10(out["capacity_mt"].clip(lower=1e-12))
    return out


def make_ridge() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=1.0)),
        ]
    )


def make_boosting() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=150, learning_rate=0.05, max_depth=3, random_state=0
    )


def fit_predict(model, X_fit, y_fit, X_pred):
    model.fit(X_fit, y_fit)
    return model.predict(X_pred)
