"""Volumetric recomputation audit of reported CO2StoP capacities."""
from __future__ import annotations

import numpy as np
import pandas as pd

# M = A * h * r * phi * rho * E  with unit conversion to Mt
# A km^2, h m, phi -, rho kg/m3, E -, r -
# 1 km^2 * 1 m * 1000 kg/m3 = 1e6 m3 * 1000 kg = 1e9 kg = 1 Mt when E=r=phi=1? 
# Actually: A[km^2]*1e6 m2/km2 * h[m] * phi * r * rho[kg/m3] * E / 1e9 = Mt
# => A * h * phi * r * rho * E * 1e6 / 1e9 = A*h*phi*r*rho*E * 1e-3


def recompute_capacity_mt(df: pd.DataFrame) -> pd.Series:
    A = df["area_km2"].astype(float)
    h = df["thickness_m"].astype(float)
    r = df["net_to_gross"].fillna(1.0).astype(float)
    # net-to-gross sometimes stored as percent
    r = r.where(r <= 1.5, r / 100.0)
    phi = df["porosity"].astype(float)
    phi = phi.where(phi <= 1.5, phi / 100.0)
    rho = df["co2_density_kg_m3"].astype(float)
    E = df["efficiency"].astype(float)
    # CO2StoP efficiency is often percent (e.g. 20 → 0.20)
    E = E.where(E <= 1.5, E / 100.0)
    return A * h * r * phi * rho * E * 1e-3


def audit_ratios(df: pd.DataFrame) -> pd.DataFrame:
    sub = df.dropna(subset=["efficiency", "area_km2", "thickness_m", "porosity", "co2_density_kg_m3"]).copy()
    sub["recomputed_mt"] = recompute_capacity_mt(sub)
    sub["ratio"] = sub["capacity_mt"] / sub["recomputed_mt"]
    sub["log10_ratio"] = np.log10(sub["ratio"].clip(lower=1e-12))
    return sub


def audit_summary(aud: pd.DataFrame) -> dict:
    q = aud["ratio"].to_numpy()
    return {
        "n": int(len(aud)),
        "median_ratio": float(np.median(q)),
        "within_10pct": float(np.mean(np.abs(np.log10(q)) <= np.log10(1.1))),
        "within_factor_2": float(np.mean((q >= 0.5) & (q <= 2.0))),
        "sd_log10_ratio": float(np.std(np.log10(q))),
    }
