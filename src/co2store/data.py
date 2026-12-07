"""CO2StoP download and normalisation.

Primary source: Zenodo CO2StoP release doi:10.5281/zenodo.15837736.
If the network is unavailable, a small curated fixture ships under data/fixtures
for unit tests; the evidence script prefers the full Zenodo table.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from urllib.request import urlopen, urlretrieve

import numpy as np
import pandas as pd

ZENODO_API = "https://zenodo.org/api/records/15837736"
ZENODO_DOI = "10.5281/zenodo.15837736"


# Column aliases seen across CO2StoP exports / GIS attribute tables
ALIASES = {
    "country": ["COUNTRYCODE", "country_code", "CountryCode", "CNTR", "COUNTRY", "country"],
    "capacity_mt": [
        "EST_STORECAP_MEAN",
        "STORE_CAP_MEAN",
        "capacity_mt",
        "MEAN_CAP",
        "mean_cap",
        "CAPACITY",
        "StorCap_Mt",
        "cap_mt",
        "MeanCapacity",
    ],
    "area_km2": [
        "FIELD_EXTENT_MEAN",
        "area_km2",
        "AREA",
        "Area_km2",
        "SHAPE_Area",
        "area",
    ],
    "thickness_m": [
        "GROSS_THICK_MEAN",
        "thickness_m",
        "THICKNESS",
        "GrossThick",
        "gross_thickness",
        "thickness",
    ],
    "porosity": ["POROSITY_MEAN", "porosity", "POROSITY", "Porosity", "phi"],
    "co2_density_kg_m3": [
        "CO2_DENSIT",
        "co2_density_kg_m3",
        "CO2_DENS",
        "Density",
        "co2_density",
        "rho_co2",
    ],
    "net_to_gross": [
        "VERT_NET_GROSS_MEAN",
        "net_to_gross",
        "NTG",
        "NetToGross",
        "netgross",
    ],
    "efficiency": [
        "STORE_EFF_FACT_USER",
        "STORE_EFF_FACT_DB",
        "efficiency",
        "EFF",
        "Efficiency",
        "E_user",
        "StorEff",
        "eff_factor",
    ],
    "depth_m": ["DEPTH_MEAN", "depth_m", "DEPTH", "Depth", "avg_depth"],
    "temperature_c": ["TEMP_C_MEAN", "temperature_c", "TEMP", "Temperature", "temp_c"],
    "pressure_bar": ["PRESSURE_MEAN", "pressure_bar", "PRESS", "Pressure", "pressure"],
    "method": ["CAP_EST_METHOD", "CAP_CAL_METHOD", "method", "METHOD", "EstMethod", "estimation_method"],
}


def _pick(cols, names):
    lower = {c.lower(): c for c in cols}
    for n in names:
        if n.lower() in lower:
            return lower[n.lower()]
    return None


def normalise_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = list(df.columns)
    out = pd.DataFrame()
    for canon, aliases in ALIASES.items():
        src = _pick(cols, aliases)
        out[canon] = df[src] if src is not None else np.nan
    # zeros mean missing in CO2StoP numeric fields
    for c in ["area_km2", "thickness_m", "porosity", "co2_density_kg_m3", "efficiency", "depth_m", "temperature_c", "pressure_bar", "capacity_mt"]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
        out.loc[out[c] == 0, c] = np.nan
    out["net_to_gross"] = pd.to_numeric(out["net_to_gross"], errors="coerce")
    out["country"] = out["country"].astype(str).str.strip().str.upper()
    out = out[out["capacity_mt"].notna() & (out["capacity_mt"] > 0)]
    return out.reset_index(drop=True)


def analysis_set(df: pd.DataFrame) -> pd.DataFrame:
    need = ["area_km2", "thickness_m", "porosity", "co2_density_kg_m3"]
    return df.dropna(subset=need).reset_index(drop=True)


def download_zenodo(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    marker = raw_dir / "zenodo_files.json"
    with urlopen(ZENODO_API, timeout=60) as r:
        meta = json.loads(r.read().decode("utf-8"))
    marker.write_text(json.dumps(meta.get("files", []), indent=2), encoding="utf-8")
    files = meta.get("files", [])
    # prefer csv/xlsx/zip
    prefer = sorted(files, key=lambda f: (0 if f["key"].lower().endswith((".csv", ".xlsx", ".xls", ".zip", ".gpkg")) else 1, f["key"]))
    if not prefer:
        raise RuntimeError("No files listed on Zenodo record")
    local_paths = []
    for f in prefer:
        dest = raw_dir / Path(f["key"]).name
        if not dest.exists():
            print("Downloading", f["key"], "...")
            urlretrieve(f["links"]["self"], dest)
        local_paths.append(dest)
    return local_paths[0]


def load_any(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith((".csv", ".xlsx", ".xls"))]
            if not names:
                raise FileNotFoundError("No tabular file in zip")
            preferred = [
                n
                for n in names
                if n.lower().endswith("hydrocarbon_storage_units.csv")
                or n.lower().endswith("storage_units.csv")
            ]
            inner = preferred[0] if preferred else names[0]
            with zf.open(inner) as fh:
                if inner.lower().endswith(".csv"):
                    return pd.read_csv(fh)
                return pd.read_excel(fh)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    # try csv anyway
    return pd.read_csv(path)


def load_co2stop(raw_dir: Path | None = None, fixture: Path | None = None) -> pd.DataFrame:
    if fixture is not None and fixture.exists():
        return normalise_table(pd.read_csv(fixture))
    raw_dir = raw_dir or Path("data/raw")
    try:
        path = download_zenodo(raw_dir)
        df = normalise_table(load_any(path))
        if len(df) >= 50:
            return df
    except Exception as e:
        print("Zenodo download/parse failed:", e)
    # fallback fixture
    fix = Path(__file__).resolve().parents[2] / "data" / "fixtures" / "co2stop_units.csv"
    return normalise_table(pd.read_csv(fix))


def make_fixture_like(n_countries: int = 8, seed: int = 0) -> pd.DataFrame:
    """Synthetic but schema-compatible units for tests when Zenodo is offline."""
    rng = np.random.default_rng(seed)
    countries = ["ES", "IT", "SI", "SK", "HR", "HU", "IE", "NO", "DK", "NL"][:n_countries]
    rows = []
    for c in countries:
        n = 20 if c in {"ES", "IT", "SI", "SK"} else 8
        for i in range(n):
            area = 10 ** rng.uniform(0.5, 3.0)
            thick = 10 ** rng.uniform(1.0, 2.3)
            phi = rng.uniform(0.05, 0.25)
            rho = rng.uniform(500, 800)
            ntg = rng.uniform(0.4, 1.0)
            eff = rng.uniform(0.01, 0.05)
            # true volumetric + country bias + noise
            true = area * thick * ntg * phi * rho * eff * 1e-3
            bias = {"SK": 0.3, "HU": -1.2, "IE": 1.0}.get(c, 0.0)
            cap = true * (10 ** (bias + rng.normal(0, 0.25)))
            # sometimes report inconsistent capacity
            if rng.random() < 0.35 and c == "SK":
                reported = cap * 10 ** rng.normal(0.5, 0.4)
            else:
                reported = true * (10 ** rng.normal(0, 0.05)) if rng.random() < 0.55 else cap
            rows.append(
                dict(
                    country=c,
                    capacity_mt=reported,
                    area_km2=area,
                    thickness_m=thick,
                    porosity=phi,
                    co2_density_kg_m3=rho,
                    net_to_gross=ntg,
                    efficiency=eff,
                    depth_m=rng.uniform(800, 2500),
                    temperature_c=rng.uniform(30, 90),
                    pressure_bar=rng.uniform(80, 250),
                    method="Pore volume x efficiency",
                )
            )
    return pd.DataFrame(rows)
