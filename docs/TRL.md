# TRL assessment (evidence-based)

**Level reached: TRL 5** — relevant-environment validation on the public European
**CO2StoP** storage-unit compilation (Zenodo doi:10.5281/zenodo.15837736): 191 analysis
units across 17 countries, volumetric audit, leave-one-country-out conformal coverage,
and local margin vs offset recalibration (`outputs/evidence.json`, source=`zenodo_co2stop`).

## Evidence

| Component | Module | Validated against |
|---|---|---|
| Volumetric recomputation audit | `audit.py` | 184 units with efficiency; ~50.5% within 10% |
| Ridge / boosting screening | `model.py` | random-split coverage ≈0.92, width ≈2.14 decades |
| Leave-one-country-out conformal | `evidence.py` | overall coverage ≈0.87; worst HU ≈0.04 |
| Local offset vs local margin | `local_cal.py` | eligible countries restore ~nominal coverage with local margins |
| CI | `tests/` | fixture + method tests on every push |

Reproduce: `python scripts/download_co2stop.py && python scripts/run_evidence.py`.

## Why TRL 5 (not 6+)

Open multi-country assessment database and cross-jurisdiction shift protocol are exercised.
Not yet embedded in an operator GIS screening workflow with sign-off.

## Remediations vs ADVEI-D-26-14033

- Host: **International Journal of Greenhouse Gas Control**.
- Affiliation: Petro Pala Toos, Tehran, Iran.
- Novelty depth: audit metrics + LOCO + local margin vs offset.
