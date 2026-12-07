# CO2Store

Audit and **conformal screening intervals** for saline-aquifer CO2 storage capacity
estimates in the open European **CO2StoP** database, with leave-one-country-out
coverage tests and local margin / offset recalibration.

**Author:** Mohammad Parsa Sohrabi · Petro Pala Toos, Tehran, Iran ·
oil.ms.sohrabi@gmail.com

## Install

```bash
pip install -e ".[dev]"
```

## Reproduce

```bash
python scripts/download_co2stop.py
python scripts/run_evidence.py
pytest -q
```

Data: CO2 Storage Potentials for Europe (CO2StoP), Zenodo
doi:10.5281/zenodo.15837736.

## Journal host

Rejected at Advanced Engineering Informatics (ADVEI-D-26-14033).
Pack host: **International Journal of Greenhouse Gas Control**.
