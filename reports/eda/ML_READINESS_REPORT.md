# Rain Drop Volume Prediction Using AI
## Machine Learning Readiness & Forecasting Feasibility Report

**Report Date:** 10 December 2026  
**Author:** Shekhar Dayama (`Shekhar0523`)  
**Evidence Sources:** `reports/eda/metrics/*`, `reports/raindrop2_analysis/*`, `reports/model_evaluation/Scientific_ML_Validity_Audit.md`, `src/train_models.py`, `src/models/*`  

---

## 1. Executive Summary

This report rigorously evaluates whether the available datasets are scientifically suitable for supervised machine learning and multi-day rainfall forecasting **before** committing to further model training.

**Core Verdict:**
1. **Individual Raindrop Volume Prediction (`RD1`):** **NOT suitable as a standalone supervised ML task** when `Diameter_mm` is an input (trivial deterministic identity $V = \frac{\pi}{6} D^3$), and **lacks sufficient predictive signal** when `Diameter_mm` is excluded (`R² = 0.0061` for Volume; `R² = -0.0381` temporally for Diameter).
2. **Unsupervised Canopy-Drop Characterization (`RD1`):** **Scientifically valid and ready** (e.g., separating free-fall throughfall vs. slow canopy drip using `(Diameter_mm, Velocity_m_s)`).
3. **1-Minute Rainfall Intensity Estimation (`RD2`):** **Partially ready as a short-horizon (1-minute) diagnostic**, though group-split validation shows Random Forest still struggles to beat a persistence baseline (`RainRate(t+1) ≈ RainRate(t)`) across unseen conditions due to 90-minute sensor shutdown artifacts and distribution shift.
4. **1–3 Day Weather / Rainfall Forecasting (Broader Goal):** **NOT READY — Blocked by Missing Meteorological Data & Temporal Span.** Neither `RD1` nor `RD2` contains atmospheric predictors or multi-season natural weather time series.

---

## 2. Six-Point Scientific Readiness Audit (`RD1`)

| Readiness Criterion | Assessment | Empirical Evidence |
|---|---|---|
| **1. Target Scientific Meaningfulness** | **Fails for `Volume_mm3` given `Diameter_mm`** | `Volume_mm3 = (pi/6) * Diameter_mm^3` with max absolute error `5.68e-14 mm³` across all 12,461,324 rows. Predicting `Volume_mm3` from `Diameter_mm` is formula recovery, not AI discovery. |
| **2. Feature Predictive Information** | **Insufficient without `Diameter_mm`** | `Velocity_m_s` + `Condition` + `Intensity_Code` + `Hour` achieve `R² = 0.0061` on `Volume_mm3` and `R² = 0.1231` (random) / `-0.0381` (temporal) on `Diameter_mm`. |
| **3. Data Leakage Risks** | **High if unguarded** | (a) `Diameter_mm` deterministically leaks `Volume_mm3`. (b) `Date` and `Condition` are 1-to-1 coupled per simulation intensity (`Jun 13 = 030`, `Jun 14 = 040`, etc.). (c) `SourceFile` duplicates `Condition`. (d) `train_models.py` uses random 80/20 split on first 30k rows (`nrows=30_000`), causing both head-sampling bias and same-second neighbor leakage. |
| **4. Temporal Coverage Sufficiency** | **Severely insufficient for forecasting** | Spans only **6 active days** (`2016-06-13` to `2016-06-20`, missing `Jun 18–19`), exclusively during **`00:00–01:59`** (90–120 min controlled simulation runs per day), not natural weather evolution. |
| **5. Supervised Learning Suitability** | **Unsuitable for Volume; viable only for regime classification or physics-informed modeling** | Supervised regression on `RD1` either memorizes $\pi D^3/6$ (`train_models.py`) or yields near-zero $R^2$ without `Diameter_mm`. |
| **6. Valid Evaluation Strategy** | **Must use Condition/Group-wise or Time-Blocked splits** | Random row splits leak neighboring 1-second drops from the same experiment (`113 drops/sec` average). Evaluation must group by `Condition` (leave-one-tree-or-intensity-out) or block strictly by elapsed experiment minute. |

---

## 3. Clear Distinction Across Three Problem Formulations

| Problem Type | Target & Horizon | Available Data in Repo | Actual Feasibility & Evidence |
|---|---|---|---|
| **A. Individual Raindrop Volume Prediction** | Predict drop `Volume_mm3` (mm³) for single drop | `RD1` (`12.46M` drops) | **Deterministic geometry** if `Diameter_mm` is given; **unpredictable** (`R² = 0.0061`) from `Velocity_m_s` + metadata alone due to canopy drip confounding. |
| **B. Short-Term Rainfall Intensity Estimation (1-min)** | Predict `RainRate(t+1 min)` (mm/h) | `RD2` (`raindrop2.zip`, `182` files, `21,840` rows) | **Tested in `reports/raindrop2_analysis/`**: Same-minute predictors (`Rain(mm)`, `KE`) leak current intensity; for next-minute forecasting under group split (`foliage_performance.csv`), RF MAE (`8.34 mm/h` Foliated, `6.13 mm/h` Unfoliated) **underperformed** persistence baseline (`5.99` and `5.67 mm/h`). Also affected by forced 90-min shutdowns to `0.0 mm/h`. |
| **C. Multi-Day Rainfall Forecasting (1–3 Days Ahead)** | Predict daily/hourly rainfall occurrence & intensity (`t + 24h` to `t + 72h`) | **None in `RD1` or `RD2`** | **Impossible with current data alone.** Controlled 2-hour simulated cedar experiments from June 2016 contain zero synoptic meteorology and zero multi-month/multi-year observations. |

---

## 4. Missing Data Requirements for 1–3 Day Rainfall Forecasting

To legitimately pursue **1–3 day rainfall intensity forecasting**, the following external datasets and engineering inputs are mandatory:
1. **Multi-Year Continuous Local Weather Time Series (≥ 2–5 years, hourly/daily):** Surface precipitation (mm/h), temperature, relative humidity, dew-point depression, barometric pressure & pressure tendency ($\Delta P / \Delta t$), wind speed/direction, and cloud cover (e.g., IMD / NOAA / ERA5 reanalysis for Jaipur or target station).
2. **Atmospheric / Synoptic Predictors:** Convective Available Potential Energy (CAPE), precipitable water (TCWV), 500/850 hPa geopotential height & moisture flux, or NWP ensemble outputs (GFS/ECMWF).
3. **Proper Time-Series Validation:** Rolling-origin / walk-forward cross-validation (`TimeSeriesSplit` with embargo gap) evaluated via skill scores against climatology and persistence baselines.

---

## 5. Final Readiness Conclusion

- **Note on Existing November Audit:** These full-population (`12.46M`) and stratified (`204k`) findings reinforce and extend the team's 19 November 2026 `reports/model_evaluation/Scientific_ML_Validity_Audit.md` (which tested 30,000 sequential rows and also concluded that `Volume_mm3` from `Diameter_mm` is a deterministic formula benchmark rather than an independent discovery task).
- **Do NOT train new supervised `Diameter -> Volume` regression models** on `RD1` solely to report inflated $R^2 \approx 1.0$ accuracy—doing so is scientifically indefensible without disclosing the deterministic identity.
- **Proceed instead with:** (1) transparent documentation of `RD1` physical drop regimes and clustering, (2) fixing sampling/path bugs in existing scripts, (3) building the **interactive EDA & diagnostic dashboard** (Shekhar Dayama's Responsibility #10) that surfaces quality, statistics, canopy-drip physics, and ML-readiness insights interactively, and (4) scoping external meteorological data (ERA5 / IMD) if 1–3 day forecasting remains a Phase-2 deliverable.
