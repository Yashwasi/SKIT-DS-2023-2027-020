# Rain Drop Volume Prediction Using AI
## Recommended Next Steps & Roadmap

**Report Date:** 10 December 2026  
**Author:** Shekhar Dayama (`Shekhar0523`)  

---

## 1. Completed Scientific Foundation (As of 10 December 2026)

- Full-population audit (`13,830,190` raw / `12,461,324` deduplicated records) completed reproducibly via DuckDB (`src/eda/scientific_analysis.py`).
- All quality, descriptive, percentile, skewness/kurtosis, correlation (Pearson & Spearman), outlier (IQR, Z-score, Modified Z-score, physical bounds), temporal, and ML-readiness metrics generated and documented in `reports/eda/`.
- 10 publication-grade diagnostic visualizations generated in `reports/eda/visualizations/`.

---

## 2. Immediate Engineering Priorities (Short-Term)

1. **Interactive Dashboard Development & Testing (Shekhar Dayama — Responsibility #10):**
   - Build a clean, lightweight dashboard (e.g., Streamlit or FastAPI + HTML/Plotly consuming `reports/eda/metrics/*.csv` and `reports/eda/visualizations/*.png`) allowing the project mentor and evaluators to interactively explore:
     - Raw vs. Deduplicated quality summary & `Condition` filters.
     - Diameter/Velocity/Volume distributions, percentiles, and canopy-drip vs. Atlas terminal-velocity scatter overlay.
     - Temporal coverage (`2016-06-13` to `2016-06-20`) and ML-readiness diagnostics.
   - Add automated pytest smoke tests for dashboard/API endpoints and `src/eda/` helpers.
2. **Fix Remaining Legacy Script Defects (With Team Coordination):**
   - Standardize dataset paths across root `analyze_*.py` / `check_*.py` scripts and `src/cluster_model.py` (pointing to `raindrop_volume_processed/` instead of `data/`).
   - Add `parallel=false` to any remaining DuckDB `read_csv_auto()` calls so they run on DuckDB 2.0.0+.
   - Replace sequential `nrows=...` head-sampling in `src/features/feature_engineering.py`, `src/cluster_model.py`, `src/models/cluster_analysis.py`, and `src/train_models.py` with stratified sampling across all 17 `Condition`s.
3. **Sync `requirements.txt` & Virtual Environment:**
   - Install or verify optional runtime dependencies (`xgboost`, `torch`, `fastapi`, `uvicorn`, `streamlit`, `pytest`) in `.venv` before finalizing API and dashboard integration tests.

---

## 3. Research & Modeling Priorities (Next Development Phase)

1. **Canopy-Drip vs. Free-Fall Drop Regime Classification (RD1):**
   - Frame an interpretable unsupervised/semi-supervised model using `log1p(Diameter_mm)` and `Velocity_m_s` (comparing against the Atlas et al. 1973 free-fall terminal velocity curve) to quantify the fraction of **foliar drip coalescence** across tree replicates (`Cedar1a`, `1b`, `1c`) and intensities (`015–100`).
2. **RD2 Short-Term Rain-Rate Modeling Clean-Up:**
   - Filter out known `90-minute` forced sensor shutdown rows (`all_conditions_shutdown.csv`) before training `RD2` next-minute models, and benchmark Gradient Boosting / Ridge / Persistence baselines under strict Leave-One-Condition-Out cross-validation.
3. **1–3 Day Rainfall Forecasting (If Pursued for Final Submission):**
   - Acquire multi-year daily/hourly meteorological data (e.g., IMD / Open-Meteo / ERA5 historical archive for Jaipur) with humidity, pressure, temperature, wind, and precipitation lags.
   - Clearly separate **disdrometer microphysics analysis (`RD1`/`RD2`)** from **macro-scale weather forecasting** in the final B.Tech project dissertation.
