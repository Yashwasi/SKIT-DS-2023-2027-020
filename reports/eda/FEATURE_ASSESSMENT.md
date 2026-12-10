# Rain Drop Volume Prediction Using AI
## Feature Assessment Report

**Report Date:** 10 December 2026  
**Author:** Shekhar Dayama (`Shekhar0523`)  
**Metrics Source:** `reports/eda/metrics/correlations_overall.csv`, `ml_readiness_experiments.csv`, `condition_summary.csv`  

---

## 1. Feature Inventory (`RD1` Deduplicated Dataset)

| Feature | Role | Units / Type | Assessment Summary |
|---|---|---|---|
| `Diameter_mm` | Physical measurement | mm (`DOUBLE`) | **Deterministic parent of `Volume_mm3`**. Cannot be used as an independent ML predictor when `Volume_mm3` is the target. |
| `Velocity_m_s` | Physical measurement | m/s (`DOUBLE`) | **Independent physical feature**, but only weakly correlated with `Diameter_mm` (`r = 0.1933`) and `Volume_mm3` (`r = 0.0293`) due to canopy drip mixing. |
| `Volume_mm3` | Derived measurement | mm³ (`DOUBLE`) | **Exact cubic transformation of `Diameter_mm`** ($V = \frac{\pi}{6} D^3$; max residual $5.68 \times 10^{-14}\text{ mm}^3$). |
| `Condition` | Experimental metadata | `VARCHAR` (17 levels) | Encodes tree replicate (`Cedar1a/1b/1c`) and nominal simulation intensity (`015`–`100`). High Kruskal–Wallis separation ($H = 33,819$ on Velocity), but tied 1-to-1 to date. |
| `SourceFile` | Provenance identifier | `VARCHAR` (17 levels) | Exact 1-to-1 duplicate of `Condition` (`RD1_EachDrop[<Condition>].csv`); provides zero incremental information beyond `Condition`. |
| `DateTime` | Timestamp (1-s grid) | `TIMESTAMP` | Confined to `00:00:00–01:59:59` on 6 dates (`Jun 13–20, 2016`). Encodes experiment clock & run date; leaks `Condition` if used naively. |

---

## 2. Pairwise Feature Relationship Assessment

### 2.1 `Diameter_mm` vs. `Volume_mm3`
- **Full-Dataset Pearson `r`:** `+0.8000` | **Spearman `rho`:** `+1.0000` | **Log10–Log10 Pearson `r`:** `+1.0000`
- **Interpretation:** `Volume_mm3` is mathematically derived from `Diameter_mm` via the spherical volume equation $V = (\pi / 6) D^3$. Any model predicting `Volume_mm3` from `Diameter_mm` is approximating a closed-form cubic curve rather than learning an empirical relationship. Even so, histogram-binned tree models (`HistGradientBoostingRegressor` in `ml_readiness_experiments.csv`) suffer tail degradation (`R² = 0.8550`, `RMSE = 1.463 mm³`) on the extreme cubic tail (`77–476 mm³`) compared to the exact analytical formula (`R² = 1.0000`, `MAE = 4.9e-18 mm³`).

### 2.2 `Diameter_mm` vs. `Velocity_m_s`
- **Full-Dataset Pearson `r`:** `+0.1933` (`+0.1638` raw) | **Spearman `rho`:** `+0.1304`
- **Interpretation:** Under free-fall atmospheric conditions, terminal velocity increases monotonically with drop diameter (Atlas et al., 1973). Here, however, all 17 files represent **foliated cedar canopy throughfall** (`Foliated_Cedar*`). Large drops (`D > 2 mm`, and especially `4.5–6.5 mm`) include coalesced foliar drips falling from low branch height at sub-terminal speeds (`~1.5–3.5 m/s`, `visualizations/05_diameter_vs_velocity_density.png`). Consequently, velocity is **not a unique or monotonic proxy for diameter** across the dataset, and per-condition `r(D, V)` swings from `+0.6317` (`Cedar1c_015`) down to `-0.1327` (`Cedar1c_040`).

### 2.3 `Velocity_m_s` vs. `Volume_mm3`
- **Full-Dataset Pearson `r`:** `+0.0293` | **Spearman `rho`:** `+0.1304` | **Log10(Volume) vs Velocity `r`:** `+0.2392`
- **Quantitative Predictive Power Without `Diameter_mm` (`ml_readiness_experiments.csv`):**
  - `LinearRegression(Velocity -> Volume)`: **`R² = 0.00049`**, `MAE = 0.5532 mm³`, `RMSE = 3.8419 mm³`
  - `HistGradientBoosting(Velocity, Condition, Intensity, Hour -> Volume)`: **`R² = 0.00609`**, `MAE = 0.5576 mm³`, `RMSE = 3.8311 mm³`
  - `HistGradientBoosting(Velocity, Condition, Intensity, Hour -> Diameter)` (Random 80/20): **`R² = 0.1231`**, `MAE = 0.1373 mm`, `RMSE = 0.2974 mm`
  - `HistGradientBoosting(Velocity, Condition, Intensity, Hour -> Diameter)` (Temporal Split, Train `Jun 13–16`, Test `Jun 17 & 20`): **`R² = -0.0381`** (fails to beat mean baseline)

---

## 3. Feature Usefulness Verdict

1. **For Unsupervised Regime Discovery (Already Implemented in `src/models/`):** `(Diameter_mm, Velocity_m_s)` is scientifically valid and informative (`Volume_mm3` rightly excluded) because it separates fine fast throughfall drops from slow coalesced canopy drip drops. Log-scaling (`np.log1p` in `src/features/feature_engineering.py`) is strongly recommended before distance-based clustering due to `+8.60` diameter skewness.
2. **For Supervised Drop Volume Prediction:** If `Diameter_mm` is known, ML is unnecessary because $V = (\pi / 6) D^3$ is exact. If `Diameter_mm` is withheld, `Velocity_m_s` + metadata explain `< 1%` of `Volume_mm3` variance (`R² = 0.0061`) and only `~12.3%` of `Diameter_mm` variance within known conditions (`-3.8%` across unseen dates/intensities).
3. **For Macro-Scale Rainfall Intensity (`RD2` Dataset):** Aggregated 1-minute disdrometer features (`N`, `KE(J/m2)`, `D50`, diameter-bin counts `N-1.0..`, rain-bin rates `R-1.0..`) in `raindrop2.zip` hold strong physical relationships with `RainRate(mm/h)`—unlike individual drop `Velocity_m_s` alone.
