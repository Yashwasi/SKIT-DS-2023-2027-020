# Rain Drop Volume Prediction Using AI
## Exploratory Data Analysis (EDA) Report

**Updated:** 10 December 2026  
**Author:** Shekhar Dayama (`Shekhar0523`)  
**Institution:** SKIT Jaipur (Batch 2027) | **Mentor:** Mr. Manish Bhardwaj  
**Analysis Pipeline:** `python -m src.eda.scientific_analysis` & `python -m src.eda.visualizations`  

---

## 1. Objective

This report documents the comprehensive Exploratory Data Analysis (EDA) of the Rain Drop Volume Prediction dataset (`RD1`), evaluating the complete **12,461,324-record deduplicated dataset** (`raindrop_volume_deduplicated.csv`) alongside its **13,830,190-record raw master source** (`raindrop_volume_dataset.csv`). It replaces preliminary sample-only notes with verified full-population statistics, distribution shape diagnostics, condition-level breakdowns, temporal coverage mapping, and visualization references.

---

## 2. Dataset Overview

| Attribute | Raw Master Dataset | Deduplicated Dataset |
|---|---|---|
| **File** | `raindrop_volume_processed/raindrop_volume_dataset.csv` | `raindrop_volume_processed/raindrop_volume_deduplicated.csv` |
| **Total Records** | 13,830,190 | 12,461,324 |
| **Exact Duplicate Rows Removed** | — | 1,368,866 (9.8977%) |
| **Columns** | 6 | 6 |
| **Distinct `Condition` Labels** | 17 | 17 |
| **Distinct `SourceFile` Entries** | 17 | 17 |
| **Observation Date Range** | 2016-06-13 to 2016-06-20 (6 active dates) | 2016-06-13 to 2016-06-20 (6 active dates) |
| **Active Hours of Day** | `00` and `01` only (00:00:00 – 01:59:59) | `00` and `01` only (00:00:00 – 01:59:59) |

### Schema & Physical Interpretation

| Column | DuckDB Type | Unit | Physical Interpretation |
|---|---|---|---|
| `DateTime` | `TIMESTAMP` | `YYYY-MM-DD HH:MM:SS` | 1-second timestamp of disdrometer drop detection |
| `Diameter_mm` | `DOUBLE` | mm | Equivalent spherical raindrop diameter |
| `Velocity_m_s` | `DOUBLE` | m/s | Measured vertical fall velocity |
| `Volume_mm3` | `DOUBLE` | mm³ | Spherical drop volume derived as $(\pi / 6) \cdot D^3$ |
| `Condition` | `VARCHAR` | categorical | Canopy + replicate + simulated rainfall intensity (`Foliated_Cedar{1a,1b,1c}_{015..100}`) |
| `SourceFile` | `VARCHAR` | categorical | Source CSV identifier (`RD1_EachDrop[<Condition>].csv`) |

---

## 3. Full-Dataset Descriptive Statistics (`N = 12,461,324`)

| Feature | Mean | Median (P50) | Std. Dev. | CV | MAD | Min | Max | Skewness | Excess Kurtosis |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Diameter_mm` | 0.767882 | 0.700000 | 0.315067 | 0.4103 | 0.091000 | 0.520000 | 9.689000 | +8.6050 | +109.8955 |
| `Velocity_m_s` | 2.311720 | 2.021000 | 1.040023 | 0.4499 | 0.607000 | 1.000000 | 11.999000 | +1.2117 | +1.8907 |
| `Volume_mm3` | 0.497723 | 0.179594 | 3.963808 | 7.9639 | 0.066497 | 0.073622 | 476.250550 | +21.3683 | +574.1459 |

### Full-Dataset Percentile Distribution

| Feature | P01 | P05 | P10 | P25 (Q1) | P50 (Median) | P75 (Q3) | P90 | P95 | P99 | P99.9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Diameter_mm` | 0.541 | 0.562 | 0.579 | 0.624 | 0.700 | 0.825 | 0.981 | 1.125 | 1.697 | 5.287 |
| `Velocity_m_s` | 1.023 | 1.114 | 1.215 | 1.528 | 2.021 | 2.920 | 3.829 | 4.240 | 5.436 | 7.345 |
| `Volume_mm3` | 0.0829 | 0.0929 | 0.1016 | 0.1272 | 0.1796 | 0.2940 | 0.4943 | 0.7455 | 2.5588 | 77.3796 |

### Distributional Interpretation
1. **Severe Right Skewness in Diameter & Volume:** 90% of all drops have `Diameter_mm <= 0.981 mm` and `Volume_mm3 <= 0.494 mm³`, yet the top 0.1% (`>= 5.287 mm`, `>= 77.38 mm³`) stretches up to `9.689 mm` (`476.25 mm³`). Consequently, `Volume_mm3` has a Coefficient of Variation (`CV = 7.96`) and Excess Kurtosis (`+574.15`).
2. **Secondary Canopy-Drip Mode:** Log-log diameter histograms (`visualizations/01_diameter_distribution.png`) reveal a distinct secondary hump around `4.5–6.0 mm`. As confirmed by `visualizations/05_diameter_vs_velocity_density.png`, these large drops fall at `~1.5–3.5 m/s`—well below the Atlas et al. (1973) free-fall terminal velocity curve (`~9.0–9.4 m/s`)—consistent with **foliage-intercepted water pooling and dripping from cedar branches/needles**.

---

## 4. Condition-Level Breakdown (All 17 Conditions)

| Condition | Records | Share (%) | Diam Mean (mm) | Diam Median (mm) | Diam Max (mm) | Vel Mean (m/s) | Vel Median (m/s) | Vol Mean (mm³) | Pearson r(D, V) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Foliated_Cedar1c_040` | 1,751,358 | 14.05% | 0.7299 | 0.700 | 7.656 | 1.9585 | 1.742 | 0.2798 | -0.1327 |
| `Foliated_Cedar1a_040` | 1,622,328 | 13.02% | 0.7394 | 0.695 | 7.786 | 1.8994 | 1.669 | 0.4231 | -0.0612 |
| `Foliated_Cedar1c_100` | 1,531,525 | 12.29% | 0.8089 | 0.745 | 6.544 | 2.5774 | 2.322 | 0.3762 | +0.3400 |
| `Foliated_Cedar1a_100` | 1,353,389 | 10.86% | 0.8056 | 0.723 | 7.947 | 2.4657 | 2.212 | 0.4893 | +0.3019 |
| `Foliated_Cedar1b_100` | 1,283,122 | 10.30% | 0.8154 | 0.725 | 9.689 | 2.4189 | 2.165 | 0.9663 | +0.0632 |
| `Foliated_Cedar1c_030` | 772,491 | 6.20% | 0.7189 | 0.685 | 6.589 | 2.1813 | 1.982 | 0.2633 | +0.1968 |
| `Foliated_Cedar1b_040` | 740,619 | 5.94% | 0.7206 | 0.661 | 8.754 | 2.1119 | 1.878 | 0.5768 | +0.0367 |
| `Foliated_Cedar1c_050` | 732,655 | 5.88% | 0.7729 | 0.672 | 6.728 | 2.6358 | 2.232 | 0.3939 | +0.5015 |
| `Foliated_Cedar1a_030` | 592,839 | 4.76% | 0.7384 | 0.707 | 9.539 | 2.3102 | 2.186 | 0.3529 | +0.1913 |
| `Foliated_Cedar1a_050` | 577,778 | 4.64% | 0.7810 | 0.669 | 6.647 | 2.5336 | 2.143 | 0.5044 | +0.4377 |
| `Foliated_Cedar1b_050` | 544,004 | 4.37% | 0.7974 | 0.669 | 9.491 | 2.5887 | 2.218 | 1.1530 | +0.1744 |
| `Foliated_Cedar1b_020` | 326,295 | 2.62% | 0.7348 | 0.687 | 7.880 | 2.5251 | 2.394 | 0.4327 | +0.0911 |
| `Foliated_Cedar1b_030` | 303,831 | 2.44% | 0.7426 | 0.672 | 7.481 | 2.2267 | 2.059 | 0.5941 | +0.1268 |
| `Foliated_Cedar1a_015` | 129,948 | 1.04% | 0.8503 | 0.812 | 6.139 | 2.8829 | 2.787 | 0.6602 | +0.3426 |
| `Foliated_Cedar1c_015` | 108,814 | 0.87% | 0.7864 | 0.726 | 4.108 | 2.7181 | 2.560 | 0.3169 | +0.6317 |
| `Foliated_Cedar1c_020` | 45,213 | 0.36% | 0.8433 | 0.816 | 4.883 | 4.2171 | 4.173 | 0.4256 | +0.0810 |
| `Foliated_Cedar1b_015` | 45,115 | 0.36% | 0.8436 | 0.740 | 7.146 | 2.7456 | 2.563 | 0.8728 | +0.2302 |

Note: `Foliated_Cedar1a_020` is absent from RD1 (`17` conditions present instead of `3 x 6 = 18`).

---

## 5. Temporal Coverage & Experimental Schedule

| Date | Records | Intensity Run | Conditions Active | Active Window | Active Minutes |
|---|---:|---|---|---|---:|
| `2016-06-13` | 1,669,161 | `030` mm/h | `Cedar1a, 1b, 1c` | `00:00:00 – 01:59:59` | 120 |
| `2016-06-14` | 4,114,305 | `040` mm/h | `Cedar1a, 1b, 1c` | `00:00:00 – 01:59:59` | 120 |
| `2016-06-15` | 283,877 | `015` mm/h | `Cedar1a, 1b, 1c` | `00:00:00 – 01:59:59` | 120 |
| `2016-06-16` | 1,854,437 | `050` mm/h | `Cedar1a, 1b, 1c` | `00:00:00 – 01:29:59` | 90 (early cutoff) |
| `2016-06-17` | 4,168,036 | `100` mm/h | `Cedar1a, 1b, 1c` | `00:00:00 – 01:29:59` | 90 (early cutoff) |
| `2016-06-18 – 2016-06-19` | 0 | — | None | Missing 2-day gap | 0 |
| `2016-06-20` | 371,508 | `020` mm/h | `Cedar1b, 1c` only | `00:00:00 – 01:48:58` (`1b`), `01:59:59` (`1c`) | 108 / 120 |

**Critical Temporal Finding:** All `12,461,324` timestamps fall exclusively within `Hour 00` (`7,271,684` rows) and `Hour 01` (`5,189,640` rows). `DateTime` encodes **elapsed experiment duration** (`0–120 min`) per simulated intensity date—not a natural 24-hour diurnal rainfall cycle.

---

## 6. Visualizations Index (`reports/eda/visualizations/`)

1. `01_diameter_distribution.png` — Linear body & log-log tail distribution of `Diameter_mm`.
2. `02_velocity_distribution.png` — Velocity histogram + KDE with IQR and free-fall terminal velocity ceiling.
3. `03_volume_distribution_log.png` — `log10(Volume_mm3)` histogram and cumulative percentile tail curve.
4. `04_feature_boxplots.png` — Comparative spread and outlier tails across all three physical measurements.
5. `05_diameter_vs_velocity_density.png` — 2D log-density hexbin vs Atlas et al. (1973) terminal velocity benchmark.
6. `06_feature_vs_volume_relationships.png` — Cubic formula identity `V = (pi/6)D^3` vs `Velocity_m_s` scatter.
7. `07_correlation_heatmaps.png` — Full-dataset Pearson and Spearman correlation matrices.
8. `08_condition_comparison.png` — Condition-stratified means, medians, and correlation heterogeneity.
9. `09_temporal_coverage_profile.png` — Daily counts, 2-day gap, and 90-minute early cutoffs.
10. `10_outlier_diagnostics.png` — IQR vs Z-score vs Modified Z-score rates and physical tail breakdown.

---

## 7. Related Detailed Reports

- [DATA_QUALITY_REPORT.md](DATA_QUALITY_REPORT.md) — Raw vs deduplicated audit, schema, formula verification, and outlier classification.
- [STATISTICAL_ANALYSIS.md](STATISTICAL_ANALYSIS.md) — Skewness, kurtosis, Pearson vs Spearman correlations, and non-parametric significance tests.
- [FEATURE_ASSESSMENT.md](FEATURE_ASSESSMENT.md) — Predictive signal evaluation, geometric leakage proof, and condition effects.
- [ML_READINESS_REPORT.md](ML_READINESS_REPORT.md) — Supervised/unsupervised task suitability and 1–3 day rainfall forecasting gap analysis.
- [NEXT_STEPS.md](NEXT_STEPS.md) — Recommended engineering and research roadmap.
