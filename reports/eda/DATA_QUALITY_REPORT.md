# Rain Drop Volume Prediction Using AI
## Dataset Quality & Integrity Assessment Report

**Report Date:** 10 December 2026  
**Author:** Shekhar Dayama (`Shekhar0523`)  
**Metrics Source:** `reports/eda/metrics/quality_summary.csv`, `raw_vs_dedup_comparison.csv`, `source_file_audit.csv`, `outliers_iqr_zscore.csv`, `outliers_by_condition.csv`  

---

## 1. Executive Summary

A full-population audit of both the **13,830,190-row raw master archive** (`raindrop_volume_dataset.csv`) and the **12,461,324-row deduplicated dataset** (`raindrop_volume_deduplicated.csv`) confirms that the deduplicated dataset has **zero NULL/NaN/Inf values**, **zero non-positive physical measurements**, **zero remaining exact duplicate rows**, **100% `Condition`–`SourceFile` consistency**, and **exact agreement (`max error = 5.68e-14 mm³`) with the spherical volume formula**. However, important structural nuances—specifically **coincident same-second drop timestamps**, **run-dependent duplicate concentration (0.32% to 12.94%)**, **missing condition `Foliated_Cedar1a_020`**, and **90-minute early cutoffs**—must be accounted for in downstream modeling.

---

## 2. Raw vs. Deduplicated Integrity Comparison

| Metric | Raw Master Dataset | Deduplicated Dataset | Delta / Status |
|---|---:|---:|---|
| Total Rows | 13,830,190 | 12,461,324 | -1,368,866 exact duplicates (-9.8977%) |
| Unique `Condition` Values | 17 | 17 | Preserved |
| Unique `SourceFile` Values | 17 | 17 | Preserved |
| `Diameter_mm` Range | 0.520 – 9.689 mm | 0.520 – 9.689 mm | Unchanged |
| `Velocity_m_s` Range | 1.000 – 11.999 m/s | 1.000 – 11.999 m/s | Unchanged |
| `Volume_mm3` Range | 0.073622 – 476.250550 mm³ | 0.073622 – 476.250550 mm³ | Unchanged |
| Pearson `r(Diameter, Velocity)` | 0.1637859 | 0.1933066 | +0.0295207 shift after deduplication |
| Pearson `r(Diameter, Volume)` | 0.7935516 | 0.7999667 | +0.0064152 shift after deduplication |
| Pearson `r(Velocity, Volume)` | 0.0255391 | 0.0292907 | +0.0037516 shift after deduplication |

### Why Deduplication Changed Correlation (`0.1638` → `0.1933`)
Inspection of `source_file_audit.csv` shows that duplicate rates were highly uneven across conditions:

| Condition | Raw Rows | Deduplicated Rows | Duplicates Removed | Duplicate Rate (%) |
|---|---:|---:|---:|---:|
| `Foliated_Cedar1c_040` | 2,011,726 | 1,751,358 | 260,368 | 12.94% |
| `Foliated_Cedar1a_040` | 1,832,766 | 1,622,328 | 210,438 | 11.48% |
| `Foliated_Cedar1c_030` | 870,351 | 772,491 | 97,860 | 11.24% |
| `Foliated_Cedar1a_100` | 1,502,647 | 1,353,389 | 149,258 | 9.93% |
| `Foliated_Cedar1b_040` | 821,639 | 740,619 | 81,020 | 9.86% |
| `Foliated_Cedar1b_100` | 1,423,216 | 1,283,122 | 140,094 | 9.84% |
| `Foliated_Cedar1c_020` | 45,407 | 45,213 | 194 | 0.43% |
| `Foliated_Cedar1b_015` | 45,260 | 45,115 | 145 | 0.32% |

High-volume `040` runs (`1c_040` and `1a_040`, which exhibit *negative* Diameter–Velocity correlation) had the highest exact-duplicate proportions (11.48%–12.94%). Note that because disdrometers log timestamps at **1-second resolution** (`DateTime`) and discretize `Diameter_mm` (0.001 mm) and `Velocity_m_s` (0.001 m/s), high drop counts per second can produce natural collisions of `(DateTime, Diameter_mm, Velocity_m_s)` in addition to any logging repetition. Across the deduplicated dataset, there are **110,239 distinct `(DateTime, Condition)` pairs**, meaning **12,351,085 rows share a 1-second timestamp** with other distinct drops in the same condition (~113 drops/second on average).

---

## 3. Schema, Missingness, Validity & Integrity Checks (`N = 12,461,324`)

| Quality Check | Result | Status |
|---|---:|---|
| Total Deduplicated Rows | 12,461,324 | Verified |
| Exact Duplicate Rows Remaining | 0 | Pass |
| `NULL` in `DateTime` | 0 | Pass |
| `NULL` / `NaN` / `Inf` in `Diameter_mm` | 0 | Pass |
| `NULL` / `NaN` / `Inf` in `Velocity_m_s` | 0 | Pass |
| `NULL` / `NaN` / `Inf` in `Volume_mm3` | 0 | Pass |
| `NULL` / Blank `Condition` | 0 | Pass |
| `NULL` / Blank `SourceFile` | 0 | Pass |
| Non-Positive Physical Rows (`<= 0`) | 0 | Pass |
| `Condition` ↔ `SourceFile` Naming Mismatches | 0 | Pass |
| Max `Volume_mm3` Formula Error (`|V - (pi/6)D^3|`) | `5.684e-14 mm³` | Machine-precision exact |
| Mean `Volume_mm3` Formula Error | `4.897e-18 mm³` | Machine-precision exact |
| Formula Errors `> 1e-9 mm³` | 0 | Pass |

**Type Verification:** `DateTime` (`TIMESTAMP`), `Diameter_mm` (`DOUBLE`), `Velocity_m_s` (`DOUBLE`), `Volume_mm3` (`DOUBLE`), `Condition` (`VARCHAR`), `SourceFile` (`VARCHAR`).

---

## 4. Outlier Audit: Statistical Flagging vs. Physical Validity

Because `Diameter_mm` (skewness `+8.60`) and `Volume_mm3` (skewness `+21.37`) are heavily right-skewed, classical symmetric rules flag substantial fractions of valid small-to-medium drops:

| Feature | IQR 1.5x Bounds | IQR 1.5x Flagged | IQR 3.0x Flagged | Z-Score (`|z|>3`) | Z-Score (`z>5`) | Modified Z (`|Mz|>3.5`) |
|---|---|---:|---:|---:|---:|---:|
| `Diameter_mm` | [0.3225, 1.1265] mm | 618,082 (4.96%) | 231,310 (1.86%) | 120,756 (0.97%) | 57,085 (0.46%) | 517,590 (4.15%) |
| `Velocity_m_s` | [-0.560, 5.008] m/s | 211,222 (1.70%) | 16,655 (0.13%) | 125,208 (1.00%) | 10,296 (0.08%) | 173,073 (1.39%) |
| `Volume_mm3` | [-0.123, 0.544] mm³ | 1,041,826 (8.36%) | 565,084 (4.53%) | 44,895 (0.36%) | 39,833 (0.32%) | 1,117,771 (8.97%) |

### Physical Classification of Extremes
1. **Valid Physical Canopy Drip (`1.13 mm < D <= 5.0 mm`):** Standard raindrops and coalesced foliar drip drops. Must **not** be removed—especially because large drops dominate total water volume!
2. **Physical Breakup / Sensor Coincidence Tail (`D > 5.0 mm` and `D > 6.0 mm`):**
   - Free-falling raindrops in air typically undergo aerodynamic breakup above `~5–6 mm` equivalent diameter, yet `Foliated_Cedar1b_050` (`0.7573%` > 5 mm; `4,120` drops, `457` > 6 mm) and `Foliated_Cedar1b_100` (`0.6167%` > 5 mm; `7,913` drops, `370` > 6 mm, max `9.689 mm`) contain thousands of `5–9.69 mm` detections.
   - Visually (`visualizations/05_diameter_vs_velocity_density.png`), these `> 5 mm` drops fall slowly (`~1.5–3.0 m/s`), consistent with either **large transient drips detaching from foliage close to the sensor** or **optical disdrometer coincidence (simultaneous drops in the laser beam)**.
3. **High-Velocity Tail (`V > 9.5 m/s`, up to `11.999 m/s`):** Exceeds sea-level raindrop terminal velocity (`~9.65 m/s` in Atlas et al., 1973), occurring sparsely (`0.00%–0.062%` per condition, highest in `Cedar1c_050` with `455` drops and `Cedar1b_050` with `230` drops) and likely reflecting splash fragments or disdrometer edge-crossing artifacts.

---

## 5. Known Pipeline & Codebase Quality Defects Found

1. **DuckDB `parallel=false` Bug:** Several repository scripts (`analyze_*.py`, `check_*.py`) call `read_csv_auto()` without `parallel=false`, failing in DuckDB 2.0.0 on the multi-GB CSV. (Fixed in `generate_eda_report.py` and handled cleanly in `src/eda/config.py`).
2. **Hardcoded Local Paths:** Legacy root scripts point to `data/` or `~/Downloads/` rather than `raindrop_volume_processed/`.
3. **Sequential `nrows` Sampling Bias:** Scripts reading only the first 20k–100k rows miss 15+ conditions and later dates. Stratified sampling (`src/eda/scientific_analysis.py`) is required for representative analysis.
4. **Missing Condition & Incomplete Runs:** `Foliated_Cedar1a_020` is absent from RD1; `050` and `100` runs terminate at 90 minutes (`01:29:59`); `1b_020` ends at `01:48:58`; `2016-06-18` and `2016-06-19` have zero records.
