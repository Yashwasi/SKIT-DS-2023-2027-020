"""Comprehensive, memory-efficient scientific data analysis for RD1 datasets.

Analyzes both the raw master dataset (raindrop_volume_dataset.csv) and the
deduplicated dataset (raindrop_volume_deduplicated.csv) using DuckDB
single-threaded streaming (parallel=false) and bounded memory, plus SciPy and
scikit-learn checks on a stratified sample across all 17 Conditions.

Outputs small, Git-safe summary CSVs to reports/eda/metrics/ and a temporary
stratified sample to raindrop_volume_processed/duckdb_temp/ for visualization.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.eda.config import (
    DEDUP_DATASET,
    DUCKDB_TEMP_DIR,
    METRICS_DIR,
    RAW_DATASET,
    csv_scan_sql,
    ensure_output_dirs,
    get_duckdb_connection,
)

NUMERIC_COLS = ["Diameter_mm", "Velocity_m_s", "Volume_mm3"]
STRATIFIED_SAMPLE_ROWS = 204_000  # 12,000 per each of 17 Conditions (or proportional)


def _parse_condition_parts(condition: str) -> tuple[str, str, int]:
    """Extract canopy status, tree/replicate ID, and nominal rainfall intensity."""
    # Example: Foliated_Cedar1a_040 -> ('Foliated', 'Cedar1a', 40)
    m = re.match(r"^([A-Za-z]+)_([A-Za-z0-9]+)_(\d+)$", str(condition))
    if not m:
        return ("Unknown", str(condition), -1)
    return (m.group(1), m.group(2), int(m.group(3)))


def _materialize_dedup_table(con: duckdb.DuckDBPyConnection) -> None:
    """Load deduplicated CSV once into an on-disk DuckDB table for fast queries."""
    dedup_scan = csv_scan_sql(DEDUP_DATASET)
    print(f"Materializing deduplicated dataset into temporary DuckDB cache...")
    con.execute(f"CREATE OR REPLACE TABLE dedup AS SELECT * FROM {dedup_scan}")
    count = con.execute("SELECT COUNT(*) FROM dedup").fetchone()[0]
    print(f"Materialized {count:,} rows.")


def run_raw_vs_dedup_audit(con: duckdb.DuckDBPyConnection) -> None:
    """Compare raw (13.83M) vs deduplicated (12.46M) counts and correlations."""
    print("\n[1/6] Running raw vs deduplicated audit...")
    raw_scan = csv_scan_sql(RAW_DATASET)

    raw_overall = con.execute(
        f"""
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT Condition) AS unique_conditions,
            COUNT(DISTINCT SourceFile) AS unique_source_files,
            CORR(Diameter_mm, Velocity_m_s) AS corr_diam_vel,
            CORR(Diameter_mm, Volume_mm3) AS corr_diam_vol,
            CORR(Velocity_m_s, Volume_mm3) AS corr_vel_vol,
            MIN(Diameter_mm) AS min_diam,
            MAX(Diameter_mm) AS max_diam,
            MIN(Velocity_m_s) AS min_vel,
            MAX(Velocity_m_s) AS max_vel,
            MIN(Volume_mm3) AS min_vol,
            MAX(Volume_mm3) AS max_vol
        FROM {raw_scan}
        """
    ).fetchone()

    dedup_overall = con.execute(
        """
        SELECT
            COUNT(*) AS total_rows,
            COUNT(DISTINCT Condition) AS unique_conditions,
            COUNT(DISTINCT SourceFile) AS unique_source_files,
            CORR(Diameter_mm, Velocity_m_s) AS corr_diam_vel,
            CORR(Diameter_mm, Volume_mm3) AS corr_diam_vol,
            CORR(Velocity_m_s, Volume_mm3) AS corr_vel_vol,
            MIN(Diameter_mm) AS min_diam,
            MAX(Diameter_mm) AS max_diam,
            MIN(Velocity_m_s) AS min_vel,
            MAX(Velocity_m_s) AS max_vel,
            MIN(Volume_mm3) AS min_vol,
            MAX(Volume_mm3) AS max_vol
        FROM dedup
        """
    ).fetchone()

    comp_df = pd.DataFrame(
        [
            ("Raw Dataset", *raw_overall),
            ("Deduplicated Dataset", *dedup_overall),
        ],
        columns=[
            "Dataset",
            "Total_Rows",
            "Unique_Conditions",
            "Unique_SourceFiles",
            "Pearson_Diam_Vel",
            "Pearson_Diam_Vol",
            "Pearson_Vel_Vol",
            "Min_Diameter_mm",
            "Max_Diameter_mm",
            "Min_Velocity_m_s",
            "Max_Velocity_m_s",
            "Min_Volume_mm3",
            "Max_Volume_mm3",
        ],
    )
    comp_df.to_csv(METRICS_DIR / "raw_vs_dedup_comparison.csv", index=False)

    # Per-condition duplicate concentration
    cond_raw = con.execute(
        f"""
        SELECT
            Condition,
            SourceFile,
            COUNT(*) AS raw_rows
        FROM {raw_scan}
        GROUP BY Condition, SourceFile
        """
    ).df()
    cond_dedup = con.execute(
        """
        SELECT
            Condition,
            SourceFile,
            COUNT(*) AS dedup_rows
        FROM dedup
        GROUP BY Condition, SourceFile
        """
    ).df()
    merged = cond_raw.merge(cond_dedup, on=["Condition", "SourceFile"], how="outer")
    merged["duplicate_rows_removed"] = merged["raw_rows"] - merged["dedup_rows"]
    merged["duplicate_pct"] = (
        merged["duplicate_rows_removed"] / merged["raw_rows"] * 100.0
    ).round(4)
    merged = merged.sort_values("duplicate_pct", ascending=False)
    merged.to_csv(METRICS_DIR / "source_file_audit.csv", index=False)


def run_quality_checks(con: duckdb.DuckDBPyConnection) -> None:
    """Verify schema, NULLs, non-positive/NaN/Inf values, duplicates, and formula."""
    print("\n[2/6] Running comprehensive data quality checks...")
    schema_rows = con.execute("DESCRIBE dedup").fetchall()
    schema_df = pd.DataFrame(
        [(r[0], r[1], r[2]) for r in schema_rows],
        columns=["Column", "DuckDB_Type", "Nullable"],
    )
    schema_df.to_csv(METRICS_DIR / "schema_verification.csv", index=False)

    total_rows = con.execute("SELECT COUNT(*) FROM dedup").fetchone()[0]
    distinct_rows = con.execute(
        "SELECT COUNT(*) FROM (SELECT DISTINCT * FROM dedup)"
    ).fetchone()[0]

    # Exact duplicate DateTime + Condition checks (coincident drops in same second)
    ts_cond_distinct = con.execute(
        "SELECT COUNT(*) FROM (SELECT DISTINCT DateTime, Condition FROM dedup)"
    ).fetchone()[0]

    null_checks = con.execute(
        """
        SELECT
            COUNT(*) FILTER (WHERE DateTime IS NULL) AS null_datetime,
            COUNT(*) FILTER (WHERE Diameter_mm IS NULL OR ISNAN(Diameter_mm) OR ISINF(Diameter_mm)) AS bad_diam,
            COUNT(*) FILTER (WHERE Velocity_m_s IS NULL OR ISNAN(Velocity_m_s) OR ISINF(Velocity_m_s)) AS bad_vel,
            COUNT(*) FILTER (WHERE Volume_mm3 IS NULL OR ISNAN(Volume_mm3) OR ISINF(Volume_mm3)) AS bad_vol,
            COUNT(*) FILTER (WHERE Condition IS NULL OR TRIM(Condition) = '') AS bad_cond,
            COUNT(*) FILTER (WHERE SourceFile IS NULL OR TRIM(SourceFile) = '') AS bad_src,
            COUNT(*) FILTER (WHERE Diameter_mm <= 0 OR Velocity_m_s <= 0 OR Volume_mm3 <= 0) AS non_positive,
            COUNT(*) FILTER (WHERE SourceFile != 'RD1_EachDrop[' || Condition || '].csv') AS cond_src_mismatch
        FROM dedup
        """
    ).fetchone()

    formula_check = con.execute(
        """
        SELECT
            MAX(ABS(Volume_mm3 - ((PI() / 6.0) * POWER(Diameter_mm, 3)))) AS max_abs_err,
            AVG(ABS(Volume_mm3 - ((PI() / 6.0) * POWER(Diameter_mm, 3)))) AS mean_abs_err,
            COUNT(*) FILTER (WHERE ABS(Volume_mm3 - ((PI() / 6.0) * POWER(Diameter_mm, 3))) > 1e-4) AS err_gt_1e4,
            COUNT(*) FILTER (WHERE ABS(Volume_mm3 - ((PI() / 6.0) * POWER(Diameter_mm, 3))) > 1e-6) AS err_gt_1e6,
            COUNT(*) FILTER (WHERE ABS(Volume_mm3 - ((PI() / 6.0) * POWER(Diameter_mm, 3))) > 1e-9) AS err_gt_1e9
        FROM dedup
        """
    ).fetchone()

    quality_records = [
        ("Total_Deduplicated_Rows", total_rows),
        ("Exact_Duplicate_Rows_Remaining", total_rows - distinct_rows),
        ("Distinct_DateTime_Condition_Pairs", ts_cond_distinct),
        ("Coincident_SameSecond_Drops_SameCondition", total_rows - ts_cond_distinct),
        ("Null_DateTime", null_checks[0]),
        ("Null_or_NonFinite_Diameter_mm", null_checks[1]),
        ("Null_or_NonFinite_Velocity_m_s", null_checks[2]),
        ("Null_or_NonFinite_Volume_mm3", null_checks[3]),
        ("Null_or_Blank_Condition", null_checks[4]),
        ("Null_or_Blank_SourceFile", null_checks[5]),
        ("Non_Positive_Physical_Rows", null_checks[6]),
        ("Condition_SourceFile_Mapping_Mismatches", null_checks[7]),
        ("Volume_Formula_Max_Abs_Error_mm3", formula_check[0]),
        ("Volume_Formula_Mean_Abs_Error_mm3", formula_check[1]),
        ("Volume_Formula_Errors_gt_1e-4", formula_check[2]),
        ("Volume_Formula_Errors_gt_1e-6", formula_check[3]),
        ("Volume_Formula_Errors_gt_1e-9", formula_check[4]),
    ]
    pd.DataFrame(quality_records, columns=["Check", "Result"]).to_csv(
        METRICS_DIR / "quality_summary.csv", index=False
    )


def run_descriptive_statistics(con: duckdb.DuckDBPyConnection) -> dict[str, dict]:
    """Compute full-dataset descriptive statistics, skewness, kurtosis, and percentiles."""
    print("\n[3/6] Computing full-dataset descriptive statistics and percentiles...")
    stats_rows = []
    pct_rows = []
    summary_cache: dict[str, dict] = {}

    for col in NUMERIC_COLS:
        res = con.execute(
            f"""
            SELECT
                COUNT("{col}") AS n,
                AVG("{col}") AS mean_val,
                MEDIAN("{col}") AS median_val,
                STDDEV_SAMP("{col}") AS std_val,
                VAR_SAMP("{col}") AS var_val,
                MIN("{col}") AS min_val,
                MAX("{col}") AS max_val,
                SKEWNESS("{col}") AS skew_val,
                KURTOSIS("{col}") AS kurt_val,
                QUANTILE_CONT("{col}", 0.01) AS p01,
                QUANTILE_CONT("{col}", 0.05) AS p05,
                QUANTILE_CONT("{col}", 0.10) AS p10,
                QUANTILE_CONT("{col}", 0.25) AS p25,
                QUANTILE_CONT("{col}", 0.50) AS p50,
                QUANTILE_CONT("{col}", 0.75) AS p75,
                QUANTILE_CONT("{col}", 0.90) AS p90,
                QUANTILE_CONT("{col}", 0.95) AS p95,
                QUANTILE_CONT("{col}", 0.99) AS p99,
                QUANTILE_CONT("{col}", 0.999) AS p999
            FROM dedup
            """
        ).fetchone()

        (
            n, mean_val, median_val, std_val, var_val, min_val, max_val,
            skew_val, kurt_val, p01, p05, p10, p25, p50, p75, p90, p95, p99, p999,
        ) = res
        iqr = p75 - p25
        cv = (std_val / mean_val) if mean_val else np.nan

        mad = con.execute(
            f'SELECT MEDIAN(ABS("{col}" - ?)) FROM dedup', [median_val]
        ).fetchone()[0]

        summary_cache[col] = {
            "count": n,
            "mean": mean_val,
            "median": median_val,
            "std": std_val,
            "var": var_val,
            "min": min_val,
            "max": max_val,
            "iqr": iqr,
            "mad": mad,
            "q1": p25,
            "q3": p75,
            "cv": cv,
            "skewness": skew_val,
            "kurtosis": kurt_val,
        }

        stats_rows.append(
            {
                "Feature": col,
                "Count": n,
                "Mean": mean_val,
                "Median": median_val,
                "Std_Dev": std_val,
                "Variance": var_val,
                "CV": cv,
                "MAD": mad,
                "Min": min_val,
                "Q1": p25,
                "Q3": p75,
                "IQR": iqr,
                "Max": max_val,
                "Range": max_val - min_val,
                "Skewness": skew_val,
                "Excess_Kurtosis": kurt_val,
            }
        )

        pct_rows.append(
            {
                "Feature": col,
                "P01": p01,
                "P05": p05,
                "P10": p10,
                "P25": p25,
                "P50": p50,
                "P75": p75,
                "P90": p90,
                "P95": p95,
                "P99": p99,
                "P99_9": p999,
            }
        )

    pd.DataFrame(stats_rows).to_csv(
        METRICS_DIR / "descriptive_stats_overall.csv", index=False
    )
    pd.DataFrame(pct_rows).to_csv(
        METRICS_DIR / "percentiles_overall.csv", index=False
    )

    # Condition-level breakdown
    cond_df = con.execute(
        """
        SELECT
            Condition,
            COUNT(*) AS Records,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 4) AS Pct_Share,
            AVG(Diameter_mm) AS Diam_Mean,
            MEDIAN(Diameter_mm) AS Diam_Median,
            STDDEV_SAMP(Diameter_mm) AS Diam_Std,
            MIN(Diameter_mm) AS Diam_Min,
            QUANTILE_CONT(Diameter_mm, 0.95) AS Diam_P95,
            QUANTILE_CONT(Diameter_mm, 0.99) AS Diam_P99,
            MAX(Diameter_mm) AS Diam_Max,
            AVG(Velocity_m_s) AS Vel_Mean,
            MEDIAN(Velocity_m_s) AS Vel_Median,
            STDDEV_SAMP(Velocity_m_s) AS Vel_Std,
            MIN(Velocity_m_s) AS Vel_Min,
            QUANTILE_CONT(Velocity_m_s, 0.95) AS Vel_P95,
            MAX(Velocity_m_s) AS Vel_Max,
            AVG(Volume_mm3) AS Vol_Mean,
            MEDIAN(Volume_mm3) AS Vol_Median,
            STDDEV_SAMP(Volume_mm3) AS Vol_Std,
            SUM(Volume_mm3) AS Total_Volume_mm3,
            CORR(Diameter_mm, Velocity_m_s) AS Pearson_Diam_Vel
        FROM dedup
        GROUP BY Condition
        ORDER BY Records DESC
        """
    ).df()
    parsed = cond_df["Condition"].apply(_parse_condition_parts)
    cond_df["Canopy"] = [p[0] for p in parsed]
    cond_df["Tree_Replicate"] = [p[1] for p in parsed]
    cond_df["Intensity_Code"] = [p[2] for p in parsed]
    cond_df.to_csv(METRICS_DIR / "condition_summary.csv", index=False)

    return summary_cache


def run_outlier_analysis(
    con: duckdb.DuckDBPyConnection, summary_cache: dict[str, dict]
) -> None:
    """Evaluate IQR, extreme IQR (3x), Z-score, Modified Z-score, and physical bounds."""
    print("\n[4/6] Running IQR, Z-score, and physical outlier analysis...")
    total_rows = summary_cache["Diameter_mm"]["count"]
    rows = []

    for col in NUMERIC_COLS:
        s = summary_cache[col]
        q1, q3, iqr = s["q1"], s["q3"], s["iqr"]
        mean_val, std_val = s["mean"], s["std"]
        median_val, mad = s["median"], s["mad"]

        iqr_low = q1 - 1.5 * iqr
        iqr_high = q3 + 1.5 * iqr
        ext_low = q1 - 3.0 * iqr
        ext_high = q3 + 3.0 * iqr

        z_low_3 = mean_val - 3.0 * std_val
        z_high_3 = mean_val + 3.0 * std_val
        z_high_5 = mean_val + 5.0 * std_val

        # Modified Z = 0.6745 * (x - median) / MAD
        mod_scale = (mad / 0.6745) if mad > 0 else np.nan
        mz_high_35 = median_val + 3.5 * mod_scale if not np.isnan(mod_scale) else np.nan

        res = con.execute(
            f"""
            SELECT
                COUNT(*) FILTER (WHERE "{col}" < ? OR "{col}" > ?) AS iqr_15_cnt,
                COUNT(*) FILTER (WHERE "{col}" < ?) AS iqr_15_low_cnt,
                COUNT(*) FILTER (WHERE "{col}" > ?) AS iqr_15_high_cnt,
                COUNT(*) FILTER (WHERE "{col}" < ? OR "{col}" > ?) AS iqr_30_cnt,
                COUNT(*) FILTER (WHERE "{col}" < ? OR "{col}" > ?) AS z_gt_3_cnt,
                COUNT(*) FILTER (WHERE "{col}" > ?) AS z_gt_5_cnt,
                COUNT(*) FILTER (WHERE ABS(0.6745 * ("{col}" - ?) / NULLIF(?, 0)) > 3.5) AS modz_gt_35_cnt
            FROM dedup
            """,
            [
                iqr_low, iqr_high, iqr_low, iqr_high,
                ext_low, ext_high,
                z_low_3, z_high_3, z_high_5,
                median_val, mad,
            ],
        ).fetchone()

        rows.append(
            {
                "Feature": col,
                "IQR_Lower_1_5": iqr_low,
                "IQR_Upper_1_5": iqr_high,
                "IQR_1_5_Count": res[0],
                "IQR_1_5_Pct": res[0] / total_rows * 100.0,
                "IQR_1_5_Low_Count": res[1],
                "IQR_1_5_High_Count": res[2],
                "IQR_Upper_3_0": ext_high,
                "IQR_3_0_Count": res[3],
                "IQR_3_0_Pct": res[3] / total_rows * 100.0,
                "Z3_Lower": z_low_3,
                "Z3_Upper": z_high_3,
                "Z_gt_3_Count": res[4],
                "Z_gt_3_Pct": res[4] / total_rows * 100.0,
                "Z5_Upper": z_high_5,
                "Z_gt_5_Count": res[5],
                "Z_gt_5_Pct": res[5] / total_rows * 100.0,
                "ModZ_3_5_Upper": mz_high_35,
                "ModZ_gt_3_5_Count": res[6],
                "ModZ_gt_3_5_Pct": res[6] / total_rows * 100.0,
            }
        )

    pd.DataFrame(rows).to_csv(METRICS_DIR / "outliers_iqr_zscore.csv", index=False)

    # Physical threshold diagnostics by Condition
    phys_df = con.execute(
        """
        SELECT
            Condition,
            COUNT(*) AS Total_Rows,
            COUNT(*) FILTER (WHERE Diameter_mm > 1.1265) AS Diam_IQR_Outliers,
            ROUND(100.0 * COUNT(*) FILTER (WHERE Diameter_mm > 1.1265) / COUNT(*), 4) AS Pct_Diam_IQR,
            COUNT(*) FILTER (WHERE Diameter_mm > 2.0) AS Diam_gt_2mm,
            ROUND(100.0 * COUNT(*) FILTER (WHERE Diameter_mm > 2.0) / COUNT(*), 4) AS Pct_gt_2mm,
            COUNT(*) FILTER (WHERE Diameter_mm > 5.0) AS Diam_gt_5mm,
            ROUND(100.0 * COUNT(*) FILTER (WHERE Diameter_mm > 5.0) / COUNT(*), 4) AS Pct_gt_5mm,
            COUNT(*) FILTER (WHERE Diameter_mm > 6.0) AS Diam_gt_6mm,
            ROUND(100.0 * COUNT(*) FILTER (WHERE Diameter_mm > 6.0) / COUNT(*), 4) AS Pct_gt_6mm,
            COUNT(*) FILTER (WHERE Velocity_m_s > 5.008) AS Vel_IQR_Outliers,
            ROUND(100.0 * COUNT(*) FILTER (WHERE Velocity_m_s > 5.008) / COUNT(*), 4) AS Pct_Vel_IQR,
            COUNT(*) FILTER (WHERE Velocity_m_s > 9.5) AS Vel_gt_9_5,
            ROUND(100.0 * COUNT(*) FILTER (WHERE Velocity_m_s > 9.5) / COUNT(*), 4) AS Pct_Vel_gt_9_5
        FROM dedup
        GROUP BY Condition
        ORDER BY Pct_gt_5mm DESC
        """
    ).df()
    phys_df.to_csv(METRICS_DIR / "outliers_by_condition.csv", index=False)


def run_temporal_analysis(con: duckdb.DuckDBPyConnection) -> None:
    """Analyze daily counts, hourly counts, per-condition schedules, and gaps."""
    print("\n[5/6] Running temporal coverage and gap analysis...")
    daily_df = con.execute(
        """
        SELECT
            CAST(DateTime AS DATE) AS Date,
            COUNT(*) AS Records,
            COUNT(DISTINCT Condition) AS Active_Conditions,
            COUNT(DISTINCT DATE_TRUNC('hour', DateTime)) AS Active_Hours,
            COUNT(DISTINCT DATE_TRUNC('minute', DateTime)) AS Active_Minutes,
            MIN(DateTime) AS First_Timestamp,
            MAX(DateTime) AS Last_Timestamp,
            AVG(Diameter_mm) AS Mean_Diameter_mm,
            MEDIAN(Diameter_mm) AS Median_Diameter_mm,
            AVG(Velocity_m_s) AS Mean_Velocity_m_s,
            AVG(Volume_mm3) AS Mean_Volume_mm3,
            SUM(Volume_mm3) AS Total_Volume_mm3
        FROM dedup
        GROUP BY CAST(DateTime AS DATE)
        ORDER BY Date
        """
    ).df()
    daily_df.to_csv(METRICS_DIR / "temporal_daily.csv", index=False)

    hourly_overall = con.execute(
        """
        SELECT
            EXTRACT(HOUR FROM DateTime) AS Hour_of_Day,
            COUNT(*) AS Records,
            COUNT(DISTINCT CAST(DateTime AS DATE)) AS Active_Days,
            COUNT(DISTINCT Condition) AS Active_Conditions,
            AVG(Diameter_mm) AS Mean_Diameter_mm,
            MEDIAN(Diameter_mm) AS Median_Diameter_mm,
            AVG(Velocity_m_s) AS Mean_Velocity_m_s,
            AVG(Volume_mm3) AS Mean_Volume_mm3
        FROM dedup
        GROUP BY EXTRACT(HOUR FROM DateTime)
        ORDER BY Hour_of_Day
        """
    ).df()
    hourly_overall.to_csv(METRICS_DIR / "temporal_hourly_overall.csv", index=False)

    date_hour_df = con.execute(
        """
        SELECT
            CAST(DateTime AS DATE) AS Date,
            EXTRACT(HOUR FROM DateTime) AS Hour_of_Day,
            COUNT(*) AS Records,
            COUNT(DISTINCT Condition) AS Active_Conditions,
            AVG(Diameter_mm) AS Mean_Diameter_mm,
            AVG(Velocity_m_s) AS Mean_Velocity_m_s
        FROM dedup
        GROUP BY CAST(DateTime AS DATE), EXTRACT(HOUR FROM DateTime)
        ORDER BY Date, Hour_of_Day
        """
    ).df()
    date_hour_df.to_csv(METRICS_DIR / "temporal_date_hour.csv", index=False)

    cond_sched = con.execute(
        """
        SELECT
            Condition,
            CAST(MIN(DateTime) AS DATE) AS Start_Date,
            CAST(MAX(DateTime) AS DATE) AS End_Date,
            COUNT(DISTINCT CAST(DateTime AS DATE)) AS Active_Days,
            COUNT(DISTINCT DATE_TRUNC('minute', DateTime)) AS Active_Minutes,
            MIN(DateTime) AS First_Timestamp,
            MAX(DateTime) AS Last_Timestamp,
            EXTRACT(EPOCH FROM (MAX(DateTime) - MIN(DateTime))) / 60.0 AS Span_Minutes,
            COUNT(*) AS Records
        FROM dedup
        GROUP BY Condition
        ORDER BY First_Timestamp, Condition
        """
    ).df()
    cond_sched.to_csv(METRICS_DIR / "temporal_condition_schedule.csv", index=False)


def build_stratified_sample_and_stats(con: duckdb.DuckDBPyConnection) -> Path:
    """Create a reproducible stratified sample across all 17 Conditions for SciPy/ML/Viz."""
    print("\n[6/6] Sampling stratified subset and running statistical & ML readiness tests...")
    sample_path = DUCKDB_TEMP_DIR / "stratified_sample_204k.csv"
    per_cond = 12_000  # 12,000 * 17 = 204,000 rows (approx 1.64% of dataset, balanced)

    # Deterministic per-condition random sampling using DuckDB hash of full row + rowid
    sample_posix = sample_path.resolve().as_posix().replace("'", "''")
    con.execute(
        f"""
        COPY (
            SELECT DateTime, Diameter_mm, Velocity_m_s, Volume_mm3, Condition, SourceFile
            FROM (
                SELECT *,
                    ROW_NUMBER() OVER (
                        PARTITION BY Condition
                        ORDER BY HASH(DateTime, Diameter_mm, Velocity_m_s, Volume_mm3, SourceFile)
                    ) AS rn
                FROM dedup
            )
            WHERE rn <= {per_cond}
        ) TO '{sample_posix}' (HEADER, DELIMITER ',')
        """
    )

    df = pd.read_csv(sample_path, parse_dates=["DateTime"])
    df["Log10_Diameter"] = np.log10(df["Diameter_mm"])
    df["Log10_Volume"] = np.log10(df["Volume_mm3"])
    df["Hour"] = df["DateTime"].dt.hour
    df["Date"] = df["DateTime"].dt.date.astype(str)
    parsed = df["Condition"].apply(_parse_condition_parts)
    df["Tree_Replicate"] = [p[1] for p in parsed]
    df["Intensity_Code"] = [p[2] for p in parsed]

    # Exact full-dataset Pearson correlations via DuckDB + sample Spearman & p-values
    full_corr = con.execute(
        """
        SELECT
            CORR(Diameter_mm, Velocity_m_s) AS p_dv,
            CORR(Diameter_mm, Volume_mm3) AS p_dvol,
            CORR(Velocity_m_s, Volume_mm3) AS p_vvol,
            CORR(LOG10(Diameter_mm), LOG10(Volume_mm3)) AS p_logd_logvol,
            CORR(LOG10(Diameter_mm), Velocity_m_s) AS p_logd_v,
            CORR(LOG10(Volume_mm3), Velocity_m_s) AS p_logvol_v
        FROM dedup
        """
    ).fetchone()

    # Full-dataset Spearman using DuckDB rank transformation
    full_spearman = con.execute(
        """
        WITH ranked AS (
            SELECT
                RANK() OVER (ORDER BY Diameter_mm) AS rd,
                RANK() OVER (ORDER BY Velocity_m_s) AS rv,
                RANK() OVER (ORDER BY Volume_mm3) AS rvol
            FROM dedup
        )
        SELECT
            CORR(rd, rv) AS s_dv,
            CORR(rd, rvol) AS s_dvol,
            CORR(rv, rvol) AS s_vvol
        FROM ranked
        """
    ).fetchone()

    pairs = [
        ("Diameter_mm", "Velocity_m_s", full_corr[0], full_spearman[0]),
        ("Diameter_mm", "Volume_mm3", full_corr[1], full_spearman[1]),
        ("Velocity_m_s", "Volume_mm3", full_corr[2], full_spearman[2]),
        ("Log10_Diameter", "Log10_Volume", full_corr[3], full_spearman[1]),
        ("Log10_Diameter", "Velocity_m_s", full_corr[4], full_spearman[0]),
        ("Log10_Volume", "Velocity_m_s", full_corr[5], full_spearman[2]),
    ]

    corr_rows = []
    for x, y, full_p, full_s in pairs:
        sp_p, sp_p_pval = stats.pearsonr(df[x], df[y])
        sp_s, sp_s_pval = stats.spearmanr(df[x], df[y])
        corr_rows.append(
            {
                "Feature_X": x,
                "Feature_Y": y,
                "Full_Dataset_Pearson_r": full_p,
                "Full_Dataset_Spearman_rho": full_s,
                "Sample_Pearson_r": sp_p,
                "Sample_Pearson_p_value": sp_p_pval,
                "Sample_Spearman_rho": sp_s,
                "Sample_Spearman_p_value": sp_s_pval,
            }
        )
    pd.DataFrame(corr_rows).to_csv(
        METRICS_DIR / "correlations_overall.csv", index=False
    )

    # Per-condition Pearson (full) and Spearman (sample)
    cond_spearman = []
    for cond, grp in df.groupby("Condition"):
        r_p, p_p = stats.pearsonr(grp["Diameter_mm"], grp["Velocity_m_s"])
        r_s, p_s = stats.spearmanr(grp["Diameter_mm"], grp["Velocity_m_s"])
        cond_spearman.append(
            {
                "Condition": cond,
                "Sample_N": len(grp),
                "Sample_Pearson_r": r_p,
                "Sample_Pearson_pval": p_p,
                "Sample_Spearman_rho": r_s,
                "Sample_Spearman_pval": p_s,
            }
        )
    cond_sp_df = pd.DataFrame(cond_spearman)
    cond_full_df = pd.read_csv(METRICS_DIR / "condition_summary.csv")[
        ["Condition", "Records", "Intensity_Code", "Pearson_Diam_Vel"]
    ]
    cond_corr_merged = cond_full_df.merge(cond_sp_df, on="Condition").sort_values(
        "Pearson_Diam_Vel", ascending=False
    )
    cond_corr_merged.to_csv(
        METRICS_DIR / "correlations_by_condition.csv", index=False
    )

    # Statistical significance tests across Conditions & Intensity_Code
    groups_d = [g["Diameter_mm"].to_numpy() for _, g in df.groupby("Condition")]
    groups_v = [g["Velocity_m_s"].to_numpy() for _, g in df.groupby("Condition")]
    groups_vol = [g["Volume_mm3"].to_numpy() for _, g in df.groupby("Condition")]

    kw_d = stats.kruskal(*groups_d)
    kw_v = stats.kruskal(*groups_v)
    kw_vol = stats.kruskal(*groups_vol)

    # Compare extreme vs normal velocity distributions for D > 5mm vs D <= 5mm
    large = df[df["Diameter_mm"] > 5.0]["Velocity_m_s"]
    small = df[df["Diameter_mm"] <= 5.0]["Velocity_m_s"]
    mw_vel = stats.mannwhitneyu(large, small, alternative="two-sided")

    stat_tests = [
        ("Kruskal_Wallis_Condition_Diameter_mm", kw_d.statistic, kw_d.pvalue, len(df)),
        ("Kruskal_Wallis_Condition_Velocity_m_s", kw_v.statistic, kw_v.pvalue, len(df)),
        ("Kruskal_Wallis_Condition_Volume_mm3", kw_vol.statistic, kw_vol.pvalue, len(df)),
        ("MannWhitneyU_Velocity_Diam_gt5_vs_le5", mw_vel.statistic, mw_vel.pvalue, len(df)),
    ]
    pd.DataFrame(
        stat_tests, columns=["Test", "Statistic", "p_value", "Sample_N"]
    ).to_csv(METRICS_DIR / "statistical_tests.csv", index=False)

    # Quantitative ML Readiness Experiments on Stratified Sample
    ml_rows = []
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(df))
    split_idx = int(0.8 * len(df))
    train_df = df.iloc[perm[:split_idx]].copy()
    test_df = df.iloc[perm[split_idx:]].copy()

    # Encode Condition as category integers for HGBR
    cond_map = {c: i for i, c in enumerate(sorted(df["Condition"].unique()))}
    for sub in (train_df, test_df):
        sub["Cond_ID"] = sub["Condition"].map(cond_map)

    def _eval_reg(name: str, model, X_tr, y_tr, X_te, y_te) -> dict:
        model.fit(X_tr, y_tr)
        pred = model.predict(X_te)
        return {
            "Experiment": name,
            "Train_Rows": len(X_tr),
            "Test_Rows": len(X_te),
            "R2": r2_score(y_te, pred),
            "MAE": mean_absolute_error(y_te, pred),
            "RMSE": math.sqrt(mean_squared_error(y_te, pred)),
        }

    # 1. Leakage/Formula recovery: Diameter -> Volume
    ml_rows.append(
        _eval_reg(
            "Target=Volume_mm3 | Features=[Diameter_mm] (HGBR - Formula Leakage)",
            HistGradientBoostingRegressor(max_iter=150, random_state=42),
            train_df[["Diameter_mm"]],
            train_df["Volume_mm3"],
            test_df[["Diameter_mm"]],
            test_df["Volume_mm3"],
        )
    )
    # 2. Volume without Diameter (genuine independent predictors only)
    ml_rows.append(
        _eval_reg(
            "Target=Volume_mm3 | Features=[Velocity_m_s] (Linear, No Diameter)",
            LinearRegression(),
            train_df[["Velocity_m_s"]],
            train_df["Volume_mm3"],
            test_df[["Velocity_m_s"]],
            test_df["Volume_mm3"],
        )
    )
    ml_rows.append(
        _eval_reg(
            "Target=Volume_mm3 | Features=[Velocity, Cond_ID, Intensity, Hour] (HGBR, No Diameter)",
            HistGradientBoostingRegressor(
                max_iter=150, categorical_features=[1], random_state=42
            ),
            train_df[["Velocity_m_s", "Cond_ID", "Intensity_Code", "Hour"]],
            train_df["Volume_mm3"],
            test_df[["Velocity_m_s", "Cond_ID", "Intensity_Code", "Hour"]],
            test_df["Volume_mm3"],
        )
    )
    # 3. Predicting Diameter without Volume (genuine physical predictability)
    ml_rows.append(
        _eval_reg(
            "Target=Diameter_mm | Features=[Velocity, Cond_ID, Intensity, Hour] (HGBR, Random Split)",
            HistGradientBoostingRegressor(
                max_iter=150, categorical_features=[1], random_state=42
            ),
            train_df[["Velocity_m_s", "Cond_ID", "Intensity_Code", "Hour"]],
            train_df["Diameter_mm"],
            test_df[["Velocity_m_s", "Cond_ID", "Intensity_Code", "Hour"]],
            test_df["Diameter_mm"],
        )
    )
    # 4. Temporal day-forward split (Train Jun 13-16, Test Jun 17 & 20)
    t_train = df[df["Date"] <= "2016-06-16"].copy()
    t_test = df[df["Date"] > "2016-06-16"].copy()
    t_train["Cond_ID"] = t_train["Condition"].map(cond_map)
    t_test["Cond_ID"] = t_test["Condition"].map(cond_map)
    ml_rows.append(
        _eval_reg(
            "Target=Diameter_mm | Features=[Velocity, Cond_ID, Intensity, Hour] (HGBR, Temporal Split)",
            HistGradientBoostingRegressor(
                max_iter=150, categorical_features=[1], random_state=42
            ),
            t_train[["Velocity_m_s", "Cond_ID", "Intensity_Code", "Hour"]],
            t_train["Diameter_mm"],
            t_test[["Velocity_m_s", "Cond_ID", "Intensity_Code", "Hour"]],
            t_test["Diameter_mm"],
        )
    )

    pd.DataFrame(ml_rows).to_csv(
        METRICS_DIR / "ml_readiness_experiments.csv", index=False
    )

    return sample_path


def main() -> None:
    """Execute the full scientific EDA pipeline cleanly and reproducibly."""
    ensure_output_dirs()
    cache_db = DUCKDB_TEMP_DIR / "eda_cache.duckdb"
    if cache_db.exists():
        cache_db.unlink()

    con = get_duckdb_connection(db_path=cache_db, memory_limit="4GB", threads=4)
    try:
        _materialize_dedup_table(con)
        run_raw_vs_dedup_audit(con)
        run_quality_checks(con)
        summary_cache = run_descriptive_statistics(con)
        run_outlier_analysis(con, summary_cache)
        run_temporal_analysis(con)
        sample_path = build_stratified_sample_and_stats(con)
        print("\nAll metrics saved to:", METRICS_DIR)
        print("Stratified sample staged at:", sample_path)
    finally:
        con.close()
        if cache_db.exists():
            cache_db.unlink()


if __name__ == "__main__":
    main()
