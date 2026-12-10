"""Generate scientific EDA and diagnostic visualizations in reports/eda/visualizations/.

Uses precomputed full-dataset summary CSVs from reports/eda/metrics/ together
with the balanced stratified sample (204,000 rows across all 17 Conditions).
"""

from __future__ import annotations

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.eda.config import (
    DUCKDB_TEMP_DIR,
    METRICS_DIR,
    VIZ_DIR,
    ensure_output_dirs,
)

SAMPLE_CSV = DUCKDB_TEMP_DIR / "stratified_sample_204k.csv"

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    }
)


def _load_inputs() -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    if not SAMPLE_CSV.exists():
        raise FileNotFoundError(
            f"Stratified sample not found at {SAMPLE_CSV}. "
            "Run `python -m src.eda.scientific_analysis` first."
        )
    sample = pd.read_csv(SAMPLE_CSV, parse_dates=["DateTime"])
    sample["Log10_Diameter"] = np.log10(sample["Diameter_mm"])
    sample["Log10_Volume"] = np.log10(sample["Volume_mm3"])

    metrics = {
        "stats": pd.read_csv(METRICS_DIR / "descriptive_stats_overall.csv").set_index("Feature"),
        "pct": pd.read_csv(METRICS_DIR / "percentiles_overall.csv").set_index("Feature"),
        "cond": pd.read_csv(METRICS_DIR / "condition_summary.csv"),
        "corr": pd.read_csv(METRICS_DIR / "correlations_overall.csv"),
        "cond_corr": pd.read_csv(METRICS_DIR / "correlations_by_condition.csv"),
        "outliers": pd.read_csv(METRICS_DIR / "outliers_iqr_zscore.csv").set_index("Feature"),
        "outliers_cond": pd.read_csv(METRICS_DIR / "outliers_by_condition.csv"),
        "daily": pd.read_csv(METRICS_DIR / "temporal_daily.csv"),
        "date_hour": pd.read_csv(METRICS_DIR / "temporal_date_hour.csv"),
        "sched": pd.read_csv(METRICS_DIR / "temporal_condition_schedule.csv"),
    }
    return sample, metrics


def plot_diameter_distribution(sample: pd.DataFrame, metrics: dict) -> None:
    s = metrics["stats"].loc["Diameter_mm"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: Main body (0.5 - 2.5 mm)
    sub = sample["Diameter_mm"][sample["Diameter_mm"] <= 2.5]
    ax1.hist(sub, bins=65, color="#2563EB", edgecolor="white", linewidth=0.3, alpha=0.85, density=True, label="Stratified sample (<= 2.5 mm)")
    ax1.axvline(s["Median"], color="#DC2626", linestyle="-", linewidth=1.6, label=f"Full Median = {s['Median']:.3f} mm")
    ax1.axvline(s["Mean"], color="#D97706", linestyle="--", linewidth=1.6, label=f"Full Mean = {s['Mean']:.3f} mm")
    ax1.axvline(1.1265, color="#059669", linestyle=":", linewidth=1.6, label="IQR Upper = 1.127 mm")
    ax1.set_title("Raindrop Diameter Distribution (0.52 - 2.50 mm)")
    ax1.set_xlabel("Diameter (mm)")
    ax1.set_ylabel("Probability Density (1/mm)")
    ax1.legend(loc="upper right")

    # Right: Log-scaled full tail up to 9.689 mm
    bins_log = np.logspace(np.log10(0.5), np.log10(10.0), 60)
    ax2.hist(sample["Diameter_mm"], bins=bins_log, color="#1E40AF", edgecolor="white", linewidth=0.3, alpha=0.85)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.axvline(5.0, color="#DC2626", linestyle="--", linewidth=1.6, label="Physical breakup ~5.0 mm")
    ax2.set_title("Full-Range Diameter Tail (Log-Log Scale)")
    ax2.set_xlabel("Diameter (mm, log10 scale)")
    ax2.set_ylabel("Observation Count (log10 scale)")
    ax2.legend(loc="upper right")

    fig.suptitle("Raindrop Diameter Distribution (N = 12,461,324; Stratified n = 204,000)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "01_diameter_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_velocity_distribution(sample: pd.DataFrame, metrics: dict) -> None:
    s = metrics["stats"].loc["Velocity_m_s"]
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    sns.histplot(sample["Velocity_m_s"], bins=70, kde=True, stat="density", color="#0EA5E9", alpha=0.55, edgecolor="white", linewidth=0.3, ax=ax, label="Observed Velocity")
    ax.axvline(s["Median"], color="#DC2626", linestyle="-", linewidth=1.8, label=f"Full Median = {s['Median']:.3f} m/s")
    ax.axvline(s["Mean"], color="#D97706", linestyle="--", linewidth=1.8, label=f"Full Mean = {s['Mean']:.3f} m/s")
    ax.axvline(5.008, color="#059669", linestyle=":", linewidth=1.8, label="IQR Upper = 5.008 m/s")
    ax.axvline(9.65, color="#7C3AED", linestyle="-.", linewidth=1.5, label="Free-fall limit ~9.65 m/s")
    ax.set_title("Raindrop Fall Velocity Distribution (N = 12,461,324; Stratified n = 204,000)")
    ax.set_xlabel("Velocity (m/s)")
    ax.set_ylabel("Probability Density (s/m)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "02_velocity_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_volume_distribution(sample: pd.DataFrame, metrics: dict) -> None:
    s = metrics["stats"].loc["Volume_mm3"]
    p = metrics["pct"].loc["Volume_mm3"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    # Left: log10(Volume)
    sns.histplot(sample["Log10_Volume"], bins=70, kde=True, color="#10B981", alpha=0.65, edgecolor="white", linewidth=0.3, ax=ax1, label="log10(Volume)")
    ax1.axvline(np.log10(s["Median"]), color="#DC2626", linestyle="-", linewidth=1.6, label=f"Median = {s['Median']:.3f} mm^3")
    ax1.axvline(np.log10(s["Mean"]), color="#D97706", linestyle="--", linewidth=1.6, label=f"Mean = {s['Mean']:.3f} mm^3")
    ax1.axvline(np.log10(p["P99"]), color="#7C3AED", linestyle=":", linewidth=1.6, label=f"P99 = {p['P99']:.2f} mm^3")
    ax1.set_title("Log10-Transformed Raindrop Volume Distribution")
    ax1.set_xlabel("log10(Volume_mm3) [where 0 = 1 mm^3, 2 = 100 mm^3]")
    ax1.set_ylabel("Observation Count")
    ax1.legend(loc="upper right")

    # Right: ECDF / Percentile curve showing extreme tail
    qs = np.linspace(0.01, 0.999, 300)
    vals = np.quantile(sample["Volume_mm3"], qs)
    ax2.plot(qs * 100, vals, color="#047857", linewidth=2.0, label="Empirical Percentile Curve")
    ax2.set_yscale("log")
    ax2.axhline(s["Median"], color="#DC2626", linestyle="--", linewidth=1.2, label=f"P50 = {s['Median']:.3f} mm^3")
    ax2.axhline(p["P99_9"], color="#7C3AED", linestyle=":", linewidth=1.4, label=f"Full P99.9 = {p['P99_9']:.2f} mm^3")
    ax2.set_title("Volume Cumulative Percentile Curve (Log Scale)")
    ax2.set_xlabel("Percentile (%)")
    ax2.set_ylabel("Volume (mm^3, log10 scale)")
    ax2.legend(loc="upper left")

    fig.suptitle(f"Raindrop Volume Skewness & Tail Behavior (Skewness = {s['Skewness']:.2f}, Max = {s['Max']:.2f} mm^3)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "03_volume_distribution_log.png", bbox_inches="tight")
    plt.close(fig)


def plot_feature_boxplots(sample: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    specs = [
        ("Diameter_mm", "Raindrop Diameter", "Diameter (mm)", "#3B82F6", False),
        ("Velocity_m_s", "Raindrop Velocity", "Velocity (m/s)", "#0EA5E9", False),
        ("Volume_mm3", "Raindrop Volume (Log Scale)", "Volume (mm^3)", "#10B981", True),
    ]
    for ax, (col, title, ylabel, color, logy) in zip(axes, specs):
        bp = ax.boxplot(
            sample[col],
            orientation="vertical",
            patch_artist=True,
            showfliers=True,
            flierprops={"marker": ".", "markersize": 2.0, "alpha": 0.25, "markerfacecolor": "#64748B", "markeredgecolor": "none"},
            medianprops={"color": "#DC2626", "linewidth": 1.8},
            boxprops={"facecolor": color, "alpha": 0.65, "edgecolor": "#1E293B"},
        )
        if logy:
            ax.set_yscale("log")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xticks([1])
        ax.set_xticklabels([col])
    fig.suptitle("Feature Spread and Outlier Extent (Stratified Sample n = 204,000)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "04_feature_boxplots.png", bbox_inches="tight")
    plt.close(fig)


def plot_diameter_vs_velocity_density(sample: pd.DataFrame, metrics: dict) -> None:
    fig, ax = plt.subplots(figsize=(10.0, 6.0))
    hb = ax.hexbin(
        sample["Diameter_mm"],
        sample["Velocity_m_s"],
        gridsize=75,
        bins="log",
        cmap="viridis",
        mincnt=1,
    )
    cb = fig.colorbar(hb, ax=ax)
    cb.set_label("log10(Observation Count per Hex Bin)")

    # Empirical binned median & IQR
    bins = np.linspace(0.5, 6.5, 25)
    sample_copy = sample[sample["Diameter_mm"] <= 6.5].copy()
    sample_copy["d_bin"] = pd.cut(sample_copy["Diameter_mm"], bins=bins)
    grp = sample_copy.groupby("d_bin", observed=True)["Velocity_m_s"].agg(
        med="median", q25=lambda x: np.quantile(x, 0.25), q75=lambda x: np.quantile(x, 0.75)
    )
    mids = [iv.mid for iv in grp.index]
    ax.plot(mids, grp["med"], color="#FACC15", linewidth=2.4, label="Observed Binned Median Velocity")
    ax.fill_between(mids, grp["q25"], grp["q75"], color="#FACC15", alpha=0.25, label="Observed Binned IQR (Q1-Q3)")

    # Atlas et al. (1973) free-fall terminal velocity benchmark: v(D) = 9.65 - 10.3 * exp(-0.6 * D)
    d_grid = np.linspace(0.52, 6.5, 200)
    v_atlas = 9.65 - 10.3 * np.exp(-0.6 * d_grid)
    ax.plot(d_grid, v_atlas, color="#F43F5E", linestyle="--", linewidth=2.2, label="Atlas et al. (1973) Free-Fall Terminal Velocity")

    ax.set_xlim(0.4, 9.8)
    ax.set_ylim(0.5, 12.3)
    ax.set_title("Diameter vs Velocity Density & Canopy-Drip Departure from Terminal Velocity")
    ax.set_xlabel("Diameter (mm)")
    ax.set_ylabel("Velocity (m/s)")
    ax.legend(loc="upper right", framealpha=0.92)
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "05_diameter_vs_velocity_density.png", bbox_inches="tight")
    plt.close(fig)


def plot_feature_vs_volume_relationships(sample: pd.DataFrame, metrics: dict) -> None:
    corr_df = metrics["corr"].set_index(["Feature_X", "Feature_Y"])
    r_dv = corr_df.loc[("Diameter_mm", "Volume_mm3"), "Full_Dataset_Pearson_r"]
    r_vv = corr_df.loc[("Velocity_m_s", "Volume_mm3"), "Full_Dataset_Pearson_r"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2))

    # Left: Diameter vs Volume (deterministic cubic identity)
    sub = sample.sample(n=30_000, random_state=42)
    ax1.scatter(sub["Diameter_mm"], sub["Volume_mm3"], s=6, alpha=0.35, color="#2563EB", label="Observed Drops (n=30,000)")
    d_line = np.linspace(0.52, 9.7, 300)
    v_line = (math.pi / 6.0) * d_line ** 3
    ax1.plot(d_line, v_line, color="#DC2626", linewidth=2.0, linestyle="--", label=r"Exact Formula: $V = (\pi/6) D^3$")
    ax1.set_title(f"Diameter vs Volume (Pearson r = {r_dv:.4f}, Spearman = 1.0000)")
    ax1.set_xlabel("Diameter (mm)")
    ax1.set_ylabel("Volume (mm^3)")
    ax1.legend(loc="upper left")

    # Right: Velocity vs Volume (log y-scale)
    ax2.scatter(sub["Velocity_m_s"], sub["Volume_mm3"], s=5, alpha=0.2, color="#059669", label="Observed Drops (n=30,000)")
    ax2.set_yscale("log")
    ax2.set_title(f"Velocity vs Volume (Pearson r = {r_vv:.4f}, Near-Zero Linear Signal)")
    ax2.set_xlabel("Velocity (m/s)")
    ax2.set_ylabel("Volume (mm^3, log10 scale)")
    ax2.legend(loc="upper right")

    fig.suptitle("Feature-to-Target Relationships: Geometric Identity vs Independent Predictor", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "06_feature_vs_volume_relationships.png", bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmaps(metrics: dict) -> None:
    corr_df = metrics["corr"]
    cols = ["Diameter_mm", "Velocity_m_s", "Volume_mm3", "Log10_Diameter", "Log10_Volume"]
    pearson_mat = np.eye(len(cols))
    spearman_mat = np.eye(len(cols))

    for _, row in corr_df.iterrows():
        x, y = row["Feature_X"], row["Feature_Y"]
        if x in cols and y in cols:
            i, j = cols.index(x), cols.index(y)
            pearson_mat[i, j] = pearson_mat[j, i] = row["Full_Dataset_Pearson_r"]
            spearman_mat[i, j] = spearman_mat[j, i] = row["Full_Dataset_Spearman_rho"]

    # Fill symmetric log10 vs linear self-monotonic pairs
    for i, c1 in enumerate(cols):
        for j, c2 in enumerate(cols):
            if i == j:
                continue
            if {c1, c2} == {"Diameter_mm", "Log10_Diameter"} or {c1, c2} == {"Volume_mm3", "Log10_Volume"}:
                spearman_mat[i, j] = 1.0
            if {c1, c2} == {"Diameter_mm", "Log10_Volume"} or {c1, c2} == {"Volume_mm3", "Log10_Diameter"}:
                spearman_mat[i, j] = 1.0

    # Compute exact remaining Pearson entries from sample only if missing (e.g., Diam vs Log10_Diam)
    sample = pd.read_csv(SAMPLE_CSV, usecols=["Diameter_mm", "Velocity_m_s", "Volume_mm3"])
    sample["Log10_Diameter"] = np.log10(sample["Diameter_mm"])
    sample["Log10_Volume"] = np.log10(sample["Volume_mm3"])
    sample_p = sample[cols].corr(method="pearson").to_numpy()
    for i in range(len(cols)):
        for j in range(len(cols)):
            if i != j and pearson_mat[i, j] == 0.0:
                pearson_mat[i, j] = sample_p[i, j]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    sns.heatmap(pd.DataFrame(pearson_mat, index=cols, columns=cols), annot=True, fmt=".4f", cmap="RdBu_r", vmin=-1, vmax=1, square=True, ax=ax1, cbar_kws={"label": "Pearson r"})
    ax1.set_title("Pearson Linear Correlation (Full 12.46M Dataset)")
    ax1.tick_params(axis="x", rotation=25)

    sns.heatmap(pd.DataFrame(spearman_mat, index=cols, columns=cols), annot=True, fmt=".4f", cmap="RdBu_r", vmin=-1, vmax=1, square=True, ax=ax2, cbar_kws={"label": "Spearman rho"})
    ax2.set_title("Spearman Rank Correlation (Full 12.46M Dataset)")
    ax2.tick_params(axis="x", rotation=25)

    fig.suptitle("Linear vs Monotonic Feature Correlation Structure", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "07_correlation_heatmaps.png", bbox_inches="tight")
    plt.close(fig)


def plot_condition_comparison(metrics: dict) -> None:
    cond = metrics["cond"].sort_values(["Intensity_Code", "Tree_Replicate"]).copy()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.8), sharey=True)

    y = np.arange(len(cond))
    labels = cond["Condition"].tolist()

    # Panel 1: Diameter Mean & Median
    axes[0].barh(y - 0.18, cond["Diam_Mean"], height=0.35, color="#3B82F6", label="Mean Diameter (mm)")
    axes[0].barh(y + 0.18, cond["Diam_Median"], height=0.35, color="#93C5FD", label="Median Diameter (mm)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Diameter (mm)")
    axes[0].set_title("Diameter by Condition")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=True)

    # Panel 2: Velocity Mean & Median
    axes[1].barh(y - 0.18, cond["Vel_Mean"], height=0.35, color="#0284C7", label="Mean Velocity (m/s)")
    axes[1].barh(y + 0.18, cond["Vel_Median"], height=0.35, color="#7DD3FC", label="Median Velocity (m/s)")
    axes[1].set_xlabel("Velocity (m/s)")
    axes[1].set_title("Velocity by Condition")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=True)

    # Panel 3: Condition-wise Pearson r(Diameter, Velocity)
    colors = ["#059669" if v >= 0 else "#DC2626" for v in cond["Pearson_Diam_Vel"]]
    axes[2].barh(y, cond["Pearson_Diam_Vel"], color=colors, height=0.6)
    axes[2].axvline(0.1933, color="#1E293B", linestyle="--", linewidth=1.3, label="Overall r = +0.1933")
    axes[2].axvline(0.0, color="#000000", linewidth=0.9)
    axes[2].set_xlabel("Pearson Correlation r(Diameter, Velocity)")
    axes[2].set_title("Diameter-Velocity Correlation Heterogeneity")
    axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), frameon=True)

    fig.suptitle("Condition-Stratified Analysis Across All 17 Experimental Runs (N = 12,461,324)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "08_condition_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_temporal_coverage(metrics: dict) -> None:
    daily = metrics["daily"].copy()
    sched = metrics["sched"].copy()

    # Build full calendar range 2016-06-13 to 2016-06-20 to explicitly show the 2-day gap
    full_dates = pd.date_range("2016-06-13", "2016-06-20", freq="D").strftime("%Y-%m-%d")
    daily_full = pd.DataFrame({"Date": full_dates}).merge(daily, on="Date", how="left").fillna({"Records": 0, "Active_Minutes": 0})

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.8))

    # Panel 1: Daily drop count + missing Jun 18-19 highlight
    bar_colors = ["#2563EB" if r > 0 else "#E2E8F0" for r in daily_full["Records"]]
    bars = ax1.bar(daily_full["Date"], daily_full["Records"] / 1e6, color=bar_colors, edgecolor="#1E293B", linewidth=0.6)
    intensity_notes = {
        "2016-06-13": "030 mm/h\n(120m)",
        "2016-06-14": "040 mm/h\n(120m)",
        "2016-06-15": "015 mm/h\n(120m)",
        "2016-06-16": "050 mm/h\n(90m cutoff)",
        "2016-06-17": "100 mm/h\n(90m cutoff)",
        "2016-06-18": "GAP\n(No Data)",
        "2016-06-19": "GAP\n(No Data)",
        "2016-06-20": "020 mm/h\n(1b,1c only)",
    }
    for bar, d_str in zip(bars, daily_full["Date"]):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}M\n{intensity_notes[d_str]}", ha="center", va="bottom", fontsize=8)
    ax1.set_ylim(0, 5.2)
    ax1.set_ylabel("Deduplicated Drop Records (Millions)")
    ax1.set_title("Daily Observation Volume & Experimental Schedule (2016-06-13 to 2016-06-20)")

    # Panel 2: Active duration (minutes) per Condition
    sched = sched.sort_values(["Start_Date", "Condition"])
    y = np.arange(len(sched))
    c_bars = ["#DC2626" if m < 115 else "#059669" for m in sched["Active_Minutes"]]
    ax2.barh(y, sched["Active_Minutes"], color=c_bars, alpha=0.85, height=0.65)
    ax2.axvline(120, color="#1E293B", linestyle="--", linewidth=1.3, label="Full 120-min Run (00:00-01:59)")
    ax2.axvline(90, color="#D97706", linestyle=":", linewidth=1.3, label="90-min Early Cutoff (050 & 100 runs)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(sched["Condition"])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 135)
    ax2.set_xlabel("Active Recording Duration (Minutes from 00:00:00)")
    ax2.set_title("Active Recording Window per Condition (Only Hours 00 & 01 Exist in RD1)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=True)

    fig.tight_layout()
    fig.savefig(VIZ_DIR / "09_temporal_coverage_profile.png", bbox_inches="tight")
    plt.close(fig)


def plot_outlier_diagnostics(metrics: dict) -> None:
    out = metrics["outliers"].reset_index()
    out_cond = metrics["outliers_cond"].sort_values("Pct_gt_2mm", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6))

    # Left: Outlier method comparison (%)
    x = np.arange(len(out))
    w = 0.2
    ax1.bar(x - 1.5 * w, out["IQR_1_5_Pct"], width=w, label="IQR (1.5x)", color="#3B82F6")
    ax1.bar(x - 0.5 * w, out["IQR_3_0_Pct"], width=w, label="Extreme IQR (3.0x)", color="#1D4ED8")
    ax1.bar(x + 0.5 * w, out["Z_gt_3_Pct"], width=w, label="Z-Score (|z| > 3)", color="#F59E0B")
    ax1.bar(x + 1.5 * w, out["ModZ_gt_3_5_Pct"], width=w, label="Modified Z (|Mz| > 3.5)", color="#DC2626")
    ax1.set_xticks(x)
    ax1.set_xticklabels(out["Feature"])
    ax1.set_ylabel("Flagged Observations (% of 12.46M)")
    ax1.set_title("Statistical Outlier Detection Rate by Method")
    ax1.legend(loc="upper left")

    # Right: Physical tail (>2mm and >5mm) by Condition
    y = np.arange(len(out_cond))
    ax2.barh(y - 0.18, out_cond["Pct_gt_2mm"], height=0.35, color="#F97316", label="Diameter > 2.0 mm (%)")
    ax2.barh(y + 0.18, out_cond["Pct_gt_5mm"], height=0.35, color="#B91C1C", label="Diameter > 5.0 mm (Breakup Regime %)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(out_cond["Condition"])
    ax2.set_xlabel("Share of Condition Drops (%)")
    ax2.set_title("Large & Breakup-Regime Drops by Condition")
    ax2.legend(loc="lower right")

    fig.suptitle("Outlier Methodology Comparison & Physical Extremes (Full 12.46M Dataset)", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(VIZ_DIR / "10_outlier_diagnostics.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Generate all 10 scientific EDA & diagnostic plots."""
    ensure_output_dirs()
    sample, metrics = _load_inputs()
    plot_diameter_distribution(sample, metrics)
    plot_velocity_distribution(sample, metrics)
    plot_volume_distribution(sample, metrics)
    plot_feature_boxplots(sample)
    plot_diameter_vs_velocity_density(sample, metrics)
    plot_feature_vs_volume_relationships(sample, metrics)
    plot_correlation_heatmaps(metrics)
    plot_condition_comparison(metrics)
    plot_temporal_coverage(metrics)
    plot_outlier_diagnostics(metrics)
    print(f"Generated 10 visualizations in: {VIZ_DIR}")


if __name__ == "__main__":
    main()
