# Rain Drop Volume Prediction Using AI
## Statistical Analysis Report

**Report Date:** 10 December 2026  
**Author:** Shekhar Dayama (`Shekhar0523`)  
**Metrics Source:** `reports/eda/metrics/descriptive_stats_overall.csv`, `correlations_overall.csv`, `correlations_by_condition.csv`, `statistical_tests.csv`, `temporal_daily.csv`, `temporal_hourly_overall.csv`  

---

## 1. Distribution Shape: Skewness, Kurtosis & Dispersion

All three physical measurements deviate substantially from Gaussian normality across the **12,461,324 deduplicated observations**:

| Feature | Mean | Median | Mean / Median Ratio | Std. Dev. | IQR | Skewness | Excess Kurtosis | Distribution Character |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Diameter_mm` | 0.7679 | 0.7000 | 1.097 | 0.3151 | 0.2010 | **+8.6050** | **+109.8955** | Strongly right-skewed, heavy upper tail (leptokurtic) |
| `Velocity_m_s` | 2.3117 | 2.0210 | 1.144 | 1.0400 | 1.3920 | **+1.2117** | **+1.8907** | Moderately right-skewed, slight heavy tail |
| `Volume_mm3` | 0.4977 | 0.1796 | **2.771** | 3.9638 | 0.1668 | **+21.3683** | **+574.1459** | Extreme power-law-like right tail (cubic amplification) |

Because `Volume_mm3` scales with `Diameter_mm^3`, its standard deviation (`3.9638 mm³`) is **7.96x** its mean and **22.1x** its median (`0.1796 mm³`). Parametric summaries (mean, std, Pearson `r`) are therefore heavily influenced by the top 0.1% extreme tail (`Volume_mm3 >= 77.38 mm³`), making non-parametric statistics (median, IQR, MAD, Spearman `rho`, Kruskal-Wallis) essential.

---

## 2. Full-Dataset & Stratified Correlation Analysis

Both exact full-population (`N = 12,461,324`) and stratified sample (`n = 204,000`, 12,000 per Condition) correlations were computed:

| Variable Pair | Full Pearson `r` (12.46M) | Full Spearman `rho` (12.46M) | Stratified Pearson `r` (204k) | Pearson `p`-value | Stratified Spearman `rho` (204k) | Spearman `p`-value |
|---|---:|---:|---:|---:|---:|---:|
| `Diameter_mm` vs `Velocity_m_s` | **+0.1933** | **+0.1304** | +0.2326 | $< 10^{-300}$ | +0.2910 | $< 10^{-300}$ |
| `Diameter_mm` vs `Volume_mm3` | **+0.8000** | **+1.0000** | +0.8075 | $< 10^{-300}$ | +1.0000 | $< 10^{-300}$ |
| `Velocity_m_s` vs `Volume_mm3` | **+0.0293** | **+0.1304** | +0.0201 | $1.18 \times 10^{-19}$ | +0.2910 | $< 10^{-300}$ |
| `Log10_Diameter` vs `Log10_Volume` | **+1.0000** | **+1.0000** | +1.0000 | $< 10^{-300}$ | +1.0000 | $< 10^{-300}$ |
| `Log10_Diameter` vs `Velocity_m_s` | **+0.2392** | **+0.1304** | +0.3298 | $< 10^{-300}$ | +0.2910 | $< 10^{-300}$ |
| `Log10_Volume` vs `Velocity_m_s` | **+0.2392** | **+0.1304** | +0.3298 | $< 10^{-300}$ | +0.2910 | $< 10^{-300}$ |

### Key Correlation Insights
1. **Linear vs. Monotonic Divergence (`Diameter` vs `Volume`):** Even though `Volume_mm3` is an exact deterministic function of `Diameter_mm`, Pearson `r` is `0.8000` (not `1.0`) purely because the relationship $V \propto D^3$ is nonlinear! Under a log10 transform (`Log10_Volume = log10(pi/6) + 3 * Log10_Diameter`), Pearson `r` becomes **`1.0000`**, and Spearman `rho` is **`1.0000`** because the transformation is strictly monotonic.
2. **Weak Global `Velocity` vs `Volume` Signal:** Globally, `Velocity_m_s` explains less than `0.09%` ($r^2 = 0.0293^2 = 0.00086$) of the linear variance in `Volume_mm3`. Log-transforming `Diameter`/`Volume` lifts Pearson correlation with `Velocity` to `0.2392` (`r² = 5.7%`), still modest.
3. **Sample-Size Caution on `p`-values:** With $N = 12.46\text{M}$ (or $n = 204\text{k}$), even negligible effect sizes ($r = 0.02$) yield $p < 10^{-19}$. Effect sizes ($r$, $\rho$, $R^2$)—not $p$-values alone—must govern scientific conclusions.

---

## 3. Condition-Wise Correlation Heterogeneity (Simpson-Style Aggregation Effect)

The global `r(Diameter, Velocity) = +0.1933` masks dramatic reversals across experimental conditions (`correlations_by_condition.csv`, `visualizations/08_condition_comparison.png`):

- **Strongest Positive Associations:**
  - `Foliated_Cedar1c_015`: Pearson `r = +0.6317` (Spearman `rho = +0.5879`)
  - `Foliated_Cedar1c_050`: Pearson `r = +0.5015` (Spearman `rho = +0.2638`)
  - `Foliated_Cedar1a_050`: Pearson `r = +0.4377` (Spearman `rho = +0.2797`)
- **Near-Zero or Negative Associations:**
  - `Foliated_Cedar1b_040`: Pearson `r = +0.0367` (Spearman `rho = -0.0356`)
  - `Foliated_Cedar1a_040`: Pearson `r = -0.0612` (Spearman `rho = -0.1801`)
  - `Foliated_Cedar1c_040`: Pearson `r = -0.1327` (Spearman `rho = -0.1820`)

**Physical Mechanism:** In `040` runs (`1a_040`, `1c_040`), abundant slow-moving canopy drip drops (`D > 2 mm`, `V ≈ 1.5–2.5 m/s`) coexist with faster small throughfall droplets, pulling the Diameter–Velocity slope flat or negative (`visualizations/05_diameter_vs_velocity_density.png`).

---

## 4. Non-Parametric Group Significance Tests (`n = 204,000`)

| Hypothesis Test | Statistic | `p`-value | Conclusion |
|---|---:|---:|---|
| Kruskal–Wallis H: `Diameter_mm` across 17 `Condition`s | $H = 11,030.65$ | $< 10^{-300}$ | Highly significant distributional shift across conditions |
| Kruskal–Wallis H: `Velocity_m_s` across 17 `Condition`s | $H = 33,819.33$ | $< 10^{-300}$ | Strongest condition separation occurs in fall velocity |
| Kruskal–Wallis H: `Volume_mm3` across 17 `Condition`s | $H = 11,030.65$ | $< 10^{-300}$ | Identical $H$ to `Diameter_mm` due to monotonic cubic map |
| Mann–Whitney U: `Velocity_m_s` (`D > 5 mm` vs `D <= 5 mm`) | $U = 26,394,086.5$ | $2.25 \times 10^{-7}$ | Extreme-diameter drops exhibit statistically distinct velocities |

---

## 5. Temporal Statistical Trends

- **Daily Mean Diameter:** Ranges from `0.7301 mm` (`2016-06-13`, `030` mm/h) to `0.8248 mm` (`2016-06-15`, `015` mm/h).
- **Daily Mean Velocity:** Ranges from `1.9628 m/s` (`2016-06-14`, `040` mm/h) to `2.7979 m/s` (`2016-06-15`, `015` mm/h).
- **Hour-of-Day Comparison:** Only `Hour 00` (`7,271,684` drops, mean `D = 0.7740 mm`, mean `V = 2.3429 m/s`) and `Hour 01` (`5,189,640` drops, mean `D = 0.7593 mm`, mean `V = 2.2681 m/s`) exist; `Hour 01` has fewer drops largely because `050` and `100` runs cut off at `01:29:59`.
- **Causation Disclaimer:** Observed correlations reflect experimental geometry (tree canopy replicate, nozzle intensity, disdrometer height) and statistical association, not causal atmospheric mechanisms.
