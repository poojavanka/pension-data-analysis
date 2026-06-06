"""
=============================================================================
Government Pension Data Analysis
Author  : Pooja Vanka | Senior Data Analyst
GitHub  : github.com/poojavanka
LinkedIn: linkedin.com/in/poojavanka
=============================================================================

PROJECT OVERVIEW
----------------
This project performs end-to-end exploratory data analysis (EDA),
statistical analysis, predictive modeling, and data visualization on a
simulated government pension dataset (modeled after NYSLRS-style records).

SKILLS DEMONSTRATED
-------------------
  - Data wrangling & cleaning with pandas / NumPy
  - Exploratory Data Analysis (EDA)
  - Statistical analysis (descriptive stats, correlation, distributions)
  - Predictive analytics (Linear Regression, retirement benefit forecasting)
  - A/B testing (hypothesis testing with scipy)
  - Data visualization (matplotlib, seaborn)
  - KPI reporting & business insight generation
  - ETL simulation (extract → transform → load pipeline)
  - Data quality checks & governance rules
  - Root cause analysis on data anomalies

TOOLS  : Python 3.x, pandas, NumPy, matplotlib, seaborn, scikit-learn, scipy
Dataset: Synthetically generated — 10,000 employee pension records
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import warnings
warnings.filterwarnings("ignore")

# ── Visual theme ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#FAFAFA",
    "axes.facecolor":   "#FFFFFF",
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "axes.grid":        True,
    "grid.alpha":       0.3,
    "font.family":      "DejaVu Sans",
    "font.size":        10,
})
PALETTE = ["#0E7C7B", "#C9A84C", "#0A1628", "#14A8A6", "#D85A30", "#6B7280"]

print("=" * 65)
print("  GOVERNMENT PENSION DATA ANALYSIS")
print("  Author: Pooja Vanka | Senior Data Analyst")
print("=" * 65)


# =============================================================================
# SECTION 1 — ETL: GENERATE & LOAD SYNTHETIC PENSION DATASET
# =============================================================================
print("\n[1/7] ETL — Generating synthetic pension dataset (10,000 records)...")

np.random.seed(42)
N = 10_000

departments = ["Administration", "Public Safety", "Education",
                "Healthcare", "Infrastructure", "Finance", "Legal", "IT"]
tiers       = ["Tier 1", "Tier 2", "Tier 3", "Tier 4", "Tier 5", "Tier 6"]
statuses    = ["Active", "Retired", "Deferred", "Disability"]
status_wts  = [0.55, 0.30, 0.10, 0.05]
regions     = ["Upstate NY", "NYC Metro", "Long Island", "Hudson Valley", "Western NY"]

df = pd.DataFrame({
    "employee_id":       [f"EMP{str(i).zfill(6)}" for i in range(1, N+1)],
    "department":        np.random.choice(departments, N),
    "tier":              np.random.choice(tiers, N, p=[0.05,0.10,0.20,0.25,0.25,0.15]),
    "region":            np.random.choice(regions, N),
    "status":            np.random.choice(statuses, N, p=status_wts),
    "years_of_service":  np.clip(np.random.normal(18, 9, N).astype(int), 1, 40),
    "age_at_retirement": np.clip(np.random.normal(62, 5, N).astype(int), 50, 75),
    "final_avg_salary":  np.clip(np.random.normal(72_000, 18_000, N), 30_000, 160_000).round(2),
    "contribution_rate": np.clip(np.random.normal(0.06, 0.015, N), 0.03, 0.12).round(4),
    "vesting_year":      np.random.randint(2000, 2022, N),
    "gender":            np.random.choice(["M", "F", "Other"], N, p=[0.48, 0.50, 0.02]),
})

# Inject realistic pension benefit formula: benefit = FAS × years × tier_factor
tier_factors = {"Tier 1":0.0200,"Tier 2":0.0185,"Tier 3":0.0175,
                "Tier 4":0.0167,"Tier 5":0.0160,"Tier 6":0.0150}
df["tier_factor"]      = df["tier"].map(tier_factors)
df["annual_benefit"]   = (df["final_avg_salary"] * df["years_of_service"] * df["tier_factor"]).round(2)
df["monthly_benefit"]  = (df["annual_benefit"] / 12).round(2)
df["replacement_ratio"]= (df["annual_benefit"] / df["final_avg_salary"]).round(4)

# Inject intentional data quality issues for root cause demo
noise_idx = np.random.choice(df.index, 150, replace=False)
df.loc[noise_idx[:50], "annual_benefit"]   = -99
df.loc[noise_idx[50:100], "final_avg_salary"] = np.nan
df.loc[noise_idx[100:], "years_of_service"]   = 0

print(f"   ✓ Dataset generated: {len(df):,} records | {df.shape[1]} columns")


# =============================================================================
# SECTION 2 — DATA QUALITY & GOVERNANCE CHECKS
# =============================================================================
print("\n[2/7] Data Quality & Governance Checks...")

issues = {}
issues["negative_benefits"]    = (df["annual_benefit"] < 0).sum()
issues["missing_salary"]       = df["final_avg_salary"].isna().sum()
issues["zero_service_years"]   = (df["years_of_service"] == 0).sum()
issues["replacement_over_100"] = (df["replacement_ratio"] > 1.0).sum()

total_issues = sum(issues.values())
print(f"   Data quality issues detected: {total_issues}")
for k, v in issues.items():
    flag = "⚠" if v > 0 else "✓"
    print(f"   {flag}  {k.replace('_',' ').title()}: {v} records")

# Fix: apply governance rules
df = df[df["annual_benefit"] >= 0]
df = df.dropna(subset=["final_avg_salary"])
df = df[df["years_of_service"] > 0]
df["replacement_ratio"] = df["replacement_ratio"].clip(upper=1.0)

print(f"\n   ✓ After cleaning: {len(df):,} records retained")
print(f"   ✓ Data quality pass rate: {len(df)/N*100:.1f}%")


# =============================================================================
# SECTION 3 — EXPLORATORY DATA ANALYSIS & KPI SUMMARY
# =============================================================================
print("\n[3/7] Exploratory Data Analysis & KPI Reporting...")

kpis = {
    "Total Employees":          f"{len(df):,}",
    "Avg Annual Benefit":       f"${df['annual_benefit'].mean():,.0f}",
    "Median Final Avg Salary":  f"${df['final_avg_salary'].median():,.0f}",
    "Avg Years of Service":     f"{df['years_of_service'].mean():.1f} yrs",
    "Avg Replacement Ratio":    f"{df['replacement_ratio'].mean()*100:.1f}%",
    "Active Members":           f"{(df['status']=='Active').sum():,}",
    "Retired Members":          f"{(df['status']=='Retired').sum():,}",
    "Avg Retirement Age":       f"{df['age_at_retirement'].mean():.1f} yrs",
}

print("\n   ╔══════════════════════════════════════╗")
print("   ║         PENSION FUND KPI SUMMARY     ║")
print("   ╠══════════════════════════════════════╣")
for k, v in kpis.items():
    print(f"   ║  {k:<28} {v:>7} ║")
print("   ╚══════════════════════════════════════╝")


# =============================================================================
# SECTION 4 — STATISTICAL ANALYSIS
# =============================================================================
print("\n[4/7] Statistical Analysis...")

# Descriptive stats
desc = df[["annual_benefit","final_avg_salary","years_of_service","replacement_ratio"]].describe()
print("\n   Descriptive Statistics:")
print(desc.to_string())

# Correlation
corr = df[["annual_benefit","final_avg_salary","years_of_service",
           "contribution_rate","replacement_ratio"]].corr()
print("\n   Correlation Matrix (key metrics):")
print(corr.round(3).to_string())

# Tier-level benefit analysis
tier_stats = df.groupby("tier")["annual_benefit"].agg(["mean","median","std","count"])
tier_stats.columns = ["Mean Benefit","Median Benefit","Std Dev","Count"]
print("\n   Average Annual Benefit by Tier:")
print(tier_stats.round(0).to_string())

# Department-level analysis
dept_stats = df.groupby("department").agg(
    avg_benefit    = ("annual_benefit","mean"),
    avg_service    = ("years_of_service","mean"),
    total_liability= ("annual_benefit","sum"),
    headcount      = ("employee_id","count")
).sort_values("total_liability", ascending=False)
print("\n   Department Summary (sorted by total liability):")
print(dept_stats.round(0).to_string())


# =============================================================================
# SECTION 5 — A/B TESTING: DO TIER 4 & TIER 5 HAVE DIFFERENT BENEFITS?
# =============================================================================
print("\n[5/7] A/B Testing — Tier 4 vs Tier 5 Benefit Comparison...")

tier4 = df[df["tier"] == "Tier 4"]["annual_benefit"]
tier5 = df[df["tier"] == "Tier 5"]["annual_benefit"]

t_stat, p_value = stats.ttest_ind(tier4, tier5)
cohens_d = (tier4.mean() - tier5.mean()) / np.sqrt(
    (tier4.std()**2 + tier5.std()**2) / 2)

print(f"\n   Tier 4  — Mean: ${tier4.mean():,.0f} | n={len(tier4):,}")
print(f"   Tier 5  — Mean: ${tier5.mean():,.0f} | n={len(tier5):,}")
print(f"   T-statistic : {t_stat:.4f}")
print(f"   P-value     : {p_value:.6f}")
print(f"   Cohen's d   : {cohens_d:.4f} (effect size)")
conclusion = "SIGNIFICANT" if p_value < 0.05 else "NOT SIGNIFICANT"
print(f"   Result      : {conclusion} difference at 95% confidence level")
if p_value < 0.05:
    print(f"   → Tier 4 members receive ${tier4.mean()-tier5.mean():,.0f}/yr more on average than Tier 5")


# =============================================================================
# SECTION 6 — PREDICTIVE ANALYTICS: FORECAST ANNUAL BENEFIT
# =============================================================================
print("\n[6/7] Predictive Analytics — Forecasting Annual Benefit...")

features = ["years_of_service", "final_avg_salary", "age_at_retirement",
            "contribution_rate", "tier_factor"]
X = df[features]
y = df["annual_benefit"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2  = r2_score(y_test, y_pred)

print(f"\n   Model        : Linear Regression")
print(f"   Train size   : {len(X_train):,} records")
print(f"   Test size    : {len(X_test):,} records")
print(f"   R² Score     : {r2:.4f}  ({r2*100:.1f}% variance explained)")
print(f"   MAE          : ${mae:,.0f}")

print("\n   Feature Coefficients:")
for feat, coef in sorted(zip(features, model.coef_), key=lambda x: abs(x[1]), reverse=True):
    print(f"   {feat:<25} {coef:>12.2f}")

# Sample prediction
sample = pd.DataFrame([{
    "years_of_service": 25,
    "final_avg_salary": 80_000,
    "age_at_retirement": 62,
    "contribution_rate": 0.06,
    "tier_factor": 0.0167
}])
pred_benefit = model.predict(sample)[0]
print(f"\n   Sample Prediction:")
print(f"   → 25 yrs service, $80K salary, age 62, Tier 4")
print(f"   → Predicted Annual Benefit: ${pred_benefit:,.0f}/yr (${pred_benefit/12:,.0f}/mo)")


# =============================================================================
# SECTION 7 — DATA VISUALIZATION DASHBOARD
# =============================================================================
print("\n[7/7] Generating Visualizations...")

fig = plt.figure(figsize=(18, 14), facecolor="#FAFAFA")
fig.suptitle("Government Pension Fund — Data Analysis Dashboard\nPooja Vanka | Senior Data Analyst",
             fontsize=15, fontweight="bold", color="#0A1628", y=0.98)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

# ── Plot 1: Annual Benefit Distribution ──────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.hist(df["annual_benefit"], bins=50, color=PALETTE[0], alpha=0.85, edgecolor="white")
ax1.axvline(df["annual_benefit"].mean(), color=PALETTE[1], lw=2, linestyle="--", label=f"Mean: ${df['annual_benefit'].mean():,.0f}")
ax1.axvline(df["annual_benefit"].median(), color=PALETTE[4], lw=2, linestyle=":", label=f"Median: ${df['annual_benefit'].median():,.0f}")
ax1.set_title("Annual Benefit Distribution", fontweight="bold", color="#0A1628")
ax1.set_xlabel("Annual Benefit ($)")
ax1.set_ylabel("Count")
ax1.legend(fontsize=8)

# ── Plot 2: Avg Benefit by Tier ───────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
tier_avg = df.groupby("tier")["annual_benefit"].mean().sort_values(ascending=False)
bars = ax2.bar(tier_avg.index, tier_avg.values, color=PALETTE[:6], edgecolor="white")
for bar in bars:
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+200,
             f"${bar.get_height():,.0f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
ax2.set_title("Avg Annual Benefit by Tier", fontweight="bold", color="#0A1628")
ax2.set_xlabel("Pension Tier")
ax2.set_ylabel("Avg Annual Benefit ($)")

# ── Plot 3: Member Status Breakdown ──────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
status_counts = df["status"].value_counts()
wedges, texts, autotexts = ax3.pie(
    status_counts, labels=status_counts.index, autopct="%1.1f%%",
    colors=PALETTE[:4], startangle=90, pctdistance=0.80)
for at in autotexts:
    at.set_fontsize(9); at.set_fontweight("bold")
ax3.set_title("Member Status Distribution", fontweight="bold", color="#0A1628")

# ── Plot 4: Years of Service vs Annual Benefit ────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
sample_df = df.sample(1000, random_state=42)
sc = ax4.scatter(sample_df["years_of_service"], sample_df["annual_benefit"],
                 c=sample_df["final_avg_salary"], cmap="YlOrRd", alpha=0.5, s=15)
plt.colorbar(sc, ax=ax4, label="Final Avg Salary ($)")
m, b = np.polyfit(sample_df["years_of_service"], sample_df["annual_benefit"], 1)
x_line = np.linspace(1, 40, 100)
ax4.plot(x_line, m*x_line+b, color=PALETTE[0], lw=2, label=f"Trend line")
ax4.set_title("Years of Service vs Annual Benefit", fontweight="bold", color="#0A1628")
ax4.set_xlabel("Years of Service")
ax4.set_ylabel("Annual Benefit ($)")
ax4.legend(fontsize=8)

# ── Plot 5: Avg Benefit by Department ─────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 1])
dept_avg = df.groupby("department")["annual_benefit"].mean().sort_values()
ax5.barh(dept_avg.index, dept_avg.values, color=PALETTE[0], alpha=0.85, edgecolor="white")
for i, v in enumerate(dept_avg.values):
    ax5.text(v+100, i, f"${v:,.0f}", va="center", fontsize=8)
ax5.set_title("Avg Annual Benefit by Department", fontweight="bold", color="#0A1628")
ax5.set_xlabel("Avg Annual Benefit ($)")

# ── Plot 6: A/B Test — Tier 4 vs Tier 5 ──────────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
ax6.hist(tier4, bins=40, alpha=0.7, color=PALETTE[0], label=f"Tier 4 (n={len(tier4):,})", density=True)
ax6.hist(tier5, bins=40, alpha=0.7, color=PALETTE[1], label=f"Tier 5 (n={len(tier5):,})", density=True)
ax6.axvline(tier4.mean(), color=PALETTE[0], lw=2, linestyle="--")
ax6.axvline(tier5.mean(), color=PALETTE[1], lw=2, linestyle="--")
ax6.set_title(f"A/B Test: Tier 4 vs Tier 5\np-value={p_value:.4f} ({'Significant ✓' if p_value<0.05 else 'Not Significant'})",
              fontweight="bold", color="#0A1628")
ax6.set_xlabel("Annual Benefit ($)")
ax6.set_ylabel("Density")
ax6.legend(fontsize=8)

# ── Plot 7: Actual vs Predicted (Regression) ─────────────────────────────────
ax7 = fig.add_subplot(gs[2, 0])
ax7.scatter(y_test[:500], y_pred[:500], alpha=0.4, color=PALETTE[0], s=12)
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
ax7.plot(lims, lims, color=PALETTE[1], lw=2, linestyle="--", label="Perfect prediction")
ax7.set_title(f"Actual vs Predicted Benefit\nR² = {r2:.3f} | MAE = ${mae:,.0f}",
              fontweight="bold", color="#0A1628")
ax7.set_xlabel("Actual Annual Benefit ($)")
ax7.set_ylabel("Predicted Annual Benefit ($)")
ax7.legend(fontsize=8)

# ── Plot 8: Replacement Ratio by Tier ────────────────────────────────────────
ax8 = fig.add_subplot(gs[2, 1])
tier_order = ["Tier 1","Tier 2","Tier 3","Tier 4","Tier 5","Tier 6"]
data_to_plot = [df[df["tier"]==t]["replacement_ratio"].values for t in tier_order]
bp = ax8.boxplot(data_to_plot, labels=tier_order, patch_artist=True, notch=False)
for patch, color in zip(bp["boxes"], PALETTE):
    patch.set_facecolor(color); patch.set_alpha(0.7)
ax8.axhline(df["replacement_ratio"].mean(), color="red", lw=1.5,
            linestyle="--", label=f"Overall avg: {df['replacement_ratio'].mean()*100:.1f}%")
ax8.set_title("Replacement Ratio by Tier", fontweight="bold", color="#0A1628")
ax8.set_xlabel("Pension Tier")
ax8.set_ylabel("Replacement Ratio")
ax8.legend(fontsize=8)

# ── Plot 9: Total Liability by Region ─────────────────────────────────────────
ax9 = fig.add_subplot(gs[2, 2])
region_liability = df.groupby("region")["annual_benefit"].sum().sort_values(ascending=False) / 1e6
ax9.bar(region_liability.index, region_liability.values,
        color=PALETTE[:5], edgecolor="white", alpha=0.85)
for i, v in enumerate(region_liability.values):
    ax9.text(i, v+0.5, f"${v:.0f}M", ha="center", fontsize=8, fontweight="bold")
ax9.set_title("Total Annual Liability by Region", fontweight="bold", color="#0A1628")
ax9.set_xlabel("Region")
ax9.set_ylabel("Total Liability ($M)")
ax9.tick_params(axis="x", rotation=20)

plt.savefig("/mnt/user-data/outputs/pension_dashboard.png", dpi=150,
            bbox_inches="tight", facecolor="#FAFAFA")
print("   ✓ Dashboard saved → pension_dashboard.png")

print("\n" + "=" * 65)
print("  ANALYSIS COMPLETE")
print(f"  Records analyzed   : {len(df):,}")
print(f"  Data quality rate  : {len(df)/N*100:.1f}%")
print(f"  Prediction R²      : {r2*100:.1f}%")
print(f"  A/B test p-value   : {p_value:.6f} (Tier 4 vs Tier 5)")
print("=" * 65)
print("\n  GitHub: github.com/poojavanka")
print("  LinkedIn: linkedin.com/in/poojavanka\n")
