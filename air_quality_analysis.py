
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures without needing a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler


# Configuration

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "AirQuality-Health-UK.csv"
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
TAB_DIR = OUT_DIR / "tables"

POLLUTANTS = ["PM2.5", "NO2", "O3"]

WEIGHTS = {"PM2.5": 0.40, "NO2": 0.35, "O3": 0.25}
ALPHA = 0.05
RANDOM_STATE = 42
SEASON_MAP = {12: "Winter", 1: "Winter", 2: "Winter",
              3: "Spring", 4: "Spring", 5: "Spring",
              6: "Summer", 7: "Summer", 8: "Summer",
              9: "Autumn", 10: "Autumn", 11: "Autumn"}
SEASON_ORDER = ["Winter", "Spring", "Summer", "Autumn"]

sns.set_theme(style="whitegrid", context="notebook")
LOG = [] 

def log(text=""):
    """Print and store a line of output."""
    print(text)
    LOG.append(str(text))


def setup_folders():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)



# 1. Data pre-processing

def load_data(path):
    """Load the CSV and convert Date strings to datetime objects."""
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="coerce")
    return df


def audit_data(df):
    """Report shape, types, missing values and duplicates."""
    log("=== DATA AUDIT ===")
    log(f"Rows: {len(df)}, Columns: {df.shape[1]}")
    log(f"Date range: {df['Date'].min().date()} to {df['Date'].max().date()}")
    log(f"Missing values per column:\n{df.isna().sum().to_string()}")
    log(f"Duplicate rows: {df.duplicated().sum()}")
    log(f"Duplicate City-Date pairs: {df.duplicated(['City', 'Date']).sum()}")


def clean_data(df):
    """
    Handle invalid values, missing values and outliers.
    - Negative pollutant concentrations are physically impossible -> set to NaN.
    - Missing values are imputed with the median of the same city and month
      (keeps local and seasonal context; median is robust to outliers).
    - Outliers in pollutants, temperature and humidity use the 1.5*IQR rule and
      are capped (winsorised) rather than deleted so every day is retained.
    - Hospital admissions outliers are flagged but KEPT: they are genuine surge
      events that matter for public health, not measurement errors.
    """
    df = df.copy()
    df["Month"] = df["Date"].dt.month
    df["Month_Name"] = df["Date"].dt.month_name()

    
    df["Season_Derived"] = df["Month"].map(SEASON_MAP)
    mismatch = (df["Season_Derived"] != df["Season"]).sum()
    log(f"\nSeason labels differing from month-derived season: {mismatch}")
    df["Season"] = df["Season_Derived"]
    df = df.drop(columns="Season_Derived")

   
    log("\n=== CLEANING ===")
    for col in POLLUTANTS:
        n_neg = int((df[col] < 0).sum())
        log(f"Negative {col} readings set to missing: {n_neg}")
        df.loc[df[col] < 0, col] = np.nan

   
    numeric = POLLUTANTS + ["Temperature", "Humidity", "Hospital_Admissions", "Population"]
    for col in numeric:
        n_missing = int(df[col].isna().sum())
        if n_missing:
            df[col] = df[col].fillna(df.groupby(["City", "Month"])[col].transform("median"))
            log(f"Imputed {n_missing} missing {col} values (city-month median)")

   
    rows = []
    for col in POLLUTANTS + ["Temperature", "Humidity", "Hospital_Admissions"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((df[col] < low) | (df[col] > high)).sum())
        action = "kept (genuine surge events)" if col == "Hospital_Admissions" else "capped"
        if col != "Hospital_Admissions":
            df[col] = df[col].clip(lower=max(low, 0) if col in POLLUTANTS else low, upper=high)
        rows.append({"Variable": col, "Lower fence": round(low, 2),
                     "Upper fence": round(high, 2), "Outliers": n_out, "Action": action})
    outlier_table = pd.DataFrame(rows)
    log(outlier_table.to_string(index=False))
    outlier_table.to_csv(TAB_DIR / "outlier_summary.csv", index=False)

   
    seasonal_temp = df.groupby("Season")["Temperature"].mean().reindex(SEASON_ORDER).round(1)
    log(f"\nMean temperature by season (degrees C):\n{seasonal_temp.to_string()}")
    log("NOTE: Autumn/Summer means are implausibly high for UK cities; the temperature "
        "field appears synthetic or mis-scaled, so conclusions about it need caution.")
    return df



# 2. Data transformation

def transform_data(df):
    """One-hot encoding, new features, normalisation and standardisation."""
    df = df.copy()

   
    df["Pollution_Index"] = sum(df[p] * w for p, w in WEIGHTS.items())
    df["Admissions_per_100k"] = df["Hospital_Admissions"] / df["Population"] * 100_000

   
    cols = ["Pollution_Index", "Temperature", "Humidity"]
    mm = MinMaxScaler()
    zs = StandardScaler()
    df[[c + "_MinMax" for c in cols]] = mm.fit_transform(df[cols])
    df[[c + "_Z" for c in cols]] = zs.fit_transform(df[cols])

  
    encoded = pd.get_dummies(df, columns=["City", "Season"], prefix=["City", "Season"], dtype=int)
   
    encoded["City"] = df["City"]
    encoded["Season"] = df["Season"]

    log("\n=== TRANSFORMATION ===")
    log(f"Pollution Index weights: {WEIGHTS}")
    log(f"One-hot columns: {[c for c in encoded.columns if c.startswith(('City_', 'Season_'))]}")
    log(df[["Pollution_Index", "Pollution_Index_MinMax", "Pollution_Index_Z",
            "Temperature_MinMax", "Temperature_Z", "Humidity_MinMax", "Humidity_Z"]]
        .describe().loc[["mean", "std", "min", "max"]].round(3).to_string())
    return encoded



# 3. Descriptive statistics and visualisation

def describe_data(df):
    """Central tendency, dispersion and skewness."""
    cols = ["PM2.5", "NO2", "O3", "Pollution_Index", "Hospital_Admissions", "Admissions_per_100k"]
    rows = []
    for c in cols:
        s = df[c]
        rows.append({
            "Variable": c, "Mean": s.mean(), "Median": s.median(),
            "Mode": s.round(1).mode().iloc[0], "Std": s.std(), "Variance": s.var(),
            "Min": s.min(), "Max": s.max(), "Range": s.max() - s.min(),
            "IQR": s.quantile(0.75) - s.quantile(0.25), "Skewness": stats.skew(s),
        })
    table = pd.DataFrame(rows).round(3)
    table.to_csv(TAB_DIR / "descriptive_statistics.csv", index=False)
    log("\n=== DESCRIPTIVE STATISTICS ===")
    log(table.to_string(index=False))

    log("\nSkewness interpretation:")
    for _, r in table.iterrows():
        k = r["Skewness"]
        label = ("approximately symmetric" if abs(k) < 0.5
                 else "moderately skewed" if abs(k) < 1 else "highly skewed")
        direction = "right (positive)" if k > 0 else "left (negative)"
        if abs(k) < 0.1:
            log(f"  {r['Variable']}: {k:.3f} -> {label} (essentially no skew)")
        else:
            log(f"  {r['Variable']}: {k:.3f} -> {label}, {direction} tail")

    by_city = df.groupby("City")[["PM2.5", "NO2", "O3", "Pollution_Index",
                                  "Hospital_Admissions", "Admissions_per_100k"]].mean().round(3)
    by_season = (df.groupby("Season")[["PM2.5", "NO2", "O3", "Pollution_Index",
                                       "Hospital_Admissions", "Admissions_per_100k"]]
                 .mean().reindex(SEASON_ORDER).round(3))
    by_city.to_csv(TAB_DIR / "means_by_city.csv")
    by_season.to_csv(TAB_DIR / "means_by_season.csv")
    log(f"\nMeans by city:\n{by_city.to_string()}")
    log(f"\nMeans by season:\n{by_season.to_string()}")
    return table


def plot_distributions(df):
    """Histogram of Pollution Index and box plot of admissions by season."""
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["Pollution_Index"], bins=30, kde=True, color="#2a7ab0", ax=ax)
    ax.axvline(df["Pollution_Index"].mean(), color="red", ls="--",
               label=f"Mean = {df['Pollution_Index'].mean():.2f}")
    ax.axvline(df["Pollution_Index"].median(), color="green", ls=":",
               label=f"Median = {df['Pollution_Index'].median():.2f}")
    ax.set(title="Distribution of Pollution Index", xlabel="Pollution Index (weighted ug/m3)",
           ylabel="Frequency")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_pollution_index_histogram.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(data=df, x="Season", y="Hospital_Admissions", order=SEASON_ORDER,
                hue="Season", palette="Set2", legend=False, ax=ax)
    ax.set(title="Daily Hospital Admissions by Season", xlabel="Season",
           ylabel="Hospital admissions per city-day")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_admissions_by_season_boxplot.png", dpi=200)
    plt.close(fig)


def plot_trends(df):
    """Monthly trend of pollution index and admissions, plus city comparison."""
    monthly = df.groupby("Month")[["Pollution_Index", "Hospital_Admissions"]].mean()
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(monthly.index, monthly["Pollution_Index"], marker="o", color="#2a7ab0")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Mean Pollution Index", color="#2a7ab0")
    ax2 = ax1.twinx()
    ax2.plot(monthly.index, monthly["Hospital_Admissions"], marker="s", color="#d1495b")
    ax2.set_ylabel("Mean daily admissions", color="#d1495b")
    ax2.grid(False)
    ax1.set_xticks(range(1, 13))
    ax1.set_title("Monthly Mean Pollution Index and Hospital Admissions (2023)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_monthly_trend.png", dpi=200)
    plt.close(fig)


def benchmark_summary(df):
    """Compare against WHO (2021) 24-hour guideline values and contrast high/low pollution days."""
    log("\n=== WHO 24-HOUR GUIDELINE EXCEEDANCE (PM2.5 15, NO2 25 ug/m3) ===")
    ex = df.groupby("City").apply(
        lambda g: pd.Series({"PM2.5 > 15 (%)": (g["PM2.5"] > 15).mean() * 100,
                             "NO2 > 25 (%)": (g["NO2"] > 25).mean() * 100}),
        include_groups=False).round(1)
    ex.loc["All cities"] = [(df["PM2.5"] > 15).mean() * 100, (df["NO2"] > 25).mean() * 100]
    ex = ex.round(1)
    ex.to_csv(TAB_DIR / "who_exceedance.csv")
    log(ex.to_string())

    q1, q3 = df["Pollution_Index"].quantile([0.25, 0.75])
    low = df.loc[df["Pollution_Index"] <= q1, "Hospital_Admissions"].mean()
    high = df.loc[df["Pollution_Index"] >= q3, "Hospital_Admissions"].mean()
    log(f"\nMean admissions on lowest-quartile pollution days: {low:.2f}")
    log(f"Mean admissions on highest-quartile pollution days: {high:.2f} "
        f"({(high / low - 1) * 100:.0f}% higher)")




# 4. Inferential statistics

def cohens_d(a, b):
    """Effect size for two independent samples (pooled SD)."""
    na, nb = len(a), len(b)
    pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return (a.mean() - b.mean()) / pooled


def two_sample_test(a, b):
    """Welch's independent t-test (does not assume equal variances)."""
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return t, p, cohens_d(a, b)


def city_t_tests(df, city_a="London", city_b="Manchester"):
    """Compare pollution between two cities (required), then all city pairs."""
    log(f"\n=== T-TESTS: {city_a} vs {city_b} (Welch) ===")
    rows = []
    for var in POLLUTANTS + ["Pollution_Index"]:
        a = df.loc[df["City"] == city_a, var]
        b = df.loc[df["City"] == city_b, var]
        t, p, d = two_sample_test(a, b)
        rows.append({"Variable": var, f"Mean {city_a}": a.mean(), f"Mean {city_b}": b.mean(),
                     "t": t, "p": p, "Cohen d": d,
                     "Significant (0.05)": "Yes" if p < ALPHA else "No"})
    table = pd.DataFrame(rows).round(4)
    table.to_csv(TAB_DIR / "ttest_london_vs_manchester.csv", index=False)
    log(table.to_string(index=False))

   
    cities = sorted(df["City"].unique())
    pairs = list(combinations(cities, 2))
    rows = []
    for a_name, b_name in pairs:
        t, p, d = two_sample_test(df.loc[df["City"] == a_name, "Pollution_Index"],
                                  df.loc[df["City"] == b_name, "Pollution_Index"])
        rows.append({"Pair": f"{a_name} vs {b_name}", "t": t, "p": p, "Cohen d": d,
                     "Significant (Bonferroni)": "Yes" if p < ALPHA / len(pairs) else "No"})
    table2 = pd.DataFrame(rows).round(4)
    table2.to_csv(TAB_DIR / "ttest_all_city_pairs.csv", index=False)
    log(f"\nAll city pairs, Pollution Index (Bonferroni alpha = {ALPHA / len(pairs):.4f}):")
    log(table2.to_string(index=False))


def season_t_tests(df):
    """Pairwise independent t-tests across the four seasons."""
    pairs = list(combinations(SEASON_ORDER, 2))
    corrected_alpha = ALPHA / len(pairs)
    for var in ["Pollution_Index", "Hospital_Admissions"]:
        rows = []
        for a_name, b_name in pairs:
            a = df.loc[df["Season"] == a_name, var]
            b = df.loc[df["Season"] == b_name, var]
            t, p, d = two_sample_test(a, b)
            rows.append({"Pair": f"{a_name} vs {b_name}", "Mean A": a.mean(), "Mean B": b.mean(),
                         "t": t, "p": p, "Cohen d": d,
                         "Sig. (0.05)": "Yes" if p < ALPHA else "No",
                         "Sig. (Bonferroni)": "Yes" if p < corrected_alpha else "No"})
        table = pd.DataFrame(rows).round(4)
        table.to_csv(TAB_DIR / f"ttest_seasons_{var}.csv", index=False)
        log(f"\n=== PAIRWISE SEASON T-TESTS: {var} (Bonferroni alpha = {corrected_alpha:.4f}) ===")
        log(table.to_string(index=False))



# 5. Correlation analysis

def correlation_analysis(df):
    """Pearson correlation (r, p) between predictors and hospital admissions."""
    predictors = ["PM2.5", "NO2", "O3", "Pollution_Index", "Temperature", "Humidity"]
    rows = []
    for var in predictors:
        r, p = stats.pearsonr(df[var], df["Hospital_Admissions"])
        r2, p2 = stats.pearsonr(df[var], df["Admissions_per_100k"])
        rows.append({"Variable": var, "r (Admissions)": r, "p (Admissions)": p,
                     "r (per 100k)": r2, "p (per 100k)": p2})
    table = pd.DataFrame(rows)
    table.round(4).to_csv(TAB_DIR / "pearson_correlations.csv", index=False)
    log("\n=== PEARSON CORRELATIONS ===")
    log(table.round(4).to_string(index=False))

    # Heatmap
    corr_cols = ["PM2.5", "NO2", "O3", "Pollution_Index", "Temperature", "Humidity",
                 "Hospital_Admissions", "Admissions_per_100k"]
    corr = df[corr_cols].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
                square=True, linewidths=0.5, ax=ax)
    ax.set_title("Pearson Correlation Matrix")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_correlation_heatmap.png", dpi=200)
    plt.close(fig)

   
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    for ax, var in zip(axes, POLLUTANTS):
        sns.regplot(data=df, x=var, y="Hospital_Admissions", ax=ax,
                    scatter_kws={"alpha": 0.25, "s": 12}, line_kws={"color": "red"})
        r = table.loc[table["Variable"] == var, "r (Admissions)"].iloc[0]
        ax.set_title(f"{var} vs Admissions (r = {r:.2f})")
        ax.set_xlabel(f"{var} (ug/m3)")
    axes[0].set_ylabel("Hospital admissions")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_scatterplots.png", dpi=200)
    plt.close(fig)
    return table



# 6. Predictive model (supports GreenPulse's proactive-intervention aim)

def regression_model(df):
    """Multiple linear regression for daily admissions, with a per-city fairness check."""
    features = ["PM2.5", "NO2", "O3", "Temperature", "Humidity"]
    X = df[features + [c for c in df.columns if c.startswith("City_")][1:]]  # drop first city dummy
    y = df["Hospital_Admissions"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE)

    model = LinearRegression().fit(X_train, y_train)
    pred = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    cv = cross_val_score(LinearRegression(), X, y, cv=5, scoring="r2")

    log("\n=== LINEAR REGRESSION (Hospital Admissions) ===")
    log(f"Test R2: {r2_score(y_test, pred):.3f} | RMSE: {rmse:.3f} | "
        f"MAE: {mean_absolute_error(y_test, pred):.3f}")
    log(f"5-fold CV R2: mean {cv.mean():.3f} (sd {cv.std():.3f})")
    coefs = pd.DataFrame({"Feature": X.columns, "Coefficient": model.coef_}).round(4)
    log(coefs.to_string(index=False))
    coefs.to_csv(TAB_DIR / "regression_coefficients.csv", index=False)

   
    test = df.loc[X_test.index, ["City"]].copy()
    test["Actual"], test["Predicted"] = y_test, pred
    test["Residual"] = test["Actual"] - test["Predicted"]
    fairness = test.groupby("City").agg(
        Mean_Residual=("Residual", "mean"),
        MAE=("Residual", lambda r: r.abs().mean()),
        N=("Residual", "size")).round(3)
    fairness.to_csv(TAB_DIR / "model_fairness_by_city.csv")
    log(f"\nModel error by city (fairness check):\n{fairness.to_string()}")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, pred, alpha=0.4, s=14)
    lims = [y.min(), y.max()]
    ax.plot(lims, lims, "r--", label="Perfect prediction")
    ax.set(title="Actual vs Predicted Admissions (test set)", xlabel="Actual", ylabel="Predicted")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_actual_vs_predicted.png", dpi=200)
    plt.close(fig)


def main():
    setup_folders()
    raw = load_data(DATA_FILE)
    audit_data(raw)
    clean = clean_data(raw)
    df = transform_data(clean)
    df.to_csv(OUT_DIR / "cleaned_transformed_data.csv", index=False)

    describe_data(df)
    plot_distributions(df)
    plot_trends(df)
    benchmark_summary(df)
    city_t_tests(df)
    season_t_tests(df)
    correlation_analysis(df)
    regression_model(df)

    (OUT_DIR / "results_summary.txt").write_text("\n".join(LOG), encoding="utf-8")
    log(f"\nDone. Outputs saved in {OUT_DIR}")


if __name__ == "__main__":
    main()
