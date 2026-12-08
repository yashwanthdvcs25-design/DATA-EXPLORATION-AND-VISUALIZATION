"""
CROP PRODUCTION AND WEATHER ANALYTICS
=====================================

1. Install dependencies:
       pip install -r requirements.txt

2. Keep this script and data_season(2).csv in the same folder.

3. Run:
       python crop_weather_analysis.py

Outputs are saved in: crop_weather_outputs/

Data-quality note:
- Missing Soil type values are filled with "Unknown".
- Exact duplicate rows are removed if present.
- Suspicious temperature readings above MAX_VALID_TEMP are flagged.
  They are NOT silently deleted from the cleaned dataset. A separate
  analysis column is used to exclude them from temperature charts.
- The threshold assumes Celsius and must be checked against the dataset
  source before making final scientific claims.
"""

from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

INPUT_FILE = "data_season(2).csv"
OUTPUT_DIR = Path("crop_weather_outputs")
MAX_VALID_TEMP = 60  # Review flag only; confirm units/source before interpreting.
SHOW_GRAPHS = True  # Set False if you only want to save PNG graph files.


def save_plot(filename):
    """Save each chart and display it as a real Matplotlib graph window."""
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=250, bbox_inches="tight")
    if SHOW_GRAPHS:
        # Each graph opens in a Matplotlib window when run as a desktop script.
        plt.show()
    plt.close()


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    if not Path(INPUT_FILE).exists():
        raise FileNotFoundError(
            f"Cannot find {INPUT_FILE}. Keep the CSV in the same folder "
            "as this Python script."
        )

    # 1. Load data
    df = pd.read_csv(INPUT_FILE)
    original_shape = df.shape
    df.columns = df.columns.str.strip()
    df = df.rename(columns={"yeilds": "Yield", "Yeilds": "Yield"})

    required = [
        "Year", "Location", "Area", "Rainfall", "Temperature",
        "Soil type", "Irrigation", "Yield", "Humidity",
        "Crops", "price", "Season"
    ]
    missing_columns = [c for c in required if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing expected columns: {missing_columns}")

    numeric_cols = ["Year", "Area", "Rainfall", "Temperature", "Yield", "Humidity", "price"]
    categorical_cols = ["Location", "Soil type", "Irrigation", "Crops", "Season"]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in categorical_cols:
        df[col] = df[col].astype("string").str.strip()
    df.replace(r"^\s*$", np.nan, regex=True, inplace=True)

    # 2. Data quality checks
    missing_before = df.isna().sum()
    duplicates_before = int(df.duplicated().sum())

    # Flag temperatures above the review threshold; do not assume they are invalid.
    suspicious_temp = df["Temperature"].notna() & (df["Temperature"] > MAX_VALID_TEMP)
    suspicious_rows = df.loc[suspicious_temp].copy()
    suspicious_rows.to_csv(OUTPUT_DIR / "suspicious_temperature_records.csv", index=False)

    quality_before = pd.DataFrame({
        "Column": df.columns,
        "Data_Type": [str(df[c].dtype) for c in df.columns],
        "Missing_Values": [int(df[c].isna().sum()) for c in df.columns],
        "Missing_Percentage": [round(df[c].isna().mean() * 100, 2) for c in df.columns]
    })
    quality_before.to_csv(OUTPUT_DIR / "data_quality_before_cleaning.csv", index=False)

    # 3. Cleaning
    cleaned = df.copy()
    cleaned["Soil type"] = cleaned["Soil type"].fillna("Unknown")
    duplicates_removed = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().copy()

    # Preserve every original temperature value. Values above the review threshold
    # are listed separately for source/unit verification, not treated as missing.

    # 4. Save cleaned dataset and after-cleaning report
    cleaned.to_csv(OUTPUT_DIR / "cleaned_crop_weather_data.csv", index=False)

    missing_after = cleaned.isna().sum()
    quality_after = pd.DataFrame({
        "Column": cleaned.columns,
        "Data_Type": [str(cleaned[c].dtype) for c in cleaned.columns],
        "Missing_Values": [int(cleaned[c].isna().sum()) for c in cleaned.columns],
        "Missing_Percentage": [round(cleaned[c].isna().mean() * 100, 2) for c in cleaned.columns]
    })
    quality_after.to_csv(OUTPUT_DIR / "data_quality_after_cleaning.csv", index=False)

    # 5. Create a readable text report
    report = [
        "CROP PRODUCTION AND WEATHER ANALYTICS - DATA REPORT",
        "=" * 58,
        f"Input file: {INPUT_FILE}",
        f"Original rows: {original_shape[0]}",
        f"Original columns: {original_shape[1]}",
        f"Rows after cleaning: {len(cleaned)}",
        f"Duplicate rows found: {duplicates_before}",
        f"Duplicate rows removed: {duplicates_removed}",
        f"Missing values before cleaning: {int(missing_before.sum())}",
        f"Missing values after cleaning: {int(missing_after.sum())}",
        f"Suspicious temperatures above {MAX_VALID_TEMP}: {int(suspicious_temp.sum())}",
        "",
        "Missing values before cleaning:",
        missing_before.to_string(),
        "",
        "Missing values after cleaning:",
        missing_after.to_string(),
        "",
        f"Year range: {cleaned['Year'].min()} to {cleaned['Year'].max()}",
        f"Number of crop types: {cleaned['Crops'].nunique()}",
        f"Number of locations: {cleaned['Location'].nunique()}",
        "",
        "Numeric summary:",
        cleaned[numeric_cols].describe().round(2).to_string(),
        "",
        "Temperature note: readings above the configured threshold are flagged",
        "for review only. No temperature values are deleted or changed. Confirm",
        "units and source before deciding whether these readings are errors."
    ]
    (OUTPUT_DIR / "analysis_report.txt").write_text("\n".join(report), encoding="utf-8")

    # Graph 1: Missing values before cleaning
    missing_nonzero = missing_before[missing_before > 0]
    plt.figure(figsize=(9, 5))
    if len(missing_nonzero):
        missing_nonzero.sort_values(ascending=False).plot(kind="bar")
        plt.ylabel("Number of missing values")
        plt.title("Missing Values Before Data Cleaning")
    else:
        plt.text(0.5, 0.5, "No missing values found", ha="center", va="center")
        plt.axis("off")
    save_plot("01_missing_values_before.png")

    # Graph 2: Missing values after cleaning
    missing_nonzero_after = missing_after[missing_after > 0]
    plt.figure(figsize=(9, 5))
    if len(missing_nonzero_after):
        missing_nonzero_after.sort_values(ascending=False).plot(kind="bar")
        plt.ylabel("Number of missing values")
        plt.title("Missing Values After Data Cleaning")
    else:
        plt.text(0.5, 0.5, "No missing values found", ha="center", va="center")
        plt.axis("off")
    save_plot("02_missing_values_after.png")

    # Graph 3: Missing percentage before and after
    comparison = pd.DataFrame({
        "Before": missing_before / len(df) * 100,
        "After": missing_after.reindex(missing_before.index, fill_value=0) / len(cleaned) * 100
    })
    plt.figure(figsize=(11, 5))
    comparison.plot(kind="bar", figsize=(11, 5))
    plt.ylabel("Missing values (%)")
    plt.title("Missing Value Comparison: Before vs After Cleaning")
    plt.xticks(rotation=45, ha="right")
    save_plot("03_missing_value_comparison.png")

    # Graph 4: Crop counts
    plt.figure(figsize=(11, 6))
    cleaned["Crops"].value_counts().plot(kind="bar")
    plt.title("Number of Records by Crop")
    plt.xlabel("Crop")
    plt.ylabel("Number of records")
    plt.xticks(rotation=45, ha="right")
    save_plot("04_crop_record_count.png")

    # Graph 5: Production/yield by crop
    crop_yield = cleaned.groupby("Crops")["Yield"].sum().sort_values(ascending=False)
    plt.figure(figsize=(11, 6))
    crop_yield.plot(kind="bar")
    plt.title("Total Recorded Yield by Crop")
    plt.xlabel("Crop")
    plt.ylabel("Total yield (dataset units)")
    plt.xticks(rotation=45, ha="right")
    save_plot("05_total_yield_by_crop.png")

    # Graph 6: Production by year
    yearly_yield = cleaned.groupby("Year")["Yield"].sum().sort_index()
    plt.figure(figsize=(10, 5))
    yearly_yield.plot(marker="o")
    plt.title("Year-wise Total Crop Yield")
    plt.xlabel("Year")
    plt.ylabel("Total yield (dataset units)")
    save_plot("06_yearly_yield_trend.png")

    # Graph 7: Top locations by yield
    location_yield = cleaned.groupby("Location")["Yield"].sum().sort_values(ascending=False)
    plt.figure(figsize=(10, 6))
    location_yield.plot(kind="bar")
    plt.title("Total Yield by Location")
    plt.xlabel("Location")
    plt.ylabel("Total yield (dataset units)")
    plt.xticks(rotation=45, ha="right")
    save_plot("07_yield_by_location.png")

    # Graph 8: Rainfall distribution
    plt.figure(figsize=(9, 5))
    cleaned["Rainfall"].dropna().plot(kind="hist", bins=25, edgecolor="black")
    plt.title("Rainfall Distribution")
    plt.xlabel("Rainfall (dataset units)")
    plt.ylabel("Frequency")
    save_plot("08_rainfall_distribution.png")

    # Graph 9: Temperature distribution using plausible-analysis column
    temp = cleaned["Temperature"].dropna()
    plt.figure(figsize=(9, 5))
    if len(temp):
        temp.plot(kind="hist", bins=20, edgecolor="black")
        plt.xlabel("Temperature (dataset units; verify source units)")
        plt.ylabel("Frequency")
        plt.title("Temperature Distribution (all recorded values)")
    else:
        plt.text(0.5, 0.5, "No temperature values available for this threshold",
                 ha="center", va="center")
        plt.axis("off")
    save_plot("09_temperature_distribution.png")

    # Graph 10: Humidity distribution
    plt.figure(figsize=(9, 5))
    cleaned["Humidity"].dropna().plot(kind="hist", bins=20, edgecolor="black")
    plt.title("Humidity Distribution")
    plt.xlabel("Humidity (dataset units)")
    plt.ylabel("Frequency")
    save_plot("10_humidity_distribution.png")

    # Graph 11: Rainfall vs yield
    plot_data = cleaned[["Rainfall", "Yield"]].dropna()
    plt.figure(figsize=(9, 5))
    plt.scatter(plot_data["Rainfall"], plot_data["Yield"], alpha=0.55)
    plt.title("Rainfall vs Crop Yield")
    plt.xlabel("Rainfall (dataset units)")
    plt.ylabel("Yield (dataset units)")
    save_plot("11_rainfall_vs_yield.png")

    # Graph 12: Area vs yield
    plot_data = cleaned[["Area", "Yield"]].dropna()
    plt.figure(figsize=(9, 5))
    plt.scatter(plot_data["Area"], plot_data["Yield"], alpha=0.55)
    plt.title("Cultivated Area vs Crop Yield")
    plt.xlabel("Area (dataset units)")
    plt.ylabel("Yield (dataset units)")
    save_plot("12_area_vs_yield.png")

    # Graph 13: Correlation heatmap (numeric fields)
    corr_cols = ["Year", "Area", "Rainfall", "Temperature",
                 "Yield", "Humidity", "price"]
    corr = cleaned[corr_cols].corr(numeric_only=True)
    plt.figure(figsize=(9, 7))
    image = plt.imshow(corr, aspect="auto", vmin=-1, vmax=1)
    plt.colorbar(image, label="Correlation")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr.index)), corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            value = corr.iloc[i, j]
            if pd.notna(value):
                plt.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8)
    plt.title("Correlation Heatmap")
    save_plot("13_correlation_heatmap.png")

    # Graph 14: Season-wise yield
    season_yield = cleaned.groupby("Season")["Yield"].sum().sort_values(ascending=False)
    plt.figure(figsize=(8, 5))
    season_yield.plot(kind="bar")
    plt.title("Total Yield by Season")
    plt.xlabel("Season")
    plt.ylabel("Total yield (dataset units)")
    plt.xticks(rotation=0)
    save_plot("14_yield_by_season.png")

    # Graph 15: Average rainfall by year
    yearly_rain = cleaned.groupby("Year")["Rainfall"].mean().sort_index()
    plt.figure(figsize=(10, 5))
    yearly_rain.plot(marker="o")
    plt.title("Average Recorded Rainfall by Year")
    plt.xlabel("Year")
    plt.ylabel("Average rainfall (dataset units)")
    save_plot("15_yearly_rainfall.png")

    # Export selected aggregate tables for use in report/PPT.
    cleaned.groupby("Crops", dropna=False)["Yield"].agg(
        Total_Yield="sum", Average_Yield="mean", Records="count"
    ).sort_values("Total_Yield", ascending=False).to_csv(
        OUTPUT_DIR / "crop_yield_summary.csv"
    )
    cleaned.groupby("Year")["Yield"].sum().to_csv(OUTPUT_DIR / "yearly_yield_summary.csv")
    corr.to_csv(OUTPUT_DIR / "correlation_matrix.csv")

    print("\nAnalysis completed successfully.")
    print(f"Original dataset shape: {original_shape}")
    print(f"Cleaned dataset shape: {cleaned.shape}")
    print(f"Missing values before cleaning: {int(missing_before.sum())}")
    print(f"Missing values after cleaning: {int(missing_after.sum())}")
    print(f"Suspicious temperature records: {int(suspicious_temp.sum())}")
    print(f"\nAll results saved in: {OUTPUT_DIR.resolve()}")
    print("Open the PNG files in that folder to view the graphs.")


if __name__ == "__main__":
    main()
