"""
Script to generate multi-dimensional data visualizations for the
CMP_SC-8630 data visualization assignment.  The script loads three
real-world datasets related to climate and hydrology and produces
visualizations that explore patterns across multiple variables and
dimensions.  The resulting figures are saved to the ``output``
directory.
"""

import os
from typing import List

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns
import numpy as np


def ensure_output_dir(path: str) -> None:
    """Ensure that the output directory exists."""
    os.makedirs(path, exist_ok=True)


def plot_weather_heatmap(df: pd.DataFrame, outdir: str) -> str:
    """Create a heatmap of average temperature by city and month."""
    # 1. Compute average monthly temperature for each city
    monthly = df.groupby(["city", "month"])["avg_temp"].mean().reset_index()

    # 2. Pivot: city as index, month as columns
    pivot = monthly.pivot(index="city", columns="month", values="avg_temp")

    # 3. Sort columns in calendar order
    pivot = pivot.reindex(sorted(pivot.columns), axis=1)

    # 4. Create heatmap
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(
        pivot,
        ax=ax,
        cmap="coolwarm",
        annot=True,
        fmt=".1f",
        cbar_kws={"label": "Average temperature"},
    )

    # 5. Labels and title
    ax.set_title("Average monthly temperature by city")
    ax.set_xlabel("Month")
    ax.set_ylabel("City")

    # 6. Save
    out_path = os.path.join(outdir, "weather_heatmap.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_weather_scatter(df: pd.DataFrame, outdir: str) -> str:
    """Create a scatter plot exploring relationships between humidity,
    temperature and precipitation."""
    # 1. Clean precip column
    df = df.copy()
    df["precip"] = pd.to_numeric(df["precip"], errors="coerce").fillna(0.0)

    # 2. Set up figure
    fig, ax = plt.subplots(figsize=(9, 6))

    # 3. Marker size range
    size_range = (20, 300)

    # 4. Scatter plot with legend=False (custom legends below)
    sns.scatterplot(
        data=df,
        x="avg_humidity",
        y="avg_temp",
        hue="city",
        size="precip",
        sizes=size_range,
        alpha=0.65,
        legend=False,
        ax=ax,
    )
    ax.set_xlabel("Average relative humidity (%)")
    ax.set_ylabel("Average temperature (°F)")

    # 5. Custom city legend
    palette = sns.color_palette(n_colors=df["city"].nunique())
    cities = sorted(df["city"].unique())
    city_handles = [
        mlines.Line2D([], [], marker="o", color="w", markerfacecolor=palette[i],
                      markersize=8, label=city)
        for i, city in enumerate(cities)
    ]
    legend1 = ax.legend(
        handles=city_handles,
        title="City",
        loc="upper left",
        bbox_to_anchor=(1.02, 1.0),
    )
    ax.add_artist(legend1)

    # 6. Custom precipitation size legend
    precip_vals = df["precip"]
    quant_vals = np.linspace(0, precip_vals.max(), 4)
    size_handles = []
    for v in quant_vals:
        s = np.interp(v, [0, precip_vals.max()], size_range)
        h = ax.scatter([], [], s=s, color="gray", alpha=0.65, label=f"{v:.2f}")
        size_handles.append(h)
    ax.legend(
        handles=size_handles,
        title="Precipitation",
        loc="lower left",
        bbox_to_anchor=(1.02, 0.0),
    )

    # 7. Title
    ax.set_title("Daily weather: temperature vs humidity with precipitation (size)")

    # 8. Save
    out_path = os.path.join(outdir, "weather_scatter.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_global_temp_heatmap(df: pd.DataFrame, outdir: str) -> str:
    """Create a heatmap of global temperature anomalies by year and month."""
    month_abbrs = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    month_map = {m: i + 1 for i, m in enumerate(month_abbrs)}

    # 1. Melt from wide to long
    long_df = df.melt(id_vars=["Year"], value_vars=month_abbrs,
                      var_name="Month", value_name="Anomaly")

    # 2. Map month abbreviations to numbers
    long_df["MonthNum"] = long_df["Month"].map(month_map)

    # 3. Pivot back to Year x MonthNum matrix
    matrix = long_df.pivot(index="Year", columns="MonthNum", values="Anomaly")

    # 4. Sort by year ascending
    matrix = matrix.sort_index(ascending=True)

    # 5. Figure
    fig, ax = plt.subplots(figsize=(10, 8))

    # 6. Heatmap
    sns.heatmap(
        matrix,
        ax=ax,
        cmap="coolwarm",
        vmin=-1.5,
        vmax=1.5,
        cbar_kws={"label": "Temperature anomaly (°C relative to 1951–1980)"},
        linewidths=0,
        linecolor="white",
    )

    # 7. x-tick labels as month abbreviations, rotated 45 degrees
    ax.set_xticks(np.arange(12) + 0.5)
    ax.set_xticklabels(month_abbrs, rotation=45, ha="right")

    # 8. Labels and title
    ax.set_title("Global land–ocean temperature anomalies (1880–2025)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Year")

    # 9. Save
    out_path = os.path.join(outdir, "global_temp_heatmap.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_minnesota_precip_line(df: pd.DataFrame, outdir: str) -> str:
    """Create a line chart of monthly precipitation by site over time."""
    df = df.copy()

    # 1. Create datetime column from year and month
    df["date"] = pd.to_datetime(
        df["year"].astype(str) + "-" + df["mo"].astype(str).str.zfill(2) + "-01"
    )

    # 2. Figure
    fig, ax = plt.subplots(figsize=(10, 6))

    # 3. Line plot
    sns.lineplot(
        data=df,
        x="date",
        y="precip",
        hue="site",
        ax=ax,
    )
    ax.set_xlabel("Year")
    ax.set_ylabel("Precipitation (inches)")

    # 4. Title
    ax.set_title("Monthly precipitation by Minnesota site (1927–1936)")

    # 5. Legend outside
    ax.legend(bbox_to_anchor=(1.05, 1), loc="upper left", title="Site")

    # 6. Save
    out_path = os.path.join(outdir, "minnesota_precip_line.png")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def main() -> List[str]:
    """Run all visualizations and return a list of generated file paths."""
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    out_dir = os.path.join(base_dir, "output")
    ensure_output_dir(out_dir)
    figures: List[str] = []

    # Load and plot weather data
    weather_path = os.path.join(data_dir, "weather_data.csv")
    weather_df = pd.read_csv(weather_path)
    figures.append(plot_weather_heatmap(weather_df, out_dir))
    figures.append(plot_weather_scatter(weather_df, out_dir))

    # Load and plot global temperature anomalies
    global_path = os.path.join(data_dir, "global_temp.csv")
    global_df = pd.read_csv(global_path, skiprows=1)
    global_df = global_df.replace("***", pd.NA)
    for col in global_df.columns[1:]:
        global_df[col] = pd.to_numeric(global_df[col], errors="coerce")
    figures.append(plot_global_temp_heatmap(global_df, out_dir))

    # Load and plot Minnesota weather data
    minn_path = os.path.join(data_dir, "minnesota_weather.csv")
    minn_df = pd.read_csv(minn_path)
    figures.append(plot_minnesota_precip_line(minn_df, out_dir))
    return figures


if __name__ == "__main__":
    generated = main()
    print("Generated figures:")
    for path in generated:
        print(path)
