# -*- coding: utf-8 -*-
"""
main.py

Entry point for the Heat Exchanger Digital Twin.

Runs the full pipeline:
  1. Generate synthetic operating data (90 days)
  2. Apply rolling-average smoothing to estimated U
  3. Check energy balance for each day
  4. Print a full diagnostic summary to the console
  5. Save all trend plots to results/
"""

import os
import sys

# Ensure src/ is importable regardless of working directory
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd

from src.data_generator import generate_synthetic_heat_exchanger_data, save_synthetic_data
from src.fault_detection import (
    classify_fouling,
    cleaning_recommendation,
    diagnostic_summary,
    check_energy_balance,
)
from src.plotting import generate_all_plots

CLEAN_U = 800.0
AREA = 25.0
ROLLING_WINDOW = 7


def apply_rolling_average(df: pd.DataFrame, window: int = ROLLING_WINDOW) -> pd.DataFrame:
    """
    Add a smoothed U-value column using a centred rolling mean.

    Smoothing reduces sensor noise so that fouling trends are clearer.
    The first and last few rows use whatever data is available (min_periods=1).
    """
    df = df.copy()
    df["estimated_u_smoothed_w_m2k"] = (
        df["estimated_u_w_m2k"]
        .rolling(window=window, center=True, min_periods=1)
        .mean()
    )
    df["performance_loss_smoothed_percent"] = (
        (CLEAN_U - df["estimated_u_smoothed_w_m2k"]) / CLEAN_U * 100.0
    )
    df["condition_smoothed"] = df["performance_loss_smoothed_percent"].apply(classify_fouling)
    return df


def print_console_summary(df: pd.DataFrame) -> None:
    """
    Print a structured diagnostic report to the console.
    """

    latest = df.iloc[-1]
    first_severe = df[df["condition_smoothed"] == "Severe Fouling"]

    print("=" * 60)
    print("  HEAT EXCHANGER DIGITAL TWIN — DIAGNOSTIC REPORT")
    print("=" * 60)
    print(f"  Simulation period : Day 1 to Day {len(df)}")
    print(f"  Clean U baseline  : {CLEAN_U:.0f} W/m²K")
    print(f"  Heat transfer area: {AREA:.0f} m²")
    print(f"  Smoothing window  : {ROLLING_WINDOW}-day rolling average")
    print("-" * 60)

    print("\n  LATEST OPERATING DAY (Day {:.0f})".format(latest["day"]))
    print(f"    Hot inlet / outlet     : {latest['hot_inlet_temp_c']:.1f} °C / {latest['hot_outlet_temp_c']:.1f} °C")
    print(f"    Cold inlet / outlet    : {latest['cold_inlet_temp_c']:.1f} °C / {latest['cold_outlet_temp_c']:.1f} °C")
    print(f"    Estimated U (raw)      : {latest['estimated_u_w_m2k']:.1f} W/m²K")
    print(f"    Estimated U (smoothed) : {latest['estimated_u_smoothed_w_m2k']:.1f} W/m²K")
    print(f"    Performance loss       : {latest['performance_loss_smoothed_percent']:.1f} %")
    print(f"    Heat duty              : {latest['q_avg_w']/1000:.1f} kW")
    print(f"    Effectiveness          : {latest['effectiveness']:.3f}")
    print(f"    Fouling resistance     : {latest['fouling_resistance_m2k_w']:.5f} m²K/W")

    eb = check_energy_balance(latest["q_hot_w"], latest["q_cold_w"])
    print(f"    Energy balance         : {eb['imbalance_percent']:.1f}% imbalance — {eb['status']}")

    print(f"\n    Condition  : {latest['condition_smoothed']}")
    print(f"    Action     : {cleaning_recommendation(latest['performance_loss_smoothed_percent'])}")

    if not first_severe.empty:
        print(f"\n  Severe fouling first detected on Day {int(first_severe.iloc[0]['day'])}")
    else:
        print("\n  No severe fouling detected in this simulation period.")

    print("\n  CONDITION BREAKDOWN ACROSS ALL DAYS")
    counts = df["condition_smoothed"].value_counts()
    for cond, count in counts.items():
        print(f"    {cond:<35} {count:>3} days")

    print("\n" + "=" * 60)
    print("  Run the Streamlit dashboard for interactive monitoring:")
    print("  > streamlit run app/streamlit_app.py")
    print("=" * 60 + "\n")


def main():
    print("\nGenerating synthetic heat exchanger data...")
    df = generate_synthetic_heat_exchanger_data(
        number_of_days=90,
        clean_u=CLEAN_U,
        area=AREA,
        random_seed=42,
    )

    print("Applying rolling-average smoothing...")
    df = apply_rolling_average(df, window=ROLLING_WINDOW)

    saved_path = save_synthetic_data(df)
    print(f"Data saved to: {saved_path}\n")

    print_console_summary(df)

    print("Generating trend plots...")
    generate_all_plots()
    print("Plots saved to results/\n")


if __name__ == "__main__":
    main()
