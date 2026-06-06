# -*- coding: utf-8 -*-
"""
Created on Tue Jun  2 17:47:10 2026

@author: shlok

plotting.py

Plotting utilities for the heat exchanger digital twin.

This file reads the synthetic heat exchanger data and creates engineering plots:
1. Estimated U-value vs time
2. Fouling resistance vs time
3. Performance loss vs time
4. Heat duty vs time
5. Effectiveness vs time

Outputs are saved in the results/ folder.
"""

import os
import sys

import pandas as pd
import matplotlib.pyplot as plt


# This makes imports and file paths work in Spyder even if run from inside src/
CURRENT_FILE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_FILE_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)


def load_heat_exchanger_data(
    input_path="data/synthetic_heat_exchanger_data.csv",
):
    """
    Load synthetic heat exchanger data from CSV.
    """

    full_path = os.path.join(PROJECT_ROOT, input_path)

    if not os.path.exists(full_path):
        raise FileNotFoundError(
            f"Could not find data file: {full_path}. "
            "Run data_generator.py first."
        )

    dataframe = pd.read_csv(full_path)
    return dataframe


def save_plot(filename):
    """
    Save current matplotlib figure to the results folder.
    """

    results_dir = os.path.join(PROJECT_ROOT, "results")
    os.makedirs(results_dir, exist_ok=True)

    output_path = os.path.join(results_dir, filename)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")

    print(f"Saved plot: {output_path}")


def plot_u_value_trend(dataframe):
    """
    Plot estimated U-value and true U-value versus time.
    """

    plt.figure(figsize=(10, 6))

    plt.plot(
        dataframe["day"],
        dataframe["estimated_u_w_m2k"],
        marker="o",
        linewidth=1.5,
        label="Estimated U from measured data",
    )

    plt.plot(
        dataframe["day"],
        dataframe["true_u_w_m2k"],
        linewidth=2.0,
        label="True simulated U",
    )

    if "estimated_u_smoothed_w_m2k" in dataframe.columns:
        plt.plot(
            dataframe["day"],
            dataframe["estimated_u_smoothed_w_m2k"],
            linewidth=2.0,
            linestyle="-.",
            label="Smoothed U (7-day avg)",
        )

    plt.axhline(
        y=dataframe["clean_u_w_m2k"].iloc[0],
        linestyle="--",
        linewidth=1.5,
        label="Clean U baseline",
    )

    plt.xlabel("Operating Day")
    plt.ylabel("Overall Heat Transfer Coefficient, U (W/m²K)")
    plt.title("Estimated U-value Trend Over Time")
    plt.grid(True, alpha=0.3)
    plt.legend()

    save_plot("u_value_trend.png")
    plt.show()


def plot_fouling_resistance_trend(dataframe):
    """
    Plot fouling resistance versus time.
    """

    plt.figure(figsize=(10, 6))

    plt.plot(
        dataframe["day"],
        dataframe["fouling_resistance_m2k_w"],
        marker="o",
        linewidth=1.5,
    )

    plt.axhline(y=0, linestyle="--", linewidth=1.2)

    plt.xlabel("Operating Day")
    plt.ylabel("Fouling Resistance, Rf (m²K/W)")
    plt.title("Estimated Fouling Resistance Over Time")
    plt.grid(True, alpha=0.3)

    save_plot("fouling_resistance_trend.png")
    plt.show()


def plot_performance_loss_trend(dataframe):
    """
    Plot performance loss percentage versus time.
    """

    plt.figure(figsize=(10, 6))

    plt.plot(
        dataframe["day"],
        dataframe["performance_loss_percent"],
        marker="o",
        linewidth=1.5,
    )

    plt.axhline(y=5, linestyle="--", linewidth=1.2, label="Mild fouling threshold")
    plt.axhline(y=15, linestyle="--", linewidth=1.2, label="Moderate fouling threshold")
    plt.axhline(y=25, linestyle="--", linewidth=1.2, label="Severe fouling threshold")

    plt.xlabel("Operating Day")
    plt.ylabel("Performance Loss (%)")
    plt.title("Heat Exchanger Performance Loss Over Time")
    plt.grid(True, alpha=0.3)
    plt.legend()

    save_plot("performance_loss_trend.png")
    plt.show()


def plot_heat_duty_trend(dataframe):
    """
    Plot average heat duty versus time.
    """

    plt.figure(figsize=(10, 6))

    plt.plot(
        dataframe["day"],
        dataframe["q_avg_w"] / 1000.0,
        marker="o",
        linewidth=1.5,
    )

    plt.xlabel("Operating Day")
    plt.ylabel("Average Heat Duty (kW)")
    plt.title("Heat Duty Trend Over Time")
    plt.grid(True, alpha=0.3)

    save_plot("heat_duty_trend.png")
    plt.show()


def plot_effectiveness_trend(dataframe):
    """
    Plot heat exchanger effectiveness versus time.
    """

    plt.figure(figsize=(10, 6))

    plt.plot(
        dataframe["day"],
        dataframe["effectiveness"],
        marker="o",
        linewidth=1.5,
    )

    plt.xlabel("Operating Day")
    plt.ylabel("Effectiveness")
    plt.title("Heat Exchanger Effectiveness Over Time")
    plt.grid(True, alpha=0.3)

    save_plot("effectiveness_trend.png")
    plt.show()


def generate_all_plots():
    """
    Load data and generate all plots.
    """

    dataframe = load_heat_exchanger_data()

    print("Data loaded successfully.")
    print(f"Number of rows: {len(dataframe)}")
    print()

    plot_u_value_trend(dataframe)
    plot_fouling_resistance_trend(dataframe)
    plot_performance_loss_trend(dataframe)
    plot_heat_duty_trend(dataframe)
    plot_effectiveness_trend(dataframe)

    print()
    print("All plots generated successfully.")


if __name__ == "__main__":
    generate_all_plots()