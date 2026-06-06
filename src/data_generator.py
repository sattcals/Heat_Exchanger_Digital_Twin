# -*- coding: utf-8 -*-
"""
Created on Tue Jun  2 16:58:10 2026

@author: shlok

data_generator.py

Synthetic process data generator for the heat exchanger digital twin.

This file creates realistic operating data for a counter-current heat exchanger.
It simulates clean operation at the beginning and gradual fouling over time.

Outputs:
    data/synthetic_heat_exchanger_data.csv
"""

import os
import sys
import numpy as np
import pandas as pd

# This makes the imports work in Spyder even if the file is run from inside src/
CURRENT_FILE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_FILE_DIR)

if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.heat_exchanger_model import (
    HeatExchangerInputs,
    solve_heat_duty_from_u_lmtd,
    analyze_measured_performance,
    HeatExchangerMeasurements,
)

from src.fault_detection import classify_fouling, cleaning_recommendation


def generate_synthetic_heat_exchanger_data(
    number_of_days=90,
    clean_u=800.0,
    area=25.0,
    random_seed=42,
):
    """
    Generate synthetic daily operating data for a heat exchanger.

    Args:
        number_of_days:
            Number of operating days to simulate.

        clean_u:
            Clean overall heat-transfer coefficient in W/(m^2 K).

        area:
            Heat-transfer area in m^2.

        random_seed:
            Random seed for reproducibility.

    Returns:
        pandas DataFrame containing synthetic heat exchanger data.
    """

    np.random.seed(random_seed)

    records = []

    for day in range(number_of_days):
        # -----------------------------
        # 1. Simulate operating inputs
        # -----------------------------

        hot_inlet_temp = 120.0 + np.random.normal(0, 1.5)
        cold_inlet_temp = 30.0 + np.random.normal(0, 1.0)

        hot_mass_flow = 2.0 + np.random.normal(0, 0.05)
        cold_mass_flow = 3.0 + np.random.normal(0, 0.07)

        hot_cp = 4180.0
        cold_cp = 4180.0

        # Prevent negative or unrealistic flow rates
        hot_mass_flow = max(hot_mass_flow, 0.5)
        cold_mass_flow = max(cold_mass_flow, 0.5)

        # ---------------------------------------------
        # 2. Simulate gradual fouling by decreasing U
        # ---------------------------------------------
        # Fouling starts mild and becomes stronger over time.
        # The U-value drops from clean_u to around 65-75% of clean_u.

        fouling_fraction = 0.30 * (day / max(number_of_days - 1, 1)) ** 1.4
        true_u = clean_u * (1.0 - fouling_fraction)

        # Add small random process variation to true U
        true_u = true_u + np.random.normal(0, 5.0)

        # Keep U physically reasonable
        true_u = max(true_u, 100.0)

        # ---------------------------------------------
        # 3. Use model to calculate true outlet temps
        # ---------------------------------------------

        inputs = HeatExchangerInputs(
            hot_inlet_temp=hot_inlet_temp,
            cold_inlet_temp=cold_inlet_temp,
            hot_mass_flow=hot_mass_flow,
            cold_mass_flow=cold_mass_flow,
            hot_cp=hot_cp,
            cold_cp=cold_cp,
            area=area,
            clean_u=true_u,
        )

        solution = solve_heat_duty_from_u_lmtd(inputs)

        true_hot_outlet_temp = solution["hot_outlet_temp_c"]
        true_cold_outlet_temp = solution["cold_outlet_temp_c"]

        # ---------------------------------------------
        # 4. Add measurement noise to outlet sensors
        # ---------------------------------------------

        measured_hot_outlet_temp = true_hot_outlet_temp + np.random.normal(0, 0.3)
        measured_cold_outlet_temp = true_cold_outlet_temp + np.random.normal(0, 0.3)

        measured_hot_inlet_temp = hot_inlet_temp + np.random.normal(0, 0.2)
        measured_cold_inlet_temp = cold_inlet_temp + np.random.normal(0, 0.2)

        measured_hot_mass_flow = hot_mass_flow + np.random.normal(0, 0.02)
        measured_cold_mass_flow = cold_mass_flow + np.random.normal(0, 0.02)

        # Again prevent negative measured flows
        measured_hot_mass_flow = max(measured_hot_mass_flow, 0.5)
        measured_cold_mass_flow = max(measured_cold_mass_flow, 0.5)

        # ---------------------------------------------
        # 5. Analyze measured performance
        # ---------------------------------------------

        measurements = HeatExchangerMeasurements(
            hot_inlet_temp=measured_hot_inlet_temp,
            hot_outlet_temp=measured_hot_outlet_temp,
            cold_inlet_temp=measured_cold_inlet_temp,
            cold_outlet_temp=measured_cold_outlet_temp,
            hot_mass_flow=measured_hot_mass_flow,
            cold_mass_flow=measured_cold_mass_flow,
            hot_cp=hot_cp,
            cold_cp=cold_cp,
            area=area,
        )

        performance = analyze_measured_performance(
            measurements=measurements,
            clean_u=clean_u,
        )

        condition = classify_fouling(
            performance["performance_loss_percent"]
        )

        recommendation = cleaning_recommendation(
            performance["performance_loss_percent"]
        )

        # ---------------------------------------------
        # 6. Store all data for this day
        # ---------------------------------------------

        record = {
            "day": day + 1,

            "hot_inlet_temp_c": measured_hot_inlet_temp,
            "hot_outlet_temp_c": measured_hot_outlet_temp,
            "cold_inlet_temp_c": measured_cold_inlet_temp,
            "cold_outlet_temp_c": measured_cold_outlet_temp,

            "hot_mass_flow_kg_s": measured_hot_mass_flow,
            "cold_mass_flow_kg_s": measured_cold_mass_flow,

            "hot_cp_j_kgk": hot_cp,
            "cold_cp_j_kgk": cold_cp,

            "area_m2": area,
            "clean_u_w_m2k": clean_u,
            "true_u_w_m2k": true_u,

            "q_hot_w": performance["q_hot_w"],
            "q_cold_w": performance["q_cold_w"],
            "q_avg_w": performance["q_avg_w"],

            "lmtd_k": performance["lmtd_k"],
            "estimated_u_w_m2k": performance["current_u_w_m2k"],
            "fouling_resistance_m2k_w": performance["fouling_resistance_m2k_w"],
            "performance_loss_percent": performance["performance_loss_percent"],
            "effectiveness": performance["effectiveness"],

            "condition": condition,
            "recommendation": recommendation,
        }

        records.append(record)

    dataframe = pd.DataFrame(records)

    return dataframe


def save_synthetic_data(dataframe, output_path="data/synthetic_heat_exchanger_data.csv"):
    """
    Save synthetic heat exchanger data to a CSV file.

    This version always saves relative to the main project folder,
    even if Spyder runs the file from inside the src folder.
    """

    full_output_path = os.path.join(PROJECT_ROOT, output_path)

    os.makedirs(os.path.dirname(full_output_path), exist_ok=True)
    dataframe.to_csv(full_output_path, index=False)

    return full_output_path


if __name__ == "__main__":
    df = generate_synthetic_heat_exchanger_data(
        number_of_days=90,
        clean_u=800.0,
        area=25.0,
        random_seed=42,
    )

    saved_path = save_synthetic_data(df)

    print("Synthetic heat exchanger data generated successfully.")
    print(f"Saved to: {saved_path}")
    print()
    print(df.head())
    print()
    print(df.tail())