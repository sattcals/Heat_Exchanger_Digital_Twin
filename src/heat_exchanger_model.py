# -*- coding: utf-8 -*-
"""
Created on Tue Jun  2 16:51:23 2026

@author: shlok

heat_exchanger_model.py

Core first-principles model for a counter-current heat exchanger digital twin.

This file contains:
1. Heat duty calculations
2. LMTD calculation
3. U-value estimation
4. Fouling resistance calculation
5. Effectiveness calculation
6. Outlet temperature prediction
7. Heat-duty solving using SciPy
8. Measured performance analysis
"""

from dataclasses import dataclass
import math
from typing import Dict

from scipy.optimize import brentq


@dataclass
class HeatExchangerInputs:
    """
    Input data for predicting heat exchanger performance.

    Temperatures: deg C
    Mass flow rates: kg/s
    Heat capacities: J/(kg K)
    Area: m^2
    clean_u: W/(m^2 K)
    """

    hot_inlet_temp: float
    cold_inlet_temp: float
    hot_mass_flow: float
    cold_mass_flow: float
    hot_cp: float
    cold_cp: float
    area: float
    clean_u: float


@dataclass
class HeatExchangerMeasurements:
    """
    Measured process data from heat exchanger sensors.

    Temperatures: deg C
    Mass flow rates: kg/s
    Heat capacities: J/(kg K)
    Area: m^2
    """

    hot_inlet_temp: float
    hot_outlet_temp: float
    cold_inlet_temp: float
    cold_outlet_temp: float
    hot_mass_flow: float
    cold_mass_flow: float
    hot_cp: float
    cold_cp: float
    area: float


def heat_duty_hot_side(
    hot_mass_flow: float,
    hot_cp: float,
    hot_inlet_temp: float,
    hot_outlet_temp: float,
) -> float:
    """
    Q_hot = m_hot * Cp_hot * (T_hot,in - T_hot,out)
    """

    return hot_mass_flow * hot_cp * (hot_inlet_temp - hot_outlet_temp)


def heat_duty_cold_side(
    cold_mass_flow: float,
    cold_cp: float,
    cold_inlet_temp: float,
    cold_outlet_temp: float,
) -> float:
    """
    Q_cold = m_cold * Cp_cold * (T_cold,out - T_cold,in)
    """

    return cold_mass_flow * cold_cp * (cold_outlet_temp - cold_inlet_temp)


def average_heat_duty(q_hot: float, q_cold: float) -> float:
    """
    Average of hot-side and cold-side heat duty.
    """

    return 0.5 * (q_hot + q_cold)


def lmtd_counter_current(
    hot_inlet_temp: float,
    hot_outlet_temp: float,
    cold_inlet_temp: float,
    cold_outlet_temp: float,
) -> float:
    """
    Counter-current log mean temperature difference.

    Delta T1 = T_hot,in - T_cold,out
    Delta T2 = T_hot,out - T_cold,in
    """

    delta_t1 = hot_inlet_temp - cold_outlet_temp
    delta_t2 = hot_outlet_temp - cold_inlet_temp

    if delta_t1 <= 0 or delta_t2 <= 0:
        raise ValueError(
            "Invalid temperature driving force. "
            "Both terminal temperature differences must be positive."
        )

    if abs(delta_t1 - delta_t2) < 1e-9:
        return delta_t1

    return (delta_t1 - delta_t2) / math.log(delta_t1 / delta_t2)


def estimate_u_value(
    heat_duty: float,
    area: float,
    lmtd: float,
) -> float:
    """
    U = Q / (A * LMTD)
    """

    if area <= 0:
        raise ValueError("Area must be positive.")

    if lmtd <= 0:
        raise ValueError("LMTD must be positive.")

    return heat_duty / (area * lmtd)


def fouling_resistance(
    clean_u: float,
    current_u: float,
) -> float:
    """
    R_f = 1/U_current - 1/U_clean
    """

    if clean_u <= 0:
        raise ValueError("Clean U must be positive.")

    if current_u <= 0:
        raise ValueError("Current U must be positive.")

    return (1.0 / current_u) - (1.0 / clean_u)


def performance_loss_percent(
    clean_u: float,
    current_u: float,
) -> float:
    """
    Performance loss based on U-value decrease.
    """

    if clean_u <= 0:
        raise ValueError("Clean U must be positive.")

    return ((clean_u - current_u) / clean_u) * 100.0


def effectiveness(
    heat_duty: float,
    hot_mass_flow: float,
    cold_mass_flow: float,
    hot_cp: float,
    cold_cp: float,
    hot_inlet_temp: float,
    cold_inlet_temp: float,
) -> float:
    """
    epsilon = Q / Q_max

    Q_max = C_min * (T_hot,in - T_cold,in)
    """

    c_hot = hot_mass_flow * hot_cp
    c_cold = cold_mass_flow * cold_cp
    c_min = min(c_hot, c_cold)

    q_max = c_min * (hot_inlet_temp - cold_inlet_temp)

    if q_max <= 0:
        raise ValueError("Q_max must be positive.")

    return heat_duty / q_max


def predict_outlet_temperatures_from_q(
    heat_duty: float,
    hot_inlet_temp: float,
    cold_inlet_temp: float,
    hot_mass_flow: float,
    cold_mass_flow: float,
    hot_cp: float,
    cold_cp: float,
) -> Dict[str, float]:
    """
    Predict outlet temperatures from known heat duty.
    """

    c_hot = hot_mass_flow * hot_cp
    c_cold = cold_mass_flow * cold_cp

    if c_hot <= 0 or c_cold <= 0:
        raise ValueError("Heat capacity rates must be positive.")

    hot_outlet_temp = hot_inlet_temp - heat_duty / c_hot
    cold_outlet_temp = cold_inlet_temp + heat_duty / c_cold

    return {
        "hot_outlet_temp": hot_outlet_temp,
        "cold_outlet_temp": cold_outlet_temp,
    }


def solve_heat_duty_from_u_lmtd(
    inputs: HeatExchangerInputs,
) -> Dict[str, float]:
    """
    Solve for heat duty when U, A, inlet temperatures, flow rates,
    and heat capacities are known.

    The equation solved is:

        Q = U * A * LMTD(Q)

    The outlet temperatures depend on Q.
    """

    c_hot = inputs.hot_mass_flow * inputs.hot_cp
    c_cold = inputs.cold_mass_flow * inputs.cold_cp

    if c_hot <= 0 or c_cold <= 0:
        raise ValueError("Heat capacity rates must be positive.")

    if inputs.area <= 0:
        raise ValueError("Area must be positive.")

    if inputs.clean_u <= 0:
        raise ValueError("U must be positive.")

    q_max = min(c_hot, c_cold) * (
        inputs.hot_inlet_temp - inputs.cold_inlet_temp
    )

    if q_max <= 0:
        raise ValueError(
            "Hot inlet temperature must be greater than cold inlet temperature."
        )

    def residual(q: float) -> float:
        temps = predict_outlet_temperatures_from_q(
            heat_duty=q,
            hot_inlet_temp=inputs.hot_inlet_temp,
            cold_inlet_temp=inputs.cold_inlet_temp,
            hot_mass_flow=inputs.hot_mass_flow,
            cold_mass_flow=inputs.cold_mass_flow,
            hot_cp=inputs.hot_cp,
            cold_cp=inputs.cold_cp,
        )

        lmtd = lmtd_counter_current(
            hot_inlet_temp=inputs.hot_inlet_temp,
            hot_outlet_temp=temps["hot_outlet_temp"],
            cold_inlet_temp=inputs.cold_inlet_temp,
            cold_outlet_temp=temps["cold_outlet_temp"],
        )

        return q - inputs.clean_u * inputs.area * lmtd

    lower_bound = 1e-6
    upper_bound = 0.999 * q_max

    q_solution = brentq(residual, lower_bound, upper_bound)

    temps = predict_outlet_temperatures_from_q(
        heat_duty=q_solution,
        hot_inlet_temp=inputs.hot_inlet_temp,
        cold_inlet_temp=inputs.cold_inlet_temp,
        hot_mass_flow=inputs.hot_mass_flow,
        cold_mass_flow=inputs.cold_mass_flow,
        hot_cp=inputs.hot_cp,
        cold_cp=inputs.cold_cp,
    )

    lmtd = lmtd_counter_current(
        hot_inlet_temp=inputs.hot_inlet_temp,
        hot_outlet_temp=temps["hot_outlet_temp"],
        cold_inlet_temp=inputs.cold_inlet_temp,
        cold_outlet_temp=temps["cold_outlet_temp"],
    )

    eps = effectiveness(
        heat_duty=q_solution,
        hot_mass_flow=inputs.hot_mass_flow,
        cold_mass_flow=inputs.cold_mass_flow,
        hot_cp=inputs.hot_cp,
        cold_cp=inputs.cold_cp,
        hot_inlet_temp=inputs.hot_inlet_temp,
        cold_inlet_temp=inputs.cold_inlet_temp,
    )

    return {
        "heat_duty_w": q_solution,
        "hot_outlet_temp_c": temps["hot_outlet_temp"],
        "cold_outlet_temp_c": temps["cold_outlet_temp"],
        "lmtd_k": lmtd,
        "effectiveness": eps,
    }


def analyze_measured_performance(
    measurements: HeatExchangerMeasurements,
    clean_u: float,
) -> Dict[str, float]:
    """
    Analyze measured heat exchanger operating data.

    Calculates:
    - hot-side heat duty
    - cold-side heat duty
    - average heat duty
    - LMTD
    - current U-value
    - fouling resistance
    - performance loss
    - effectiveness
    """

    q_hot = heat_duty_hot_side(
        hot_mass_flow=measurements.hot_mass_flow,
        hot_cp=measurements.hot_cp,
        hot_inlet_temp=measurements.hot_inlet_temp,
        hot_outlet_temp=measurements.hot_outlet_temp,
    )

    q_cold = heat_duty_cold_side(
        cold_mass_flow=measurements.cold_mass_flow,
        cold_cp=measurements.cold_cp,
        cold_inlet_temp=measurements.cold_inlet_temp,
        cold_outlet_temp=measurements.cold_outlet_temp,
    )

    q_avg = average_heat_duty(q_hot, q_cold)

    lmtd = lmtd_counter_current(
        hot_inlet_temp=measurements.hot_inlet_temp,
        hot_outlet_temp=measurements.hot_outlet_temp,
        cold_inlet_temp=measurements.cold_inlet_temp,
        cold_outlet_temp=measurements.cold_outlet_temp,
    )

    current_u = estimate_u_value(
        heat_duty=q_avg,
        area=measurements.area,
        lmtd=lmtd,
    )

    rf = fouling_resistance(
        clean_u=clean_u,
        current_u=current_u,
    )

    loss = performance_loss_percent(
        clean_u=clean_u,
        current_u=current_u,
    )

    eps = effectiveness(
        heat_duty=q_avg,
        hot_mass_flow=measurements.hot_mass_flow,
        cold_mass_flow=measurements.cold_mass_flow,
        hot_cp=measurements.hot_cp,
        cold_cp=measurements.cold_cp,
        hot_inlet_temp=measurements.hot_inlet_temp,
        cold_inlet_temp=measurements.cold_inlet_temp,
    )

    return {
        "q_hot_w": q_hot,
        "q_cold_w": q_cold,
        "q_avg_w": q_avg,
        "lmtd_k": lmtd,
        "current_u_w_m2k": current_u,
        "fouling_resistance_m2k_w": rf,
        "performance_loss_percent": loss,
        "effectiveness": eps,
    }


if __name__ == "__main__":
    print("Testing heat_exchanger_model.py...")

    test_inputs = HeatExchangerInputs(
        hot_inlet_temp=120.0,
        cold_inlet_temp=30.0,
        hot_mass_flow=2.0,
        cold_mass_flow=3.0,
        hot_cp=4180.0,
        cold_cp=4180.0,
        area=25.0,
        clean_u=800.0,
    )

    results = solve_heat_duty_from_u_lmtd(test_inputs)

    print("Model test successful.")
    print(results)