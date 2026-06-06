# -*- coding: utf-8 -*-
"""
Created on Tue Jun  2 16:52:07 2026

@author: shlok

fault_detection.py

Fault detection and diagnostic logic for the heat exchanger digital twin.

This file classifies heat exchanger condition based on U-value degradation.
"""


def classify_fouling(performance_loss_percent: float) -> str:
    """
    Classify exchanger fouling severity based on performance loss.

    Args:
        performance_loss_percent:
            Percent drop in U-value compared to clean baseline.

    Returns:
        Fouling condition as a string.
    """

    if performance_loss_percent < 0:
        return "Sensor/Data Check Required"

    if performance_loss_percent < 5:
        return "Normal / Clean"

    if performance_loss_percent < 15:
        return "Mild Fouling"

    if performance_loss_percent < 25:
        return "Moderate Fouling"

    return "Severe Fouling"


def cleaning_recommendation(performance_loss_percent: float) -> str:
    """
    Generate a cleaning or monitoring recommendation.
    """

    if performance_loss_percent < 0:
        return (
            "Current U-value is higher than the clean baseline. "
            "Check sensor calibration, flow measurements, or clean U assumption."
        )

    if performance_loss_percent < 5:
        return (
            "Heat exchanger is operating normally. "
            "Continue routine monitoring."
        )

    if performance_loss_percent < 15:
        return (
            "Mild fouling detected. "
            "Monitor U-value trend and inspect if fouling continues to increase."
        )

    if performance_loss_percent < 25:
        return (
            "Moderate fouling detected. "
            "Plan maintenance or cleaning during the next available shutdown window."
        )

    return (
        "Severe fouling detected. "
        "Cleaning or maintenance should be scheduled as soon as possible."
    )


def diagnostic_summary(
    current_u: float,
    clean_u: float,
    fouling_resistance: float,
    performance_loss_percent: float,
) -> str:
    """
    Create a readable diagnostic summary.
    """

    condition = classify_fouling(performance_loss_percent)
    recommendation = cleaning_recommendation(performance_loss_percent)

    summary = f"""
Heat Exchanger Diagnostic Summary
---------------------------------
Clean U-value: {clean_u:.2f} W/m²K
Current U-value: {current_u:.2f} W/m²K
Performance loss: {performance_loss_percent:.2f} %
Estimated fouling resistance: {fouling_resistance:.6f} m²K/W

Condition: {condition}

Recommendation:
{recommendation}
"""

    return summary


def check_energy_balance(q_hot: float, q_cold: float, tolerance: float = 0.05) -> dict:
    """
    Check whether hot-side and cold-side heat duties are consistent.

    A mismatch larger than tolerance suggests a sensor problem rather than
    (or in addition to) fouling.

    Args:
        q_hot: Hot-side heat duty in W.
        q_cold: Cold-side heat duty in W.
        tolerance: Fractional imbalance threshold (default 5%).

    Returns:
        Dict with keys: imbalance_percent, status, flag.
    """

    avg = 0.5 * (abs(q_hot) + abs(q_cold))
    if avg == 0:
        return {"imbalance_percent": 0.0, "status": "No flow", "flag": True}

    imbalance_pct = abs(q_hot - q_cold) / avg * 100.0
    flag = imbalance_pct > tolerance * 100.0
    status = "OK" if not flag else "Check sensors — large energy imbalance"

    return {
        "imbalance_percent": imbalance_pct,
        "status": status,
        "flag": flag,
    }


if __name__ == "__main__":
    print("Testing fault_detection.py...")

    test_loss = 18.5

    print("Condition:", classify_fouling(test_loss))
    print("Recommendation:", cleaning_recommendation(test_loss))

    print(
        diagnostic_summary(
            current_u=652.0,
            clean_u=800.0,
            fouling_resistance=0.000284,
            performance_loss_percent=test_loss,
        )
    )