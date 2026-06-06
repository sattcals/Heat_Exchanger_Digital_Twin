# -*- coding: utf-8 -*-
"""
streamlit_app.py

Interactive dashboard for the Heat Exchanger Digital Twin.

Launch with:
    streamlit run app/streamlit_app.py

Sections:
  1. Sidebar — day selector
  2. Status cards — key KPIs for the selected day
  3. Trend plots — U-value, fouling, performance loss, heat duty, effectiveness
  4. Diagnostic panel — condition, energy balance, recommendation
  5. Condition timeline — colour-coded bar across all days
  6. Manual simulator — predict outlet temps from user inputs
  7. Raw data table
"""

import os
import sys

import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# Make src/ importable when launched from any working directory
APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(APP_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.fault_detection import (
    classify_fouling,
    cleaning_recommendation,
    check_energy_balance,
)
from src.heat_exchanger_model import (
    HeatExchangerInputs,
    solve_heat_duty_from_u_lmtd,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Heat Exchanger Digital Twin",
    page_icon="♨",
    layout="wide",
)

CLEAN_U = 800.0
ROLLING_WINDOW = 7
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "synthetic_heat_exchanger_data.csv")

CONDITION_COLORS = {
    "Normal / Clean": "#2ecc71",
    "Mild Fouling": "#f1c40f",
    "Moderate Fouling": "#e67e22",
    "Severe Fouling": "#e74c3c",
    "Sensor/Data Check Required": "#9b59b6",
}


def condition_color(condition: str) -> str:
    return CONDITION_COLORS.get(condition, "#888888")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

@st.cache_data
def load_data(path: str):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    if "estimated_u_smoothed_w_m2k" not in df.columns:
        df["estimated_u_smoothed_w_m2k"] = (
            df["estimated_u_w_m2k"]
            .rolling(window=ROLLING_WINDOW, center=True, min_periods=1)
            .mean()
        )
        df["performance_loss_smoothed_percent"] = (
            (CLEAN_U - df["estimated_u_smoothed_w_m2k"]) / CLEAN_U * 100.0
        )
        df["condition_smoothed"] = df["performance_loss_smoothed_percent"].apply(classify_fouling)
    return df


# ---------------------------------------------------------------------------
# Trend chart helper
# ---------------------------------------------------------------------------

def trend_chart(df, y_col, ylabel, title, hlines=None, smoothed_col=None, y_scale=1.0, selected_day=None):
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(df["day"], df[y_col] * y_scale, color="#3498db",
            linewidth=1.2, alpha=0.5, label="Daily estimate")
    if smoothed_col and smoothed_col in df.columns:
        ax.plot(df["day"], df[smoothed_col] * y_scale, color="#2c3e50",
                linewidth=2.0, label=f"{ROLLING_WINDOW}-day avg")
    if hlines:
        palette = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"]
        for i, (yval, lbl) in enumerate(hlines):
            ax.axhline(y=yval * y_scale, linestyle="--", linewidth=1.0,
                       color=palette[i % len(palette)], label=lbl)
    if selected_day is not None:
        ax.axvline(x=selected_day, color="red", linewidth=1.0, linestyle=":", alpha=0.7)
    ax.set_xlabel("Operating Day")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def main():
    st.title("♨ Heat Exchanger Digital Twin")
    st.caption(
        "Counter-current shell-and-tube heat exchanger — "
        "fouling detection and performance monitoring"
    )

    df = load_data(DATA_PATH)

    if df is None:
        st.error(
            "No data file found. Run `main.py` or `src/data_generator.py` first "
            "to generate `data/synthetic_heat_exchanger_data.csv`."
        )
        st.stop()

    # -----------------------------------------------------------------------
    # Sidebar
    # -----------------------------------------------------------------------

    with st.sidebar:
        st.header("Controls")
        selected_day = st.slider(
            "Select operating day",
            min_value=int(df["day"].min()),
            max_value=int(df["day"].max()),
            value=int(df["day"].max()),
            step=1,
        )
        st.divider()
        show_raw = st.checkbox("Show raw data table", value=False)
        show_simulator = st.checkbox("Show manual simulator", value=True)
        st.divider()
        st.markdown(
            "**About**\n\n"
            "Simulates 90 days of operation with gradual fouling. "
            "Fouling is detected by tracking the decline in overall "
            "heat-transfer coefficient U."
        )

    row = df[df["day"] == selected_day].iloc[0]

    # -----------------------------------------------------------------------
    # Condition banner
    # -----------------------------------------------------------------------

    condition = row["condition_smoothed"]
    color = condition_color(condition)
    st.markdown(
        f"""
        <div style="background-color:{color}22; border-left:5px solid {color};
                    padding:12px 18px; border-radius:6px; margin-bottom:16px;">
            <span style="font-size:1.2rem; font-weight:600; color:{color};">
                Day {int(row['day'])} — {condition}
            </span><br/>
            <span style="font-size:0.9rem; color:#555;">
                {cleaning_recommendation(row['performance_loss_smoothed_percent'])}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # -----------------------------------------------------------------------
    # KPI cards
    # -----------------------------------------------------------------------

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("U — smoothed (W/m²K)", f"{row['estimated_u_smoothed_w_m2k']:.0f}")
    c2.metric("U — raw (W/m²K)", f"{row['estimated_u_w_m2k']:.0f}")
    c3.metric("Performance loss (%)", f"{row['performance_loss_smoothed_percent']:.1f}")
    c4.metric("Heat duty (kW)", f"{row['q_avg_w']/1000:.1f}")
    c5.metric("Effectiveness", f"{row['effectiveness']:.3f}")
    c6.metric("Fouling Rf (m²K/W)", f"{row['fouling_resistance_m2k_w']:.5f}")

    st.divider()

    # -----------------------------------------------------------------------
    # Trend plots
    # -----------------------------------------------------------------------

    st.subheader("Trend plots")
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "U-value", "Fouling Resistance", "Performance Loss", "Heat Duty", "Effectiveness"
    ])

    with tab1:
        fig = trend_chart(
            df, "estimated_u_w_m2k", "U  (W/m²K)",
            "Overall Heat-Transfer Coefficient Over Time",
            smoothed_col="estimated_u_smoothed_w_m2k",
            hlines=[(CLEAN_U, f"Clean U = {CLEAN_U:.0f} W/m²K")],
            selected_day=selected_day,
        )
        st.pyplot(fig); plt.close(fig)

    with tab2:
        fig = trend_chart(
            df, "fouling_resistance_m2k_w", "Rf  (m²K/W)",
            "Fouling Resistance Over Time",
            hlines=[(0, "Clean baseline")],
            selected_day=selected_day,
        )
        st.pyplot(fig); plt.close(fig)

    with tab3:
        fig = trend_chart(
            df, "performance_loss_percent", "Performance loss  (%)",
            "Heat Exchanger Performance Loss Over Time",
            smoothed_col="performance_loss_smoothed_percent",
            hlines=[
                (5,  "Mild (5%)"),
                (15, "Moderate (15%)"),
                (25, "Severe (25%)"),
            ],
            selected_day=selected_day,
        )
        st.pyplot(fig); plt.close(fig)

    with tab4:
        fig = trend_chart(
            df, "q_avg_w", "Heat duty  (kW)",
            "Average Heat Duty Over Time",
            y_scale=1/1000,
            selected_day=selected_day,
        )
        st.pyplot(fig); plt.close(fig)

    with tab5:
        fig = trend_chart(
            df, "effectiveness", "Effectiveness  (–)",
            "Heat Exchanger Effectiveness Over Time",
            selected_day=selected_day,
        )
        st.pyplot(fig); plt.close(fig)

    st.divider()

    # -----------------------------------------------------------------------
    # Diagnostic panel
    # -----------------------------------------------------------------------

    st.subheader(f"Diagnostics — Day {int(row['day'])}")
    diag_col, temp_col = st.columns(2)

    with diag_col:
        eb = check_energy_balance(row["q_hot_w"], row["q_cold_w"])
        eb_color = "#2ecc71" if not eb["flag"] else "#e74c3c"
        st.markdown(f"**Condition:** {condition}")
        st.markdown(f"**Performance loss (smoothed):** {row['performance_loss_smoothed_percent']:.2f} %")
        st.markdown(f"**Performance loss (raw):** {row['performance_loss_percent']:.2f} %")
        st.markdown(f"**Estimated U (raw):** {row['estimated_u_w_m2k']:.1f} W/m²K")
        st.markdown(f"**Estimated U (smoothed):** {row['estimated_u_smoothed_w_m2k']:.1f} W/m²K")
        st.markdown(f"**True simulated U:** {row['true_u_w_m2k']:.1f} W/m²K")
        st.markdown(
            f"**Energy balance imbalance:** "
            f"<span style='color:{eb_color};font-weight:600'>"
            f"{eb['imbalance_percent']:.1f}% — {eb['status']}"
            f"</span>",
            unsafe_allow_html=True,
        )

    with temp_col:
        st.markdown("**Temperature summary**")
        st.table(pd.DataFrame({
            "Stream": ["Hot side", "Cold side"],
            "Inlet (°C)": [f"{row['hot_inlet_temp_c']:.1f}", f"{row['cold_inlet_temp_c']:.1f}"],
            "Outlet (°C)": [f"{row['hot_outlet_temp_c']:.1f}", f"{row['cold_outlet_temp_c']:.1f}"],
            "ΔT (°C)": [
                f"{row['hot_inlet_temp_c'] - row['hot_outlet_temp_c']:.1f}",
                f"{row['cold_outlet_temp_c'] - row['cold_inlet_temp_c']:.1f}",
            ],
        }))
        st.markdown(f"**LMTD:** {row['lmtd_k']:.2f} K")
        st.markdown(f"**Hot flow:** {row['hot_mass_flow_kg_s']:.3f} kg/s  |  "
                    f"**Cold flow:** {row['cold_mass_flow_kg_s']:.3f} kg/s")

    st.divider()

    # -----------------------------------------------------------------------
    # Condition timeline
    # -----------------------------------------------------------------------

    st.subheader("Condition timeline (all days)")
    fig2, ax2 = plt.subplots(figsize=(10, 1.8))
    bar_colors = [condition_color(c) for c in df["condition_smoothed"]]
    ax2.bar(df["day"], [1] * len(df), color=bar_colors, width=1.0)
    ax2.axvline(x=selected_day, color="black", linewidth=1.5, linestyle="--")
    ax2.set_xlabel("Operating Day")
    ax2.set_yticks([])
    ax2.set_title("Condition per Day (smoothed U)")
    ax2.set_xlim(df["day"].min() - 0.5, df["day"].max() + 0.5)
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=v, label=k)
        for k, v in CONDITION_COLORS.items()
        if k in df["condition_smoothed"].values
    ]
    ax2.legend(handles=legend_elements, loc="upper left", fontsize=7, ncol=3)
    fig2.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    st.divider()

    # -----------------------------------------------------------------------
    # Manual simulator
    # -----------------------------------------------------------------------

    if show_simulator:
        st.subheader("Manual simulator")
        st.caption(
            "Enter any operating conditions to predict outlet temperatures, "
            "heat duty, and exchanger condition using the first-principles model."
        )
        s1, s2, s3 = st.columns(3)
        with s1:
            sim_hot_in   = st.number_input("Hot inlet temp (°C)",      value=120.0, step=1.0)
            sim_cold_in  = st.number_input("Cold inlet temp (°C)",      value=30.0,  step=1.0)
        with s2:
            sim_hot_flow  = st.number_input("Hot mass flow (kg/s)",     value=2.0,   step=0.1,  min_value=0.1)
            sim_cold_flow = st.number_input("Cold mass flow (kg/s)",    value=3.0,   step=0.1,  min_value=0.1)
        with s3:
            sim_area = st.number_input("Heat transfer area (m²)",       value=25.0,  step=1.0,  min_value=1.0)
            sim_u    = st.number_input("U-value to simulate (W/m²K)",   value=float(CLEAN_U), step=10.0, min_value=50.0)

        if st.button("Run simulation", type="primary"):
            try:
                result = solve_heat_duty_from_u_lmtd(HeatExchangerInputs(
                    hot_inlet_temp=sim_hot_in,
                    cold_inlet_temp=sim_cold_in,
                    hot_mass_flow=sim_hot_flow,
                    cold_mass_flow=sim_cold_flow,
                    hot_cp=4180.0,
                    cold_cp=4180.0,
                    area=sim_area,
                    clean_u=sim_u,
                ))
                perf_loss = (CLEAN_U - sim_u) / CLEAN_U * 100.0
                cond = classify_fouling(perf_loss)

                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Hot outlet (°C)",  f"{result['hot_outlet_temp_c']:.1f}")
                r2.metric("Cold outlet (°C)", f"{result['cold_outlet_temp_c']:.1f}")
                r3.metric("Heat duty (kW)",   f"{result['heat_duty_w']/1000:.1f}")
                r4.metric("Effectiveness",    f"{result['effectiveness']:.3f}")
                st.info(
                    f"**Condition:** {cond}  |  "
                    f"Performance loss: {perf_loss:.1f}%  |  "
                    f"LMTD: {result['lmtd_k']:.2f} K"
                )
            except Exception as exc:
                st.error(f"Simulation error: {exc}")

        st.divider()

    # -----------------------------------------------------------------------
    # Raw data table
    # -----------------------------------------------------------------------

    if show_raw:
        st.subheader("Raw data table")
        display_cols = [
            "day", "hot_inlet_temp_c", "hot_outlet_temp_c",
            "cold_inlet_temp_c", "cold_outlet_temp_c",
            "estimated_u_w_m2k", "estimated_u_smoothed_w_m2k",
            "performance_loss_percent", "performance_loss_smoothed_percent",
            "fouling_resistance_m2k_w", "q_avg_w", "effectiveness",
            "condition_smoothed",
        ]
        cols = [c for c in display_cols if c in df.columns]
        st.dataframe(df[cols], use_container_width=True, height=400)


if __name__ == "__main__":
    main()
