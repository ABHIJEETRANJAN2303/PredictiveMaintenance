import sys
import time
from pathlib import Path
from collections import deque

import plotly.graph_objects as go
import streamlit as st


# --------------------------------------------------
# Project Path
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

sys.path.append(str(BASE_DIR))


from ml.predict import get_prediction


# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.title("⚙️ System Information")

st.sidebar.markdown("### Sensors")
st.sidebar.write("MPU6050 + KY-028")

st.sidebar.markdown("### Sampling Rate")
st.sidebar.write("300 Hz")

st.sidebar.markdown("### Window Size")
st.sidebar.write("2 Seconds")

st.sidebar.markdown("### Features")
st.sidebar.write("30")

st.sidebar.markdown("### Model")
st.sidebar.write("Isolation Forest")

st.sidebar.success("Monitoring")


# --------------------------------------------------
# Main Page
# --------------------------------------------------

st.title(
    "⚙️ Predictive Maintenance Dashboard"
)

st.caption(
    "Real-Time Predictive Maintenance using "
    "ESP32 + MPU6050 + KY-028 + Isolation Forest"
)


# --------------------------------------------------
# Dashboard State
# --------------------------------------------------

placeholder = st.empty()

start_time = time.time()

prediction_count = 0

anomaly_count = 0

temperature_history = deque(
    maxlen=100
)


# --------------------------------------------------
# Live Dashboard
# --------------------------------------------------

while True:

    prediction = get_prediction()

    if prediction is None:
        continue


    # ----------------------------------------------
    # Update Counters
    # ----------------------------------------------

    prediction_count += 1

    if prediction["status"] == "ANOMALY":
        anomaly_count += 1


    # ----------------------------------------------
    # Sensor Data
    # ----------------------------------------------

    df = prediction["data"]

    latest_temperature = (
        df["temperature"].iloc[-1]
    )

    temperature_history.append(
        latest_temperature
    )


    # ----------------------------------------------
    # Monitoring Time
    # ----------------------------------------------

    uptime = int(
        time.time() - start_time
    )

    hours = uptime // 3600

    minutes = (
        uptime % 3600
    ) // 60

    seconds = uptime % 60

    uptime_text = (
        f"{hours:02}:{minutes:02}:{seconds:02}"
    )


    # ----------------------------------------------
    # Dashboard
    # ----------------------------------------------

    with placeholder.container():

        st.markdown("---")


        # ==========================================
        # MACHINE HEALTH
        # ==========================================

        c1, c2, c3 = st.columns(
            [1.5, 1, 1]
        )


        with c1:

            st.subheader(
                "Machine Health"
            )

            if prediction["status"] == "NORMAL":

                st.success(
                    "🟢 NORMAL"
                )

            else:

                st.error(
                    "🔴 ANOMALY"
                )


        with c2:

            st.metric(
                "Temperature",
                f"{latest_temperature:.1f} °C"
            )


        with c3:

            st.metric(
                "Samples / Window",
                prediction["samples"]
            )


        st.markdown("---")


        # ==========================================
        # SYSTEM INFORMATION
        # ==========================================

        a, b, c = st.columns(3)


        a.metric(
            "Monitoring Time",
            uptime_text
        )


        b.metric(
            "Predictions",
            prediction_count
        )


        c.metric(
            "Anomalies Detected",
            anomaly_count
        )


        st.markdown("---")


        # ==========================================
        # LIVE VIBRATION
        # ==========================================

        st.subheader(
            "Live Vibration"
        )

        vibration = df[
            ["ax", "ay", "az"]
        ].reset_index(
            drop=True
        )

        st.line_chart(
            vibration,
            use_container_width=True
        )


        st.markdown("---")


        # ==========================================
        # TEMPERATURE
        # ==========================================

        st.subheader(
            "Temperature"
        )

        temperature_df = {
            "Temperature (°C)": list(
                temperature_history
            )
        }

        st.line_chart(
            temperature_df,
            use_container_width=True
        )


        st.markdown("---")


        # ==========================================
        # CURRENT STATUS
        # ==========================================

        st.subheader(
            "Current System Status"
        )

        if prediction["status"] == "NORMAL":

            st.success(
                "System operating within the "
                "current learned baseline."
            )

        else:

            st.error(
                "Abnormal sensor pattern detected."
            )


    time.sleep(0.1)