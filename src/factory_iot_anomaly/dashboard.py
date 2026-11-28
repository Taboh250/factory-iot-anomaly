import streamlit as st
import requests
import pandas as pd
import plotly.express as px
from streamlit_autorefresh import st_autorefresh

# API configuration

API_BASE_URL = "http://127.0.0.1:8000"

# Page configuration

st.set_page_config(
    page_title="Factory IoT Monitoring",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="collapsed"
)
# Automatically refresh dashboard every 5 seconds
st_autorefresh(interval=5000, key="dashboard_refresh")
# Compact dashboard styling

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 0.5rem;
        max-width: 100%;
    }

    [data-testid="stVerticalBlock"] {
        gap: 0.5rem;
    }

    [data-testid="stMetricValue"] {
        font-size: 26px;
    }

    [data-testid="stMetricLabel"] {
        font-size: 14px;
    }

    h1 {
        font-size: 28px !important;
        padding-bottom: 0 !important;
    }

    h3 {
        font-size: 18px !important;
    }

/* Improved dashboard readability */

h1 {
    font-size: 36px !important;
}

h2 {
    font-size: 28px !important;
}

h3 {
    font-size: 24px !important;
}

[data-testid="stMetricLabel"] p {
    font-size: 18px !important;
}

[data-testid="stMetricValue"] {
    font-size: 34px !important;
}

[data-testid="stCaptionContainer"] p {
    font-size: 16px !important;
}

[data-testid="stAlert"] p {
    font-size: 18px !important;
}

.block-container {
    padding-top: 2rem !important;
    padding-bottom: 1rem !important;
}

</style>
""", unsafe_allow_html=True)


# API communication function

def fetch_api_data(endpoint):

    try:
        response = requests.get(
            f"{API_BASE_URL}/{endpoint}",
            timeout=5
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.RequestException as error:

        st.error(f"API connection failed: {error}")

        return None


# Dashboard header

header_col, health_col = st.columns([4, 1])

with header_col:

    st.title("🏭 Factory IoT Monitoring Dashboard")

    st.caption(
        "Real-time anomaly detection and performance monitoring"
    )

with health_col:

    health_data = fetch_api_data("health")

    if health_data is not None:
        st.success("🟢 Backend Online")
    else:
        st.error("🔴 Backend Offline")


# Retrieve monitoring data

metrics_data = fetch_api_data("metrics")
drift_data = fetch_api_data("drift")


# Key Performance Indicators

if metrics_data is not None:

    cols = st.columns(6)

    cols[0].metric(
        "Total Predictions",
        metrics_data["total_stored_predictions"]
    )

    cols[1].metric(
        "Normal",
        metrics_data["normal_predictions"]
    )

    cols[2].metric(
        "Anomalies",
        metrics_data["anomaly_predictions"]
    )

    cols[3].metric(
        "Anomaly Rate",
        f'{metrics_data["anomaly_rate_percent"]:.2f}%'
    )

    cols[4].metric(
        "Avg. Latency",
        f'{metrics_data["average_latency_ms"]:.2f} ms'
        if metrics_data["average_latency_ms"] is not None
        else "N/A"
    )

    cols[5].metric(
        "Session Error Rate",
        f'{metrics_data["error_rate_percent"]:.2f}%'
        if metrics_data["total_requests"] > 0
        else "N/A"
    )


# Side-by-side monitoring charts

left_col, right_col = st.columns([1, 1.5])


# Prediction distribution

with left_col:

    st.subheader("Prediction Distribution")

    if metrics_data is not None:

        prediction_df = pd.DataFrame({
            "Status": ["Normal", "Anomaly"],
            "Count": [
                metrics_data["normal_predictions"],
                metrics_data["anomaly_predictions"]
            ]
        })

        fig = px.pie(
            prediction_df,
            names="Status",
            values="Count",
            hole=0.6,
            color="Status",
            color_discrete_map={
                "Normal": "#2ECC71",
                "Anomaly": "#E74C3C"
            }
        )

        fig.update_traces(
            textinfo="percent",
            textposition="inside"
        )

        fig.update_layout(
            height=300,
            font=dict(size=16),
            margin=dict(l=10, r=10, t=10, b=10),
            legend=dict(orientation="h")
        )

        st.plotly_chart(fig, width="stretch")


# Data drift monitoring

with right_col:

    st.subheader("Data Drift Monitoring")

    if drift_data is not None:

        if drift_data.get("status") == "insufficient_data":

            st.warning("Insufficient data")

        else:

            if drift_data["overall_drift_detected"]:
                st.error("🔴 Data drift detected")
            else:
                st.success("🟢 No significant mean drift")

            drift_cols = st.columns(3)

            for col, (feature, result) in zip(
                drift_cols, drift_data["features"].items()
            ):

                col.metric(
                    feature.capitalize(),
                    f'{result["deviation_percent"]:.2f}%'
                )

            drift_df = pd.DataFrame([
                {
                    "Feature": feature.capitalize(),
                    "Deviation (%)": result["deviation_percent"],
                    "Status": (
                        "Drift Detected"
                        if result["drift_detected"]
                        else "Stable"
                    )
                }
                for feature, result
                in drift_data["features"].items()
            ])

            drift_fig = px.bar(
                drift_df,
                x="Feature",
                y="Deviation (%)",
                color="Status",
                text="Deviation (%)",
                color_discrete_map={
                    "Stable": "#2ECC71",
                    "Drift Detected": "#E74C3C"
                }
            )

            drift_fig.add_hline(
                y=drift_data["threshold_percent"],
                line_dash="dash",
                line_color="red",
                annotation_text="Threshold"
            )

            drift_fig.update_layout(
                height=300,
                font=dict(size=16, color="#FFFFFF"),
                margin=dict(l=10, r=10, t=10, b=10),
                showlegend=False,
                xaxis_title=None
            )

            st.plotly_chart(
                drift_fig,
                width="stretch"
            )

            st.caption(
                f'Window: {drift_data["records_analyzed"]} readings | '
                f'Threshold: {drift_data["threshold_percent"]}%'
            )

# Live sensor visualization

st.subheader("Live Sensor Monitoring")

readings_data = fetch_api_data("readings")

if readings_data and readings_data.get("readings"):

    sensor_df = pd.DataFrame(readings_data["readings"])

    sensor_df["timestamp"] = pd.to_datetime(
        sensor_df["timestamp"]
    )

    sensor_cols = st.columns(3)

    sensor_config = [
        ("temperature", "Temperature (°C)", "#FF9800"),
        ("humidity", "Humidity (%)", "#00BFFF"),
        ("sound", "Sound (dB)", "#BB86FC")
    ]

    for col, (feature, title, color) in zip(
        sensor_cols, sensor_config
    ):

        with col:

            sensor_fig = px.line(
                sensor_df,
                x="timestamp",
                y=feature,
                title=title
            )

            sensor_fig.update_traces(
                line=dict(color=color, width=2)
            )

            sensor_fig.update_layout(
                height=260,
                margin=dict(l=10, r=10, t=30, b=10),
                paper_bgcolor="#000000",
                plot_bgcolor="#000000",
                font=dict(color="#FFFFFF", size=16),
                xaxis_title=None,
                yaxis_title=None,
                showlegend=False
            )

            sensor_fig.update_xaxes(
                tickformat="%H:%M:%S",
                nticks=4
            )

            st.plotly_chart(
                sensor_fig,
                width="stretch"
            )

else:
    st.warning("No sensor readings available.")

