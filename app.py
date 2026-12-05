
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import os

st.set_page_config(
    page_title="Urban Water Analysis",
    page_icon="💧",
    layout="wide"
)

st.title("💧 Urban Water Consumption & Leakage Analysis")
st.write("An interactive dashboard for monitoring water usage, detecting unusual consumption, and forecasting future demand.")

# Load CSV files
def load_data(filename):
    if os.path.exists(filename):
        return pd.read_csv(filename)
    return None

df = load_data("cleaned_urban_water_consumption.csv")
anomaly_df = load_data("water_anomaly_detection_results.csv")
alert_df = load_data("water_leakage_alert_report.csv")
prediction_df = load_data("water_consumption_predictions.csv")
forecast_df = load_data("water_7_day_forecast.csv")

if df is None:
    st.error("Please place cleaned_urban_water_consumption.csv in the same folder as app.py.")
    st.stop()

df["Date"] = pd.to_datetime(df["Date"])

# Sidebar filters
st.sidebar.header("Dashboard Filters")

areas = ["All"] + sorted(df["Area"].dropna().unique().tolist())
selected_area = st.sidebar.selectbox("Select Area", areas)

filtered_df = df.copy()

if selected_area != "All":
    filtered_df = filtered_df[filtered_df["Area"] == selected_area]

# Key metrics
st.header("📊 Water Consumption Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Consumption",
    f"{filtered_df['Daily_Consumption_Liters'].sum():,.0f} L"
)

col2.metric(
    "Average Daily Consumption",
    f"{filtered_df['Daily_Consumption_Liters'].mean():,.0f} L"
)

col3.metric(
    "Total Households",
    filtered_df["Household_ID"].nunique()
)

st.divider()

# Daily consumption trend
st.subheader("1. Daily Water Consumption Trend")

daily = filtered_df.groupby("Date")["Daily_Consumption_Liters"].mean()

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(daily.index, daily.values)
ax.set_xlabel("Date")
ax.set_ylabel("Average Consumption (Liters)")
ax.set_title("Daily Average Water Consumption")
ax.grid(True)
st.pyplot(fig)
plt.close(fig)

# Monthly consumption
st.subheader("2. Monthly Water Consumption")

monthly = filtered_df.groupby("Month")["Daily_Consumption_Liters"].sum()

fig, ax = plt.subplots(figsize=(10, 4))
monthly.plot(kind="bar", ax=ax)
ax.set_xlabel("Month")
ax.set_ylabel("Total Consumption (Liters)")
ax.set_title("Monthly Water Consumption")
st.pyplot(fig)
plt.close(fig)

# Household comparison
st.subheader("3. Household-wise Consumption")

household = filtered_df.groupby("Household_ID")["Daily_Consumption_Liters"].mean().sort_values(ascending=False)

fig, ax = plt.subplots(figsize=(12, 4))
household.plot(kind="bar", ax=ax)
ax.set_xlabel("Household")
ax.set_ylabel("Average Daily Consumption (Liters)")
ax.set_title("Average Consumption by Household")
st.pyplot(fig)
plt.close(fig)

# Anomaly detection
st.subheader("4. Anomaly Detection & Leakage Analysis")

if anomaly_df is not None:
    if "Anomaly_Status" in anomaly_df.columns:
        st.write("Anomaly detection results:")
        st.dataframe(anomaly_df.head(20), use_container_width=True)

    elif "Anomaly" in anomaly_df.columns:
        st.write(anomaly_df["Anomaly"].value_counts())

    else:
        st.info("Anomaly results file found, but the expected anomaly label column was not identified.")

    if alert_df is not None:
        st.write("Household Leakage Alert Report")
        st.dataframe(alert_df, use_container_width=True)
else:
    st.info("Upload water_anomaly_detection_results.csv to view anomaly results.")

# Prediction results
st.subheader("5. Actual vs Predicted Consumption")

if prediction_df is not None:
    if {"Date", "Actual", "Predicted"}.issubset(prediction_df.columns):
        prediction_df["Date"] = pd.to_datetime(prediction_df["Date"])
        comparison = prediction_df.groupby("Date")[["Actual", "Predicted"]].mean()

        st.line_chart(comparison)
        st.dataframe(prediction_df.head(10), use_container_width=True)
    else:
        st.warning("Prediction file does not contain the expected Date, Actual and Predicted columns.")
else:
    st.info("Upload water_consumption_predictions.csv to view prediction results.")

# Future forecast
st.subheader("6. Next 7-Day Water Consumption Forecast")

if forecast_df is not None:
    forecast_df["Date"] = pd.to_datetime(forecast_df["Date"])

    if "Predicted_Consumption_Liters" in forecast_df.columns:
        forecast_daily = forecast_df.groupby("Date")["Predicted_Consumption_Liters"].sum()

        st.line_chart(forecast_daily)
        st.dataframe(forecast_df, use_container_width=True)

        st.metric(
            "Total Forecasted Water Requirement",
            f"{forecast_df['Predicted_Consumption_Liters'].sum():,.0f} L"
        )
    else:
        st.warning("The forecast file does not contain the expected consumption column.")
else:
    st.info("Upload water_7_day_forecast.csv to view future predictions.")

st.divider()

st.caption("Academic Data Science Project | Urban Water Consumption & Leakage Pattern Analysis")
