import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# -------------------------------
# 🌍 App Title
# -------------------------------
st.title("🌍 Climate Trend Analyzer")

st.write("""
This app analyzes climate data to identify trends, detect anomalies, 
and visualize temperature and rainfall patterns over time.
""")

# -------------------------------
# 📂 Load Data
# -------------------------------
df = pd.read_csv("data/climate_data.csv")
df['date'] = pd.to_datetime(df['date'])

# -------------------------------
# 📊 Sidebar Filters
# -------------------------------
st.sidebar.header("🔧 Controls")

year_range = st.sidebar.slider(
    "Select Year Range",
    int(df['date'].dt.year.min()),
    int(df['date'].dt.year.max()),
    (2012, 2018)
)

df_filtered = df[
    (df['date'].dt.year >= year_range[0]) &
    (df['date'].dt.year <= year_range[1])
]

# -------------------------------
# 📈 KPI Metrics
# -------------------------------
st.subheader("📊 Key Insights")

col1, col2, col3 = st.columns(3)

col1.metric("Avg Temp (°C)", round(df_filtered['temperature'].mean(), 2))
col2.metric("Max Temp (°C)", round(df_filtered['temperature'].max(), 2))
col3.metric("Min Temp (°C)", round(df_filtered['temperature'].min(), 2))

# -------------------------------
# 📊 Temperature Trend
# -------------------------------
st.subheader("🌡️ Temperature Trend")

# Moving average
df_filtered['temp_trend'] = df_filtered['temperature'].rolling(window=30).mean()

fig, ax = plt.subplots(figsize=(10,4))
ax.plot(df_filtered['date'], df_filtered['temperature'], label='Actual', alpha=0.5)
ax.plot(df_filtered['date'], df_filtered['temp_trend'], label='Trend', linewidth=2)

ax.set_title("Temperature Trend")
ax.set_xlabel("Date")
ax.set_ylabel("Temperature (°C)")
ax.legend()

st.pyplot(fig)

# -------------------------------
# 🌧️ Rainfall Trend
# -------------------------------
st.subheader("🌧️ Rainfall Trend")

df_filtered['rain_trend'] = df_filtered['rainfall'].rolling(window=30).mean()

fig, ax = plt.subplots(figsize=(10,4))
ax.plot(df_filtered['date'], df_filtered['rainfall'], label='Actual', alpha=0.5)
ax.plot(df_filtered['date'], df_filtered['rain_trend'], label='Trend', linewidth=2)

ax.set_title("Rainfall Trend")
ax.set_xlabel("Date")
ax.set_ylabel("Rainfall")
ax.legend()

st.pyplot(fig)

# -------------------------------
# 🚨 Anomaly Detection
# -------------------------------
st.subheader("🚨 Temperature Anomalies")

mean_temp = df_filtered['temperature'].mean()
std_temp = df_filtered['temperature'].std()

df_filtered['z_score'] = (df_filtered['temperature'] - mean_temp) / std_temp
df_filtered['anomaly'] = np.where(abs(df_filtered['z_score']) > 2, 1, 0)

anomalies = df_filtered[df_filtered['anomaly'] == 1]

fig, ax = plt.subplots(figsize=(10,4))
ax.plot(df_filtered['date'], df_filtered['temperature'], label='Temperature')
ax.scatter(anomalies['date'], anomalies['temperature'], color='red', label='Anomaly')

ax.set_title("Anomaly Detection")
ax.set_xlabel("Date")
ax.set_ylabel("Temperature (°C)")
ax.legend()

st.pyplot(fig)

# -------------------------------
# 📋 Show Anomaly Table
# -------------------------------
st.subheader("📋 Anomaly Data")

st.dataframe(anomalies[['date', 'temperature']].head(10))

# -------------------------------
# 📌 Footer
# -------------------------------
st.write("✅ Project by Sinchana | Climate Data Analysis using Python")