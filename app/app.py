import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title("🌍 Climate Trend Analyzer Dashboard")

# Load data
df = pd.read_csv("data/climate_data.csv")

# 🔥 Fix column issues
df.columns = df.columns.str.strip()        # remove spaces
df.columns = df.columns.str.capitalize()  # normalize names

# Debug: show columns
st.write("Columns in dataset:", df.columns)

# Check if Date exists
if 'Date' not in df.columns:
    st.error("❌ 'Date' column not found. Check your dataset!")
    st.stop()

# Convert date
df['Date'] = pd.to_datetime(df['Date'])

st.subheader("Dataset Preview")
st.write(df.head())

# Plot
st.subheader("Temperature Trend")

plt.figure()
plt.plot(df['Date'], df['Temperature'])
plt.xlabel("Date")
plt.ylabel("Temperature")

st.pyplot(plt)
# Anomaly Detection
st.subheader("⚠️ Anomaly Detection")

mean = df['Temperature'].mean()
std = df['Temperature'].std()

df['Z_score'] = (df['Temperature'] - mean) / std
df['Anomaly'] = df['Z_score'].apply(lambda x: 1 if abs(x) > 2 else 0)

anomalies = df[df['Anomaly'] == 1]

st.write("Detected Anomalies:")
st.write(anomalies)
st.subheader("📊 Temperature with Anomalies")
st.sidebar.header("Filter Data")

year = st.sidebar.selectbox("Select Year", df['Date'].dt.year.unique())

filtered_df = df[df['Date'].dt.year == year]

plt.figure()
plt.plot(df['Date'], df['Temperature'], label='Temperature')

# Highlight anomalies
plt.scatter(anomalies['Date'], anomalies['Temperature'], label='Anomaly')

plt.legend()
st.pyplot(plt)
filtered_df['Moving_Avg'] = filtered_df['Temperature'].rolling(30).mean()

st.subheader("📈 Trend Analysis")

plt.figure()
plt.plot(filtered_df['Date'], filtered_df['Temperature'], label='Temp')
plt.plot(filtered_df['Date'], filtered_df['Moving_Avg'], label='Trend')

plt.legend()
st.pyplot(plt)
# Save processed data
df.to_csv("outputs/processed_data.csv", index=False)

st.success("✅ Processed data saved successfully!")