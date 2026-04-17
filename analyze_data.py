import pandas as pd
import matplotlib.pyplot as plt

print("Loading dataset...")

# Load dataset
df = pd.read_csv("data/climate_data.csv")

# Convert date column
df['date'] = pd.to_datetime(df['date'])

print("Dataset loaded successfully!")

# -------------------------------
# 📊 Temperature Trend + Moving Average
# -------------------------------

# Create moving average (30 days)
df['temp_trend'] = df['temperature'].rolling(window=30).mean()

plt.figure(figsize=(12,5))
plt.plot(df['date'], df['temperature'], label='Actual Temperature', alpha=0.5)
plt.plot(df['date'], df['temp_trend'], label='30-Day Trend', linewidth=2)

plt.title("Temperature Trend with Moving Average")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.legend()

plt.savefig("outputs_temperature_trend.png")
plt.show()

# -------------------------------
# 🌧️ Rainfall Trend
# -------------------------------

df['rain_trend'] = df['rainfall'].rolling(window=30).mean()

plt.figure(figsize=(12,5))
plt.plot(df['date'], df['rainfall'], label='Actual Rainfall', alpha=0.5)
plt.plot(df['date'], df['rain_trend'], label='30-Day Trend', linewidth=2)

plt.title("Rainfall Trend with Moving Average")
plt.xlabel("Date")
plt.ylabel("Rainfall")
plt.legend()

plt.savefig("outputs_rainfall_trend.png")
plt.show()
# -------------------------------
# 🚨 Anomaly Detection (Z-score)
# -------------------------------

import numpy as np

# Calculate mean and std
mean_temp = df['temperature'].mean()
std_temp = df['temperature'].std()

# Z-score
df['z_score'] = (df['temperature'] - mean_temp) / std_temp

# Mark anomalies (threshold = 2)
df['anomaly'] = np.where(abs(df['z_score']) > 2, 1, 0)

print("Total anomalies detected:", df['anomaly'].sum())

# -------------------------------
# 📊 Plot anomalies
# -------------------------------

anomalies = df[df['anomaly'] == 1]

plt.figure(figsize=(12,5))

plt.plot(df['date'], df['temperature'], label='Temperature')
plt.scatter(anomalies['date'], anomalies['temperature'], color='red', label='Anomaly')

plt.title("Temperature Anomaly Detection")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.legend()

plt.savefig("outputs_anomaly_detection.png")
plt.show()

# -------------------------------
# 💾 Save anomaly data
# -------------------------------

df[df['anomaly'] == 1].to_csv("anomalies.csv", index=False)

print("Anomaly detection completed!")
# -------------------------------
# 📈 Temperature Forecasting
# -------------------------------

from sklearn.linear_model import LinearRegression

# Convert date to numeric (days)
df['date_ordinal'] = df['date'].map(pd.Timestamp.toordinal)

# Prepare data
X = df[['date_ordinal']]
y = df['temperature']

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict future (next 365 days)
future_dates = pd.date_range(start=df['date'].max(), periods=365)
future_ordinal = future_dates.map(pd.Timestamp.toordinal)

future_preds = model.predict(future_ordinal.values.reshape(-1,1))

# -------------------------------
# 📊 Plot forecast
# -------------------------------

plt.figure(figsize=(12,5))

plt.plot(df['date'], df['temperature'], label='Historical Data')
plt.plot(future_dates, future_preds, label='Forecast', linestyle='dashed')

plt.title("Temperature Forecast (Next 1 Year)")
plt.xlabel("Date")
plt.ylabel("Temperature (°C)")
plt.legend()

plt.savefig("outputs_forecast.png")
plt.show()

print("Forecasting completed!")
# -------------------------------
# 📊 Insights
# -------------------------------

avg_temp = df['temperature'].mean()
max_temp = df['temperature'].max()
min_temp = df['temperature'].min()

print("\n--- Climate Insights ---")
print(f"Average Temperature: {avg_temp:.2f}")
print(f"Max Temperature: {max_temp:.2f}")
print(f"Min Temperature: {min_temp:.2f}")