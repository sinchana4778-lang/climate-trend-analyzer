import pandas as pd
import numpy as np

print("Starting dataset generation...")

# Create date range (2010–2020 daily data)
dates = pd.date_range(start="2010-01-01", end="2020-12-31")

# Convert day of year to pure NumPy array (SAFE)
day_of_year = np.array([d.timetuple().tm_yday for d in dates])

# Generate temperature (seasonal + noise)
temperature = 25 + 10 * np.sin(2 * np.pi * day_of_year / 365)
temperature = temperature + np.random.normal(0, 2, len(dates))

# Generate rainfall (seasonal + noise)
rainfall = 5 + 5 * np.sin(2 * np.pi * day_of_year / 365)
rainfall = rainfall + np.random.normal(0, 1, len(dates))

# Ensure NumPy arrays (IMPORTANT)
temperature = np.array(temperature)
rainfall = np.array(rainfall)

# Add anomalies (extreme events)
temperature[100] += 10   # heatwave
temperature[500] -= 8    # cold wave
rainfall[700] += 15      # heavy rainfall

# Create DataFrame
df = pd.DataFrame({
    "date": dates,
    "temperature": temperature,
    "rainfall": rainfall
})

# Save dataset
df.to_csv("data/climate_data.csv", index=False)

print("Dataset created successfully!")
print("File saved at: data/climate_data.csv")