import pandas as pd
import matplotlib.pyplot as plt
import os

# Load the data
df = pd.read_csv("report/prediction_vs_actual.csv", parse_dates=['timestamp'])

# Plot
plt.figure(figsize=(12, 6))
plt.plot(df['timestamp'], df['Actual'], label='Actual Demand (MW)', alpha=0.7)
plt.plot(df['timestamp'], df['Predicted'], label='Predicted Demand (MW)', alpha=0.7)
plt.title("Actual vs Predicted Hourly Demand (Last 168 Hours)")
plt.xlabel("Time")
plt.ylabel("Demand (MW)")
plt.legend()
plt.grid(True)
plt.tight_layout()

# Save the plot
os.makedirs("report", exist_ok=True)
plt.savefig("report/forecast_viz.png")
print("Visualization saved to report/forecast_viz.png")
