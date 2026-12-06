import pandas as pd
import matplotlib.pyplot as plt
import os

# Load the data
df_train = pd.read_csv("results/robust_training_results.csv", parse_dates=['timestamp'])
df_test = pd.read_csv("results/robust_validation_results.csv", parse_dates=['timestamp'])

# We need a sample of training data for the plot because the full training set is too large
train_sample = df_train.iloc[-168:]  # Last 1 week of training

# Plot
plt.figure(figsize=(14, 7))

# Training Sample
plt.plot(train_sample['timestamp'], train_sample['Actual'], label='Training Actual (Sample)', alpha=0.5, color='blue', linestyle='--')
plt.plot(train_sample['timestamp'], train_sample['Predicted'], label='Training Predicted (Sample)', alpha=0.5, color='cyan')

# Validation (Testing)
plt.plot(df_test['timestamp'], df_test['Actual'], label='Validation Actual', alpha=0.8, color='green')
plt.plot(df_test['timestamp'], df_test['Predicted'], label='Validation Predicted', alpha=0.8, color='orange')

plt.title("Model Fit: Training vs Validation (Out-of-Sample)")
plt.xlabel("Time")
plt.ylabel("Demand (MW)")
plt.legend()
plt.grid(True)
plt.tight_layout()

# Save
plt.savefig("report/robust_validation_viz.png")
print("Visualization saved to report/robust_validation_viz.png")
