import pandas as pd
import matplotlib.pyplot as plt
import os

# Load validation results
# Ensure the timestamp index is correctly parsed
df = pd.read_csv('results/robust_validation_results.csv', index_col=0, parse_dates=True)
df['abs_error'] = (df['Actual'] - df['Predicted']).abs()

# Ensure report directory exists
os.makedirs('report', exist_ok=True)

# 1. MAE by Hour of Day
hourly_mae = df.groupby(df.index.hour)['abs_error'].mean()
print("\nMAE by Hour of Day:")
print(hourly_mae.sort_values(ascending=False))
plt.figure(figsize=(10, 5))
hourly_mae.plot(kind='bar')
plt.title('Mean Absolute Error by Hour of Day')
plt.xlabel('Hour of Day')
plt.ylabel('MAE (MW)')
plt.grid(True, axis='y')
plt.savefig('report/error_by_hour.png')
print("Saved report/error_by_hour.png")

# 2. MAE by Month
monthly_mae = df.groupby(df.index.month)['abs_error'].mean()
print("\nMAE by Month:")
print(monthly_mae.sort_values(ascending=False))
plt.figure(figsize=(10, 5))
monthly_mae.plot(kind='bar')
plt.title('Mean Absolute Error by Month')
plt.xlabel('Month')
plt.ylabel('MAE (MW)')
plt.grid(True, axis='y')
plt.savefig('report/error_by_month.png')
print("Saved report/error_by_month.png")
