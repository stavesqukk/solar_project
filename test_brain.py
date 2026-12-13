import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from energy.controller import decide_plan, simulate, score

# Generate 48 hours of fake data (2 days)
# Demand: High in evening, low elsewhere
# Solar: 0 at night, peak at noon
t_range = pd.date_range(start="2026-01-01", periods=48, freq="h")
demand = np.tile(np.array([10]*17 + [20]*5 + [10]*2), 2)
solar = np.tile(np.array([0]*6 + [2, 5, 8, 10, 8, 5, 2] + [0]*11), 2)

# Create a plan using our brain
# We need to reshape for decide_plan which expects the whole array
plans = decide_plan(demand, solar)

# Run simulation
print("Running simulation with fake data...")
run_results = simulate(plans, demand, solar, grid_topup=True, priority=True)

# Score
results = score(run_results)
print("\nSimulation Results:")
for k, v in results.items():
    print(f"{k}: {v}")

# Verify logic
print("\nBrain Decision (Plan) for Day 1:")
print(f"Target SOC: {plans[0]['soc']:.2f}")
print("Critical need profile:")
print(plans[0]['crit_need'])
