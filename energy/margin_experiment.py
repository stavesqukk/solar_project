"""
Margin Experiment for Student Analysis.
Determines optimal safety margin for evening demand forecasts.
Integrates directly with the controller logic.

Usage:
    python energy/margin_experiment.py [--margins 0 5 10 20] [--top-up] [--priority]
"""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import sys

# Ensure energy directory is in path
sys.path.append(str(Path(__file__).parent))
from controller import decide_plan, simulate, score, PARAMS

# --- Configuration ---
WEIGHTS = dict(unserved_critical=10.0, grid=1.0, spill=0.3)
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

def get_reason(row, is_evening):
    """Derives a plain-language reason for the battery action."""
    charge, discharge, grid_charge = row["charge_kw"], row["discharge_kw"], row["grid_charge_kw"]
    unserved = row["unserved_kw"] + row["unserved_critical_kw"]
    spill = row["spill_kw"]

    if unserved > 0: return "shortage: load not served"
    if is_evening:
        return "evening discharge" if discharge > 0 else "evening idle"
    if charge > 0:
        if spill > 0: return "charging from solar surplus"
        if grid_charge > 0: return "grid top-up to reach plan SOC"
        return "charging from solar"
    if discharge > 0: return "daytime discharge"
    return "solar spilled, battery full" if spill > 0 else "idle"

def run_experiment(args):
    # Load and Prepare Data
    fc = pd.read_csv("energy/demand_forecast.csv", parse_dates=["timestamp"])
    scale = 10.0 / fc.groupby(fc["timestamp"].dt.date)["actual_demand_mw"].sum().mean()

    fc["date"] = fc["timestamp"].dt.date
    fc["hour"] = fc["timestamp"].dt.hour

    # Use 28 complete days
    days = [d for d, g in fc.groupby("date") if g["hour"].nunique() == 24][:28]
    fc_clean = fc[fc["date"].isin(days)].sort_values("timestamp")

    actual_demand = np.array([fc_clean[fc_clean["date"] == d].sort_values("hour")["actual_demand_mw"].to_numpy() * scale for d in days]).flatten()
    forecast_demand = np.array([fc_clean[fc_clean["date"] == d].sort_values("hour")["naive_24h_forecast_mw"].to_numpy() * scale for d in days]).flatten()
    solar_actual = np.tile(np.array([0,0,0,0,0,0,0.1,0.3,0.5,0.7,0.9,1.0,1.0,0.9,0.7,0.5,0.3,0.1,0,0,0,0,0,0]) * 2.0, len(days))

    results_table = {}
    best_cost = float('inf')
    best_run = None

    # Simulation Loop
    for m in args.margins:
        plans = decide_plan(forecast_demand, solar_actual, evening_margin=m)
        run = simulate(plans, actual_demand, solar_actual, grid_topup=args.top_up, priority=args.priority)
        s = score(run)
        cost = (s["unserved critical kWh"] * WEIGHTS["unserved_critical"] + s["grid import kWh"] * WEIGHTS["grid"] + s["spilled solar kWh"] * WEIGHTS["spill"])
        results_table[f"{int(m*100)}%"] = {**s, "cost": round(cost, 2)}

        if cost < best_cost:
            best_cost, best_run = cost, run

    # Save Outputs
    pd.DataFrame(results_table).T.to_csv(RESULTS_DIR / "margin_experiment_summary.csv")
    best_run["reason"] = [get_reason(best_run.iloc[t], (t%24 in PARAMS["evening"])) for t in range(len(best_run))]
    best_run.to_csv(RESULTS_DIR / "battery_schedule_best.csv")
    print(pd.DataFrame(results_table).T.to_string())

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--margins", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2, 0.3])
    parser.add_argument("--top-up", action="store_true", default=True)
    parser.add_argument("--priority", action="store_true", default=True)
    run_experiment(parser.parse_args())
