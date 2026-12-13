"""
Margin Experiment & Analysis.
Combines margin testing with SOC estimation demo.

Usage:
    python energy/margin_experiment.py [--margins 0 5 10 20]
"""
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
import sys

# Ensure energy directory is in path
sys.path.append(str(Path(__file__).parent))
from controller import decide_plan, simulate, score, PARAMS

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# --- Margin Experiment Logic ---
def get_reason(row, is_evening):
    charge, discharge, grid_charge = row["charge_kw"], row["discharge_kw"], row["grid_charge_kw"]
    unserved = row["unserved_kw"] + row["unserved_critical_kw"]
    spill = row["spill_kw"]
    if unserved > 0: return "shortage: load not served"
    if is_evening: return "evening discharge" if discharge > 0 else "evening idle"
    if charge > 0:
        if spill > 0: return "charging from solar surplus"
        if grid_charge > 0: return "grid top-up to reach plan SOC"
        return "charging from solar"
    if discharge > 0: return "daytime discharge"
    return "solar spilled, battery full" if spill > 0 else "idle"

def run_margin_experiment(args):
    fc = pd.read_csv("energy/demand_forecast.csv", parse_dates=["timestamp"])
    scale = 10.0 / fc.groupby(fc["timestamp"].dt.date)["actual_demand_mw"].sum().mean()
    fc["date"], fc["hour"] = fc["timestamp"].dt.date, fc["timestamp"].dt.hour
    days = [d for d, g in fc.groupby("date") if g["hour"].nunique() == 24][:28]
    fc_clean = fc[fc["date"].isin(days)].sort_values("timestamp")
    actual_demand = np.array([fc_clean[fc_clean["date"] == d].sort_values("hour")["actual_demand_mw"].to_numpy() * scale for d in days]).flatten()
    forecast_demand = np.array([fc_clean[fc_clean["date"] == d].sort_values("hour")["naive_24h_forecast_mw"].to_numpy() * scale for d in days]).flatten()
    solar_actual = np.tile(np.array([0,0,0,0,0,0,0.1,0.3,0.5,0.7,0.9,1.0,1.0,0.9,0.7,0.5,0.3,0.1,0,0,0,0,0,0]) * 2.0, len(days))

    results_table = {}
    best_cost, best_run = float('inf'), None
    for m in args.margins:
        plans = decide_plan(forecast_demand, solar_actual, evening_margin=m)
        run = simulate(plans, actual_demand, solar_actual)
        s = score(run)
        cost = (s["unserved critical kWh"] * 10.0 + s["grid import kWh"] * 1.0 + s["spilled solar kWh"] * 0.3)
        results_table[f"{int(m*100)}%"] = {**s, "cost": round(cost, 2)}
        if cost < best_cost: best_cost, best_run = cost, run

    pd.DataFrame(results_table).T.to_csv(RESULTS_DIR / "margin_experiment_summary.csv")
    best_run["reason"] = [get_reason(best_run.iloc[t], (t%24 in PARAMS["evening"])) for t in range(len(best_run))]
    best_run.to_csv(RESULTS_DIR / "battery_schedule_best.csv")
    print("Margin Experiment Results:\n", pd.DataFrame(results_table).T.to_string())

# --- SOC Estimation Demo ---
def run_soc_demo():
    print("\nRunning SOC Estimation Demo...")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    CELLS, CAP_AH, R_PACK = 13, 100.0, 0.05
    def ocv(soc): return CELLS * (3.2 + 0.8 * soc + 0.2 * soc ** 2)
    minutes = np.arange(3 * 24 * 60)
    power = np.zeros(len(minutes))
    power[((minutes // 60) % 24 >= 6) & ((minutes // 60) % 24 < 9)] = 0.20
    power[((minutes // 60) % 24 >= 9) & ((minutes // 60) % 24 < 16)] = -0.40
    power[((minutes // 60) % 24 >= 16) & ((minutes // 60) % 24 < 22)] = 0.37
    soc_true = np.zeros(len(minutes)); soc_true[0] = 0.5
    for k in range(len(minutes) - 1):
        v = ocv(soc_true[k])
        i = power[k] * 1000 / v
        soc_true[k+1] = soc_true[k] - i / 60 / CAP_AH
    i_meas = (power * 1000 / ocv(soc_true)) * 1.02 + rng.normal(0, 0.2, len(minutes))
    v_meas = (ocv(soc_true) - (power * 1000 / ocv(soc_true)) * R_PACK) + rng.normal(0, 0.05, len(minutes))
    cc = np.zeros(len(minutes)); cc[0] = 0.55
    fix = np.zeros(len(minutes)); fix[0] = 0.55
    rest_m = 0
    for k in range(len(minutes) - 1):
        cc[k+1] = cc[k] - i_meas[k] / 60 / CAP_AH
        fix[k+1] = fix[k] - i_meas[k] / 60 / CAP_AH
        rest_m = rest_m + 1 if abs(i_meas[k]) < 0.5 else 0
        if rest_m >= 30: fix[k+1] += 0.05 * (np.interp(v_meas[k+1], ocv(np.linspace(0,1,1001)), np.linspace(0,1,1001)) - fix[k+1])
    print(f"Coulomb counting error: {np.abs(cc - soc_true).mean()*100:.2f} SOC points")
    print(f"Corrected error: {np.abs(fix - soc_true).mean()*100:.2f} SOC points")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--margins", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.2, 0.3])
    args = parser.parse_args()
    run_margin_experiment(args)
    run_soc_demo()
