"""
Battery Controller for Solar+Battery Household Model.

Contains the core controller logic (decide_plan, simulate) and
integrated validation checks for robust simulation.
"""
import numpy as np
import pandas as pd

PARAMS = dict(
    batt_kwh=5.0, batt_kw=2.0,          # battery energy and maximum power
    soc_min=0.20, soc_max=0.90,         # protection limits (fractions)
    eff=0.95,                           # one-way efficiency
    evening=tuple(range(17, 22)),       # hours with no grid
    critical_share=0.40,                # share of load that is critical
)

# --- Controller Logic ---

def decide_plan(demand_fc_kw, solar_fc_kw, params=PARAMS, evening_margin=0.0):
    p = params
    demand_fc_kw = np.asarray(demand_fc_kw).copy()
    solar_fc_kw = np.asarray(solar_fc_kw)
    days = len(demand_fc_kw) // 24
    ev = list(p["evening"])
    for d in range(days):
        d_range = slice(d*24, (d+1)*24)
        demand_fc_kw[d_range][ev] *= (1 + evening_margin)
    plans = []
    for d in range(days):
        d_range = slice(d*24, (d+1)*24)
        day_demand = demand_fc_kw[d_range]
        day_solar = solar_fc_kw[d_range]
        deficit = np.clip(day_demand - day_solar, 0, None)
        crit_need = np.zeros(24)
        crit_need[ev] = np.minimum(deficit[ev], p["critical_share"] * day_demand[ev])
        soc = p["soc_min"] + crit_need.sum() / (p["eff"] * p["batt_kwh"])
        plans.append({"soc": float(min(soc, p["soc_max"])), "crit_need": crit_need})
    return plans

def simulate(plans, demand_kw, solar_kw, soc0=0.5, params=PARAMS, grid_topup=False, priority=False):
    p = params
    ev = p["evening"]
    soc, rows = soc0, []
    for t in range(len(solar_kw)):
        day, h = divmod(t, 24)
        evening = h in ev
        plan = None if plans is None else plans[day]
        floor = p["soc_min"] if (evening or plan is None) else max(p["soc_min"], plan["soc"])
        net = solar_kw[t] - demand_kw[t]
        charge = out = spill = grid = top = unserved = unserved_crit = 0.0
        if net > 0:
            charge = min(net, p["batt_kw"], (p["soc_max"] - soc) * p["batt_kwh"] / p["eff"])
            soc += charge * p["eff"] / p["batt_kwh"]
            spill = net - charge
        else:
            need = -net
            avail = min(p["batt_kw"], max(0.0, soc - floor) * p["batt_kwh"] * p["eff"])
            if evening and priority and plan is not None:
                crit = min(need, p["critical_share"] * demand_kw[t])
                out_c = min(crit, avail)
                soc_after = soc - out_c / p["eff"] / p["batt_kwh"]
                future_crit = sum(plan["crit_need"][k] for k in ev if k > h)
                spare = max(0.0, (soc_after - p["soc_min"]) * p["batt_kwh"] * p["eff"] - future_crit)
                out_n = min(need - crit, avail - out_c, spare)
                out = out_c + out_n
                unserved_crit = crit - out_c
            else:
                out = min(need, avail)
                unserved_crit = p["critical_share"] * (need - out) if evening else 0.0
            soc -= out / p["eff"] / p["batt_kwh"]
            rest = need - out
            if evening: unserved = rest
            else:       grid = rest
        if grid_topup and plan is not None and not evening and soc < floor:
            room = p["batt_kw"] - charge
            top = max(0.0, min(room, (floor - soc) * p["batt_kwh"] / p["eff"]))
            soc += top * p["eff"] / p["batt_kwh"]
        rows.append((t, soc * 100, charge, out, grid, top, unserved, unserved_crit, spill))
    return pd.DataFrame(rows, columns=["t", "soc_pct", "charge_kw", "discharge_kw", "grid_kw", "grid_charge_kw", "unserved_kw", "unserved_critical_kw", "spill_kw"]).set_index("t")

def score(r, params=PARAMS):
    return {
        "unserved critical kWh": round(r.unserved_critical_kw.sum(), 2),
        "unserved total kWh": round(r.unserved_kw.sum(), 2),
        "grid import kWh": round((r.grid_kw + r.grid_charge_kw).sum(), 2),
        "spilled solar kWh": round(r.spill_kw.sum(), 2),
        "min SOC %": round(r.soc_pct.min(), 1),
        "battery cycles": round(r.discharge_kw.sum() / params["batt_kwh"], 2),
    }

# --- Validation Logic (Formerly controller_checks) ---

def run_all_checks(r, p, initial_soc_pct=50.0):
    try:
        # SOC Bounds
        assert r.soc_pct.min() >= (p["soc_min"] * 100) - 0.1, "SOC below min"
        assert r.soc_pct.max() <= (p["soc_max"] * 100) + 0.1, "SOC above max"
        # Power Limits
        assert r.charge_kw.max() <= p["batt_kw"] + 0.01, "Charge limit exceeded"
        assert r.discharge_kw.max() <= p["batt_kw"] + 0.01, "Discharge limit exceeded"
        # Energy Balance
        soc_kwh = (r.soc_pct / 100) * p["batt_kwh"]
        soc_kwh_full = np.concatenate([[initial_soc_pct/100 * p["batt_kwh"]], soc_kwh.to_numpy()])
        actual_change = np.diff(soc_kwh_full)
        expected_change = (r.charge_kw * p["eff"]) - (r.discharge_kw / p["eff"])
        np.testing.assert_allclose(actual_change, expected_change, atol=0.01, err_msg="Energy balance inconsistent")
        return True
    except AssertionError as e:
        print(f"Controller check failed: {e}")
        return False
