"""
Battery controllers for the solar + battery household model.

Two steps, as agreed for the pipeline:
  1. decide_plan(...)  uses FORECASTS only and returns a plan: the SOC to protect and the
                       forecast critical load for each hour.
  2. simulate(...)     plays the days with the ACTUAL demand and solar and returns an hourly table.

A controller is built from three switches, so you can see what each idea is worth:
  plan        hold back charge for the evening peak (needs decide_plan)
  grid_topup  when the grid is available and SOC is below the plan, charge from the grid
  priority    in the evening, serve critical load first and shed non-critical load
              if the battery cannot cover the rest of the evening

Run the demo:  python energy/controller.py
"""
import numpy as np
import pandas as pd

PARAMS = dict(
    batt_kwh=5.0, batt_kw=2.0,          # battery energy and maximum power
    soc_min=0.20, soc_max=0.90,         # protection limits (fractions)
    eff=0.95,                           # one-way efficiency
    evening=tuple(range(17, 22)),       # hours with no grid (load shedding / import limits)
    critical_share=0.40,                # share of the load that is critical (lights, fridge, router)
)


def decide_plan(demand_fc_kw, solar_fc_kw, params=PARAMS, evening_margin=0.0):
    """
    Uses forecasts only. Returns a list of daily plans (SOC to protect, critical need per hour).
    Expects demand_fc_kw and solar_fc_kw as time-series arrays.
    evening_margin: percentage (0.0 to 1.0) to add to the forecast evening demand.
    """
    p = params
    demand_fc_kw = np.asarray(demand_fc_kw).copy()
    solar_fc_kw = np.asarray(solar_fc_kw)
    days = len(demand_fc_kw) // 24

    # Apply evening margin to forecast demand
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
    """Play the days hour by hour with ACTUAL demand and solar (arrays of length 24 * days).
    plans: list with one plan per day (from decide_plan), or None for the baseline controller."""
    p = params
    ev = p["evening"]
    soc, rows = soc0, []
    for t in range(len(solar_kw)):
        day, h = divmod(t, 24)
        evening = h in ev
        plan = None if plans is None else plans[day]
        floor = p["soc_min"] if (evening or plan is None) else max(p["soc_min"], plan["soc"])
        net = solar_kw[t] - demand_kw[t]                        # positive = solar surplus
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
                future_crit = sum(plan["crit_need"][k] for k in ev if k > h)       # forecast, not actual
                spare = max(0.0, (soc_after - p["soc_min"]) * p["batt_kwh"] * p["eff"] - future_crit)
                out_n = min(need - crit, avail - out_c, spare)                      # non-critical only from spare energy
                out = out_c + out_n
                unserved_crit = crit - out_c
            else:
                out = min(need, avail)
                unserved_crit = p["critical_share"] * (need - out) if evening else 0.0
            soc -= out / p["eff"] / p["batt_kwh"]
            rest = need - out
            if evening: unserved = rest                          # no grid: this load goes without power
            else:       grid = rest

        if grid_topup and plan is not None and not evening and soc < floor:
            room = p["batt_kw"] - charge                         # power left on the battery link
            top = max(0.0, min(room, (floor - soc) * p["batt_kwh"] / p["eff"]))
            soc += top * p["eff"] / p["batt_kwh"]
        rows.append((t, soc * 100, charge, out, grid, top, unserved, unserved_crit, spill))
    cols = ["t", "soc_pct", "charge_kw", "discharge_kw", "grid_kw", "grid_charge_kw",
            "unserved_kw", "unserved_critical_kw", "spill_kw"]
    return pd.DataFrame(rows, columns=cols).set_index("t")


def score(r, params=PARAMS):
    """The scoreboard for one run (each hourly row is one hour, so kW summed over rows = kWh)."""
    return {
        "unserved critical kWh": round(r.unserved_critical_kw.sum(), 2),
        "unserved total kWh": round(r.unserved_kw.sum(), 2),
        "grid import kWh": round((r.grid_kw + r.grid_charge_kw).sum(), 2),
        "spilled solar kWh": round(r.spill_kw.sum(), 2),
        "min SOC %": round(r.soc_pct.min(), 1),
        "battery cycles": round(r.discharge_kw.sum() / params["batt_kwh"], 2),
    }


# ----------------------------------------------------------------------------- demo
if __name__ == "__main__":
    from pathlib import Path
    from pvlib.location import Location
    from pvlib import irradiance

    site = Location(27.67, 85.32, tz="Asia/Kathmandu", altitude=1300)
    times = pd.date_range("2026-12-15", periods=24, freq="h", tz=site.tz)
    cs, sp = site.get_clearsky(times), site.get_solarposition(times)
    poa = irradiance.get_total_irradiance(27, 180, sp["apparent_zenith"], sp["azimuth"],
                                          cs["dni"], cs["ghi"], cs["dhi"])["poa_global"].fillna(0)
    clear = (2.0 * poa / 1000 * 0.8).to_numpy()                  # 2 kW panel, 0.8 system losses

    path = next((q for q in ["data/demand_hourly.csv", "../data/demand_hourly.csv"] if Path(q).exists()), None)
    if path:
        d = pd.read_csv(path, index_col=0, parse_dates=True)
        d = d[d["season"] == "dry"]
        shape = d.groupby(d.index.hour)["demand_mw"].mean().reindex(range(24)).to_numpy()
    else:
        shape = 800 + 350 * np.exp(-((np.arange(24) - 19) ** 2) / 4) + 100 * np.exp(-((np.arange(24) - 8) ** 2) / 4)
    one_day = shape / shape.sum() * 10.0                          # 10 kWh per day household

    # Load Demand Forecast
    demand_fc_path = Path("energy/demand_forecast.csv")
    if demand_fc_path.exists():
        df_demand = pd.read_csv(demand_fc_path, index_col=0, parse_dates=True)
        # Scale national demand down to household level (10 kWh/day)
        # Using the average of the shape calculated earlier for reference
        national_avg_daily_mwh = (shape.sum() / 1000) # Assuming shape was MW
        household_scale_factor = 10.0 / national_avg_daily_mwh

        demand_fc_values = (df_demand["naive_24h_forecast_mw"].values / 1000) * household_scale_factor
    else:
        # Fallback if file missing
        demand_fc_values = one_day

    # Placeholder for Solar Forecast
    # Tile the solar profile for all days
    days = len(demand_fc_values) // 24
    solar_profile = np.array([0,0,0,0,0,0,0.1,0.3,0.5,0.7,0.9,1.0,1.0,0.9,0.7,0.5,0.3,0.1,0,0,0,0,0,0])
    solar_fc_values = np.tile(solar_profile * 2.0, days)

    # Prepare plans
    plans = decide_plan(demand_fc_values, solar_fc_values)

    print("Plan SOC per day (%):", [round(pl["soc"] * 100) for pl in plans[:5]], "... (first 5 days)\n")

    # Run simulation with forecast data
    runs = {
        "Baseline":                    simulate(None, demand_fc_values, solar_fc_values),
        "Plan only":                   simulate(plans, demand_fc_values, solar_fc_values),
        "Plan + grid top-up":          simulate(plans, demand_fc_values, solar_fc_values, grid_topup=True),
        "Plan + top-up + critical 1st": simulate(plans, demand_fc_values, solar_fc_values, grid_topup=True, priority=True),
    }
    print(pd.DataFrame({k: score(v) for k, v in runs.items()}).to_string())
