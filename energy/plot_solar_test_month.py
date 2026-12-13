"""Fair-test graph: old daily-factor forecast vs ML midnight vs ML noon update, on a month
from the TEST period (the ML models never saw these days).

Run from the repo root:   python energy/plot_solar_test_month.py
Needs models/k_models.joblib  (made by train_k_models()); it does NOT retrain anything.
Writes results/forecast_solar_test_month_2025.csv and results/forecast_solar_test_month_2025.png

Array size: PV_KW below is a PLACEHOLDER. Set it to your real array size.
Noon update: the morning (before 12:00) is fed in from NASA data as a stand-in for a real
panel reading, so the noon line is an upper bound on what real hardware would give.
"""
import warnings
warnings.filterwarnings("ignore", message=".*dayofyear.*")   # harmless pandas rename warning

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import forecast_solar as fs

PV_KW = 3.0                                  # PLACEHOLDER: replace with your real array size
START, END = "2025-04-14", "2025-05-14"      # a Baisakh-like month inside the test period
ZOOM_START, ZOOM_DAYS = "2025-04-27", 3      # days shown hour by hour
AFT = (12, 18)                               # afternoon window, hours 12..17

test_start = fs._models()["meta"]["test_start"]
if pd.Timestamp(START) < pd.Timestamp(test_start):
    print(f"WARNING: {START} is before the test period starts ({test_start}); the ML models saw it.")

parts = []
for d in pd.date_range(START, END, freq="D", tz=fs.TZ):
    actual = fs.actual_solar_kw(d, PV_KW)
    if actual.isna().any():
        continue
    morning = pd.Series(actual.to_numpy()[:fs.NOON_HOUR], index=range(fs.NOON_HOUR))
    parts.append(pd.DataFrame({
        "p_actual_kw": actual,
        "p_forecast_old_kw": fs.solar_next_day_persistence(d, PV_KW),
        "p_forecast_ml_midnight_kw": fs.solar_next_day(d, PV_KW),
        "p_forecast_ml_noon_kw": fs.solar_noon_update(d, PV_KW, measured_kw=morning),
        "p_clearsky_kw": fs.clearsky_kw(d, PV_KW),
    }))
t = pd.concat(parts)
csv = fs.ROOT / "results" / "forecast_solar_test_month_2025.csv"
csv.parent.mkdir(exist_ok=True)
t.round(4).to_csv(csv, index_label="time")

STYLE = {
    "p_actual_kw":               ("Actual (NASA)",            "black",   2.2, "-"),
    "p_forecast_old_kw":         ("Old: daily factor",        "#1b9e77", 1.5, "--"),
    "p_forecast_ml_midnight_kw": ("ML midnight (hourly K)",   "#d95f02", 1.8, "-"),
    "p_forecast_ml_noon_kw":     ("ML noon update",           "#1f78b4", 1.8, "-"),
    "p_clearsky_kw":             ("Clear-sky (no clouds)",    "#7570b3", 1.2, ":"),
}

# afternoon scores
aft = t[(t.index.hour >= AFT[0]) & (t.index.hour < AFT[1])]
day = aft.index.tz_localize(None).normalize()
scores = {}
for col in ("p_forecast_old_kw", "p_forecast_ml_midnight_kw", "p_forecast_ml_noon_kw"):
    err = aft[col] - aft["p_actual_kw"]
    scores[col] = dict(MAE=err.abs().mean(), bias_kWh_day=err.groupby(day).sum().mean())
print(f"{len(t)} hourly rows ({len(parts)} days, {PV_KW:g} kW array). Afternoon {AFT[0]}:00-{AFT[1]}:00:")
for col, s in scores.items():
    print(f"  {STYLE[col][0]:26s} MAE {s['MAE']:.3f} kW | bias {s['bias_kWh_day']:+.2f} kWh/day")

fig = plt.figure(figsize=(13, 9))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], width_ratios=[1.6, 1])
ax1 = fig.add_subplot(gs[0, :]); ax2 = fig.add_subplot(gs[1, 0]); ax3 = fig.add_subplot(gs[1, 1])

daily = t.groupby(t.index.tz_localize(None).normalize()).sum()      # kW x 1 h = kWh per local day
for col, (label, color, lw, ls) in STYLE.items():
    ax1.plot(daily.index, daily[col], label=label, color=color, lw=lw, ls=ls)
ax1.set_title(f"Solar energy per day, {START} to {END} (test period), {PV_KW:g} kW array")
ax1.set_ylabel("Energy per day (kWh)")
ax1.xaxis.set_major_locator(mdates.DayLocator(interval=4))
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax1.grid(alpha=0.3)
ax1.legend(loc="lower right", ncol=3, fontsize=8)

zs = pd.Timestamp(ZOOM_START, tz=t.index.tz)
z = t.loc[zs : zs + pd.Timedelta(days=ZOOM_DAYS) - pd.Timedelta(hours=1)]
for col, (label, color, lw, ls) in STYLE.items():
    ax2.plot(z.index, z[col], label=label, color=color, lw=lw, ls=ls)
ax2.set_title(f"Hourly power, {ZOOM_DAYS} days from {ZOOM_START}")
ax2.set_ylabel("Power (kW)")
ax2.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12], tz=t.index.tz))
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M", tz=t.index.tz))
ax2.tick_params(axis="x", labelsize=8)
ax2.grid(alpha=0.3)

names = [STYLE[c][0] for c in scores]
bars = ax3.bar(range(3), [s["MAE"] for s in scores.values()],
               color=[STYLE[c][1] for c in scores])
ax3.bar_label(bars, fmt="%.3f", fontsize=9)
ax3.set_xticks(range(3)); ax3.set_xticklabels(["Old", "ML\nmidnight", "ML\nnoon"])
ax3.set_ylabel("Mean error (kW, lower is better)")
ax3.set_title(f"Afternoon {AFT[0]}:00-{AFT[1]}:00 error")
ax3.set_ylim(0, max(s["MAE"] for s in scores.values()) * 1.25)

fig.tight_layout()
png = fs.ROOT / "results" / "forecast_solar_test_month_2025.png"
fig.savefig(png, dpi=150)
print(f"Saved {csv.name} and {png.name} in {csv.parent}")