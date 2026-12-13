"""Plot the Baisakh 2073 (13 Apr - 13 May 2016) solar forecast table.

Reads  results/forecast_solar_baisakh_2016.csv   (made by energy/forecast_solar.py)
Writes results/forecast_solar_baisakh_2016.png

NOTE: this month is inside the ML training period, so the ML line looks better than it
would on new days. Treat this graph as a demo, not a fair test.
"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "results" / "forecast_solar_baisakh_2016.csv"
PNG = ROOT / "results" / "forecast_solar_baisakh_2016.png"
ZOOM_START, ZOOM_DAYS = "2016-05-11", 3          # days shown hour by hour in the lower panel

STYLE = {                                          # column -> (label, color, linewidth, linestyle)
    "p_actual_kw":       ("Actual (NASA)",              "black",   2.2, "-"),
    "p_forecast_kw":     ("Forecast, ML hourly K",      "#d95f02", 1.8, "-"),
    "p_forecast_old_kw": ("Forecast, old daily factor", "#1b9e77", 1.5, "--"),
    "p_persistence_kw":  ("Persistence (yesterday's output)", "#999999", 1.2, "-."),
    "p_clearsky_kw":     ("Clear-sky (no clouds)",      "#7570b3", 1.5, ":"),
}

t = pd.read_csv(CSV, index_col="time", parse_dates=True)
t.index = t.index.tz_convert("Asia/Kathmandu")
STYLE = {c: s for c, s in STYLE.items() if c in t.columns}   # skip a column if the CSV lacks it

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8))

# Top: energy per day over the whole month
daily = t.groupby(t.index.date).sum()              # kW x 1 h = kWh
for col, (label, color, lw, ls) in STYLE.items():
    ax1.plot(pd.to_datetime(daily.index), daily[col], label=label, color=color, lw=lw, ls=ls)
ax1.set_title("Solar energy per day, Baisakh 2073 (13 Apr - 13 May 2016), 3 kW array")
ax1.set_ylabel("Energy per day (kWh)")
ax1.grid(alpha=0.3)
ax1.xaxis.set_major_locator(mdates.DayLocator(interval=4))
ax1.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
ax1.legend(loc="lower left", ncol=3, fontsize=8)

# Bottom: hour-by-hour curves for a few days
start = pd.Timestamp(ZOOM_START, tz="Asia/Kathmandu")
z = t.loc[start : start + pd.Timedelta(days=ZOOM_DAYS) - pd.Timedelta(hours=1)]
for col, (label, color, lw, ls) in STYLE.items():
    ax2.plot(z.index, z[col], label=label, color=color, lw=lw, ls=ls)
ax2.set_title(f"Hourly power, {ZOOM_DAYS} days from {ZOOM_START}")
ax2.set_ylabel("Power (kW)")
ax2.set_xlabel("Time (Asia/Kathmandu)")
ax2.grid(alpha=0.3)
ax2.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12], tz=z.index.tz))
ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M", tz=z.index.tz))

fig.tight_layout()
fig.savefig(PNG, dpi=150)
print(f"Saved {PNG}")