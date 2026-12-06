"""B1: next-day solar forecast for a fixed PV array at Lalitpur.

Method (persistence of cloudiness):
    1. Compute CLEAR-SKY plane-of-array irradiance for the target day (pure geometry).
    2. Measure yesterday's cloudiness factor = measured / clear-sky, over daylight hours only.
    3. Forecast = clear-sky output of the target day x yesterday's factor.

Contract with the rest of the project (agreed signature):
    solar_next_day(date, pv_kw) -> pd.Series of 24 hourly kW, index Asia/Kathmandu.

All assumptions are in the SETTINGS block below so they can move to config later.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pvlib

# ---------------------------------------------------------------- settings
LAT, LON, ALTITUDE_M, TZ = 27.67, 85.32, 1300, "Asia/Kathmandu"
WEATHER_CSV = Path(__file__).resolve().parents[1] / "data" / "weather_hourly.csv"

TILT_DEG = 27.67          # fixed panel, tilted about equal to latitude
AZIMUTH_DEG = 180         # facing south
SYSTEM_EFFICIENCY = 0.86  # inverter, wiring, soiling, mismatch (assumption)
TEMP_COEFF = -0.004       # power change per degC above 25 degC (silicon, ~-0.4 %/degC)
NOCT_RISE = 25.0 / 800.0  # cell temp rise above air temp per W/m2 (simple model)
DAYLIGHT_MIN_WM2 = 50.0   # hours with clear-sky POA below this are ignored for the factor
CLOUDY_TEST_FACTOR = 0.30 # used when cloudy=True (for testing the controller)
FALLBACK_FACTOR = 0.80    # used only if no past weather exists at all

_LOCATION = pvlib.location.Location(LAT, LON, tz=TZ, altitude=ALTITUDE_M)
_weather_cache = None


# ---------------------------------------------------------------- data
def load_weather() -> pd.DataFrame:
    """Hourly NASA weather (ghi, dni, dhi, temp_air, wind_speed), index in Asia/Kathmandu.

    Swap-ready: replace this one function when new data arrives.
    """
    global _weather_cache
    if _weather_cache is None:
        df = pd.read_csv(WEATHER_CSV, parse_dates=["time"]).set_index("time")
        df.index = df.index.tz_convert(TZ)
        _weather_cache = df.sort_index()
    return _weather_cache


def _day_index(date) -> pd.DatetimeIndex:
    """24 hourly timestamps, 00:00..23:00 local time, for one calendar date."""
    start = pd.Timestamp(date).normalize()
    start = start.tz_localize(TZ) if start.tzinfo is None else start.tz_convert(TZ)
    return pd.date_range(start, periods=24, freq="h")


# ---------------------------------------------------------------- physics
def _poa(index, ghi, dni, dhi) -> pd.Series:
    """Plane-of-array irradiance (W/m2) on the fixed tilted panel.

    NASA hourly values are averages over [t, t+1h], so the sun position is
    evaluated at the middle of the hour (t + 30 min).
    """
    mid = index + pd.Timedelta(minutes=30)
    sp = _LOCATION.get_solarposition(mid)
    sp.index = index
    out = pvlib.irradiance.get_total_irradiance(
        TILT_DEG, AZIMUTH_DEG, sp["apparent_zenith"], sp["azimuth"],
        dni=dni, ghi=ghi, dhi=dhi,
    )
    return out["poa_global"].fillna(0.0).clip(lower=0.0)


def clearsky_poa(index) -> pd.Series:
    """Clear-sky plane-of-array irradiance (W/m2), hour-averaged like NASA data."""
    mid = index + pd.Timedelta(minutes=30)
    cs = _LOCATION.get_clearsky(mid)
    cs.index = index
    return _poa(index, cs["ghi"], cs["dni"], cs["dhi"])


def measured_poa(index) -> pd.Series:
    """POA irradiance computed from NASA measurements. NaN where data is missing."""
    w = load_weather().reindex(index)
    poa = _poa(index, w["ghi"], w["dni"], w["dhi"])
    return poa.where(w["ghi"].notna())


def _to_kw(poa_wm2, temp_air_c, pv_kw) -> pd.Series:
    """Irradiance + air temperature -> AC kW for a pv_kw array."""
    cell_t = temp_air_c + NOCT_RISE * poa_wm2
    temp_factor = 1.0 + TEMP_COEFF * (cell_t - 25.0)
    return (pv_kw * poa_wm2 / 1000.0 * temp_factor * SYSTEM_EFFICIENCY).clip(lower=0.0)


# ---------------------------------------------------------------- cloudiness
def cloudiness_factor(date) -> float:
    """Cloudiness factor of the calendar day `date` (1.0 = clear, ~0 = very overcast).

    = sum(measured POA) / sum(clear-sky POA) over DAYLIGHT hours only.
    A ratio of sums (not a mean of hourly ratios) avoids dividing by tiny
    numbers near sunrise and sunset.
    """
    idx = _day_index(date)
    clear = clearsky_poa(idx)
    meas = measured_poa(idx)
    ok = (clear > DAYLIGHT_MIN_WM2) & meas.notna()
    if ok.sum() < 4:
        return np.nan
    return float(np.clip(meas[ok].sum() / clear[ok].sum(), 0.05, 1.0))


def _recent_factor(date) -> float:
    """Yesterday's factor; if yesterday is missing, median of the last 7 days."""
    day = pd.Timestamp(date).normalize()
    f = cloudiness_factor(day - pd.Timedelta(days=1))
    if not np.isnan(f):
        return f
    past = [cloudiness_factor(day - pd.Timedelta(days=k)) for k in range(2, 9)]
    past = [p for p in past if not np.isnan(p)]
    return float(np.median(past)) if past else FALLBACK_FACTOR


# ---------------------------------------------------------------- public API
def solar_next_day(date, pv_kw: float, cloudy: bool = False) -> pd.Series:
    """Forecast 24 hourly solar kW for `date`, using only information from before it.

    Parameters
    ----------
    date   : the day to forecast (str, date or Timestamp).
    pv_kw  : panel size in kW (1 kW panel gives ~1 kW at 1000 W/m2).
    cloudy : if True, ignore yesterday and apply a fixed low factor (testing).
    """
    idx = _day_index(date)
    factor = CLOUDY_TEST_FACTOR if cloudy else _recent_factor(date)

    # Temperature: no forecast available, so assume today looks like yesterday.
    w = load_weather()
    yday_t = w["temp_air"].reindex(idx - pd.Timedelta(days=1))
    temp = pd.Series(yday_t.to_numpy(), index=idx).fillna(w["temp_air"].mean())

    kw = _to_kw(clearsky_poa(idx) * factor, temp, pv_kw)
    kw.name = "solar_kw"
    return kw


def actual_solar_kw(date, pv_kw: float) -> pd.Series:
    """What the panel really made on `date`, from NASA data (for evaluation)."""
    idx = _day_index(date)
    temp = load_weather()["temp_air"].reindex(idx)
    kw = _to_kw(measured_poa(idx), temp, pv_kw)
    kw.name = "solar_kw_actual"
    return kw


# ---------------------------------------------------------------- self-test
if __name__ == "__main__":
    PV_KW = 3.0
    days = pd.date_range("2025-12-01", "2026-03-30", freq="D", tz=TZ)
    rows = []
    for d in days:
        actual = actual_solar_kw(d, PV_KW)
        if actual.isna().any():
            continue
        fc = solar_next_day(d, PV_KW)
        persist = actual_solar_kw(d - pd.Timedelta(days=1), PV_KW)
        persist.index = actual.index
        rows.append({
            "date": d.date(),
            "mae_forecast": (fc - actual).abs().mean(),
            "mae_persistence": (persist - actual).abs().mean(),
            "mae_clearsky": (clearsky_poa(actual.index) / 1000 * PV_KW * SYSTEM_EFFICIENCY - actual).abs().mean(),
        })
    r = pd.DataFrame(rows)
    print(f"Backtest, {len(r)} dry-season days, {PV_KW:g} kW array (MAE in kW, all 24 h):")
    print(r[["mae_forecast", "mae_persistence", "mae_clearsky"]].mean().round(3).to_string())
    print("\nSunny vs cloudy test (daily kWh):")
    print("  forecast, normal :", round(solar_next_day("2026-02-10", PV_KW).sum(), 2))
    print("  forecast, cloudy :", round(solar_next_day("2026-02-10", PV_KW, cloudy=True).sum(), 2))