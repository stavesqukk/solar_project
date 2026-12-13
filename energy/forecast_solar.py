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
ROOT = Path(__file__).resolve().parents[1]
WEATHER_CSV = ROOT / "data" / "weather_hourly.csv"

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
def solar_next_day_persistence(date, pv_kw: float, cloudy: bool = False) -> pd.Series:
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


def clearsky_kw(date, pv_kw: float) -> pd.Series:
    """Output with NO clouds at all (cloudiness factor = 1). Same temperature assumption as the forecast."""
    idx = _day_index(date)
    w = load_weather()
    yday_t = w["temp_air"].reindex(idx - pd.Timedelta(days=1))
    temp = pd.Series(yday_t.to_numpy(), index=idx).fillna(w["temp_air"].mean())
    return _to_kw(clearsky_poa(idx), temp, pv_kw).rename("solar_kw_clearsky")


def persistence_kw(date, pv_kw: float) -> pd.Series:
    """Baseline: yesterday's ACTUAL output, copied hour by hour onto `date`."""
    idx = _day_index(date)
    yesterday = actual_solar_kw(pd.Timestamp(idx[0]) - pd.Timedelta(days=1), pv_kw)
    return pd.Series(yesterday.to_numpy(), index=idx, name="solar_kw_persistence")
# =============================================================================
# ML hourly-K upgrade for your B1 solar module.  NOT a standalone file.
#
# HOW TO APPLY (3 edits to your existing module):
#   1. In your existing module rename   def solar_next_day(   ->   def solar_next_day_persistence(
#      (body unchanged; it stays as the baseline and as the fallback).
#   2. Paste everything below the "=====" line BETWEEN persistence_kw() and `if __name__ == "__main__":`.
#   3. pip install scikit-learn xgboost joblib
#
# THEN, in Python (from your project root):
#   from <your_module> import train_k_models, evaluate_methods, solar_next_day, solar_noon_update
#   train_k_models()          # trains + saves models/k_models.joblib, prints K errors
#   evaluate_methods(3.0)     # old vs new in kW on the untouched test dates (use your real pv_kw)
#
# Why it fits your design: K is computed with YOUR _poa / clearsky_poa / measured_poa
# (same NASA data, same POA settings), and the final kW still goes through YOUR _to_kw,
# so SYSTEM_EFFICIENCY, TEMP_COEFF and NOCT_RISE are kept. solar_next_day(date, pv_kw)
# keeps its signature and its cloudy= test option.
# =============================================================================
import joblib
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

K_HOURS = (7, 17)          # hours that get an hourly K (inclusive)
K_MAX = 1.5
NOON_HOUR = 12
MIN_MORN_HOURS = 2         # need this many valid morning K hours for the noon update
CLIM_WIN = 15              # +- days for the seasonal ("typical") K
MIN_HIST_DAYS = 30
SPLIT = (0.6, 0.2)         # train, val fractions by date; rest = test
SEED = 42
MODEL_PATH = ROOT / "models" / "k_models.joblib"

_BASE = ["hour", "doy_s", "doy_c", "cs_y", "clim", "lag1", "lag1_prev",
         "lag1_next", "lag2", "roll7", "kday_prev"]
_NOONF = ["k_morn_mean", "k_morn_last", "m_delta", "m_ratio"]
_k_cache = None
_model_cache = None


def _hours():
    return list(range(K_HOURS[0], K_HOURS[1] + 1))


def _rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def _naive_day(date):
    d = pd.Timestamp(date)
    d = d.tz_convert(TZ).tz_localize(None) if d.tzinfo else d
    return d.normalize()


def _assumed_temp(idx) -> pd.Series:
    """Same assumption as your solar_next_day: today's temperature = yesterday's."""
    w = load_weather()
    yday_t = w["temp_air"].reindex(idx - pd.Timedelta(days=1))
    return pd.Series(yday_t.to_numpy(), index=idx).fillna(w["temp_air"].mean())


# ---------------------------------------------------------------- hourly K history
def _k_table():
    """Hourly K = measured POA / clear-sky POA (your functions), as date x hour tables."""
    global _k_cache
    if _k_cache is None:
        w = load_weather()
        idx = pd.date_range(w.index.min().normalize(),
                            w.index.max().normalize() + pd.Timedelta(hours=23), freq="h")
        clear, meas = clearsky_poa(idx), measured_poa(idx)
        hrs = idx.hour
        ok = ((clear > DAYLIGHT_MIN_WM2) & meas.notna()
              & (hrs >= K_HOURS[0]) & (hrs <= K_HOURS[1]))
        k = (meas / clear).where(ok).clip(0, K_MAX)
        dates = idx.tz_localize(None).normalize()
        t = pd.DataFrame({"date": dates, "hour": hrs, "k": k.values,
                          "cs": (clear / 1000.0).values})
        cal = pd.date_range(dates.min(), dates.max(), freq="D")

        def piv(col):
            return (t.groupby(["date", "hour"])[col].first().unstack()
                     .reindex(index=cal, columns=range(24)))

        _k_cache = (piv("k")[_hours()], piv("cs"))
    return _k_cache


def _build_rows(date, mode, csy, obs=None):
    """Features for one target day from data strictly BEFORE `date`
    (+ the same day's morning K for mode='noon'). Used for training and forecasting."""
    Kp, _ = _k_table()
    H = _hours()
    one = pd.Timedelta(days=1)
    pos = Kp.index.searchsorted(date)
    if pos < MIN_HIST_DAYS:
        return None
    past = Kp.iloc[:pos]
    dist = np.abs(past.index.dayofyear.values - date.dayofyear)
    dist = np.minimum(dist, 365 - dist)
    sel = past[dist <= CLIM_WIN]
    clim = (sel if len(sel) >= 5 else past).mean()
    nan = pd.Series(np.nan, index=H)
    row = lambda k: Kp.loc[date - k * one] if (date - k * one) in Kp.index else nan
    l1, l2 = row(1).fillna(clim), row(2).fillna(clim)
    r7 = past[past.index >= date - 7 * one].mean().fillna(clim)
    hrs = H if mode == "midnight" else [h for h in H if h >= NOON_HOUR]
    f = pd.DataFrame({"date": date, "hour": hrs})
    f["doy_s"] = np.sin(2 * np.pi * date.dayofyear / 365.25)
    f["doy_c"] = np.cos(2 * np.pi * date.dayofyear / 365.25)
    f["cs_y"] = csy.loc[hrs].values
    f["clim"] = clim[hrs].values
    f["lag1"] = l1[hrs].values
    f["lag1_prev"] = l1.shift(1).fillna(l1)[hrs].values
    f["lag1_next"] = l1.shift(-1).fillna(l1)[hrs].values
    f["lag2"] = l2[hrs].values
    f["roll7"] = r7[hrs].values
    f["kday_prev"] = l1.mean()
    if mode == "noon":
        morn = [h for h in H if h < NOON_HOUR]
        if obs is None:
            o = Kp.loc[date, morn] if date in Kp.index else pd.Series(np.nan, index=morn)
        else:
            o = obs
        o = o.reindex(morn)
        if o.notna().sum() < MIN_MORN_HOURS:
            return None
        cm, km = clim[morn][o.notna()].mean(), o.mean()
        f["k_morn_mean"], f["k_morn_last"] = km, o.dropna().iloc[-1]
        f["m_delta"] = km - cm
        f["m_ratio"] = km / cm if cm > 0.05 else 1.0
    return f


def _dataset(mode):
    Kp, CSp = _k_table()
    parts = []
    for date in Kp.index:
        r = _build_rows(date, mode, CSp.loc[date])
        if r is None:
            continue
        r["k"] = Kp.loc[date, r["hour"]].values
        parts.append(r)
    d = pd.concat(parts, ignore_index=True)
    cols = _BASE + (_NOONF if mode == "noon" else []) + ["k"]
    return d.dropna(subset=cols).reset_index(drop=True)


# ---------------------------------------------------------------- training
def train_k_models(save: bool = True):
    """Midnight = statistical blend (weight tuned on validation).
    Noon = XGBoost (small grid on validation), Linear Regression kept for comparison.
    Chronological split; test touched once at the end; final fit on train+val."""
    mid, noon = _dataset("midnight"), _dataset("noon")
    ud = sorted(mid.date.unique())
    n = len(ud)
    b1 = ud[int(n * SPLIT[0]) - 1]
    b2 = ud[int(n * (SPLIT[0] + SPLIT[1])) - 1]
    for d in (mid, noon):
        d["split"] = np.where(d.date <= b1, "train", np.where(d.date <= b2, "val", "test"))

    # midnight blend weight
    va = mid[mid.split == "val"]
    ws = np.linspace(0, 1, 21)
    errs = [_rmse(va.k, np.clip(w * va.lag1 + (1 - w) * va.clim, 0, K_MAX)) for w in ws]
    w = float(ws[int(np.argmin(errs))])

    # noon models
    cols = _BASE + _NOONF
    tr, va, te = (noon[noon.split == s] for s in ("train", "val", "test"))
    trva = noon[noon.split != "test"]
    best = None
    for depth in (3, 5):
        for trees in (200, 500):
            m = XGBRegressor(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                             max_depth=depth, n_estimators=trees,
                             random_state=SEED, n_jobs=-1)
            m.fit(tr[cols].values, tr.k.values)
            e = _rmse(va.k, np.clip(m.predict(va[cols].values), 0, K_MAX))
            if best is None or e < best[0]:
                best = (e, dict(max_depth=depth, n_estimators=trees))
    xgb = XGBRegressor(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                       random_state=SEED, n_jobs=-1, **best[1]).fit(trva[cols].values, trva.k.values)
    lr = make_pipeline(StandardScaler(), LinearRegression()).fit(trva[cols].values, trva.k.values)

    # ---- single look at the test set
    tm = mid[mid.split == "test"]
    tm_aft = tm[tm.hour >= NOON_HOUR]
    blend = lambda d: np.clip(w * d.lag1 + (1 - w) * d.clim, 0, K_MAX)
    print(f"split: train <= {b1:%Y-%m-%d} < val <= {b2:%Y-%m-%d} < test")
    print(f"midnight blend weight w (yesterday) = {w:.2f}")
    print(f"noon XGBoost params: {best[1]}")
    print("TEST RMSE of K, afternoon rows:")
    print(f"  midnight blend   {_rmse(tm_aft.k, blend(tm_aft)):.3f}")
    print(f"  midnight persist {_rmse(tm_aft.k, tm_aft.lag1):.3f}")
    print(f"  noon XGBoost     {_rmse(te.k, np.clip(xgb.predict(te[cols].values), 0, K_MAX)):.3f}")
    print(f"  noon LinearReg   {_rmse(te.k, np.clip(lr.predict(te[cols].values), 0, K_MAX)):.3f}")

    art = dict(w=w, noon_model=xgb, noon_lr=lr, features=cols,
               meta=dict(test_start=(b2 + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                         test_end=ud[-1].strftime("%Y-%m-%d"), xgb_params=best[1]))
    if save:
        MODEL_PATH.parent.mkdir(exist_ok=True)
        joblib.dump(art, MODEL_PATH)
        print(f"saved {MODEL_PATH}")
    global _model_cache
    _model_cache = art
    return art


def _models():
    global _model_cache
    if _model_cache is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError("Run train_k_models() first")
        _model_cache = joblib.load(MODEL_PATH)
    return _model_cache


# ---------------------------------------------------------------- forecasting
def _predict_k(date, mode, obs=None):
    """Hourly K forecast (Series indexed by hour) or None if not enough history."""
    day = _naive_day(date)
    idx = _day_index(date)
    csy = pd.Series(clearsky_poa(idx).to_numpy() / 1000.0, index=range(24))
    r = _build_rows(day, mode, csy, obs)
    if r is None:
        return None
    m = _models()
    if mode == "midnight":
        p = m["w"] * r["lag1"].to_numpy() + (1 - m["w"]) * r["clim"].to_numpy()
    else:
        p = m["noon_model"].predict(r[m["features"]].values)
    return pd.Series(np.clip(p, 0, K_MAX), index=r["hour"].values)


def _kw_from_k(idx, k, pv_kw) -> pd.Series:
    """Hourly K -> kW through YOUR _to_kw (efficiency + temperature derate kept)."""
    fac = pd.Series(idx.hour, index=idx).map(k).fillna(float(k.mean()))
    return _to_kw(clearsky_poa(idx) * fac, _assumed_temp(idx), pv_kw)


def solar_next_day(date, pv_kw: float, cloudy: bool = False, method: str = "ml") -> pd.Series:
    """Midnight forecast: 24 hourly kW, index Asia/Kathmandu (same contract as before).
    cloudy=True or method='persistence' -> your original yesterday-factor forecast."""
    if cloudy or method == "persistence":
        return solar_next_day_persistence(date, pv_kw, cloudy)
    k = _predict_k(date, "midnight")
    if k is None:                       # not enough history -> old method
        return solar_next_day_persistence(date, pv_kw)
    kw = _kw_from_k(_day_index(date), k, pv_kw)
    kw.name = "solar_kw"
    return kw


def solar_noon_update(date, pv_kw: float, measured_kw=None) -> pd.Series:
    """Noon update of the afternoon. measured_kw: measured panel kW for the morning hours,
    a Series indexed by integer hour (7..11). None = simulation: morning K comes from the
    historical weather data. Efficiency cancels in K = measured kW / clear-sky kW."""
    idx = _day_index(date)
    base = solar_next_day(date, pv_kw)
    obs = None
    if measured_kw is not None:
        mk = pd.Series(measured_kw)
        clear_kw = pd.Series(_to_kw(clearsky_poa(idx), _assumed_temp(idx), pv_kw).to_numpy(),
                             index=range(24))
        clear_poa = pd.Series(clearsky_poa(idx).to_numpy(), index=range(24))
        obs = (mk / clear_kw.reindex(mk.index)).replace([np.inf, -np.inf], np.nan).clip(0, K_MAX)
        obs = obs.where(clear_poa.reindex(mk.index) > DAYLIGHT_MIN_WM2)
    k = _predict_k(date, "noon", obs)
    if k is None:
        return base
    upd = _kw_from_k(idx, k, pv_kw)
    out = base.copy()
    aft = idx.hour >= NOON_HOUR
    out[aft] = upd[aft]
    if measured_kw is not None:
        for h, v in pd.Series(measured_kw).items():
            out.iloc[int(h)] = float(v)
    out.name = "solar_kw_noon_update"
    return out


# ---------------------------------------------------------------- evaluation in kW
def evaluate_methods(pv_kw: float, start=None, end=None):
    """Old yesterday-factor vs ML midnight vs ML noon, in kW, on the TEST dates by default.
    Afternoon = 12:00-18:00. For the noon method, the morning is fed in as 'measured'
    (simulation stand-in for the real panel)."""
    if start is None:
        meta = _models()["meta"]
        start, end = meta["test_start"], meta["test_end"]
    frames = []
    for d in pd.date_range(start, end, freq="D"):
        act = actual_solar_kw(d, pv_kw)
        if act.isna().any():
            continue
        morning = pd.Series(act.to_numpy()[:NOON_HOUR], index=range(NOON_HOUR))
        fcs = {"old_persistence": solar_next_day_persistence(d, pv_kw),
               "ml_midnight": solar_next_day(d, pv_kw),
               "ml_noon": solar_noon_update(d, pv_kw, measured_kw=morning)}
        for name, s in fcs.items():
            frames.append(pd.DataFrame({"date": d, "hour": np.arange(24), "method": name,
                                        "err": s.to_numpy() - act.to_numpy()}))
    e = pd.concat(frames, ignore_index=True)
    rows = []
    for name, g in e.groupby("method"):
        subsets = {"afternoon": g[(g.hour >= 12) & (g.hour < 18)]}
        if name != "ml_noon":              # noon method only changes the afternoon
            subsets["day"] = g
        for sname, s in subsets.items():
            daily = s.groupby("date").err.sum()   # hourly kW summed = kWh per day
            rows.append(dict(method=name, subset=sname, days=s.date.nunique(),
                             MAE_kW=s.err.abs().mean(), RMSE_kW=float(np.sqrt((s.err ** 2).mean())),
                             bias_kW=s.err.mean(), MAE_kWh_per_day=daily.abs().mean(),
                             bias_kWh_per_day=daily.mean()))
    res = pd.DataFrame(rows).sort_values(["subset", "RMSE_kW"])
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return res


# ---------------------------------------------------------------- baisakh 2073 table
if __name__ == "__main__":
    PV_KW = 3.0
    START, END = "2016-04-13", "2016-05-13"      # Baisakh 2073 BS (31 days)

    parts = []
    for d in pd.date_range(START, END, freq="D", tz=TZ):
        actual = actual_solar_kw(d, PV_KW)
        if actual.isna().any():
            continue
        parts.append(pd.DataFrame({
            "p_forecast_kw": solar_next_day(d, PV_KW),
            "p_actual_kw": actual,
            "p_persistence_kw": persistence_kw(d, PV_KW),
            "p_clearsky_kw": clearsky_kw(d, PV_KW),
            "p_forecast_old_kw": solar_next_day_persistence(d, PV_KW),
        }))
    table = pd.concat(parts)

    out = ROOT / "results" / "forecast_solar_baisakh_2016.csv"
    out.parent.mkdir(exist_ok=True)
    table.round(4).to_csv(out, index_label="time")
    print(f"Saved {len(table)} hourly rows ({len(parts)} days, {PV_KW:g} kW array) to {out}")