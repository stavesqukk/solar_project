"""
Hourly-K solar forecasting: statistical vs ML, midnight vs noon.  (Lalitpur PV, Asia/Kathmandu)

INSTALL:   pip install pandas numpy scikit-learn xgboost pvlib h5py matplotlib joblib
RUN:       fill in CFG below, then   python solar_k_forecast.py
OUTPUT:    ./k_forecast_out/  results_test.csv, results_val.csv, plots_*.png, artifacts.joblib
API:       from solar_k_forecast import solar_next_day, solar_noon_update   (after a run)

Definitions (verify against your existing code!):
  POA_actual = POA from observed GHI/DHI/DNI;  POA_clear = POA from a pvlib Ineichen clear-sky
  K = POA_actual / POA_clear  (only where POA_clear >= CS_MIN and hour in K_HOURS)
  generation (kW) = K * POA_clear/1000 * pv_kw     (pv_kw only scales; K itself is per-kWp)
NOTE: "actual generation" here is a POA-based proxy, not measured inverter output.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pvlib
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

TZ = "Asia/Kathmandu"

# ----------------------------------------------------------------------------- CONFIG
ROOT = Path(__file__).resolve().parent.parent      # repo root (script is in energy/)

CFG = dict(
    # ---- data ----
    CSV_PATH=ROOT / "data" / "weather_hourly.csv",
    TIME_COL="time",
    GHI_COL="ghi", DHI_COL="dhi", DNI_COL="dni", TEMP_COL="temp_air",
    DATA_TZ="Asia/Kathmandu",   # not used: the timestamps already carry +05:45
    HOUR_LABEL="start",         # each value is the average over the hour starting at its label
    # ---- panel: fill in YOUR values ----
    TILT=27.67, AZIMUTH=180,    # degrees; pvlib: azimuth 180 = south
    # ---- optional ----
    PV_KW=None,
    OUT_DIR=ROOT / "results" / "k_forecast_out",
    # ---- site / model settings (the original defaults) ----
    LAT=27.67, LON=85.32, ALT_M=1300,
    ALBEDO=0.2, POA_MODEL="haydavies", LINKE=None,
    IRR_MAX=1500,
    K_HOURS=(7, 17), CS_MIN=50.0, K_MAX=1.5,
    NOON_HOUR=12, MIN_MORN_HOURS=2,
    CLIM_WIN=15, MIN_HIST_DAYS=30,
    SPLIT=(0.6, 0.2),
    SEED=42,
)
BASE = ["hour", "doy_s", "doy_c", "cs_y", "clim", "lag1", "lag1_prev", "lag1_next",
        "lag2", "roll7", "kday_prev"]
WX = ["temp_prev", "dfrac_prev"]            # PREVIOUS-day temperature / diffuse fraction only
NOONF = ["k_morn_mean", "k_morn_last", "m_delta", "m_ratio"]
FEATS = {"midnight": {"K": BASE, "K+wxlag": BASE + WX},
         "noon": {"K": BASE + NOONF, "K+wxlag": BASE + WX + NOONF}}
GRIDS = {
    "LinearRegression": [{}],
    "RandomForest": [dict(max_depth=d, min_samples_leaf=l) for d in (6, 12, None) for l in (3, 10)],
    "XGBoost": [dict(max_depth=d, n_estimators=n) for d in (3, 5) for n in (200, 500)],
}


def validate(c):
    req = ["CSV_PATH", "TIME_COL", "GHI_COL", "DHI_COL", "DNI_COL", "TEMP_COL",
           "DATA_TZ", "HOUR_LABEL", "TILT", "AZIMUTH"]
    miss = [k for k in req if c[k] is None]
    if miss:
        sys.exit(f"Fill in these CFG values first: {miss}")


# ----------------------------------------------------------------------------- DATA
def load_hourly(c):
    raw = pd.read_csv(c["CSV_PATH"])
    t = pd.to_datetime(raw[c["TIME_COL"]], errors="coerce")
    if t.dt.tz is None:
        t = t.dt.tz_localize(c["DATA_TZ"], ambiguous="NaT", nonexistent="NaT")
    t = t.dt.tz_convert(TZ)
    cols = {"ghi": c["GHI_COL"], "dhi": c["DHI_COL"], "dni": c["DNI_COL"], "temp": c["TEMP_COL"]}
    df = pd.DataFrame({k: pd.to_numeric(raw[v], errors="coerce").values for k, v in cols.items()},
                      index=pd.DatetimeIndex(t))
    df = df[df.index.notna()]
    df = df[~df.index.duplicated(keep="first")].sort_index()
    for k in ("ghi", "dhi", "dni"):   # small negatives (night noise) -> 0; absurd values -> missing
        df[k] = df[k].clip(lower=0).where(df[k] < c["IRR_MAX"])
    return df.resample("1h").mean()   # continuous hourly grid, gaps become NaN


def make_loc(c):
    return pvlib.location.Location(c["LAT"], c["LON"], tz=TZ, altitude=c["ALT_M"])


def geometry(idx, c, loc):
    off = {"start": 30, "end": -30, "instant": 0}[c["HOUR_LABEL"]]
    t = idx + pd.Timedelta(minutes=off)
    sp = loc.get_solarposition(t); sp.index = idx
    kw = {} if c["LINKE"] is None else {"linke_turbidity": c["LINKE"]}
    cs = loc.get_clearsky(t, model="ineichen", **kw); cs.index = idx
    ex = pd.Series(np.asarray(pvlib.irradiance.get_extra_radiation(t)), index=idx)
    return sp, cs, ex


def poa(sp, ex, ghi, dhi, dni, c):
    return pvlib.irradiance.get_total_irradiance(
        c["TILT"], c["AZIMUTH"], sp["apparent_zenith"], sp["azimuth"], dni, ghi, dhi,
        dni_extra=ex, albedo=c["ALBEDO"], model=c["POA_MODEL"])["poa_global"]


def prepare(df, c):
    loc = make_loc(c)
    sp, cs, ex = geometry(df.index, c, loc)
    poa_act = poa(sp, ex, df.ghi, df.dhi, df.dni, c)
    poa_cs = poa(sp, ex, cs.ghi, cs.dhi, cs.dni, c)
    act_y, cs_y = poa_act / 1000.0, poa_cs.fillna(0) / 1000.0     # kW per kWp
    H = list(range(c["K_HOURS"][0], c["K_HOURS"][1] + 1))
    hr = df.index.hour
    ok = (poa_cs >= c["CS_MIN"]) & np.isin(hr, H)
    K = (poa_act / poa_cs).where(ok).clip(0, c["K_MAX"])   # NaN if any input missing
    dates = df.index.tz_localize(None).normalize()
    t = pd.DataFrame({"date": dates, "hour": hr, "k": K.values, "cs": cs_y.values, "act": act_y.values})
    cal = pd.date_range(dates.min(), dates.max(), freq="D")

    def piv(col):
        return t.groupby(["date", "hour"])[col].first().unstack().reindex(index=cal, columns=range(24))

    g = pd.DataFrame({"temp": df.temp.values, "ghi": df.ghi.values, "dhi": df.dhi.values},
                     index=dates).groupby(level=0)
    D = pd.DataFrame({"temp": g.temp.mean(),
                      "dfrac": g.dhi.sum() / g.ghi.sum().replace(0, np.nan)}).reindex(cal)
    return dict(cfg=c, loc=loc, hours=H, Kp=piv("k")[H], CSp=piv("cs"), ACTp=piv("act"), D=D)


# ----------------------------------------------------------------------------- FEATURES
def build_rows(ctx, date, mode, csy, obs=None):
    """Features for one target day using ONLY data strictly before `date`
    (plus, for mode='noon', the morning K of `date` itself). Used for training AND inference."""
    c, Kp, D, H = ctx["cfg"], ctx["Kp"], ctx["D"], ctx["hours"]
    one = pd.Timedelta(days=1)
    pos = Kp.index.searchsorted(date)                 # rows strictly before date
    if pos < c["MIN_HIST_DAYS"]:
        return None
    past = Kp.iloc[:pos]
    dist = np.abs(past.index.dayofyear.values - date.dayofyear)
    dist = np.minimum(dist, 365 - dist)
    sel = past[dist <= c["CLIM_WIN"]]
    clim = (sel if len(sel) >= 5 else past).mean()    # seasonal K for each hour, past only
    nan = pd.Series(np.nan, index=H)
    row = lambda k: Kp.loc[date - k * one] if (date - k * one) in Kp.index else nan
    l1, l2 = row(1).fillna(clim), row(2).fillna(clim)
    r7 = past[past.index >= date - 7 * one].mean().fillna(clim)
    dp = D.loc[:date - one]
    prev = D.loc[date - one] if (date - one) in D.index else None

    def dget(col):
        v = prev[col] if prev is not None else np.nan
        return v if pd.notna(v) else dp[col].mean()

    nh = c["NOON_HOUR"]
    hrs = H if mode == "midnight" else [h for h in H if h >= nh]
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
    f["temp_prev"], f["dfrac_prev"] = dget("temp"), dget("dfrac")
    if mode == "noon":
        morn = [h for h in H if h < nh]
        if obs is None:
            o = Kp.loc[date, morn] if date in Kp.index else pd.Series(np.nan, index=morn)
        else:
            o = obs
        o = o.reindex(morn)
        if o.notna().sum() < c["MIN_MORN_HOURS"]:
            return None
        cm, km = clim[morn][o.notna()].mean(), o.mean()
        f["k_morn_mean"], f["k_morn_last"] = km, o.dropna().iloc[-1]
        f["m_delta"] = km - cm
        f["m_ratio"] = km / cm if cm > 0.05 else 1.0
    return f


def build_dataset(ctx, mode):
    parts = []
    for date in ctx["Kp"].index:
        r = build_rows(ctx, date, mode, ctx["CSp"].loc[date])
        if r is None:
            continue
        r["k"] = ctx["Kp"].loc[date, r["hour"]].values
        r["act_y"] = ctx["ACTp"].loc[date, r["hour"]].values
        parts.append(r)
    d = pd.concat(parts, ignore_index=True)
    need = FEATS[mode]["K+wxlag"] + ["k", "act_y"]
    d = d.dropna(subset=need).reset_index(drop=True)
    d["key"] = d.date.astype(str) + "_" + d.hour.astype(str)
    return d


# ----------------------------------------------------------------------------- MODELS
def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def build_model(name, p, seed):
    if name == "LinearRegression":
        return make_pipeline(StandardScaler(), LinearRegression())
    if name == "RandomForest":
        return RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1, **p)
    return XGBRegressor(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                        random_state=seed, n_jobs=-1, **p)


def apply_pred(spec, d):
    if spec["kind"] == "const":
        p = np.full(len(d), spec["v"])
    elif spec["kind"] == "stat":          # blend of yesterday's K and seasonal K (+ morning correction)
        p = spec["w"] * d["lag1"].values + (1 - spec["w"]) * d["clim"].values
        if spec.get("a"):
            p = p + spec["a"] * d["m_delta"].values
    else:
        p = spec["model"].predict(d[spec["features"]].values)
    return np.clip(p, 0, CFG["K_MAX"])


def tune_stat(va, noon):
    best = None
    for w in np.linspace(0, 1, 21):
        for a in (np.linspace(0, 1.5, 16) if noon else [0.0]):
            s = dict(kind="stat", w=float(w), a=float(a))
            e = rmse(va.k.values, apply_pred(s, va))
            if best is None or e < best[0]:
                best = (e, s)
    return best[1]


def score(sub, p, scale):
    ty, py = sub.act_y.values * scale, p * sub.cs_y.values * scale
    return dict(n=len(sub), MAE_K=mean_absolute_error(sub.k, p), RMSE_K=rmse(sub.k, p),
                R2_K=r2_score(sub.k, p), MAE_kW=mean_absolute_error(ty, py),
                RMSE_kW=rmse(ty, py), R2_kW=r2_score(ty, py))


def run_scenario(tag, d, avg_tr, avg_trva, c):
    noon = tag == "noon"
    tr, va, te = (d[d.split == s] for s in ("train", "val", "test"))
    trva = d[d.split != "test"]
    stat = tune_stat(va, noon)
    stat_final = {"orig_avgK": dict(kind="const", v=avg_trva),
                  "persist": dict(kind="stat", w=1.0, a=0.0),
                  "clim": dict(kind="stat", w=0.0, a=0.0),
                  "stat_blend": stat}
    stat_val = dict(stat_final); stat_val["orig_avgK"] = dict(kind="const", v=avg_tr)
    vals = {k: rmse(va.k.values, apply_pred(s, va)) for k, s in stat_val.items()}
    final, info = dict(stat_final), {"stat_blend": stat}
    for mname, grid in GRIDS.items():
        for fs, cols in FEATS[tag].items():
            best = None
            for p in grid:
                m = build_model(mname, p, c["SEED"]).fit(tr[cols].values, tr.k.values)
                e = rmse(va.k.values, np.clip(m.predict(va[cols].values), 0, c["K_MAX"]))
                if best is None or e < best[0]:
                    best = (e, p)
            key = f"{mname}[{fs}]"
            vals[key], info[key] = best[0], best[1]
            m2 = build_model(mname, best[1], c["SEED"]).fit(trva[cols].values, trva.k.values)
            final[key] = dict(kind="ml", model=m2, features=cols)
    best_key = min(vals, key=vals.get)       # chosen on VALIDATION only
    preds = {k: apply_pred(s, te) for k, s in final.items()}   # test touched only here
    return dict(te=te, preds=preds, vals=vals, info=info, final=final, best=best_key)


def table_rows(tag, te, preds, scale, common=None):
    nh = CFG["NOON_HOUR"]
    subs = {"afternoon": (te.hour >= nh).values}
    if tag == "midnight":
        subs["day"] = np.ones(len(te), bool)
        if common is not None:
            subs["afternoon_noonset"] = ((te.hour >= nh) & te.key.isin(common)).values
    rows = []
    for sname, mask in subs.items():
        sub = te[mask]
        if len(sub) == 0:
            continue
        for m, p in preds.items():
            rows.append(dict(scenario=tag, subset=sname, model=m, **score(sub, p[mask], scale)))
    return rows


def make_plots(tag, te, preds, best, table, scale, out):
    nh = CFG["NOON_HOUR"]
    p = te.copy()
    p["actual"] = p.act_y * scale
    p["pred"] = preds[best] * p.cs_y * scale
    p["err"] = p.pred - p.actual
    fig, ax = plt.subplots(2, 2, figsize=(15, 10))
    a = p[p.hour >= nh]
    ax[0, 0].scatter(a.actual, a.pred, s=6, alpha=.4)
    lim = [0, max(a.actual.max(), a.pred.max())]
    ax[0, 0].plot(lim, lim, "k--")
    ax[0, 0].set(title=f"{tag}: {best} - afternoon actual vs predicted", xlabel="actual kW", ylabel="predicted kW")
    for i, dt in enumerate(sorted(p.date.unique())[:10]):
        g = p[p.date == dt]
        x = g.date + pd.to_timedelta(g.hour, "h")
        ax[0, 1].plot(x, g.actual, "k.-", label="actual" if i == 0 else None)
        ax[0, 1].plot(x, g.pred, "r.-", label="predicted" if i == 0 else None)
    ax[0, 1].set(title="first 10 test days (kW)"); ax[0, 1].legend()
    ax[0, 1].tick_params(axis="x", rotation=30)
    hrs = sorted(p.hour.unique())
    ax[1, 0].boxplot([p[p.hour == h].err.values for h in hrs])
    ax[1, 0].set_xticklabels(hrs)
    ax[1, 0].axhline(0, color="k", lw=.8)
    ax[1, 0].set(title="prediction error by hour (pred - actual, kW)", xlabel="hour")
    tb = table[(table.scenario == tag) & (table.subset == "afternoon")].sort_values("RMSE_kW")
    ax[1, 1].barh(tb.model, tb.RMSE_kW)
    ax[1, 1].invert_yaxis()
    ax[1, 1].set(title="test RMSE (kW), afternoon")
    plt.tight_layout()
    fig.savefig(Path(out) / f"plots_{tag}.png", dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------- MAIN
def main():
    c = CFG
    validate(c)
    np.random.seed(c["SEED"])
    out = Path(c["OUT_DIR"]); out.mkdir(parents=True, exist_ok=True)
    scale = c["PV_KW"] if c["PV_KW"] else 1.0
    df = load_hourly(c)
    ctx = prepare(df, c)
    mid, noon = build_dataset(ctx, "midnight"), build_dataset(ctx, "noon")
    ud = sorted(mid.date.unique())
    n = len(ud)
    b1 = ud[int(n * c["SPLIT"][0]) - 1]
    b2 = ud[int(n * (c["SPLIT"][0] + c["SPLIT"][1])) - 1]
    for d in (mid, noon):
        d["split"] = np.where(d.date <= b1, "train", np.where(d.date <= b2, "val", "test"))
    print(f"data {df.index.min():%Y-%m-%d} -> {df.index.max():%Y-%m-%d} | midnight rows {len(mid)}, noon rows {len(noon)}")
    print(f"train <= {b1:%Y-%m-%d} < val <= {b2:%Y-%m-%d} < test | K mean {mid.k.mean():.3f}, std {mid.k.std():.3f}")
    avg_tr = mid[mid.split == "train"].k.mean()
    avg_trva = mid[mid.split != "test"].k.mean()

    res = {t: run_scenario(t, d, avg_tr, avg_trva, c) for t, d in (("midnight", mid), ("noon", noon))}
    common = set(res["noon"]["te"].key)
    rows = []
    for t in res:
        rows += table_rows(t, res[t]["te"], res[t]["preds"], scale, common if t == "midnight" else None)
    table = pd.DataFrame(rows)
    table.to_csv(out / "results_test.csv", index=False)
    pd.concat([pd.Series(r["vals"], name=t) for t, r in res.items()], axis=1).rename_axis("model") \
        .to_csv(out / "results_val.csv")
    for t, r in res.items():
        make_plots(t, r["te"], r["preds"], r["best"], table, scale, out)
        print(f"[{t}] best on VAL: {r['best']} | tuned: { {k: v for k, v in r['info'].items()} }")
    joblib.dump({"midnight": res["midnight"]["final"][res["midnight"]["best"]],
                 "noon": res["noon"]["final"][res["noon"]["best"]],
                 "best_names": {t: r["best"] for t, r in res.items()}, "cfg": c}, out / "artifacts.joblib")
    show = ["scenario", "subset", "model", "n", "MAE_K", "RMSE_K", "R2_K", "MAE_kW", "RMSE_kW", "R2_kW"]
    print("\nTEST metrics (kW are per kWp unless PV_KW is set; K window only)")
    t2 = table.sort_values(["scenario", "subset", "RMSE_kW"])
    print(t2[show].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


# ----------------------------------------------------------------------------- API
_STATE = {}


def _state():
    if not _STATE:
        validate(CFG)
        _STATE["ctx"] = prepare(load_hourly(CFG), CFG)
        _STATE["art"] = joblib.load(Path(CFG["OUT_DIR"]) / "artifacts.joblib")
    return _STATE["ctx"], _STATE["art"]


def _day(date):
    d = pd.Timestamp(date)
    return (d.tz_localize(None) if d.tzinfo else d).normalize()


def _cs_day(ctx, d):
    idx = pd.date_range(d, periods=24, freq="h", tz=TZ)
    sp, cs, ex = geometry(idx, CFG, ctx["loc"])
    return idx, (poa(sp, ex, cs.ghi, cs.dhi, cs.dni, CFG).fillna(0) / 1000.0).reset_index(drop=True)


def solar_next_day(date, pv_kw):
    """Midnight forecast. Needs history up to date-1 in the CSV. -> 24 kW values, Asia/Kathmandu."""
    ctx, art = _state()
    d = _day(date)
    idx, csy = _cs_day(ctx, d)
    r = build_rows(ctx, d, "midnight", csy)
    if r is None:
        raise ValueError("Not enough history before this date")
    k = pd.Series(apply_pred(art["midnight"], r), index=r["hour"].values)
    kfill = k.mean()                      # outside K_HOURS: scale clear-sky by the day's mean K
    vals = [max(0.0, float(k.get(h, kfill)) * csy[h] * pv_kw) for h in range(24)]
    return pd.Series(vals, index=idx, name="kW")


def solar_noon_update(date, pv_kw, morning_kw=None):
    """Noon update. morning_kw: measured kW Series indexed by hour (0-23 ints) for hours < NOON_HOUR.
    If None, morning K comes from the historical CSV (simulation mode)."""
    ctx, art = _state()
    d = _day(date)
    idx, csy = _cs_day(ctx, d)
    obs = None
    if morning_kw is not None:
        obs = (pd.Series(morning_kw) / pv_kw / csy.reindex(pd.Series(morning_kw).index)).clip(0, CFG["K_MAX"])
    r = build_rows(ctx, d, "noon", csy, obs=obs)
    base = solar_next_day(date, pv_kw)
    if r is None:
        return base
    k = apply_pred(art["noon"], r)
    for h, kk in zip(r["hour"].values, k):
        base.iloc[h] = max(0.0, float(kk) * csy[h] * pv_kw)
    if morning_kw is not None:
        for h, v in pd.Series(morning_kw).items():
            base.iloc[int(h)] = float(v)
    return base


if __name__ == "__main__":
    main()