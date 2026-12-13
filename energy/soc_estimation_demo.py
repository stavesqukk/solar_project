"""
Part A starter: why battery SOC estimates drift, and how a rest-voltage correction fixes it.
Needs no data files.  Run:  python energy/soc_estimation_demo.py

Idea
- The battery's TRUE state of charge (SOC) is simulated from the true current.
- The BMS only sees a slightly wrong current sensor and a noisy voltage sensor.
- Method 1, coulomb counting: add up the measured current over time. Errors pile up (drift).
- Method 2, coulomb counting + rest correction: when the battery rests (almost no current),
  its voltage is close to the open-circuit voltage (OCV), which tells us the SOC. Nudge the estimate toward it.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# ---- Battery model (all assumptions) ----
CELLS, CAP_AH, R_PACK = 13, 100.0, 0.05               # 13S pack, 100 Ah, 0.05 ohm
def ocv(soc):                                         # open-circuit voltage of the pack
    return CELLS * (3.2 + 0.8 * soc + 0.2 * soc ** 2)
soc_grid = np.linspace(0, 1, 1001)
ocv_grid = ocv(soc_grid)                              # lookup table for the inverse (voltage -> SOC)

# ---- Sensor errors (assumptions) ----
I_BIAS, I_NOISE, V_NOISE = 0.02, 0.2, 0.05            # 2% gain error, 0.2 A noise, 0.05 V noise
SOC_START_TRUE, SOC_START_EST = 0.50, 0.55            # the BMS starts 5% wrong

# ---- A 3-day power profile in 1-minute steps (kW, positive = discharging) ----
minutes = np.arange(3 * 24 * 60)
hour = (minutes // 60) % 24
power = np.zeros(len(minutes))
power[(hour >= 6) & (hour < 9)] = 0.20                # morning discharge
power[(hour >= 9) & (hour < 16)] = -0.40              # daytime solar charging
power[(hour >= 16) & (hour < 22)] = 0.37              # evening discharge; nights are rest

# ---- True battery ----
soc_true = np.zeros(len(minutes)); soc_true[0] = SOC_START_TRUE
v_true = np.zeros(len(minutes)); i_true = np.zeros(len(minutes))
for k in range(len(minutes)):
    v = ocv(soc_true[k])
    i = power[k] * 1000 / v                           # amps, positive = discharge
    v_true[k] = v - i * R_PACK
    i_true[k] = i
    if k + 1 < len(minutes):
        soc_true[k + 1] = soc_true[k] - i / 60 / CAP_AH

# ---- What the BMS measures ----
i_meas = i_true * (1 + I_BIAS) + rng.normal(0, I_NOISE, len(minutes))
v_meas = v_true + rng.normal(0, V_NOISE, len(minutes))

# ---- Estimators ----
cc = np.zeros(len(minutes)); cc[0] = SOC_START_EST            # method 1
fix = np.zeros(len(minutes)); fix[0] = SOC_START_EST          # method 2
rest_minutes = 0
for k in range(len(minutes) - 1):
    cc[k + 1] = cc[k] - i_meas[k] / 60 / CAP_AH
    fix[k + 1] = fix[k] - i_meas[k] / 60 / CAP_AH
    rest_minutes = rest_minutes + 1 if abs(i_meas[k]) < 0.5 else 0
    if rest_minutes >= 30:                                    # rested for 30 minutes: voltage is close to OCV
        soc_from_v = np.interp(v_meas[k + 1], ocv_grid, soc_grid)
        fix[k + 1] += 0.05 * (soc_from_v - fix[k + 1])        # nudge 5% of the gap each minute

def report(name, est):
    err = np.abs(est - soc_true) * 100
    print(f"{name:34s} mean error {err.mean():5.2f} SOC points | max {err.max():5.2f} | end of day 3 {err[-1]:5.2f}")

print(f"True SOC range: {soc_true.min()*100:.0f}% to {soc_true.max()*100:.0f}%\n")
report("Coulomb counting only", cc)
report("Coulomb counting + rest correction", fix)

t = minutes / 60
fig, ax = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
ax[0].plot(t, soc_true * 100, label="True SOC", lw=2)
ax[0].plot(t, cc * 100, label="Coulomb counting", alpha=0.8)
ax[0].plot(t, fix * 100, label="With rest correction", alpha=0.8)
ax[0].set_ylabel("SOC (%)"); ax[0].legend(); ax[0].grid(alpha=0.3)
ax[1].plot(t, (cc - soc_true) * 100, label="Error, coulomb counting")
ax[1].plot(t, (fix - soc_true) * 100, label="Error, with rest correction")
ax[1].set_ylabel("Error (SOC points)"); ax[1].set_xlabel("Hours"); ax[1].legend(); ax[1].grid(alpha=0.3)
fig.tight_layout(); Path("results").mkdir(exist_ok=True); fig.savefig("results/soc_estimation_demo.png", dpi=120)
print("\nSaved results/soc_estimation_demo.png")
