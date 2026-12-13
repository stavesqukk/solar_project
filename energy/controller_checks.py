"""
Controller Checks for Solar+Battery Household Model.
This suite validates the output of simulate() against physical constraints and logical consistency.

Usage:
    from controller_checks import run_all_checks
    results_df = simulate(...)
    run_all_checks(results_df, PARAMS)
"""
import numpy as np
import pandas as pd

def check_soc_bounds(r, p, tolerance=0.1):
    """Checks if SOC stays within physical limits."""
    # Tolerance allows for slight floating point errors
    assert r.soc_pct.min() >= (p["soc_min"] * 100) - tolerance, f"SOC dropped below min: {r.soc_pct.min()}"
    assert r.soc_pct.max() <= (p["soc_max"] * 100) + tolerance, f"SOC exceeded max: {r.soc_pct.max()}"
    return True

def check_power_limits(r, p, tolerance=0.01):
    """Checks if battery power does not exceed physical capabilities."""
    assert r.charge_kw.max() <= p["batt_kw"] + tolerance, "Charge power exceeds limit"
    assert r.discharge_kw.max() <= p["batt_kw"] + tolerance, "Discharge power exceeds limit"
    return True

def check_energy_balance(r, p, initial_soc_pct=50.0):
    """
    Validates if SOC change is consistent with energy flow.
    """
    # Convert SOC % to kWh
    soc_kwh = (r.soc_pct / 100) * p["batt_kwh"]

    # Prepend the initial SOC to calculate the change for the first hour correctly
    soc_kwh_full = np.concatenate([[initial_soc_pct/100 * p["batt_kwh"]], soc_kwh.to_numpy()])
    actual_change = np.diff(soc_kwh_full)

    # Energy flow: dSOC = (charge * eff - discharge / eff) * dt (dt=1hr)
    expected_change = (r.charge_kw * p["eff"]) - (r.discharge_kw / p["eff"])

    # Check if they match closely
    np.testing.assert_allclose(actual_change, expected_change, atol=0.01,
                               err_msg="Energy balance inconsistent")
    return True

def run_all_checks(r, p, initial_soc_pct=50.0):
    """Runs all available checks."""
    try:
        check_soc_bounds(r, p)
        check_power_limits(r, p)
        check_energy_balance(r, p, initial_soc_pct)
        print("All controller checks passed.")
        return True
    except AssertionError as e:
        print(f"Controller check failed: {e}")
        return False
