import sys
from pathlib import Path
import numpy as np

# Add project root to path, then import from energy
sys.path.append(str(Path(__file__).parent.parent))

from energy.controller import simulate, PARAMS
from energy.controller_checks import run_all_checks

# Simple test case: 1 day, 0.5 kW constant demand, 0.2 kW solar
days = 1
demand = np.full(24 * days, 0.5)
solar = np.full(24 * days, 0.2)

# Run simulation
print("Running simulation for check demo...")
results = simulate(None, demand, solar, soc0=0.5, params=PARAMS)

# Run checks
print("Running controller checks...")
passed = run_all_checks(results, PARAMS)

if passed:
    print("Demo: Checks passed successfully.")
else:
    print("Demo: Checks failed.")
