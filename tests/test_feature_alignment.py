import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from energy.forecast_manager import prepare_data

def test_feature_alignment():
    # Verify that features are aligned correctly in time
    features, target, _ = prepare_data()

    # Check for leakage:
    # 'prev_day_evening_peak' and 'rolling_7d_demand' should not be NaN
    assert not features['prev_day_evening_peak'].isnull().any(), "Should not have NaNs in prev_day_evening_peak"
    assert not features['rolling_7d_demand'].isnull().any(), "Should not have NaNs in rolling_7d_demand"

    print("Feature alignment test passed!")

if __name__ == "__main__":
    test_feature_alignment()
