import sys
from pathlib import Path
# Insert energy directory at the beginning of path to pick up correct modules
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import joblib
import yaml
from pathlib import Path
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
from load_demand import MONTH_STARTS_2073

# Configuration
DEMAND_DATA = Path("data/demand_hourly_features.csv")
WEATHER_DATA = Path("data/weather_hourly.csv")
MODEL_PATH = Path("energy/demand_model.joblib")
ASSUMPTIONS_PATH = Path("config/assumptions.yaml")

def get_bs_month(date):
    current_month = None
    for month, start_date in MONTH_STARTS_2073.items():
        start_ts = pd.Timestamp(start_date).tz_localize("Asia/Kathmandu")
        if date >= start_ts:
            current_month = month
        else:
            break
    return current_month

def get_monthly_supply_assumption(month_name):
    with open(ASSUMPTIONS_PATH, 'r') as f:
        config = yaml.safe_load(f)
    months = config.get('fy_2025_26_dry_monthly_balance', {}).get('months', {})
    if month_name in months:
        gwh = months[month_name].get('domestic_generation_gwh', 0)
        mw = (gwh * 1000) / 720
        return mw
    return 0

def prepare_data():
    demand_df = pd.read_csv(DEMAND_DATA, parse_dates=['timestamp'])
    weather_df = pd.read_csv(WEATHER_DATA, parse_dates=['time'])

    # Merge and Sort to ensure time-series integrity for feature creation
    df = pd.merge(demand_df, weather_df, left_on='timestamp', right_on='time', how='left')
    df = df.set_index('timestamp')
    df = df.sort_index()

    # Weather imputation (Move to pipeline to avoid leakage)
    weather_cols = ['ghi', 'dni', 'dhi', 'temp_air', 'wind_speed']

    # --- A2 Feature Engineering (Strictly Past) ---
    # 1. Previous day's 18:00–21:00 demand peak (using .shift() to avoid leakage)
    evening_hours = df.between_time('18:00', '21:00')
    daily_evening_peak = evening_hours['demand_mw'].resample('D').max()
    df['prev_day_evening_peak'] = df.index.normalize().map(daily_evening_peak.shift(1))

    # 2. Strictly-past 7-day rolling demand average
    df['rolling_7d_demand'] = df['demand_mw'].shift(1).rolling(window=24*7).mean()

    # Target and Features
    target = 'demand_mw'
    # Drop rows created by shifting/rolling that have NaN
    df = df.dropna(subset=['prev_day_evening_peak', 'rolling_7d_demand', target])

    features = df.drop(columns=[target, 'readings_in_hour', 'month', 'time'], errors='ignore')

    # Categorical and numerical columns
    cat_cols = ['day_of_week', 'is_nepal_weekend', 'season_type']
    num_cols = [c for c in features.columns if c not in cat_cols]

    # Preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', SimpleImputer(strategy='median'), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
        ]
    )

    return features, df[target], preprocessor

def train_model():
    X, y, preprocessor = prepare_data()

    # 1. Pipeline and Param Grid
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', xgb.XGBRegressor(n_jobs=-1, random_state=42))
    ])

    param_grid = {
        'regressor__n_estimators': [100, 200],
        'regressor__learning_rate': [0.01, 0.1],
        'regressor__max_depth': [3, 5, 7]
    }

    # 2. Grid Search
    tscv = TimeSeriesSplit(n_splits=5)
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=tscv,
        scoring='neg_mean_absolute_error',
        n_jobs=-1
    )

    grid_search.fit(X, y)

    print(f"Best parameters: {grid_search.best_params_}")

    # 3. Final Model
    best_model = grid_search.best_estimator_

    # 4. Save best model
    joblib.dump(best_model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    # 5. Save results
    results_df = pd.DataFrame(grid_search.cv_results_)
    results_df.to_csv("results/forecast_results.csv", index=False)
    print("Optimization results saved to results/forecast_results.csv")

def get_visualization_data():
    X, y, preprocessor = prepare_data()
    model = joblib.load(MODEL_PATH)

    # Get last 168 hours (one week) to visualize recent performance
    X_sample = X.iloc[-168:]
    y_sample = y.iloc[-168:]

    predictions = model.predict(X_sample)

    results = pd.DataFrame({
        'Actual': y_sample,
        'Predicted': predictions
    }, index=X_sample.index)

    return results

def run_robust_validation():
    X, y, preprocessor = prepare_data()

    # Reserve last 20% for out-of-sample testing (Chronological)
    split_index = int(len(X) * 0.8)

    X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
    y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

    print(f"Training on first 80% ({len(X_train)} hours).")
    print(f"Testing on last 20% ({len(X_test)} hours).")

    # Re-train model on Train set only for true out-of-sample validation
    model = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', xgb.XGBRegressor(n_jobs=-1, random_state=42))
    ])
    model.fit(X_train, y_train)

    # Predict
    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)

    # Calculate metrics
    train_mae = mean_absolute_error(y_train, train_preds)
    test_mae = mean_absolute_error(y_test, test_preds)

    print("\nRobust Validation Metrics (80/20 Chronological Split):")
    print(f"Training MAE: {train_mae:.2f}")
    print(f"Testing MAE: {test_mae:.2f}")

    # Save validation report
    val_results = pd.DataFrame({'Actual': y_test, 'Predicted': test_preds}, index=X_test.index)
    val_results.to_csv("results/robust_validation_results.csv")

    # Save train results
    train_results = pd.DataFrame({'Actual': y_train, 'Predicted': train_preds}, index=X_train.index)
    train_results.to_csv("results/robust_training_results.csv")

    print("Results saved to results/robust_validation_results.csv and results/robust_training_results.csv")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == '--train':
        train_model()
    elif len(sys.argv) > 1 and sys.argv[1] == '--viz':
        results = get_visualization_data()
        results.to_csv("report/prediction_vs_actual.csv")
        print("Saved visualization data to report/prediction_vs_actual.csv")
    elif len(sys.argv) > 1 and sys.argv[1] == '--validate':
        run_robust_validation()
    else:
        print("Usage: python energy/forecast_manager.py [--train | --viz | --validate]")
