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
    # df[weather_cols] = df[weather_cols].fillna(df[weather_cols].mean())  <-- Removed

    # --- A2 Feature Engineering (Strictly Past) ---
    # 1. Previous day's 18:00–21:00 demand peak (using .shift() to avoid leakage)
    evening_hours = df.between_time('18:00', '21:00')
    daily_evening_peak = evening_hours['demand_mw'].resample('D').max()
    df['prev_day_evening_peak'] = df.index.normalize().map(daily_evening_peak.shift(1))

    # 2. Strictly-past 7-day rolling demand average
    df['rolling_7d_demand'] = df['demand_mw'].shift(1).rolling(window=24*7).mean()

    # 3. Saturday flag (reuse existing 'is_nepal_weekend' column)
    # The requirement asks for a Saturday flag. 'is_nepal_weekend' is already in the dataset.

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

    tscv = TimeSeriesSplit(n_splits=5)

    models = {
        'LinearRegression': Pipeline([('preprocessor', preprocessor), ('regressor', LinearRegression())]),
        'RandomForest': Pipeline([('preprocessor', preprocessor), ('regressor', RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42))]),
        'XGBoost': Pipeline([('preprocessor', preprocessor), ('regressor', xgb.XGBRegressor(random_state=42, n_jobs=-1))])
    }

    # Calculate errors helper
    def get_errors(y_true, y_pred, index):
        df_eval = pd.DataFrame({'actual': y_true, 'predicted': y_pred}, index=index)
        df_eval = df_eval.dropna()

        mae = mean_absolute_error(df_eval['actual'], df_eval['predicted'])
        evening_df = df_eval.between_time('18:00', '21:00')
        evening_mae = mean_absolute_error(evening_df['actual'], evening_df['predicted'])
        return mae, evening_mae

    # Fold comparison
    fold_results = {name: {'AllHours': [], 'Evening': []} for name in list(models.keys()) + ['Baseline']}

    for train_index, test_index in tscv.split(X):
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = y.iloc[train_index], y.iloc[test_index]

        # Baseline (24-hour lag)
        baseline_preds = y.shift(24).iloc[test_index]

        mae, evening_mae = get_errors(y_test, baseline_preds, y_test.index)
        fold_results['Baseline']['AllHours'].append(mae)
        fold_results['Baseline']['Evening'].append(evening_mae)

        for name, model in models.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            mae, evening_mae = get_errors(y_test, preds, y_test.index)
            fold_results[name]['AllHours'].append(mae)
            fold_results[name]['Evening'].append(evening_mae)

    # Calculate averages
    final_results = []
    for name, metrics in fold_results.items():
        final_results.append({
            'Model': name,
            'AllHoursMAE': np.mean(metrics['AllHours']),
            'EveningMAE': np.mean(metrics['Evening'])
        })

    results_df = pd.DataFrame(final_results)
    results_df.to_csv("results/forecast_results.csv", index=False)
    print(results_df)

    # Save best model
    best_model_name = results_df.loc[results_df['EveningMAE'].idxmin()]['Model']
    print(f"Best model for evening: {best_model_name}")

    # Re-train chosen/best model on full dataset
    best_model = models.get(best_model_name, models['XGBoost'])
    best_model.fit(X, y)
    joblib.dump(best_model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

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

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == '--train':
        train_model()
    elif len(sys.argv) > 1 and sys.argv[1] == '--viz':
        results = get_visualization_data()
        results.to_csv("report/prediction_vs_actual.csv")
        print("Saved visualization data to report/prediction_vs_actual.csv")
    else:
        predict()
