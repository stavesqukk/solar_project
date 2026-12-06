import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
import numpy as np

# Load Data and Model
DEMAND_DATA = Path("data/demand_hourly_features.csv")
WEATHER_DATA = Path("data/weather_hourly.csv")
MODEL_PATH = Path("energy/demand_model.joblib")

def prepare_data():
    demand_df = pd.read_csv(DEMAND_DATA, parse_dates=['timestamp'])
    weather_df = pd.read_csv(WEATHER_DATA, parse_dates=['time'])

    # Merge on timestamp
    df = pd.merge(demand_df, weather_df, left_on='timestamp', right_on='time', how='left')
    df = df.set_index('timestamp')

    # Handle NaN weather values
    weather_cols = ['ghi', 'dni', 'dhi', 'temp_air', 'wind_speed']
    df[weather_cols] = df[weather_cols].fillna(df[weather_cols].mean())

    # Target
    target = 'demand_mw'

    # Features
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

    return df, features, df[target], preprocessor

def get_visualization_data():
    df, X, y, preprocessor = prepare_data()

    if not MODEL_PATH.exists():
        print("Model not found. Training...")
        valid_rows = y.notna()
        model = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
        ])
        model.fit(X[valid_rows], y[valid_rows])
        joblib.dump(model, MODEL_PATH)
    else:
        model = joblib.load(MODEL_PATH)

    # Get last 168 hours (one week) to visualize recent performance
    valid_rows = y.notna()
    X_sample = X[valid_rows].iloc[-168:]
    y_sample = y[valid_rows].iloc[-168:]

    predictions = model.predict(X_sample)

    results = pd.DataFrame({
        'Actual': y_sample,
        'Predicted': predictions
    }, index=X_sample.index)

    return results

if __name__ == "__main__":
    results = get_visualization_data()
    results.to_csv("report/prediction_vs_actual.csv")
    print("Saved visualization data to report/prediction_vs_actual.csv")
