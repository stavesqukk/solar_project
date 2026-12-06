import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
import joblib
from pathlib import Path

# Load Data
DEMAND_DATA = Path("data/demand_hourly_features.csv")
WEATHER_DATA = Path("data/weather_hourly.csv")

def prepare_data():
    demand_df = pd.read_csv(DEMAND_DATA, parse_dates=['timestamp'])
    weather_df = pd.read_csv(WEATHER_DATA, parse_dates=['time'])

    # Merge on timestamp
    # Use left join to keep all demand data
    df = pd.merge(demand_df, weather_df, left_on='timestamp', right_on='time', how='left')
    df = df.set_index('timestamp')
    print(f"Merged dataframe shape: {df.shape}")

    # Handle NaN weather values
    weather_cols = ['ghi', 'dni', 'dhi', 'temp_air', 'wind_speed']
    # Use mean imputation for missing weather data
    df[weather_cols] = df[weather_cols].fillna(df[weather_cols].mean())

    # Target
    target = 'demand_mw'

    # Features
    # Dropping non-predictive or redundant columns
    features = df.drop(columns=[target, 'readings_in_hour', 'month', 'time'], errors='ignore')

    # Impute missing values (Random Forest handles some, but better safe)
    # Categorical and numerical columns
    cat_cols = ['day_of_week', 'is_nepal_weekend', 'season_type']
    num_cols = [c for c in features.columns if c not in cat_cols]

    # Build preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', SimpleImputer(strategy='median'), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols)
        ]
    )

    return features, df[target], preprocessor

def train_and_save():
    X, y, preprocessor = prepare_data()

    if X is None:
        return

    # Drop rows with NaN in target (if any)
    valid_rows = y.notna()
    X = X[valid_rows]
    y = y[valid_rows]

    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))
    ])

    model.fit(X, y)

    # Save model
    model_path = Path("energy/demand_model.joblib")
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_and_save()
