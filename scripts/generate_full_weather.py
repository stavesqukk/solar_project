import os
import pvlib
import pandas as pd

# NASA POWER API has a limit on the number of days per request.
# Downloading from 2016-04-01 to 2026-12-01 in chunks to avoid timeout/limits.
start_date = "2016-04-01"
end_date = "2026-12-01"
chunks = pd.date_range(start_date, end_date, freq='365D')

all_data = []

print("Starting download...")
for i in range(len(chunks)-1):
    chunk_start = chunks[i].strftime('%Y-%m-%d')
    chunk_end = chunks[i+1].strftime('%Y-%m-%d')
    print(f"Downloading {chunk_start} to {chunk_end}...")

    data, meta = pvlib.iotools.get_nasa_power(
        latitude=27.67,
        longitude=85.32,
        start=chunk_start,
        end=chunk_end,
        parameters=["ALLSKY_SFC_SW_DWN", "ALLSKY_SFC_SW_DNI",
                    "ALLSKY_SFC_SW_DIFF", "T2M", "WS10M"],
    )
    all_data.append(data)

# Combine and process
combined_data = pd.concat(all_data)
# Remove duplicates
combined_data = combined_data[~combined_data.index.duplicated(keep='first')]
combined_data = combined_data.tz_convert("Asia/Kathmandu")

# Rename columns to match expected names
combined_data = combined_data.rename(columns={
    'ALLSKY_SFC_SW_DWN': 'ghi',
    'ALLSKY_SFC_SW_DNI': 'dni',
    'ALLSKY_SFC_SW_DIFF': 'dhi',
    'T2M': 'temp_air',
    'WS10M': 'wind_speed'
})

# Move from :45 to :00
target = pd.date_range(combined_data.index.min().ceil("h"),
                       combined_data.index.max().floor("h"), freq="h")
hourly = (combined_data.reindex(combined_data.index.union(target))
              .interpolate("time")
              .loc[target])

# Save
os.makedirs("data", exist_ok=True)
hourly.to_csv("data/weather_hourly.csv", index_label="time")
print("Successfully generated full weather history.")
