from pathlib import Path
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# FILE PATHS RELATIVE TO THIS SCRIPT
current_dir = Path(__file__).resolve().parent
data_dir = current_dir.parent / "Data"
graphs_dir = current_dir.parent / "Phase5_Graphs"
graphs_dir.mkdir(parents=True, exist_ok=True)

weather_path = data_dir / "combined_weather_selected.csv"
power_path = data_dir / "southernedison_selected.csv"

# LOAD DATA & STANDARDIZE DATES
weather = pd.read_csv(weather_path)
power = pd.read_csv(power_path)

weather['Date'] = pd.to_datetime(weather['Date'])
power['Date'] = pd.to_datetime(power['Date'])

# CONDENSE BOTH CITIES INTO ONE DAILY SERIES
daily = weather.groupby('Date', as_index=False)[['Max_Temp_C', 'Humidity_Pct', 'Solar_Rad']].mean()
daily = daily.sort_values('Date').reset_index(drop=True)

# TRACK HOT AND COLD DAYS & STREAKS
daily['Hot_Day'] = (daily['Max_Temp_C'] >= daily['Max_Temp_C'].quantile(0.85)).astype(int)
daily['Cold_Day'] = (daily['Max_Temp_C'] <= daily['Max_Temp_C'].quantile(0.15)).astype(int)

def longest_streak(series):
    streak = 0
    best = 0
    for val in series:
        if val == 1:
            streak += 1
            if streak > best:
                best = streak
        else:
            streak = 0
    return best

# AGGREGATE DAILY ROWS INTO MONTHLY FEATURES
daily['Date'] = daily['Date'].dt.to_period('M').dt.to_timestamp()
monthly = daily.groupby('Date').agg(
    temp_mean=('Max_Temp_C', 'mean'),
    temp_max=('Max_Temp_C', 'max'),
    temp_min=('Max_Temp_C', 'min'),
    hot_days_count=('Hot_Day', 'sum'),
    cold_days_count=('Cold_Day', 'sum'),
    hot_days_streak=('Hot_Day', longest_streak),
    cold_days_streak=('Cold_Day', longest_streak),
    humid_mean=('Humidity_Pct', 'mean'),
    solar_rad_mean=('Solar_Rad', 'mean')
).reset_index()

power_monthly = power.copy()
power_monthly['Date'] = power_monthly['Date'].dt.to_period('M').dt.to_timestamp()
power_monthly = power_monthly.groupby('Date', as_index=False)['Peak_Demand_MW'].mean().sort_values('Date')

df = pd.merge(monthly, power_monthly, on='Date', how='inner').sort_values('Date').reset_index(drop=True)

# PREVIOUS MONTH TEMP & SEASONAL FFT FEATURE
df['time_lag1'] = df['temp_mean'].shift(1).bfill()

N = len(df)
fft_vals = np.abs(fft(df['temp_mean'].values))[:N // 2]
fft_freqs = fftfreq(N, d=1)[:N // 2]
main_freq = fft_freqs[np.argmax(fft_vals[1:]) + 1]
df['fft_season_sin'] = np.sin(2 * np.pi * main_freq * np.arange(N))

# FEATURE MATRIX, SCALING & 80/20 CHRONOLOGICAL SPLIT
features = [
    'temp_mean', 'temp_max', 'temp_min',
    'hot_days_count', 'cold_days_count',
    'hot_days_streak', 'cold_days_streak',
    'humid_mean', 'solar_rad_mean',
    'time_lag1', 'fft_season_sin'
]
df = df.dropna(subset=features + ['Peak_Demand_MW']).reset_index(drop=True)

X = df[features]
y = df['Peak_Demand_MW']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
test_dates = df['Date'].iloc[-len(y_test):]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# TRAIN & EVALUATE LINEAR REGRESSION
t0 = time.perf_counter()
model = LinearRegression()
model.fit(X_train_scaled, y_train)
fit_time = time.perf_counter() - t0

y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)

print("\n--- Linear Regression (No PCA) ---")
print("Train R2:", round(r2_score(y_train, y_train_pred), 4))
print("Test R2 :", round(r2_score(y_test, y_test_pred), 4))
print("Test MSE:", round(mean_squared_error(y_test, y_test_pred), 2))
print(f"Fit Time: {fit_time:.5f}s")

# PLOT ACTUAL VS PREDICTED ON TEST SET
plt.figure(figsize=(11, 5))
plt.plot(test_dates, y_test.values, label='Actual Peak Demand', color='black', linewidth=2, marker='o')
plt.plot(test_dates, y_test_pred, label='Predicted (Linear Regression)', color='tab:blue', linewidth=2, linestyle='--', marker='x')
plt.title('Linear Regression (No PCA): Actual vs. Predicted Peak Demand')
plt.xlabel('Date')
plt.ylabel('Peak Demand (MW)')
plt.xticks(rotation=30)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(graphs_dir / "linear_regression_no_pca.png", dpi=300)
plt.close()
