from pathlib import Path
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.fft import fft, fftfreq
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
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

# SPLIT FEATURES INTO Pc1 (WEATHER -> PCA) AND Pc2 (TEMPORAL -> SCALED)
Pc1 = [
    'temp_mean', 'temp_max', 'temp_min',
    'hot_days_count', 'cold_days_count',
    'hot_days_streak', 'cold_days_streak',
    'humid_mean', 'solar_rad_mean'
]
Pc2 = ['time_lag1', 'fft_season_sin']
all_features = Pc1 + Pc2

df = df.dropna(subset=all_features + ['Peak_Demand_MW']).reset_index(drop=True)

X = df[all_features]
y = df['Peak_Demand_MW']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
test_dates = df['Date'].iloc[-len(y_test):]

# PCA WITH 95% VARIANCE ON WEATHER FEATURES ONLY
preprocessor = ColumnTransformer(transformers=[
    ('weather_pca', Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=0.95))
    ]), Pc1),
    ('temporal_pass', StandardScaler(), Pc2)
])

t0 = time.perf_counter()
model = Pipeline([
    ('prep', preprocessor),
    ('reg', LinearRegression())
])
model.fit(X_train, y_train)
fit_time = time.perf_counter() - t0

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

fitted_pca = model.named_steps['prep'].named_transformers_['weather_pca'].named_steps['pca']
print(f"\n--- Linear Regression (PCA: {fitted_pca.n_components_} weather PCs, 95% variance) ---")
print("Explained variance ratio per weather PC:", np.round(fitted_pca.explained_variance_ratio_, 4))
print("Train R2:", round(r2_score(y_train, y_train_pred), 4))
print("Test R2 :", round(r2_score(y_test, y_test_pred), 4))
print("Test MSE:", round(mean_squared_error(y_test, y_test_pred), 2))
print(f"Fit Time: {fit_time:.5f}s")

# PLOT PCA EXPLAINED VARIANCE (WEATHER FEATURES, TRAIN SET)
evr = fitted_pca.explained_variance_ratio_
cum_evr = np.cumsum(evr)
components = np.arange(1, len(evr) + 1)

plt.figure(figsize=(8, 4.8))
plt.bar(components, evr, alpha=0.75, color='#1f77b4', label='Individual Explained Variance')
plt.plot(components, cum_evr, marker='o', color='crimson', linewidth=2, label='Cumulative Explained Variance')
plt.axhline(0.95, color='gray', linestyle='--', linewidth=1.3, label='95% Variance Threshold')
plt.title('PCA Explained Variance Across Weather Features (Train Split)')
plt.xlabel('Principal Component')
plt.ylabel('Explained Variance Ratio')
plt.xticks(components)
plt.ylim(0, 1.05)
plt.grid(True, linestyle='--', alpha=0.4)
plt.legend()
plt.tight_layout()
plt.savefig(graphs_dir / "pca_explained_variance.png", dpi=300)
plt.close()

# PLOT ACTUAL VS PREDICTED ON TEST SET
plt.figure(figsize=(11, 5))
plt.plot(test_dates, y_test.values, label='Actual Peak Demand', color='black', linewidth=2, marker='o')
plt.plot(test_dates, y_test_pred, label='Predicted (Linear Regression + PCA)', color='#1f77b4', linewidth=2, linestyle='--', marker='x')
plt.title(f'Linear Regression (PCA - {fitted_pca.n_components_} PCs): Actual vs. Predicted Peak Demand')
plt.xlabel('Date')
plt.ylabel('Peak Demand (MW)')
plt.xticks(rotation=30)
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(graphs_dir / "linear_regression_pca.png", dpi=300)
plt.close()
