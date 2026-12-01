from pathlib import Path
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy.fft import fft, fftfreq
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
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

# HYPERPARAMETER TUNING LOOP: POLYNOMIAL DEGREES 1 TO 4 WITH PCA
degrees = [1, 2, 3, 4]
train_r2s = []
test_r2s = []
test_mses = []
trained_models = {}

print("\n--- Tuning Polynomial Degree (With PCA 95% Variance) ---")
for deg in degrees:
    t0 = time.perf_counter()
    pca_pipe = Pipeline([
        ('prep', preprocessor),
        ('poly', PolynomialFeatures(degree=deg, include_bias=False)),
        ('reg', LinearRegression())
    ])
    pca_pipe.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0
    trained_models[deg] = pca_pipe

    y_tr_pred = pca_pipe.predict(X_train)
    y_te_pred = pca_pipe.predict(X_test)

    tr_r2 = r2_score(y_train, y_tr_pred)
    te_r2 = r2_score(y_test, y_te_pred)
    te_mse = mean_squared_error(y_test, y_te_pred)

    train_r2s.append(tr_r2)
    test_r2s.append(te_r2)
    test_mses.append(te_mse)

    print(f"Degree {deg} -> Train R2: {tr_r2:.4f} | Test R2: {te_r2:.4f} | Test MSE: {te_mse:.2f} | Time: {elapsed:.5f}s")

best_idx = int(np.argmax(test_r2s))
best_deg = degrees[best_idx]
print(f"\nBest Degree (PCA): {best_deg} (Test R2: {test_r2s[best_idx]:.4f})")

# PLOT 1: DEGREE TUNING CURVE WITH PCA
plt.figure(figsize=(10, 5))
plt.plot(degrees, train_r2s, marker='o', label='Train R2 (PCA)', linewidth=2, color='blue')
plt.plot(degrees, test_r2s, marker='s', label='Test R2 (PCA)', linewidth=2, color='orange')
plt.title('Polynomial Degree Tuning (PCA 95% Variance on Weather)')
plt.xlabel('Polynomial Degree')
plt.ylabel('R2 Score')
plt.xticks(degrees)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig(graphs_dir / "polynomial_tuning_pca.png", dpi=300)
plt.close()

# PLOT 2: FORECAST & PARITY PLOT FOR DEGREE 2 (PCA)
deg2_model = trained_models[2]
y_pred_pca = deg2_model.predict(X_test)
fitted_pca = deg2_model.named_steps['prep'].named_transformers_['weather_pca'].named_steps['pca']
print(f"Weather features condensed from {len(Pc1)} -> {fitted_pca.n_components_} components (95% variance)")

def billions(x, pos):
    return f'{x / 1e9:.1f}'

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
plt.subplots_adjust(wspace=0.25)

axes[0].plot(test_dates, y_test.values, label='Actual Usage', color='black', linewidth=2.2, marker='o', markersize=4)
axes[0].plot(
    test_dates,
    y_pred_pca,
    label=f'PCA Polynomial Deg 2 (R² = {r2_score(y_test, y_pred_pca):.2f})',
    color='#1f77b4',
    linewidth=2,
    linestyle='--'
)
axes[0].set_title('Test Set Forecast: Actual vs. PCA Polynomial Regression', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Date (Test Period)')
axes[0].set_ylabel('Total Monthly Usage (Billion kWh)')
axes[0].yaxis.set_major_formatter(ticker.FuncFormatter(billions))
axes[0].tick_params(axis='x', rotation=30)
axes[0].grid(True, alpha=0.3)
axes[0].legend()

axes[1].scatter(y_test.values, y_pred_pca, color='#1f77b4', edgecolor='black', alpha=0.8, s=60, label='Test Months')
min_val = min(y_test.min(), y_pred_pca.min())
max_val = max(y_test.max(), y_pred_pca.max())
axes[1].plot([min_val, max_val], [min_val, max_val], color='crimson', linestyle='--', linewidth=1.8, label='Perfect Prediction (y = x)')
axes[1].set_title('PCA Polynomial Model: Predicted vs. Actual', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Actual Monthly Usage (Billion kWh)')
axes[1].set_ylabel('Predicted Monthly Usage (Billion kWh)')
axes[1].xaxis.set_major_formatter(ticker.FuncFormatter(billions))
axes[1].yaxis.set_major_formatter(ticker.FuncFormatter(billions))
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()
plt.savefig(graphs_dir / "pca_polynomial_results.png", dpi=300, bbox_inches='tight')
plt.close()
