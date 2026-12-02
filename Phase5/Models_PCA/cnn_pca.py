from pathlib import Path
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.fft import fft, fftfreq
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# SEEDS FOR REPRODUCIBILITY
BASE_SEED = 42
torch.manual_seed(BASE_SEED)
np.random.seed(BASE_SEED)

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

# FIT PCA ON WEATHER FEATURES (TRAINING DATA ONLY) & SCALE TEMPORAL FEATURES
preprocessor = ColumnTransformer(transformers=[
    ('weather_pca', Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=0.95))
    ]), Pc1),
    ('temporal_pass', StandardScaler(), Pc2)
])

X_train_pca = preprocessor.fit_transform(X_train)
X_test_pca = preprocessor.transform(X_test)

fitted_pca = preprocessor.named_transformers_['weather_pca'].named_steps['pca']
print(f"\nCNN PCA Summary: {len(Pc1)} weather features -> {fitted_pca.n_components_} PCs (+ {len(Pc2)} temporal = {X_train_pca.shape[1]} channels)")

# CONVERT DEMAND INTO 3 QUANTILE CLASSES USING TRAINING QUANTILES
q33, q66 = np.quantile(y_train, [1 / 3, 2 / 3])

def to_demand_class(values):
    arr = np.asarray(values)
    return np.where(arr <= q33, 0, np.where(arr <= q66, 1, 2)).astype(np.int64)

y_train_cls = to_demand_class(y_train)
y_test_cls = to_demand_class(y_test)
num_classes = 3

# SLIDING-WINDOW SEQUENCE DATASET FOR 1D CNN
class SequenceClassificationDataset(Dataset):
    def __init__(self, X_data, y_data, seq_len=3):
        sequences = []
        labels = []
        for i in range(len(X_data) - seq_len + 1):
            seq = X_data[i : i + seq_len].T
            sequences.append(seq)
            labels.append(y_data[i + seq_len - 1])
        self.X = torch.tensor(np.array(sequences), dtype=torch.float32)
        self.y = torch.tensor(np.array(labels), dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

seq_len = 3
X_test_windowed = np.vstack([X_train_pca[-(seq_len - 1):], X_test_pca])
y_test_cls_windowed = np.concatenate([y_train_cls[-(seq_len - 1):], y_test_cls])

cnn_train_ds = SequenceClassificationDataset(X_train_pca, y_train_cls, seq_len=seq_len)
cnn_test_ds = SequenceClassificationDataset(X_test_windowed, y_test_cls_windowed, seq_len=seq_len)

generator = torch.Generator().manual_seed(BASE_SEED)
cnn_train_loader = DataLoader(cnn_train_ds, batch_size=8, shuffle=True, generator=generator)
cnn_test_loader = DataLoader(cnn_test_ds, batch_size=8, shuffle=False)

# TUNABLE 1D CNN ARCHITECTURE
def get_cnn_activation(name):
    acts = {
        "relu": nn.ReLU(),
        "leaky_relu": nn.LeakyReLU(0.1),
        "elu": nn.ELU(),
    }
    return acts[name.lower()]

class Tunable1DCNN(nn.Module):
    def __init__(self, in_channels, num_classes, num_filters=32, activation="relu"):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels, num_filters, kernel_size=2, padding=1),
            get_cnn_activation(activation),
            nn.Conv1d(num_filters, num_filters * 2, kernel_size=2, padding=1),
            get_cnn_activation(activation),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
        )
        self.fc = nn.Sequential(
            nn.Linear(num_filters * 2, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.fc(self.conv_block(x))

def find_convergence_epoch(acc_curve, min_delta=0.005, patience=4):
    n = len(acc_curve)
    if n == 0:
        return 0
    for i in range(n - patience):
        window = acc_curve[i : i + patience + 1]
        if (max(window) - min(window)) <= min_delta:
            return i + 1
    return n

def run_single_cnn(num_filters=32, lr=1e-3, epochs=25, activation="relu", seed=BASE_SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Tunable1DCNN(
        in_channels=X_train_pca.shape[1],
        num_classes=num_classes,
        num_filters=num_filters,
        activation=activation,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_accs, test_accs = [], []
    t0 = time.perf_counter()

    for _ in range(epochs):
        model.train()
        tr_correct, tr_total = 0, 0
        for xb, yb in cnn_train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            tr_correct += (out.argmax(dim=1) == yb).sum().item()
            tr_total += yb.size(0)
        train_accs.append(tr_correct / tr_total)

        model.eval()
        te_correct, te_total = 0, 0
        with torch.no_grad():
            for xb, yb in cnn_test_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                te_correct += (out.argmax(dim=1) == yb).sum().item()
                te_total += yb.size(0)
        test_accs.append(te_correct / te_total)

    elapsed = time.perf_counter() - t0
    conv_ep = find_convergence_epoch(test_accs)
    return {
        "train_acc": train_accs,
        "test_acc": test_accs,
        "best_test_acc": max(test_accs),
        "final_test_acc": test_accs[-1],
        "convergence_epoch": conv_ep,
        "fit_time_sec": elapsed,
    }

def plot_cnn_sweep(results_dict, title, save_path):
    plt.figure(figsize=(8, 5))
    for label, res in results_dict.items():
        ep_axis = range(1, len(res["test_acc"]) + 1)
        plt.plot(
            ep_axis,
            res["test_acc"],
            marker="o",
            markersize=3,
            label=f"{label} (conv @ ep {res['convergence_epoch']})",
        )
    plt.xlabel("Epoch")
    plt.ylabel("Test Accuracy")
    plt.title(title)
    plt.ylim(-0.05, 1.05)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()

# RUN THE 4 HYPERPARAMETER SWEEPS (WITH PCA)
base_f, base_lr, base_ep, base_act = 32, 1e-3, 25, "relu"

sweeps = {
    "Number of Filters": {
        f"filters={f}": run_single_cnn(num_filters=f, lr=base_lr, epochs=base_ep, activation=base_act)
        for f in [16, 32, 64]
    },
    "Learning Rate": {
        f"lr={lr}": run_single_cnn(num_filters=base_f, lr=lr, epochs=base_ep, activation=base_act)
        for lr in [1e-2, 1e-3, 1e-4]
    },
    "Number of Epochs": {
        f"epochs={ep}": run_single_cnn(num_filters=base_f, lr=base_lr, epochs=ep, activation=base_act)
        for ep in [15, 25, 40]
    },
    "Activation Function": {
        f"act={act}": run_single_cnn(num_filters=base_f, lr=base_lr, epochs=base_ep, activation=act)
        for act in ["relu", "leaky_relu", "elu"]
    },
}

file_names = {
    "Number of Filters": "cnn_pca_acc_vs_epochs_filters.png",
    "Learning Rate": "cnn_pca_acc_vs_epochs_lr.png",
    "Number of Epochs": "cnn_pca_acc_vs_epochs_epochs.png",
    "Activation Function": "cnn_pca_acc_vs_epochs_activation.png",
}

for sweep_title, runs in sweeps.items():
    plot_cnn_sweep(runs, f"CNN Accuracy vs. Epochs ({sweep_title}, PCA)", graphs_dir / file_names[sweep_title])
    print(f"\n--- [PCA] {sweep_title} ---")
    for name, r in runs.items():
        print(
            f"{name:18s} | Best Test Acc: {r['best_test_acc']:.3f} "
            f"| Final Test Acc: {r['final_test_acc']:.3f} "
            f"| Convergence Epoch: {r['convergence_epoch']} "
            f"| Time: {r['fit_time_sec']:.4f}s"
        )

# SUMMARY COMPARISON PLOT ACROSS ALL PCA CNN SWEEPS
labels = []
best_accs = []
final_accs = []

for sweep_title, runs in sweeps.items():
    for name, r in runs.items():
        labels.append(f"{sweep_title[:6]}: {name}")
        best_accs.append(r["best_test_acc"])
        final_accs.append(r["final_test_acc"])

x = np.arange(len(labels))
width = 0.38

plt.figure(figsize=(12, 5.2))
plt.bar(x - width / 2, best_accs, width, label="Best Test Accuracy", color="#1f77b4")
plt.bar(x + width / 2, final_accs, width, label="Final Test Accuracy", color="#ff7f0e")
plt.ylabel("Accuracy")
plt.title("1D CNN (PCA) Best vs. Final Test Accuracy Across Hyperparameter Sweeps")
plt.xticks(x, labels, rotation=35, ha="right")
plt.ylim(0, 1.05)
plt.grid(True, axis="y", linestyle="--", alpha=0.4)
plt.legend()
plt.tight_layout()
plt.savefig(graphs_dir / "cnn_pca_results.png", dpi=300)
plt.close()
