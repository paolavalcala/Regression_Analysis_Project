# Regression_Analysis_Project

# Predicting Inland Empire Grid Strain During Extreme Heat Events Using Regression Analysis and CNN

**Authors:** Paola Alcala, Trinie Ngo, Angel Gonzalez-Villeda
**Institution:** University of California Riverside
**Contact:** `palca017@ucr.edu`, `tngo108@ucr.edu`, `agonz1132@ucr.edu`

## Overview

This study combines Southern California Edison (SCE) peak demand data (`Peak_Demand_MW`) with NOAA meteorological observations aggregated to a monthly series across 11 features:
- **Weather features (9):** `temp_mean`, `temp_max`, `temp_min`, `hot_days_count`, `cold_days_count`, `hot_days_streak`, `cold_days_streak`, `humid_mean`, and `solar_rad_mean`
- **Temporal features (2):** `time_lag1` (one-month temperature lag) and `fft_season_sin` (seasonal Fast Fourier Transform component)

All models use a chronological 80/20 train/test split. Continuous regression models predict `Peak_Demand_MW` directly, while a 1D Convolutional Neural Network (1D CNN) evaluates 3-month sliding windows (`seq_len = 3`) to classify demand into three quantile tiers (**Low**, **Medium**, and **High**).

## Modeling Tasks & Feature Configurations

| Model Family | Target / Task | Input Representation |
| :--- | :--- | :--- |
| Linear Regression | Continuous `Peak_Demand_MW` | 11 standardized monthly features (No PCA) or 4 weather PCs + 2 temporal features (PCA, 95% variance) |
| Polynomial Regression | Continuous `Peak_Demand_MW` | Degrees 2–4 on standardized features (No PCA) or PCA-reduced feature set |
| 1D CNN (`seq_len=3`) | 3-Class Demand Quantiles | 3-month sliding sequences across feature channels (No PCA vs. PCA) |

## Key Findings

### Without PCA
- **Linear Regression:** Achieves a training $R^2$ of `0.7680`, a test $R^2$ of `0.3198`, and a test MSE of `0.76`.
- **Polynomial Regression:** Degree 1 matches the linear baseline (`Test R^2 = 0.3198`, `Test MSE = 0.76`). Higher degrees overfit the training split (reaching training $R^2 = 1.0000$ at degrees 3 and 4), dropping test $R^2$ to `-0.0122` (degree 2), `-6.5608` (degree 3), and `-12.9470` (degree 4).
- **1D CNN (`seq_len=3`):** Across hyperparameter sweeps (filters: `16, 32, 64`; learning rates: `0.01, 0.001, 0.0001`; epochs: `15, 25, 40`; activations: `relu, leaky_relu, elu`), `lr = 0.01` reaches the strongest performance with `0.852` best test accuracy and `0.778` final test accuracy (converging at epoch 25).

### With PCA (95% Variance Threshold on Weather Features)
- **Explained Variance:** Applying PCA at a `95%` variance threshold to the 9 weather features produces 4 principal components with explained variance ratios of `[0.7211, 0.1365, 0.0778, 0.0260]` (`96.14%` cumulative variance), paired with the 2 temporal features (`6` input channels total).
- **Linear Regression + PCA:** Improves out-of-sample performance to `Test R^2 = 0.4002` and `Test MSE = 0.67` (`Train R^2 = 0.7438`).
- **Polynomial Regression + PCA:** **Degree 2** is the strongest continuous regression model (`Test R^2 = 0.4838`, `Test MSE = 0.58`, `Train R^2 = 0.8449`), while degrees 3 and 4 degrade on the test set.
- **1D CNN + PCA:** Reaches a peak best test accuracy of `0.778` (e.g., `lr = 0.0001` and `epochs = 40` each with `0.741` final test accuracy; `act = relu` with `0.704` final test accuracy), indicating that unreduced channel-level details aid 3-class sequence classification.

## Summary Table

| Task | Best Configuration | Key Outcome |
| :--- | :--- | :--- |
| Continuous Demand Regression | Polynomial Regression (PCA, Degree 2) | Highest test $R^2$ (`0.4838`) and lowest test MSE (`0.58`) among regression models |
| 3-Class Demand Classification | 1D CNN (No PCA, `lr = 0.01`, `seq_len=3`) | Highest best test accuracy (`0.852`) and final test accuracy (`0.778`, conv. @ epoch 25) |

## Data & Tooling Sources
- National Oceanic and Atmospheric Administration (NOAA) Meteorological Records
- Southern California Edison (SCE) / CAISO Historical Peak Demand Data
- `scikit-learn` (Pedregosa et al., *JMLR* 12, pp. 2825–2830, 2011)
- `PyTorch` (Paszke et al., *NeurIPS* 2019)
