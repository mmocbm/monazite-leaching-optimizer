# Monazite Leaching Efficiency Optimizer

Web GUI for predicting and optimizing the sulphuric-acid leaching efficiency of monazite.
Companion code for the associated research paper *(under review)*.

## What you can do with it

### 1. Predict leaching efficiency
Enter values for the 8 process parameters and get the predicted
**Monazite Processing Efficiency (%)** from a trained **XGBoost** regression model
(5-fold cross-validated, predictions clipped to 0–100 %).

### 2. Optimize process parameters
Run **Bayesian optimization** (Optuna, TPE sampler) over user-defined parameter bounds
to find the combination that maximizes the predicted efficiency.
Progress, current best value, and the final best parameter set are streamed live to the browser.

## Process parameters

| Parameter | Typical range |
|---|---|
| Median particle size (µm) | 10 – 274 |
| Sulphuric acid to monazite ratio | 0.6 – 40 |
| Sulphuric acid concentration (%) | 4.8 – 99 |
| Baking time (min) | 15 – 540 |
| Baking temperature (°C) | 80 – 800 |
| Liquid to solid ratio | 1.34 – 40 |
| Leaching temperature (°C) | 25 – 75 |
| Leaching time (min) | 30 – 900 |

## Run locally

```
runApp.bat
```
then open http://127.0.0.1:5000/

(Requirements: Python 3.13, packages in `requirements.txt`)

## Repository contents

| File | Purpose |
|---|---|
| `app.py` | Flask app: prediction + Bayesian optimization with live progress (SSE) |
| `model_xgb.pkl` | Trained XGBoost regression model |
| `model_meta.json` | Feature names, target name, output clip range |
| `Leaching_Parameters_2026_09_05.csv` | Experimental leaching dataset |
| `XGB_Optimized_FullCV_Report.csv` | Model training / cross-validation report |
| `GUI_Code.ipynb` | Notebook version of the GUI code |
