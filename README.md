# NARX Volatility Forecast

This repository contains a trained NARX-style neural network for forecasting the next 15-minute realized variance of BTC-USDT using 5-second CryptoLake trade-derived features.

The model is trained on prepared 5-second feature panels from 2020-01-01 to 2026-08-11. The final checkpoint was selected using Optuna hyperparameter tuning followed by multi-seed retraining.

## Repository Contents

```text
src/
  download_cryptolake_5s.py          Download and aggregate CryptoLake trades to 5s bars
  prepare_cryptolake_5s.py           Build single-file NARX feature panels
  prepare_narx_chunks.py             Build memory-safe chunked feature panels
  train_narx.py                      Single-file trainer
  train_narx_chunks.py               Chunked trainer
  train_narx_multiseed_chunks.py     Multi-seed final retraining
  tune_narx_chunks.py                Optuna tuning on chunked data
  predict_15min.py                   Load checkpoint and predict on prepared data
  evaluate_15min_baselines_chunks.py Evaluate NARX vs persistence and EWMA
  plot_15min_forecasts_chunks.py     Plot actual vs predicted test forecasts
  explain_15min_shap_chunks.py       SHAP explanation script

models/
  narx_15min_multiseed_best.pt       Final trained model checkpoint
  multiseed_summary.json             Multi-seed training summary
  evaluation_15min_baselines.json    Final baseline comparison

outputs/
  plots/forecast_15min_test.png
  shap/shap_summary_bar.png
  shap/shap_summary_beeswarm.png
  shap/shap_feature_importance.csv
```

Raw CryptoLake data and prepared parquet chunks are intentionally not committed.

## Model Summary

Target:

```text
target_log_RV_next_15min
```

The model predicts log realized variance for the next 15 minutes. The variance forecast is obtained with:

```python
pred_RV_next_15min = exp(pred_log_RV_next_15min)
```

Final architecture and training settings:

```text
input_dim: 232 engineered features
n_d: 2 NARX lag inputs
hidden_dims: [177, 48, 154]
dropout: 0.08187182597169232
optimizer: AdamW
learning_rate: 0.0004988863519350896
loss: QLIKE
best_seed: 2
```

Final multi-seed test result:

```text
NARX test QLIKE: 0.294144
```

Baseline comparison on the same chunked test split:

```text
Persistence QLIKE: 2.859616
EWMA QLIKE:        2.858191
NARX QLIKE:        0.294144
```

Daily paired test against EWMA:

```text
t-stat: 60.5280
p-value: 0.000000
n_days: 240
```

## Model Inputs

The checkpoint stores the exact input columns:

```python
checkpoint["x_cols"]    # 232 engineered features
checkpoint["lag_cols"]  # 2 NARX lag features
checkpoint["hparams"]   # model architecture
```

Final NARX lag inputs:

```text
log_RV_previous_15min_lag_1
log_RV_previous_15min_lag_2
```

Engineered features include:

```text
5-second return and microstructure features
lagged 5-second microstructure features
rolling momentum windows: 15min, 30min, 1h, 3h, 6h, 1d, 1w
rolling realized volatility features
downside volatility features
volume, trade count, range, and illiquidity features
distance from rolling highs/lows
intraday and weekly seasonality features
holiday/weekend flags
```

## Setup

Use Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

If you only want to run inference from an already prepared parquet file, you mainly need:

```text
pandas
numpy
pyarrow
torch
```

## Quick Prediction

Use this when you already have a prepared parquet/csv with the same feature columns used during training.

```bash
python src/predict_15min.py \
  --checkpoint models/narx_15min_multiseed_best.pt \
  --input data/prepared/YOUR_PREPARED_FEATURES.parquet \
  --output outputs/predictions_15min.csv \
  --device cpu
```

On a CUDA machine:

```bash
python src/predict_15min.py \
  --checkpoint models/narx_15min_multiseed_best.pt \
  --input data/prepared/YOUR_PREPARED_FEATURES.parquet \
  --output outputs/predictions_15min.csv \
  --device cuda
```

Prediction output:

```text
timestamp
pred_log_RV_next_15min
pred_RV_next_15min
```

If the prepared file also contains `target_log_RV_next_15min`, the script includes actual target columns too.

## Preparing CryptoLake Data

Create `.env` locally from `.env.example` and add CryptoLake credentials. Do not commit `.env`.

Download 5-second BTC-USDT data:

```bash
python src/download_cryptolake_5s.py \
  --table trades \
  --exchange BINANCE \
  --symbol BTC-USDT \
  --start 2025-01-01 \
  --end 2026-08-11 \
  --output-dir data/raw/cryptolake_5s \
  --clear-cache-after-month
```

For large multi-year data, prepare chunked panels:

```bash
python src/prepare_narx_chunks.py \
  --input data/raw/cryptolake_5s \
  --output-dir data/prepared/chunks_2020_2026 \
  --start 2020-01-01 \
  --end 2026-08-11 \
  --freq 5s \
  --chunk-months 3 \
  --warmup-days 16
```

This writes a manifest similar to:

```text
data/prepared/chunks_2020_2026/btcusdt_5s_next_15min_narx_chunks_manifest.json
```

## Evaluate Model Against Baselines

```bash
python src/evaluate_15min_baselines_chunks.py \
  --manifest data/prepared/chunks_2020_2026/btcusdt_5s_next_15min_narx_chunks_manifest.json \
  --checkpoint models/narx_15min_multiseed_best.pt \
  --output models/evaluation_15min_baselines.json \
  --batch-size 65536 \
  --device cuda
```

This compares:

```text
Persistence
EWMA tuned on train data
NARX
```

using QLIKE on the unseen test split.

## Plot Forecasts

```bash
python src/plot_15min_forecasts_chunks.py \
  --manifest data/prepared/chunks_2020_2026/btcusdt_5s_next_15min_narx_chunks_manifest.json \
  --checkpoint models/narx_15min_multiseed_best.pt \
  --output outputs/plots/forecast_15min_test.png \
  --csv-output outputs/plots/forecast_15min_test_sample.csv \
  --batch-size 65536 \
  --max-points 50000 \
  --device cuda
```

The plot compares:

```text
Actual next 15-minute realized variance
NARX forecast
EWMA forecast
Persistence forecast
```

## SHAP Explanation

Start small because Kernel SHAP is slow on hundreds of features:

```bash
python src/explain_15min_shap_chunks.py \
  --manifest data/prepared/chunks_2020_2026/btcusdt_5s_next_15min_narx_chunks_manifest.json \
  --checkpoint models/narx_15min_multiseed_best.pt \
  --output-dir outputs/shap \
  --background-size 30 \
  --test-size 50 \
  --nsamples 200 \
  --device cuda
```

Outputs:

```text
outputs/shap/shap_summary_beeswarm.png
outputs/shap/shap_summary_bar.png
outputs/shap/shap_feature_importance.csv
```

Top SHAP features from the saved run were mostly realized-volatility state variables, including:

```text
log_RV_previous_15min
log_RV_previous_3h
log_RV_previous_1w
log_RV_previous_30min
log_RV_previous_1h
```

## Retraining

Optuna tuning:

```bash
python src/tune_narx_chunks.py \
  --manifest data/prepared/chunks_2020_2026/btcusdt_5s_next_15min_narx_chunks_manifest.json \
  --output-dir models \
  --study-name narx_15min_chunks_2024_2026 \
  --storage sqlite:///models/optuna_narx_15min_chunks_2024_2026.db \
  --tune-start 2024-01-01 \
  --tune-end 2026-08-11 \
  --n-trials 20 \
  --epochs 8 \
  --patience 3 \
  --device cuda
```

Final multi-seed retraining with the selected hyperparameters:

```bash
python src/train_narx_multiseed_chunks.py \
  --manifest data/prepared/chunks_2020_2026/btcusdt_5s_next_15min_narx_chunks_manifest.json \
  --output-dir models/multiseed_optuna_2020_2026 \
  --hidden-dims 177,48,154 \
  --n-d 2 \
  --batch-size 65536 \
  --epochs 50 \
  --patience 8 \
  --optimizer adamw \
  --lr 0.0004988863519350896 \
  --dropout 0.08187182597169232 \
  --weight-decay 0.0 \
  --seeds 0,1,2 \
  --device cuda
```

## Upload To GitHub

From this folder:

```bash
git init
git add .
git status
git commit -m "Initial NARX volatility forecast model"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/NARX-VolatilityForecast.git
git push -u origin main
```

If GitHub rejects the model file due to size in a future run, use Git LFS:

```bash
git lfs install
git lfs track "*.pt"
git add .gitattributes
git add models/narx_15min_multiseed_best.pt
git commit -m "Track model checkpoints with Git LFS"
```

The current checkpoint is small enough for normal GitHub upload.

## Notes

This project is for research and educational use. It is not financial advice. Volatility forecasts can fail during market regime shifts, outages, exchange microstructure changes, and extreme events.

