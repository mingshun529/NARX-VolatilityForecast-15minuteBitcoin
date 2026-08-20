from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from evaluate_15min_baselines_chunks import (
    collect_split_arrays,
    ewma_variance_next,
    predict_model_on_split,
    qlike_loss_np,
    tune_ewma_lambda,
)
from train_narx import ForecastNet, choose_device
from train_narx_chunks import load_manifest, split_chunk_ranges


def downsample(frame: pd.DataFrame, max_points: int) -> pd.DataFrame:
    if max_points <= 0 or len(frame) <= max_points:
        return frame
    idx = np.linspace(0, len(frame) - 1, max_points).astype(int)
    return frame.iloc[idx].copy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 15-minute NARX test forecasts against EWMA and persistence.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("models/forecast_plots/forecast_15min_test.png"))
    parser.add_argument("--csv-output", type=Path, default=None)
    parser.add_argument("--target-col", default=None)
    parser.add_argument("--current-log-rv-col", default=None)
    parser.add_argument("--batch-size", default=65536, type=int)
    parser.add_argument("--train-frac", default=0.8, type=float)
    parser.add_argument("--val-frac", default=0.1, type=float)
    parser.add_argument("--ewma-grid-size", default=100, type=int)
    parser.add_argument("--ewma-min-lambda", default=0.30, type=float)
    parser.add_argument("--ewma-max-lambda", default=0.999, type=float)
    parser.add_argument("--max-points", default=50000, type=int)
    parser.add_argument("--skip-first", default=0, type=int)
    parser.add_argument("--y-scale", default="linear", choices=("linear", "log"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = choose_device(args.device)
    manifest = load_manifest(args.manifest)
    ranges = split_chunk_ranges(manifest["chunks"], args.train_frac, args.val_frac)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    hparams = checkpoint["hparams"]
    x_cols = checkpoint["x_cols"]
    lag_cols = checkpoint["lag_cols"]
    target_col = args.target_col or checkpoint.get("target_col") or "target_log_RV_next_15min"
    current_log_rv_col = args.current_log_rv_col or lag_cols[0]

    model = ForecastNet(hparams).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    print(f"device={device}", flush=True)
    print(f"target={target_col}", flush=True)
    print(f"current_log_rv_col={current_log_rv_col}", flush=True)

    train = collect_split_arrays(ranges, "train", current_log_rv_col, target_col)
    val = collect_split_arrays(ranges, "val", current_log_rv_col, target_col)
    test = collect_split_arrays(ranges, "test", current_log_rv_col, target_col)

    best_lam, _ = tune_ewma_lambda(
        train["current_rv"],
        train["target_rv"],
        args.ewma_grid_size,
        args.ewma_min_lambda,
        args.ewma_max_lambda,
    )
    history_rv = np.concatenate([train["current_rv"], val["current_rv"], test["current_rv"]])
    ewma_all = ewma_variance_next(history_rv, best_lam)
    test_start = len(train["current_rv"]) + len(val["current_rv"])
    ewma_test = ewma_all[test_start:]
    persistence_test = test["current_rv"]
    model_test = predict_model_on_split(
        model,
        ranges,
        "test",
        x_cols,
        lag_cols,
        target_col,
        device,
        args.batch_size,
    )

    plot_data = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(test["timestamp"]),
            "actual_rv": test["target_rv"],
            "narx": model_test,
            "ewma": ewma_test,
            "persistence": persistence_test,
        }
    )
    if args.skip_first > 0:
        plot_data = plot_data.iloc[args.skip_first:].reset_index(drop=True)

    qlikes = {
        "persistence": qlike_loss_np(plot_data["actual_rv"], plot_data["persistence"]),
        "ewma": qlike_loss_np(plot_data["actual_rv"], plot_data["ewma"]),
        "narx": qlike_loss_np(plot_data["actual_rv"], plot_data["narx"]),
    }

    if args.csv_output is not None:
        args.csv_output.parent.mkdir(parents=True, exist_ok=True)
        downsample(plot_data, args.max_points).to_csv(args.csv_output, index=False)
        print(f"csv_saved={args.csv_output}", flush=True)

    shown = downsample(plot_data, args.max_points)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 7))
    ax.plot(shown["timestamp"], shown["actual_rv"], label="Actual 15m RV", alpha=0.45, linewidth=1.0)
    ax.plot(shown["timestamp"], shown["narx"], label="NARX", alpha=0.85, linewidth=1.2)
    ax.plot(shown["timestamp"], shown["ewma"], label=f"EWMA lambda={best_lam:.3f}", alpha=0.75, linewidth=1.0, linestyle="--")
    ax.plot(shown["timestamp"], shown["persistence"], label="Persistence", alpha=0.45, linewidth=0.8, linestyle=":")
    ax.set_title("BTC 15-minute realized variance forecast, test period")
    ax.set_xlabel("Date")
    ax.set_ylabel("Realized variance")
    ax.set_yscale(args.y_scale)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(args.output, dpi=160)
    plt.close(fig)

    print(f"rows_total={len(plot_data):,} rows_plotted={len(shown):,}", flush=True)
    print(f"Persistence QLIKE (plotted period): {qlikes['persistence']:.6f}", flush=True)
    print(f"EWMA QLIKE (plotted period): {qlikes['ewma']:.6f}", flush=True)
    print(f"NARX QLIKE (plotted period): {qlikes['narx']:.6f}", flush=True)
    print(f"plot_saved={args.output}", flush=True)


if __name__ == "__main__":
    main()
