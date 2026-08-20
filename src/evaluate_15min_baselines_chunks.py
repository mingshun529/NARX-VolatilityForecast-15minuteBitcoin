from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train_narx import ForecastNet, NarxDataset, choose_device, clamp_log_rv
from train_narx_chunks import (
    assert_columns,
    load_manifest,
    nonempty_slice,
    read_frame,
    slice_len,
    split_chunk_ranges,
)


def qlike_loss_np(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> float:
    y = np.maximum(np.asarray(y_true, dtype=float), eps)
    h = np.maximum(np.asarray(y_pred, dtype=float), eps)
    ratio = y / h
    return float(np.mean(ratio - np.log(np.maximum(ratio, eps)) - 1.0))


def qlike_values_np(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    y = np.maximum(np.asarray(y_true, dtype=float), eps)
    h = np.maximum(np.asarray(y_pred, dtype=float), eps)
    ratio = y / h
    return ratio - np.log(np.maximum(ratio, eps)) - 1.0


def ewma_variance_next(rv: np.ndarray, lam: float) -> np.ndarray:
    alpha = 1.0 - lam
    return pd.Series(np.asarray(rv, dtype=float)).ewm(alpha=alpha, adjust=False).mean().to_numpy()


def tune_ewma_lambda(
    rv_train: np.ndarray,
    target_train: np.ndarray,
    grid_size: int,
    min_lambda: float,
    max_lambda: float,
) -> tuple[float, list[dict[str, float]]]:
    lam_grid = np.linspace(min_lambda, max_lambda, grid_size)
    losses = []
    for lam in lam_grid:
        forecast = ewma_variance_next(rv_train, float(lam))
        losses.append(qlike_loss_np(target_train, forecast))

    best_idx = int(np.argmin(losses))
    return float(lam_grid[best_idx]), [
        {"lambda": float(lam), "train_qlike": float(loss)}
        for lam, loss in zip(lam_grid, losses)
    ]


def frame_slice(frame: pd.DataFrame, row_slice: tuple[int, int]) -> pd.DataFrame:
    start, end = row_slice
    return frame.iloc[start:end].reset_index(drop=True)


def timestamps_from_frame(frame: pd.DataFrame) -> pd.Series:
    if "timestamp" in frame.columns:
        return pd.to_datetime(frame["timestamp"], utc=True)
    if isinstance(frame.index, pd.DatetimeIndex):
        return pd.Series(frame.index, index=frame.index).reset_index(drop=True)
    return pd.Series(pd.RangeIndex(len(frame)))


def collect_split_arrays(
    ranges: list[dict],
    split_name: str,
    current_log_rv_col: str,
    target_col: str,
) -> dict[str, np.ndarray]:
    split_key = f"{split_name}_slice"
    timestamps = []
    current_rv = []
    target_rv = []
    split_ranges = [item for item in ranges if nonempty_slice(item[split_key]) is not None]

    for i, item in enumerate(split_ranges, start=1):
        path = Path(item["path"])
        row_slice = nonempty_slice(item[split_key])
        if row_slice is None:
            continue
        print(
            f"collect_{split_name}_chunk={i}/{len(split_ranges)} "
            f"path={path.name} rows={row_slice[1] - row_slice[0]:,}",
            flush=True,
        )
        frame = read_frame(path)
        assert_columns(frame, [current_log_rv_col, target_col], path)
        sliced = frame_slice(frame, row_slice)
        timestamps.append(timestamps_from_frame(sliced))
        current_rv.append(np.exp(sliced[current_log_rv_col].to_numpy(dtype=float)))
        target_rv.append(np.exp(sliced[target_col].to_numpy(dtype=float)))

        del frame, sliced

    return {
        "timestamp": pd.concat(timestamps, ignore_index=True).to_numpy() if timestamps else np.array([]),
        "current_rv": np.concatenate(current_rv) if current_rv else np.array([], dtype=float),
        "target_rv": np.concatenate(target_rv) if target_rv else np.array([], dtype=float),
    }


@torch.no_grad()
def predict_model_on_split(
    model: ForecastNet,
    ranges: list[dict],
    split_name: str,
    x_cols: list[str],
    lag_cols: list[str],
    target_col: str,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    preds = []
    split_key = f"{split_name}_slice"
    split_ranges = [item for item in ranges if nonempty_slice(item[split_key]) is not None]

    for i, item in enumerate(split_ranges, start=1):
        path = Path(item["path"])
        row_slice = nonempty_slice(item[split_key])
        if row_slice is None:
            continue
        print(
            f"predict_{split_name}_chunk={i}/{len(split_ranges)} "
            f"path={path.name} rows={row_slice[1] - row_slice[0]:,}",
            flush=True,
        )
        frame = read_frame(path)
        assert_columns(frame, [*x_cols, *lag_cols, target_col], path)
        sliced = frame_slice(frame, row_slice)
        loader = DataLoader(
            NarxDataset(sliced, x_cols, lag_cols, target_col),
            batch_size=batch_size,
            shuffle=False,
        )
        for x, lags, _ in loader:
            pred_log_rv = clamp_log_rv(model(x.to(device), lags.to(device)))
            preds.append(np.exp(pred_log_rv.cpu().numpy()))

        del frame, sliced, loader

    return np.concatenate(preds) if preds else np.array([], dtype=float)


def paired_daily_ttest(timestamps: np.ndarray, baseline_loss: np.ndarray, model_loss: np.ndarray) -> dict[str, float]:
    diff = baseline_loss - model_loss
    daily = pd.DataFrame({"timestamp": pd.to_datetime(timestamps), "d": diff})
    daily["date"] = daily["timestamp"].dt.date
    daily_diff = daily.groupby("date")["d"].mean()
    n_days = int(len(daily_diff))
    mean_diff = float(daily_diff.mean()) if n_days else float("nan")

    if n_days < 2:
        return {
            "n_days": n_days,
            "mean_daily_diff": mean_diff,
            "t_stat": float("nan"),
            "p_value": float("nan"),
        }

    std = float(daily_diff.std(ddof=1))
    t_stat = mean_diff / (std / math.sqrt(n_days)) if std > 0 else float("inf")
    try:
        from scipy import stats

        p_value = float(stats.ttest_1samp(daily_diff, popmean=0.0).pvalue)
    except Exception:
        p_value = float(math.erfc(abs(t_stat) / math.sqrt(2.0)))

    return {
        "n_days": n_days,
        "mean_daily_diff": mean_diff,
        "t_stat": float(t_stat),
        "p_value": p_value,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained 15-minute NARX checkpoint against baselines.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("models/evaluation_15min_baselines.json"))
    parser.add_argument("--target-col", default=None)
    parser.add_argument("--current-log-rv-col", default=None)
    parser.add_argument("--batch-size", default=65536, type=int)
    parser.add_argument("--train-frac", default=0.8, type=float)
    parser.add_argument("--val-frac", default=0.1, type=float)
    parser.add_argument("--ewma-grid-size", default=100, type=int)
    parser.add_argument("--ewma-min-lambda", default=0.30, type=float)
    parser.add_argument("--ewma-max-lambda", default=0.999, type=float)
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

    train_rows = sum(slice_len(item["train_slice"]) for item in ranges)
    val_rows = sum(slice_len(item["val_slice"]) for item in ranges)
    test_rows = sum(slice_len(item["test_slice"]) for item in ranges)
    print(f"device={device}", flush=True)
    print(f"train_rows={train_rows:,} val_rows={val_rows:,} test_rows={test_rows:,}", flush=True)
    print(f"x_features={len(x_cols)} rv_lags={len(lag_cols)} target={target_col}", flush=True)
    print(f"current_log_rv_col={current_log_rv_col}", flush=True)

    train = collect_split_arrays(ranges, "train", current_log_rv_col, target_col)
    val = collect_split_arrays(ranges, "val", current_log_rv_col, target_col)
    test = collect_split_arrays(ranges, "test", current_log_rv_col, target_col)

    best_lam, ewma_grid = tune_ewma_lambda(
        train["current_rv"],
        train["target_rv"],
        args.ewma_grid_size,
        args.ewma_min_lambda,
        args.ewma_max_lambda,
    )
    print(f"best_ewma_lambda={best_lam:.6f}", flush=True)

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

    if not (len(test["target_rv"]) == len(persistence_test) == len(ewma_test) == len(model_test)):
        raise ValueError(
            "Prediction lengths do not match: "
            f"target={len(test['target_rv'])} persistence={len(persistence_test)} "
            f"ewma={len(ewma_test)} model={len(model_test)}"
        )

    persistence_qlike = qlike_loss_np(test["target_rv"], persistence_test)
    ewma_qlike = qlike_loss_np(test["target_rv"], ewma_test)
    model_qlike = qlike_loss_np(test["target_rv"], model_test)
    ttest_vs_ewma = paired_daily_ttest(
        test["timestamp"],
        qlike_values_np(test["target_rv"], ewma_test),
        qlike_values_np(test["target_rv"], model_test),
    )
    ttest_vs_persistence = paired_daily_ttest(
        test["timestamp"],
        qlike_values_np(test["target_rv"], persistence_test),
        qlike_values_np(test["target_rv"], model_test),
    )

    result = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "target_col": target_col,
        "current_log_rv_col": current_log_rv_col,
        "rows": {
            "train": int(len(train["target_rv"])),
            "val": int(len(val["target_rv"])),
            "test": int(len(test["target_rv"])),
        },
        "ewma": {
            "best_lambda": best_lam,
            "grid_size": args.ewma_grid_size,
            "grid": ewma_grid,
        },
        "test_qlike": {
            "persistence": persistence_qlike,
            "ewma": ewma_qlike,
            "narx": model_qlike,
        },
        "daily_ttest": {
            "ewma_minus_narx": ttest_vs_ewma,
            "persistence_minus_narx": ttest_vs_persistence,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"Persistence QLIKE (test): {persistence_qlike:.6f}", flush=True)
    print(f"EWMA tuned lambda: {best_lam:.6f}", flush=True)
    print(f"EWMA QLIKE (test): {ewma_qlike:.6f}", flush=True)
    print(f"NARX QLIKE (test): {model_qlike:.6f}", flush=True)
    print(
        "t-stat vs EWMA (test): "
        f"{ttest_vs_ewma['t_stat']:.4f}, p-value: {ttest_vs_ewma['p_value']:.6f}, "
        f"n_days={ttest_vs_ewma['n_days']}",
        flush=True,
    )
    print(f"saved={args.output}", flush=True)


if __name__ == "__main__":
    main()
