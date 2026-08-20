from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from train_narx import (
    DEFAULT_LAG_SOURCE,
    TARGET_COL,
    ForecastNet,
    NarxDataset,
    choose_device,
    choose_lag_cols,
    clamp_log_rv,
    make_loss_fn,
    make_optimizer,
    parse_hidden_dims,
    read_feature_cols,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def load_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if "chunks" not in manifest or not manifest["chunks"]:
        raise ValueError(f"No chunks found in manifest: {path}")
    return manifest


def split_chunk_ranges(
    chunks: list[dict],
    train_frac: float,
    val_frac: float,
) -> list[dict]:
    total_rows = sum(int(chunk["rows"]) for chunk in chunks)
    train_end = int(total_rows * train_frac)
    val_end = int(total_rows * (train_frac + val_frac))

    ranges = []
    cursor = 0
    for chunk in chunks:
        rows = int(chunk["rows"])
        start = cursor
        end = cursor + rows
        ranges.append(
            {
                **chunk,
                "global_start": start,
                "global_end": end,
                "train_slice": (0, min(rows, train_end - start)) if start < train_end else None,
                "val_slice": (
                    max(0, train_end - start),
                    min(rows, val_end - start),
                )
                if start < val_end and end > train_end
                else None,
                "test_slice": (max(0, val_end - start), rows) if end > val_end else None,
            }
        )
        cursor = end
    return ranges


def slice_len(value: tuple[int, int] | None) -> int:
    value = nonempty_slice(value)
    if value is None:
        return 0
    start, end = value
    return end - start


def nonempty_slice(value: tuple[int, int] | None) -> tuple[int, int] | None:
    if value is None:
        return None
    start, end = value
    if end <= start:
        return None
    return start, end


def assert_columns(frame: pd.DataFrame, columns: list[str], path: Path) -> None:
    missing = [col for col in columns if col not in frame.columns]
    if missing:
        raise KeyError(f"{path} is missing columns: {missing[:10]}")


def make_loader(
    frame: pd.DataFrame,
    row_slice: tuple[int, int],
    x_cols: list[str],
    lag_cols: list[str],
    target_col: str,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    start, end = row_slice
    sliced = frame.iloc[start:end].reset_index(drop=True)
    data = NarxDataset(sliced, x_cols, lag_cols, target_col)
    drop_last = shuffle and len(data) % batch_size == 1
    return DataLoader(data, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)


def train_epoch_from_chunks(
    model: ForecastNet,
    ranges: list[dict],
    x_cols: list[str],
    lag_cols: list[str],
    target_col: str,
    optimizer: torch.optim.Optimizer,
    loss_fn,
    device: torch.device,
    batch_size: int,
    max_grad_norm: float,
    epoch: int,
) -> float:
    model.train()
    total_loss = 0.0
    total_rows = 0
    train_ranges = [item for item in ranges if nonempty_slice(item["train_slice"]) is not None]
    random.shuffle(train_ranges)

    for i, item in enumerate(train_ranges, start=1):
        path = Path(item["path"])
        row_slice = nonempty_slice(item["train_slice"])
        if row_slice is None:
            continue
        print(
            f"epoch={epoch:03d} train_chunk={i}/{len(train_ranges)} "
            f"path={path.name} rows={row_slice[1] - row_slice[0]:,}",
            flush=True,
        )
        frame = read_frame(path)
        assert_columns(frame, [*x_cols, *lag_cols, target_col], path)
        loader = make_loader(frame, row_slice, x_cols, lag_cols, target_col, batch_size, shuffle=True)

        for x, lags, y in loader:
            x = x.to(device, non_blocking=True)
            lags = lags.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x, lags), y)
            loss.backward()
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            optimizer.step()

            total_loss += float(loss.item()) * len(y)
            total_rows += len(y)

        del frame, loader

    return total_loss / max(total_rows, 1)


@torch.no_grad()
def evaluate_from_chunks(
    model: ForecastNet,
    ranges: list[dict],
    split_name: str,
    x_cols: list[str],
    lag_cols: list[str],
    target_col: str,
    device: torch.device,
    batch_size: int,
) -> dict[str, float]:
    model.eval()
    total_rows = 0
    sum_sq_error = 0.0
    sum_abs_error = 0.0
    sum_qlike = 0.0
    split_key = f"{split_name}_slice"
    split_ranges = [item for item in ranges if nonempty_slice(item[split_key]) is not None]

    for i, item in enumerate(split_ranges, start=1):
        path = Path(item["path"])
        row_slice = nonempty_slice(item[split_key])
        if row_slice is None:
            continue
        print(
            f"eval_{split_name}_chunk={i}/{len(split_ranges)} "
            f"path={path.name} rows={row_slice[1] - row_slice[0]:,}",
            flush=True,
        )
        frame = read_frame(path)
        assert_columns(frame, [*x_cols, *lag_cols, target_col], path)
        loader = make_loader(frame, row_slice, x_cols, lag_cols, target_col, batch_size, shuffle=False)

        for x, lags, y in loader:
            pred = clamp_log_rv(model(x.to(device), lags.to(device))).cpu().numpy()
            true = y.numpy()
            error = pred - true
            pred_rv = np.exp(pred)
            true_rv = np.exp(true)
            ratio = true_rv / np.clip(pred_rv, 1e-12, None)
            qlike = ratio - np.log(np.clip(ratio, 1e-12, None)) - 1.0

            total_rows += len(true)
            sum_sq_error += float(np.sum(error**2))
            sum_abs_error += float(np.sum(np.abs(error)))
            sum_qlike += float(np.sum(qlike))

        del frame, loader

    mse = sum_sq_error / max(total_rows, 1)
    return {
        "rows": float(total_rows),
        "mse": mse,
        "rmse": math.sqrt(mse),
        "mae": sum_abs_error / max(total_rows, 1),
        "qlike": sum_qlike / max(total_rows, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NARX from prepared chunk parquet files.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--features", type=Path, default=None)
    parser.add_argument("--target-col", default=TARGET_COL)
    parser.add_argument("--lag-source", default=DEFAULT_LAG_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--hidden-dims", default="256,128,64")
    parser.add_argument("--dropout", default=0.1, type=float)
    parser.add_argument("--batch-size", default=32768, type=int)
    parser.add_argument("--n-d", default=None, type=int, help="Use only the first N log-RV lag columns.")
    parser.add_argument("--eval-batch-size", default=None, type=int)
    parser.add_argument("--epochs", default=50, type=int)
    parser.add_argument("--loss", default="qlike", choices=("qlike", "mse"))
    parser.add_argument("--optimizer", default="adamw", choices=("sgd", "adamw"))
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--momentum", default=0.9, type=float)
    parser.add_argument("--weight-decay", default=1e-4, type=float)
    parser.add_argument("--max-grad-norm", default=1.0, type=float)
    parser.add_argument("--patience", default=8, type=int)
    parser.add_argument("--train-frac", default=0.8, type=float)
    parser.add_argument("--val-frac", default=0.1, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--run-name", default="narx_15min_chunks")
    args = parser.parse_args()

    set_seed(args.seed)
    device = choose_device(args.device)
    eval_batch_size = args.eval_batch_size or args.batch_size
    manifest = load_manifest(args.manifest)
    ranges = split_chunk_ranges(manifest["chunks"], args.train_frac, args.val_frac)

    first_chunk = Path(manifest["chunks"][0]["path"])
    feature_path = args.features or first_chunk.with_suffix(first_chunk.suffix + ".features.txt")
    feature_cols = read_feature_cols(feature_path)
    available_lag_cols = choose_lag_cols(feature_cols, args.lag_source)
    if not available_lag_cols:
        raise ValueError(f"No log-RV lag columns found in {feature_path}")
    lag_cols = available_lag_cols[: args.n_d] if args.n_d else available_lag_cols
    x_cols = [col for col in feature_cols if col not in set(available_lag_cols)]

    train_rows = sum(slice_len(item["train_slice"]) for item in ranges)
    val_rows = sum(slice_len(item["val_slice"]) for item in ranges)
    test_rows = sum(slice_len(item["test_slice"]) for item in ranges)

    hparams = {
        "input_dim": len(x_cols),
        "n_d": len(lag_cols),
        "hidden_dims": parse_hidden_dims(args.hidden_dims),
        "dropout": args.dropout,
        "optimizer": args.optimizer,
        "lr": args.lr,
        "momentum": args.momentum,
        "weight_decay": args.weight_decay,
        "max_grad_norm": args.max_grad_norm,
        "loss": args.loss,
    }
    model = ForecastNet(hparams).to(device)
    optimizer = make_optimizer(model, args.optimizer, args.lr, args.weight_decay, args.momentum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = make_loss_fn(args.loss)

    print(f"device={device}", flush=True)
    print(f"chunks={len(manifest['chunks'])}", flush=True)
    print(f"train_rows={train_rows:,} val_rows={val_rows:,} test_rows={test_rows:,}", flush=True)
    print(f"x_features={len(x_cols)} rv_lags={len(lag_cols)} target={args.target_col}", flush=True)
    print(f"loss={args.loss} optimizer={args.optimizer}", flush=True)

    best_state = None
    best_val_loss = float("inf")
    bad_epochs = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch_from_chunks(
            model,
            ranges,
            x_cols,
            lag_cols,
            args.target_col,
            optimizer,
            loss_fn,
            device,
            args.batch_size,
            args.max_grad_norm,
            epoch,
        )
        scheduler.step()
        val_metrics = evaluate_from_chunks(
            model,
            ranges,
            "val",
            x_cols,
            lag_cols,
            args.target_col,
            device,
            eval_batch_size,
        )
        val_loss = val_metrics["qlike"] if args.loss == "qlike" else val_metrics["mse"]
        current_lr = float(scheduler.get_last_lr()[0])
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_mse": val_metrics["mse"],
                "val_rmse": val_metrics["rmse"],
                "val_mae": val_metrics["mae"],
                "val_qlike": val_metrics["qlike"],
                "early_stop_metric": val_loss,
                "lr": current_lr,
            }
        )

        print(
            f"epoch={epoch:03d} train_{args.loss}={train_loss:.6f} "
            f"val_mse={val_metrics['mse']:.6f} val_qlike={val_metrics['qlike']:.6f} "
            f"lr={current_lr:.8f}",
            flush=True,
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early_stop_epoch={epoch}", flush=True)
                break

    if best_state is None:
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    test_metrics = evaluate_from_chunks(
        model,
        ranges,
        "test",
        x_cols,
        lag_cols,
        args.target_col,
        device,
        eval_batch_size,
    )
    print(
        f"test mse={test_metrics['mse']:.6f} rmse={test_metrics['rmse']:.6f} "
        f"mae={test_metrics['mae']:.6f} qlike={test_metrics['qlike']:.6f}",
        flush=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "narx_15min_chunks.pt"
    metrics_path = args.output_dir / "narx_15min_chunks_metrics.json"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "hparams": hparams,
            "x_cols": x_cols,
            "lag_cols": lag_cols,
            "target_col": args.target_col,
            "manifest": str(args.manifest),
            "loss": args.loss,
        },
        checkpoint_path,
    )
    metrics_path.write_text(
        json.dumps(
            {
                "checkpoint": str(checkpoint_path),
                "manifest": str(args.manifest),
                "features": str(feature_path),
                "hparams": hparams,
                "train_rows": train_rows,
                "val_rows": val_rows,
                "test_rows": test_rows,
                "history": history,
                "test_metrics": test_metrics,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"checkpoint={checkpoint_path}", flush=True)
    print(f"metrics={metrics_path}", flush=True)


if __name__ == "__main__":
    main()
