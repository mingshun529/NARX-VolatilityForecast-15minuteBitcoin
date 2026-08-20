from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import torch

from train_narx import DEFAULT_LAG_SOURCE, TARGET_COL, ForecastNet, choose_device, choose_lag_cols, read_feature_cols
from train_narx_chunks import (
    evaluate_from_chunks,
    load_manifest,
    split_chunk_ranges,
    train_epoch_from_chunks,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def filter_chunks_by_date(
    chunks: list[dict],
    start: str | None,
    end: str | None,
) -> list[dict]:
    start_ts = pd.Timestamp(start) if start else pd.Timestamp.min
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.max
    selected = []
    for chunk in chunks:
        chunk_start = pd.Timestamp(chunk["chunk_start"])
        chunk_end = pd.Timestamp(chunk["chunk_end"])
        if chunk_start < end_ts and chunk_end > start_ts:
            selected.append(chunk)
    if not selected:
        raise ValueError("No chunks selected by --tune-start/--tune-end")
    return selected


def suggest_hparams(
    trial: optuna.Trial,
    input_dim: int,
    max_n_d: int,
    epochs: int,
    patience: int,
    loss_name: str,
    max_grad_norm: float,
) -> dict:
    n_layers = trial.suggest_int("n_layers", 1, 4)
    hidden_dims = [
        trial.suggest_int(f"hidden_dim_{i}", 32, 512, log=True)
        for i in range(n_layers)
    ]
    optimizer = trial.suggest_categorical("optimizer", ["adamw", "sgd"])
    momentum = trial.suggest_float("momentum", 0.8, 0.99) if optimizer == "sgd" else 0.9

    return {
        "input_dim": input_dim,
        "hidden_dims": hidden_dims,
        "dropout": trial.suggest_float("dropout", 0.0, 0.4),
        "lr": trial.suggest_float("lr", 1e-5, 3e-3, log=True),
        "momentum": momentum,
        "weight_decay": trial.suggest_categorical("weight_decay", [0.0, 1e-5, 1e-4, 1e-3]),
        "batch_size": trial.suggest_categorical("batch_size", [32768, 65536, 131072]),
        "n_d": trial.suggest_int("n_d", 1, max_n_d),
        "epochs": epochs,
        "patience": patience,
        "optimizer": optimizer,
        "loss": loss_name,
        "max_grad_norm": max_grad_norm,
    }


def objective(
    trial: optuna.Trial,
    ranges: list[dict],
    base_x_cols: list[str],
    available_lag_cols: list[str],
    target_col: str,
    device: torch.device,
    args: argparse.Namespace,
) -> float:
    set_seed(args.seed + trial.number)
    hparams = suggest_hparams(
        trial,
        input_dim=len(base_x_cols),
        max_n_d=len(available_lag_cols),
        epochs=args.epochs,
        patience=args.patience,
        loss_name=args.loss,
        max_grad_norm=args.max_grad_norm,
    )
    lag_cols = available_lag_cols[: hparams["n_d"]]
    model = ForecastNet(hparams).to(device)
    if hparams["optimizer"] == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=hparams["lr"], weight_decay=hparams["weight_decay"])
    else:
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=hparams["lr"],
            momentum=hparams["momentum"],
            weight_decay=hparams["weight_decay"],
            nesterov=True,
        )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=hparams["epochs"])

    from train_narx import make_loss_fn

    loss_fn = make_loss_fn(args.loss)
    best_val_loss = float("inf")
    bad_epochs = 0
    history = []

    for epoch in range(1, hparams["epochs"] + 1):
        train_loss = train_epoch_from_chunks(
            model,
            ranges,
            base_x_cols,
            lag_cols,
            target_col,
            optimizer,
            loss_fn,
            device,
            hparams["batch_size"],
            args.max_grad_norm,
            epoch,
        )
        scheduler.step()
        val_metrics = evaluate_from_chunks(
            model,
            ranges,
            "val",
            base_x_cols,
            lag_cols,
            target_col,
            device,
            hparams["batch_size"],
        )
        val_loss = val_metrics["qlike"] if args.loss == "qlike" else val_metrics["mse"]
        if math.isnan(val_loss) or math.isinf(val_loss):
            raise optuna.exceptions.TrialPruned()

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_mse": val_metrics["mse"],
                "val_qlike": val_metrics["qlike"],
                "val_loss": val_loss,
            }
        )
        trial.report(val_loss, epoch)
        print(
            f"trial={trial.number} epoch={epoch:03d} train_{args.loss}={train_loss:.6f} "
            f"val_qlike={val_metrics['qlike']:.6f}",
            flush=True,
        )

        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= hparams["patience"]:
                break

    trial.set_user_attr("hidden_dims", hparams["hidden_dims"])
    trial.set_user_attr("lag_cols", lag_cols)
    trial.set_user_attr("history", history)
    trial.set_user_attr("best_val_loss", best_val_loss)
    return float(best_val_loss)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune NARX hyperparameters from chunk parquet files.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--features", type=Path, default=None)
    parser.add_argument("--target-col", default=TARGET_COL)
    parser.add_argument("--lag-source", default=DEFAULT_LAG_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--study-name", default="narx_15min_chunks")
    parser.add_argument("--storage", default="sqlite:///models/optuna_narx_15min_chunks.db")
    parser.add_argument("--n-trials", default=20, type=int)
    parser.add_argument("--epochs", default=8, type=int)
    parser.add_argument("--patience", default=3, type=int)
    parser.add_argument("--train-frac", default=0.8, type=float)
    parser.add_argument("--val-frac", default=0.1, type=float)
    parser.add_argument("--tune-start", default="2024-01-01")
    parser.add_argument("--tune-end", default="2026-08-11")
    parser.add_argument("--loss", default="qlike", choices=("qlike", "mse"))
    parser.add_argument("--max-grad-norm", default=1.0, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    set_seed(args.seed)
    device = choose_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_manifest(args.manifest)
    selected_chunks = filter_chunks_by_date(manifest["chunks"], args.tune_start, args.tune_end)
    ranges = split_chunk_ranges(selected_chunks, args.train_frac, args.val_frac)

    first_chunk = Path(selected_chunks[0]["path"])
    feature_path = args.features or first_chunk.with_suffix(first_chunk.suffix + ".features.txt")
    feature_cols = read_feature_cols(feature_path)
    available_lag_cols = choose_lag_cols(feature_cols, args.lag_source)
    if not available_lag_cols:
        raise ValueError(f"No log-RV lag columns found in {feature_path}")
    base_x_cols = [col for col in feature_cols if col not in set(available_lag_cols)]

    print(f"device={device}", flush=True)
    print(f"selected_chunks={len(selected_chunks)} tune_start={args.tune_start} tune_end={args.tune_end}", flush=True)
    print(f"x_features={len(base_x_cols)} available_lags={len(available_lag_cols)}", flush=True)

    study = optuna.create_study(
        direction="minimize",
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2),
    )
    study.optimize(
        lambda trial: objective(
            trial,
            ranges,
            base_x_cols,
            available_lag_cols,
            args.target_col,
            device,
            args,
        ),
        n_trials=args.n_trials,
    )

    best_trial = study.best_trial
    best_output = {
        "best_value": study.best_value,
        "best_params": dict(best_trial.params),
        "best_hidden_dims": best_trial.user_attrs.get("hidden_dims"),
        "best_lag_cols": best_trial.user_attrs.get("lag_cols"),
        "best_history": best_trial.user_attrs.get("history"),
        "study_name": args.study_name,
        "storage": args.storage,
        "manifest": str(args.manifest),
        "feature_path": str(feature_path),
        "tune_start": args.tune_start,
        "tune_end": args.tune_end,
        "loss": args.loss,
        "max_grad_norm": args.max_grad_norm,
    }
    output_path = args.output_dir / "optuna_15min_chunks_best.json"
    output_path.write_text(json.dumps(best_output, indent=2) + "\n", encoding="utf-8")
    print("Best hyperparameters:", best_output["best_params"], flush=True)
    print("Best validation loss:", study.best_value, flush=True)
    print(f"saved={output_path}", flush=True)


if __name__ == "__main__":
    main()
