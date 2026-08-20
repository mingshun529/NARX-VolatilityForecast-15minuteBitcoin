from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import optuna
import torch

from train_narx import (
    DEFAULT_LAG_SOURCE,
    TARGET_COL,
    ForecastNet,
    assert_columns,
    choose_device,
    choose_lag_cols,
    make_loaders,
    make_tb_logger,
    metrics_from_predictions,
    predict,
    read_feature_cols,
    read_frame,
    set_seed,
    split_path,
    train_model,
)


def suggest_hparams(
    trial: optuna.Trial,
    input_dim: int,
    max_n_d: int,
    epochs: int,
    patience: int,
    optimizer_name: str,
    loss_name: str,
    max_grad_norm: float,
) -> dict:
    n_layers = trial.suggest_int("n_layers", 1, 5)
    hidden_dims = [
        trial.suggest_int(f"hidden_dim_{i}", 4, 1024, log=True)
        for i in range(n_layers)
    ]

    return {
        "input_dim": input_dim,
        "hidden_dims": hidden_dims,
        "dropout": trial.suggest_float("dropout", 0.0, 0.5),
        "lr": trial.suggest_float("lr", 1e-4, 0.1, log=True),
        "momentum": trial.suggest_float("momentum", 0.8, 0.99),
        "weight_decay": trial.suggest_categorical(
            "weight_decay",
            [0.0, 1e-5, 1e-4, 1e-3, 1e-2],
        ),
        "epochs": epochs,
        "patience": patience,
        "batch_size": trial.suggest_categorical(
            "batch_size",
            [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536],
        ),
        "n_d": trial.suggest_int("n_d", 1, max_n_d),
        "optimizer": optimizer_name,
        "loss": loss_name,
        "max_grad_norm": max_grad_norm,
    }


def objective(
    trial: optuna.Trial,
    train_frame,
    val_frame,
    test_frame,
    base_x_cols: list[str],
    available_lag_cols: list[str],
    target_col: str,
    device: torch.device,
    tb_logdir: Path | None,
    args: argparse.Namespace,
) -> float:
    hparams = suggest_hparams(
        trial,
        input_dim=len(base_x_cols),
        max_n_d=len(available_lag_cols),
        epochs=args.epochs,
        patience=args.patience,
        optimizer_name=args.optimizer,
        loss_name=args.loss,
        max_grad_norm=args.max_grad_norm,
    )
    lag_cols = available_lag_cols[: hparams["n_d"]]

    train_loader, val_loader, _ = make_loaders(
        train_frame,
        val_frame,
        test_frame,
        base_x_cols,
        lag_cols,
        target_col,
        hparams["batch_size"],
    )

    set_seed(args.seed + trial.number)
    model = ForecastNet(hparams).to(device)
    trial_logdir = tb_logdir / f"trial_{trial.number}" if tb_logdir is not None else None
    tb_logger = make_tb_logger(trial_logdir)

    try:
        _, history = train_model(
            model,
            train_loader,
            val_loader,
            device,
            epochs=hparams["epochs"],
            lr=hparams["lr"],
            weight_decay=hparams["weight_decay"],
            patience=hparams["patience"],
            loss_name=args.loss,
            optimizer_name=args.optimizer,
            momentum=hparams["momentum"],
            max_grad_norm=args.max_grad_norm,
            tb_logger=tb_logger,
            log_name=f"trial_{trial.number}",
        )
    finally:
        if tb_logger is not None:
            tb_logger.flush()
            tb_logger.close()

    val_pred, val_true = predict(model, val_loader, device)
    val_metrics = metrics_from_predictions(val_pred, val_true)
    val_loss = val_metrics["qlike"] if args.loss == "qlike" else val_metrics["mse"]

    if np.isnan(val_loss) or np.isinf(val_loss):
        raise optuna.exceptions.TrialPruned()

    trial.set_user_attr("hidden_dims", hparams["hidden_dims"])
    trial.set_user_attr("lag_cols", lag_cols)
    trial.set_user_attr("history", history)
    trial.set_user_attr("val_metrics", val_metrics)
    return float(val_loss)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tune the 15-minute NARX volatility model with Optuna."
    )
    parser.add_argument("--data", required=True, type=Path, help="Prepared full model table path.")
    parser.add_argument("--features", type=Path, default=None, help="Feature list path. Defaults to DATA.features.txt.")
    parser.add_argument("--target-col", default=TARGET_COL)
    parser.add_argument("--lag-source", default=DEFAULT_LAG_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--study-name", default="narx_15min")
    parser.add_argument("--storage", default="sqlite:///models/optuna_narx_15min.db")
    parser.add_argument("--n-trials", default=50, type=int)
    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--patience", default=10, type=int)
    parser.add_argument("--loss", default="qlike", choices=("qlike", "mse"))
    parser.add_argument("--optimizer", default="sgd", choices=("sgd", "adamw"))
    parser.add_argument("--max-grad-norm", default=1.0, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tensorboard-logdir", type=Path, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    device = choose_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    feature_path = args.features or args.data.with_suffix(args.data.suffix + ".features.txt")
    feature_cols = read_feature_cols(feature_path)
    available_lag_cols = choose_lag_cols(feature_cols, args.lag_source)
    if not available_lag_cols:
        raise ValueError(
            "No 15-minute log-RV lag columns found. Expected columns like "
            f"{args.lag_source}_lag_1 in {feature_path}."
        )
    base_x_cols = [col for col in feature_cols if col not in set(available_lag_cols)]

    train_frame = read_frame(split_path(args.data, "train"))
    val_frame = read_frame(split_path(args.data, "val"))
    test_frame = read_frame(split_path(args.data, "test"))
    for name, frame in (("train", train_frame), ("val", val_frame), ("test", test_frame)):
        assert_columns(frame, [*base_x_cols, *available_lag_cols, args.target_col], name)

    print(f"device={device}")
    print(f"x_features={len(base_x_cols)}")
    print(f"available_15min_rv_lags={len(available_lag_cols)}")
    print(f"target={args.target_col}")
    print(f"loss={args.loss}")
    print(f"study={args.study_name}")

    study = optuna.create_study(
        direction="minimize",
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=True,
    )
    study.optimize(
        lambda trial: objective(
            trial,
            train_frame,
            val_frame,
            test_frame,
            base_x_cols,
            available_lag_cols,
            args.target_col,
            device,
            args.tensorboard_logdir,
            args,
        ),
        n_trials=args.n_trials,
    )

    best_trial = study.best_trial
    best_params = dict(best_trial.params)
    best_output = {
        "best_value": study.best_value,
        "best_params": best_params,
        "best_hidden_dims": best_trial.user_attrs.get("hidden_dims"),
        "best_lag_cols": best_trial.user_attrs.get("lag_cols"),
        "best_val_metrics": best_trial.user_attrs.get("val_metrics"),
        "study_name": args.study_name,
        "storage": args.storage,
        "loss": args.loss,
        "optimizer": args.optimizer,
        "max_grad_norm": args.max_grad_norm,
        "target_col": args.target_col,
        "feature_path": str(feature_path),
        "data": str(args.data),
    }

    output_path = args.output_dir / "optuna_15min_best.json"
    output_path.write_text(json.dumps(best_output, indent=2) + "\n", encoding="utf-8")

    print("Best hyperparameters:", best_params)
    print("Best validation loss:", study.best_value)
    print(f"saved={output_path}")


if __name__ == "__main__":
    main()
