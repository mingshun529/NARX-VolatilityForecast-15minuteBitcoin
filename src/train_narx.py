from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


TARGET_COL = "target_log_RV_next_15min"
DEFAULT_LAG_SOURCE = "log_RV_previous_15min"
LOG_RV_CLAMP_MIN = -20.0
LOG_RV_CLAMP_MAX = 20.0


class ForecastNet(nn.Module):
    def __init__(self, hparams: dict):
        super().__init__()
        self.hparams = hparams
        self.n_d = hparams["n_d"]

        layers = []
        in_dim = hparams["input_dim"] + self.n_d
        for hidden_dim in hparams["hidden_dims"]:
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            if hparams.get("dropout", 0.0) > 0:
                layers.append(nn.Dropout(hparams["dropout"]))
            in_dim = hidden_dim

        self.features = nn.Sequential(*layers)
        self.output = nn.Linear(in_dim, 1)
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor, lags: torch.Tensor) -> torch.Tensor:
        z = self.features(torch.cat([x, lags], dim=-1))
        return self.output(z).squeeze(-1)


class NarxDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        x_cols: list[str],
        lag_cols: list[str],
        target_col: str,
    ) -> None:
        self.x = frame[x_cols].to_numpy(dtype=np.float32, copy=True)
        self.lags = frame[lag_cols].to_numpy(dtype=np.float32, copy=True)
        self.y = frame[target_col].to_numpy(dtype=np.float32, copy=True)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.x[idx]),
            torch.from_numpy(self.lags[idx]),
            torch.tensor(self.y[idx]),
        )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_path(base_path: Path, split_name: str) -> Path:
    return base_path.with_name(f"{base_path.stem}_{split_name}{base_path.suffix}")


def read_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def read_feature_cols(feature_path: Path) -> list[str]:
    return [line.strip() for line in feature_path.read_text().splitlines() if line.strip()]


def lag_number(column: str) -> int:
    match = re.search(r"_lag_(\d+)$", column)
    return int(match.group(1)) if match else -1


def choose_lag_cols(feature_cols: list[str], lag_source: str) -> list[str]:
    lag_cols = [
        col
        for col in feature_cols
        if col.startswith(f"{lag_source}_lag_") and lag_number(col) >= 0
    ]
    if not lag_cols:
        lag_cols = [
            col
            for col in feature_cols
            if col.startswith("log_RV_previous_") and "_lag_" in col and lag_number(col) >= 0
        ]
    return sorted(lag_cols, key=lag_number)


def assert_columns(frame: pd.DataFrame, columns: list[str], frame_name: str) -> None:
    missing = [col for col in columns if col not in frame.columns]
    if missing:
        raise KeyError(f"{frame_name} is missing columns: {missing[:10]}")


def make_loaders(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    x_cols: list[str],
    lag_cols: list[str],
    target_col: str,
    batch_size: int,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_data = NarxDataset(train_frame, x_cols, lag_cols, target_col)
    val_data = NarxDataset(val_frame, x_cols, lag_cols, target_col)
    test_data = NarxDataset(test_frame, x_cols, lag_cols, target_col)
    drop_last_train = len(train_data) % batch_size == 1

    return (
        DataLoader(train_data, batch_size=batch_size, shuffle=True, drop_last=drop_last_train),
        DataLoader(val_data, batch_size=batch_size, shuffle=False),
        DataLoader(test_data, batch_size=batch_size, shuffle=False),
    )


def train_one_epoch(
    model: ForecastNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    device: torch.device,
    max_grad_norm: float,
    tb_logger: object | None = None,
    global_step_start: int = 0,
    log_name: str = "narx_15min",
) -> float:
    model.train()
    total_loss = 0.0
    total_rows = 0
    recent_losses = []
    loss_cutoff = max(len(loader) // 10, 1)

    for step, (x, lags, y) in enumerate(loader):
        x = x.to(device)
        lags = lags.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        pred = model(x, lags)
        loss = loss_fn(pred, y)
        loss.backward()
        if max_grad_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        optimizer.step()

        total_loss += float(loss.item()) * len(y)
        total_rows += len(y)
        recent_losses.append(float(loss.item()))
        recent_losses = recent_losses[-loss_cutoff:]

        if tb_logger is not None:
            tb_logger.add_scalar(
                f"{log_name}/train_loss",
                float(np.mean(recent_losses)),
                global_step_start + step,
            )

    return total_loss / max(total_rows, 1)


@torch.no_grad()
def predict(
    model: ForecastNet,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    preds = []
    targets = []

    for x, lags, y in loader:
        pred = model(x.to(device), lags.to(device))
        pred = clamp_log_rv(pred)
        preds.append(pred.cpu().numpy())
        targets.append(y.numpy())

    return np.concatenate(preds), np.concatenate(targets)


def metrics_from_predictions(pred_log_rv: np.ndarray, true_log_rv: np.ndarray) -> dict[str, float]:
    error = pred_log_rv - true_log_rv
    mse = float(np.mean(error**2))
    mae = float(np.mean(np.abs(error)))
    rmse = float(math.sqrt(mse))

    pred_rv = np.exp(pred_log_rv)
    true_rv = np.exp(true_log_rv)
    eps = 1e-12
    ratio = true_rv / np.clip(pred_rv, eps, None)
    qlike = float(np.mean(ratio - np.log(np.clip(ratio, eps, None)) - 1.0))

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "qlike": qlike,
    }


def clamp_log_rv(log_rv: torch.Tensor) -> torch.Tensor:
    return torch.clamp(log_rv, min=LOG_RV_CLAMP_MIN, max=LOG_RV_CLAMP_MAX)


def qlike_loss_from_log_rv(
    pred_log_rv: torch.Tensor,
    true_log_rv: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    sigma2_hat = torch.exp(clamp_log_rv(pred_log_rv)).clamp_min(eps)
    r2_true = torch.exp(true_log_rv).clamp_min(eps)
    ratio = r2_true / sigma2_hat
    return torch.mean(ratio - torch.log(ratio + eps) - 1.0)


def mse_loss_on_log_rv(pred_log_rv: torch.Tensor, true_log_rv: torch.Tensor) -> torch.Tensor:
    return nn.functional.mse_loss(pred_log_rv, true_log_rv)


def make_loss_fn(loss_name: str) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    if loss_name == "qlike":
        return qlike_loss_from_log_rv
    if loss_name == "mse":
        return mse_loss_on_log_rv
    raise ValueError("Expected --loss to be one of: qlike, mse")


def make_optimizer(
    model: ForecastNet,
    optimizer_name: str,
    lr: float,
    weight_decay: float,
    momentum: float,
) -> torch.optim.Optimizer:
    if optimizer_name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=True,
        )
    if optimizer_name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError("Expected --optimizer to be one of: sgd, adamw")


def make_tb_logger(log_dir: Path | None):
    if log_dir is None:
        return None
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as exc:
        raise ImportError(
            "TensorBoard logging requested but tensorboard is not installed. "
            "Install requirements.txt or omit --tensorboard-logdir."
        ) from exc
    log_dir.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(log_dir=str(log_dir))


def load_optuna_best(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def optuna_hidden_dims(best_config: dict) -> list[int]:
    hidden_dims = best_config.get("best_hidden_dims")
    if hidden_dims:
        return [int(value) for value in hidden_dims]

    params = best_config["best_params"]
    n_layers = int(params["n_layers"])
    return [int(params[f"hidden_dim_{i}"]) for i in range(n_layers)]


def train_model(
    model: ForecastNet,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    patience: int,
    loss_name: str,
    optimizer_name: str,
    momentum: float,
    max_grad_norm: float,
    tb_logger: object | None,
    log_name: str,
) -> tuple[dict, list[dict[str, float]]]:
    optimizer = make_optimizer(model, optimizer_name, lr, weight_decay, momentum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = make_loss_fn(loss_name)
    best_state = None
    best_val_loss = float("inf")
    bad_epochs = 0
    history = []
    global_step = 0

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            device,
            max_grad_norm=max_grad_norm,
            tb_logger=tb_logger,
            global_step_start=global_step,
            log_name=log_name,
        )
        global_step += len(train_loader)
        scheduler.step()

        val_pred, val_true = predict(model, val_loader, device)
        val_metrics = metrics_from_predictions(val_pred, val_true)
        val_loss = val_metrics["qlike"] if loss_name == "qlike" else val_metrics["mse"]
        current_lr = float(scheduler.get_last_lr()[0])

        history.append(
            {
                "epoch": epoch,
                "loss": loss_name,
                "optimizer": optimizer_name,
                "lr": current_lr,
                "train_loss": train_loss,
                "val_mse": val_metrics["mse"],
                "val_rmse": val_metrics["rmse"],
                "val_mae": val_metrics["mae"],
                "val_qlike": val_metrics["qlike"],
                "early_stop_metric": val_loss,
            }
        )

        if tb_logger is not None:
            tb_logger.add_scalar(f"{log_name}/val_loss", val_loss, epoch)
            tb_logger.add_scalar(f"{log_name}/val_mse", val_metrics["mse"], epoch)
            tb_logger.add_scalar(f"{log_name}/val_qlike", val_metrics["qlike"], epoch)
            tb_logger.add_scalar(f"{log_name}/learning_rate", current_lr, epoch)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        print(
            f"epoch={epoch:03d} "
            f"train_{loss_name}={train_loss:.6f} "
            f"val_mse={val_metrics['mse']:.6f} "
            f"val_qlike={val_metrics['qlike']:.6f} "
            f"lr={current_lr:.8f}"
        )

        if bad_epochs >= patience:
            print(f"early_stop_epoch={epoch}")
            break

    if best_state is None:
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best_state, history


def parse_hidden_dims(value: str) -> list[int]:
    dims = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not dims:
        raise ValueError("Expected at least one hidden dimension")
    return dims


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a NARX-style PyTorch network using the current prepared feature inputs."
    )
    parser.add_argument("--data", required=True, type=Path, help="Prepared full model table path.")
    parser.add_argument("--features", type=Path, default=None, help="Feature list path. Defaults to DATA.features.txt.")
    parser.add_argument("--target-col", default=TARGET_COL)
    parser.add_argument("--lag-source", default=DEFAULT_LAG_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--optuna-best", type=Path, default=None, help="Use best params from tune_narx.py JSON.")
    parser.add_argument("--hidden-dims", default="128,64")
    parser.add_argument("--dropout", default=0.1, type=float)
    parser.add_argument("--batch-size", default=512, type=int)
    parser.add_argument("--epochs", default=100, type=int)
    parser.add_argument("--loss", default="qlike", choices=("qlike", "mse"))
    parser.add_argument("--optimizer", default="sgd", choices=("sgd", "adamw"))
    parser.add_argument("--lr", default=1e-3, type=float)
    parser.add_argument("--momentum", default=0.9, type=float)
    parser.add_argument("--weight-decay", default=1e-4, type=float)
    parser.add_argument("--max-grad-norm", default=1.0, type=float)
    parser.add_argument("--patience", default=10, type=int)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tensorboard-logdir", type=Path, default=None)
    parser.add_argument("--run-name", default="narx_15min")
    args = parser.parse_args()

    set_seed(args.seed)
    device = choose_device(args.device)

    feature_path = args.features or args.data.with_suffix(args.data.suffix + ".features.txt")
    feature_cols = read_feature_cols(feature_path)
    available_lag_cols = choose_lag_cols(feature_cols, args.lag_source)
    if not available_lag_cols:
        raise ValueError(
            "No log-RV lag columns found. Expected columns like "
            f"{args.lag_source}_lag_1 in {feature_path}."
        )

    best_config = load_optuna_best(args.optuna_best) if args.optuna_best else None
    if best_config:
        best_params = best_config["best_params"]
        requested_n_d = int(best_params["n_d"])
        lag_cols = best_config.get("best_lag_cols") or available_lag_cols[:requested_n_d]
        args.hidden_dims = ",".join(str(value) for value in optuna_hidden_dims(best_config))
        args.dropout = float(best_params["dropout"])
        args.batch_size = int(best_params["batch_size"])
        args.lr = float(best_params["lr"])
        args.momentum = float(best_params.get("momentum", args.momentum))
        args.weight_decay = float(best_params["weight_decay"])
        args.loss = best_config.get("loss", args.loss)
        args.optimizer = best_config.get("optimizer", args.optimizer)
        args.max_grad_norm = float(best_config.get("max_grad_norm", args.max_grad_norm))
    else:
        lag_cols = available_lag_cols

    x_cols = [col for col in feature_cols if col not in set(available_lag_cols)]

    train_path = split_path(args.data, "train")
    val_path = split_path(args.data, "val")
    test_path = split_path(args.data, "test")
    train_frame = read_frame(train_path)
    val_frame = read_frame(val_path)
    test_frame = read_frame(test_path)

    for name, frame in (("train", train_frame), ("val", val_frame), ("test", test_frame)):
        assert_columns(frame, [*x_cols, *lag_cols, args.target_col], name)

    train_loader, val_loader, test_loader = make_loaders(
        train_frame,
        val_frame,
        test_frame,
        x_cols,
        lag_cols,
        args.target_col,
        args.batch_size,
    )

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
    tb_logger = make_tb_logger(args.tensorboard_logdir)

    print(f"device={device}")
    print(f"x_features={len(x_cols)}")
    print(f"rv_lags={len(lag_cols)}")
    print(f"target={args.target_col}")
    print(f"loss={args.loss}")
    print(f"optimizer={args.optimizer}")
    if args.optuna_best:
        print(f"optuna_best={args.optuna_best}")

    try:
        _, history = train_model(
            model,
            train_loader,
            val_loader,
            device,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            loss_name=args.loss,
            optimizer_name=args.optimizer,
            momentum=args.momentum,
            max_grad_norm=args.max_grad_norm,
            tb_logger=tb_logger,
            log_name=args.run_name,
        )
    finally:
        if tb_logger is not None:
            tb_logger.flush()
            tb_logger.close()

    test_pred, test_true = predict(model, test_loader, device)
    test_metrics = metrics_from_predictions(test_pred, test_true)
    print(
        "test "
        f"mse={test_metrics['mse']:.6f} "
        f"rmse={test_metrics['rmse']:.6f} "
        f"mae={test_metrics['mae']:.6f} "
        f"qlike={test_metrics['qlike']:.6f}"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "narx_15min.pt"
    metrics_path = args.output_dir / "narx_15min_metrics.json"
    predictions_path = args.output_dir / "narx_15min_test_predictions.csv"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "hparams": hparams,
            "x_cols": x_cols,
            "lag_cols": lag_cols,
            "target_col": args.target_col,
            "loss": args.loss,
        },
        checkpoint_path,
    )

    output = {
        "checkpoint": str(checkpoint_path),
        "data": str(args.data),
        "features": str(feature_path),
        "hparams": hparams,
        "loss": args.loss,
        "test_metrics": test_metrics,
        "history": history,
    }
    metrics_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    pred_frame = pd.DataFrame(
        {
            "timestamp": test_frame["timestamp"],
            "actual_log_rv": test_true,
            "predicted_log_rv": test_pred,
            "actual_rv": np.exp(test_true),
            "predicted_rv": np.exp(test_pred),
        }
    )
    pred_frame.to_csv(predictions_path, index=False)

    print(f"checkpoint={checkpoint_path}")
    print(f"metrics={metrics_path}")
    print(f"test_predictions={predictions_path}")


if __name__ == "__main__":
    main()
