from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from train_narx import (
    DEFAULT_LAG_SOURCE,
    TARGET_COL,
    ForecastNet,
    choose_device,
    choose_lag_cols,
    make_loss_fn,
    make_optimizer,
    parse_hidden_dims,
    read_feature_cols,
)
from train_narx_chunks import (
    evaluate_from_chunks,
    load_manifest,
    set_seed,
    slice_len,
    split_chunk_ranges,
    train_epoch_from_chunks,
)


def parse_seeds(value: str) -> list[int]:
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not seeds:
        raise ValueError("Expected at least one seed")
    return seeds


def train_one_seed(
    seed: int,
    ranges: list[dict],
    x_cols: list[str],
    lag_cols: list[str],
    target_col: str,
    hparams: dict,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[ForecastNet, dict, list[dict]]:
    set_seed(seed)
    model = ForecastNet(hparams).to(device)
    optimizer = make_optimizer(model, args.optimizer, args.lr, args.weight_decay, args.momentum)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    loss_fn = make_loss_fn(args.loss)
    eval_batch_size = args.eval_batch_size or args.batch_size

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
            target_col,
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
            target_col,
            device,
            eval_batch_size,
        )
        val_loss = val_metrics["qlike"] if args.loss == "qlike" else val_metrics["mse"]
        current_lr = float(scheduler.get_last_lr()[0])
        history.append(
            {
                "epoch": epoch,
                "seed": seed,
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
            f"seed={seed} epoch={epoch:03d} train_{args.loss}={train_loss:.6f} "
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
                print(f"seed={seed} early_stop_epoch={epoch}", flush=True)
                break

    if best_state is None:
        best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)
    best_history = min(history, key=lambda item: item["early_stop_metric"])
    return model, best_history, history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the same chunked NARX config over multiple random seeds.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--features", type=Path, default=None)
    parser.add_argument("--target-col", default=TARGET_COL)
    parser.add_argument("--lag-source", default=DEFAULT_LAG_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=Path("models/multiseed"))
    parser.add_argument("--hidden-dims", required=True)
    parser.add_argument("--n-d", required=True, type=int)
    parser.add_argument("--dropout", required=True, type=float)
    parser.add_argument("--batch-size", required=True, type=int)
    parser.add_argument("--eval-batch-size", default=None, type=int)
    parser.add_argument("--epochs", default=50, type=int)
    parser.add_argument("--loss", default="qlike", choices=("qlike", "mse"))
    parser.add_argument("--optimizer", default="adamw", choices=("sgd", "adamw"))
    parser.add_argument("--lr", required=True, type=float)
    parser.add_argument("--momentum", default=0.9, type=float)
    parser.add_argument("--weight-decay", default=0.0, type=float)
    parser.add_argument("--max-grad-norm", default=1.0, type=float)
    parser.add_argument("--patience", default=8, type=int)
    parser.add_argument("--train-frac", default=0.8, type=float)
    parser.add_argument("--val-frac", default=0.1, type=float)
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = choose_device(args.device)
    manifest = load_manifest(args.manifest)
    ranges = split_chunk_ranges(manifest["chunks"], args.train_frac, args.val_frac)
    first_chunk = Path(manifest["chunks"][0]["path"])
    feature_path = args.features or first_chunk.with_suffix(first_chunk.suffix + ".features.txt")
    feature_cols = read_feature_cols(feature_path)
    available_lag_cols = choose_lag_cols(feature_cols, args.lag_source)
    if args.n_d > len(available_lag_cols):
        raise ValueError(f"--n-d {args.n_d} exceeds available lags {len(available_lag_cols)}")
    lag_cols = available_lag_cols[: args.n_d]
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

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device}", flush=True)
    print(f"seeds={parse_seeds(args.seeds)}", flush=True)
    print(f"train_rows={train_rows:,} val_rows={val_rows:,} test_rows={test_rows:,}", flush=True)
    print(f"x_features={len(x_cols)} rv_lags={len(lag_cols)} target={args.target_col}", flush=True)
    print(f"hparams={hparams}", flush=True)

    results = []
    best_result = None
    for seed in parse_seeds(args.seeds):
        seed_dir = args.output_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        print(f"start_seed={seed}", flush=True)
        model, best_history, history = train_one_seed(
            seed,
            ranges,
            x_cols,
            lag_cols,
            args.target_col,
            hparams,
            args,
            device,
        )
        test_metrics = evaluate_from_chunks(
            model,
            ranges,
            "test",
            x_cols,
            lag_cols,
            args.target_col,
            device,
            args.eval_batch_size or args.batch_size,
        )
        result = {
            "seed": seed,
            "best_val_qlike": best_history["val_qlike"],
            "best_val_mse": best_history["val_mse"],
            "best_epoch": best_history["epoch"],
            "test_metrics": test_metrics,
            "history": history,
        }
        results.append(result)
        checkpoint_path = seed_dir / "narx_15min_chunks.pt"
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "hparams": hparams,
                "x_cols": x_cols,
                "lag_cols": lag_cols,
                "target_col": args.target_col,
                "seed": seed,
                "manifest": str(args.manifest),
                "loss": args.loss,
            },
            checkpoint_path,
        )
        (seed_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            f"seed={seed} best_epoch={result['best_epoch']} "
            f"best_val_qlike={result['best_val_qlike']:.6f} "
            f"test_qlike={test_metrics['qlike']:.6f}",
            flush=True,
        )

        if best_result is None or result["best_val_qlike"] < best_result["best_val_qlike"]:
            best_result = result
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "hparams": hparams,
                    "x_cols": x_cols,
                    "lag_cols": lag_cols,
                    "target_col": args.target_col,
                    "seed": seed,
                    "manifest": str(args.manifest),
                    "loss": args.loss,
                },
                args.output_dir / "narx_15min_multiseed_best.pt",
            )

    summary = {
        "manifest": str(args.manifest),
        "features": str(feature_path),
        "hparams": hparams,
        "train_rows": train_rows,
        "val_rows": val_rows,
        "test_rows": test_rows,
        "results": results,
        "best": best_result,
        "best_checkpoint": str(args.output_dir / "narx_15min_multiseed_best.pt"),
    }
    (args.output_dir / "multiseed_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"best_seed={best_result['seed']}", flush=True)
    print(f"best_val_qlike={best_result['best_val_qlike']:.6f}", flush=True)
    print(f"best_test_qlike={best_result['test_metrics']['qlike']:.6f}", flush=True)
    print(f"summary={args.output_dir / 'multiseed_summary.json'}", flush=True)
    print(f"checkpoint={args.output_dir / 'narx_15min_multiseed_best.pt'}", flush=True)


if __name__ == "__main__":
    main()
