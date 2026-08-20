from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train_narx import ForecastNet, choose_device, clamp_log_rv


def read_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 15-minute NARX volatility forecasts on prepared feature data.")
    parser.add_argument("--checkpoint", type=Path, default=Path("models/narx_15min_multiseed_best.pt"))
    parser.add_argument("--input", required=True, type=Path, help="Prepared parquet/csv containing model feature columns.")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", default=65536, type=int)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = choose_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model = ForecastNet(checkpoint["hparams"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    x_cols = checkpoint["x_cols"]
    lag_cols = checkpoint["lag_cols"]
    target_col = checkpoint.get("target_col", "target_log_RV_next_15min")
    needed = [*x_cols, *lag_cols]

    frame = read_frame(args.input)
    missing = [col for col in needed if col not in frame.columns]
    if missing:
        raise KeyError(f"{args.input} is missing required columns: {missing[:20]}")

    preds = []
    for start in range(0, len(frame), args.batch_size):
        batch = frame.iloc[start : start + args.batch_size]
        x = torch.tensor(batch[x_cols].to_numpy(dtype=np.float32), device=device)
        lags = torch.tensor(batch[lag_cols].to_numpy(dtype=np.float32), device=device)
        with torch.no_grad():
            pred_log_rv = clamp_log_rv(model(x, lags))
        preds.append(pred_log_rv.cpu().numpy())

    pred_log = np.concatenate(preds) if preds else np.array([], dtype=float)
    result = pd.DataFrame(
        {
            "timestamp": frame["timestamp"] if "timestamp" in frame.columns else np.arange(len(frame)),
            "pred_log_RV_next_15min": pred_log,
            "pred_RV_next_15min": np.exp(pred_log),
        }
    )

    if target_col in frame.columns:
        result[target_col] = frame[target_col].to_numpy()
        result["target_RV_next_15min"] = np.exp(frame[target_col].to_numpy(dtype=float))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"rows={len(result):,}")
    print(f"saved={args.output}")


if __name__ == "__main__":
    main()
