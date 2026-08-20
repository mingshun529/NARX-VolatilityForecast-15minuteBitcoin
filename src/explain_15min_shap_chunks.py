from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch

from train_narx import ForecastNet, choose_device, clamp_log_rv
from train_narx_chunks import assert_columns, load_manifest, nonempty_slice, read_frame, split_chunk_ranges


class ModelWrapper:
    def __init__(self, model: ForecastNet, device: torch.device, n_features: int) -> None:
        self.model = model
        self.device = device
        self.n_features = n_features

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x_t = torch.tensor(x, dtype=torch.float32, device=self.device)
        x_part = x_t[:, : self.n_features]
        lags_part = x_t[:, self.n_features :]
        self.model.eval()
        with torch.no_grad():
            log_out = clamp_log_rv(self.model(x_part, lags_part))
            out = torch.exp(log_out).detach().cpu().numpy()
        return out


def sample_split_rows(
    ranges: list[dict],
    split_name: str,
    columns: list[str],
    n_rows: int,
    random_state: int,
) -> pd.DataFrame:
    split_key = f"{split_name}_slice"
    candidates = [item for item in ranges if nonempty_slice(item[split_key]) is not None]
    total_rows = sum(nonempty_slice(item[split_key])[1] - nonempty_slice(item[split_key])[0] for item in candidates)
    if total_rows <= 0:
        raise ValueError(f"No rows available for split {split_name}")

    rng = np.random.default_rng(random_state)
    take = min(n_rows, total_rows)
    global_positions = np.sort(rng.choice(total_rows, size=take, replace=False))
    samples = []
    cursor = 0

    for i, item in enumerate(candidates, start=1):
        path = Path(item["path"])
        row_slice = nonempty_slice(item[split_key])
        if row_slice is None:
            continue
        start, end = row_slice
        rows = end - start
        local_mask = (global_positions >= cursor) & (global_positions < cursor + rows)
        local_positions = global_positions[local_mask] - cursor
        cursor += rows
        if len(local_positions) == 0:
            continue

        print(
            f"sample_{split_name}_chunk={i}/{len(candidates)} path={path.name} rows={len(local_positions):,}",
            flush=True,
        )
        frame = read_frame(path)
        assert_columns(frame, columns, path)
        chunk_sample = frame.iloc[start:end].iloc[local_positions][columns]
        samples.append(chunk_sample)
        del frame, chunk_sample

    if not samples:
        raise ValueError(f"Could not sample rows for split {split_name}")
    return pd.concat(samples, ignore_index=True)


def normalize_shap_values(values) -> np.ndarray:
    if isinstance(values, list):
        values = values[0]
    values = np.asarray(values)
    if values.ndim == 3 and values.shape[-1] == 1:
        values = values[:, :, 0]
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="Explain a trained 15-minute NARX checkpoint with Kernel SHAP.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("models/shap_15min"))
    parser.add_argument("--background-size", default=50, type=int)
    parser.add_argument("--test-size", default=100, type=int)
    parser.add_argument("--nsamples", default=300, type=int)
    parser.add_argument("--train-frac", default=0.8, type=float)
    parser.add_argument("--val-frac", default=0.1, type=float)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = choose_device(args.device)
    manifest = load_manifest(args.manifest)
    ranges = split_chunk_ranges(manifest["chunks"], args.train_frac, args.val_frac)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    hparams = checkpoint["hparams"]
    x_cols = checkpoint["x_cols"]
    lag_cols = checkpoint["lag_cols"]
    target_col = checkpoint.get("target_col") or "target_log_RV_next_15min"
    all_cols = [*x_cols, *lag_cols]

    model = ForecastNet(hparams).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device}", flush=True)
    print(f"x_features={len(x_cols)} rv_lags={len(lag_cols)} all_features={len(all_cols)}", flush=True)
    print(f"background_size={args.background_size} test_size={args.test_size} nsamples={args.nsamples}", flush=True)

    background = sample_split_rows(
        ranges,
        "train",
        all_cols,
        args.background_size,
        args.seed,
    )
    test_sample = sample_split_rows(
        ranges,
        "test",
        [*all_cols, target_col],
        args.test_size,
        args.seed + 1,
    )
    x_test = test_sample[all_cols]

    wrapped_model = ModelWrapper(model, device=device, n_features=len(x_cols))
    explainer = shap.KernelExplainer(wrapped_model, background.to_numpy(dtype=np.float32))
    shap_values = explainer.shap_values(x_test.to_numpy(dtype=np.float32), nsamples=args.nsamples)
    shap_values = normalize_shap_values(shap_values)

    np.save(args.output_dir / "shap_values.npy", shap_values)
    background.to_csv(args.output_dir / "background_sample.csv", index=False)
    test_sample.to_csv(args.output_dir / "test_sample.csv", index=False)

    importance = pd.DataFrame(
        {
            "feature": all_cols,
            "mean_abs_shap": np.mean(np.abs(shap_values), axis=0),
            "mean_shap": np.mean(shap_values, axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(args.output_dir / "shap_feature_importance.csv", index=False)

    shap.summary_plot(shap_values, x_test, feature_names=all_cols, show=False, max_display=30)
    plt.tight_layout()
    plt.savefig(args.output_dir / "shap_summary_beeswarm.png", dpi=160, bbox_inches="tight")
    plt.close()

    shap.summary_plot(shap_values, x_test, feature_names=all_cols, plot_type="bar", show=False, max_display=30)
    plt.tight_layout()
    plt.savefig(args.output_dir / "shap_summary_bar.png", dpi=160, bbox_inches="tight")
    plt.close()

    metadata = {
        "checkpoint": str(args.checkpoint),
        "manifest": str(args.manifest),
        "target_col": target_col,
        "background_size": int(len(background)),
        "test_size": int(len(test_sample)),
        "nsamples": args.nsamples,
        "top_features": importance.head(30).to_dict(orient="records"),
    }
    (args.output_dir / "shap_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"top_feature={importance.iloc[0]['feature']} mean_abs_shap={importance.iloc[0]['mean_abs_shap']:.8g}", flush=True)
    print(f"importance={args.output_dir / 'shap_feature_importance.csv'}", flush=True)
    print(f"summary_plot={args.output_dir / 'shap_summary_beeswarm.png'}", flush=True)
    print(f"bar_plot={args.output_dir / 'shap_summary_bar.png'}", flush=True)


if __name__ == "__main__":
    main()
