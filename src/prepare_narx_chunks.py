from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd


def month_chunks(start: str, end: str, chunk_months: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if end_ts <= start_ts:
        raise ValueError("--end must be after --start")
    if chunk_months < 1:
        raise ValueError("--chunk-months must be >= 1")

    chunks = []
    current = start_ts
    while current < end_ts:
        stop = min(current + pd.DateOffset(months=chunk_months), end_ts)
        chunks.append((current, stop))
        current = stop
    return chunks


def read_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        frame.to_parquet(path, index=False)
    else:
        frame.to_csv(path, index=False)


def timestamp_series(frame: pd.DataFrame) -> pd.Series:
    if "timestamp" in frame.columns:
        return pd.to_datetime(frame["timestamp"])
    if isinstance(frame.index, pd.DatetimeIndex):
        frame["timestamp"] = frame.index
        return pd.to_datetime(frame["timestamp"])
    raise KeyError("Prepared chunk has no timestamp column or DatetimeIndex")


def sidecar(path: Path, suffix: str) -> Path:
    return path.with_suffix(path.suffix + suffix)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare NARX volatility data in memory-safe chronological chunks."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True, help="Exclusive end timestamp.")
    parser.add_argument("--freq", default="5s")
    parser.add_argument("--chunk-months", default=3, type=int)
    parser.add_argument(
        "--warmup-days",
        default=16,
        type=int,
        help="Extra history loaded before each chunk for 1w features + 1w Z-score.",
    )
    parser.add_argument("--base-name", default="btcusdt_5s_next_15min_narx")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    script_path = Path(__file__).with_name("prepare_cryptolake_5s.py")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = args.output_dir / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "input": str(args.input),
        "start": args.start,
        "end": args.end,
        "freq": args.freq,
        "chunk_months": args.chunk_months,
        "warmup_days": args.warmup_days,
        "chunks": [],
    }

    for chunk_start, chunk_end in month_chunks(args.start, args.end, args.chunk_months):
        chunk_id = f"{chunk_start:%Y%m%d}_{chunk_end:%Y%m%d}"
        out_path = args.output_dir / f"{args.base_name}_{chunk_id}.parquet"
        if out_path.exists() and not args.overwrite:
            rows = len(pd.read_parquet(out_path, columns=["timestamp"]))
            print(f"skip_existing chunk={chunk_id} rows={rows:,} path={out_path}", flush=True)
            manifest["chunks"].append(
                {
                    "chunk_start": str(chunk_start),
                    "chunk_end": str(chunk_end),
                    "path": str(out_path),
                    "rows": rows,
                }
            )
            continue

        warmup_start = max(pd.Timestamp(args.start), chunk_start - pd.Timedelta(days=args.warmup_days))
        tmp_path = tmp_dir / f"{args.base_name}_{chunk_id}_warmup.parquet"
        print(
            f"prepare_chunk={chunk_id} load_start={warmup_start.date()} "
            f"keep_start={chunk_start.date()} end={chunk_end.date()}",
            flush=True,
        )
        cmd = [
            sys.executable,
            str(script_path),
            "--input",
            str(args.input),
            "--output",
            str(tmp_path),
            "--freq",
            args.freq,
            "--start",
            str(warmup_start.date()),
            "--end",
            str(chunk_end.date()),
            "--skip-splits",
        ]
        subprocess.run(cmd, check=True)

        frame = read_frame(tmp_path)
        ts = timestamp_series(frame)
        keep = (ts >= chunk_start) & (ts < chunk_end)
        frame = frame.loc[keep].reset_index(drop=True)
        write_frame(frame, out_path)
        rows = len(frame)

        features_src = sidecar(tmp_path, ".features.txt")
        metadata_src = sidecar(tmp_path, ".metadata.json")
        if features_src.exists():
            shutil.copyfile(features_src, sidecar(out_path, ".features.txt"))
        if metadata_src.exists():
            metadata = json.loads(metadata_src.read_text(encoding="utf-8"))
            metadata["chunk_start"] = str(chunk_start)
            metadata["chunk_end"] = str(chunk_end)
            metadata["warmup_start"] = str(warmup_start)
            metadata["chunk_rows"] = rows
            sidecar(out_path, ".metadata.json").write_text(
                json.dumps(metadata, indent=2) + "\n",
                encoding="utf-8",
            )

        for cleanup_path in (tmp_path, features_src, metadata_src):
            if cleanup_path.exists():
                cleanup_path.unlink()

        print(f"saved_chunk={out_path} rows={rows:,}", flush=True)
        manifest["chunks"].append(
            {
                "chunk_start": str(chunk_start),
                "chunk_end": str(chunk_end),
                "warmup_start": str(warmup_start),
                "path": str(out_path),
                "rows": rows,
            }
        )

    manifest_path = args.output_dir / f"{args.base_name}_chunks_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"manifest={manifest_path}", flush=True)


if __name__ == "__main__":
    main()
