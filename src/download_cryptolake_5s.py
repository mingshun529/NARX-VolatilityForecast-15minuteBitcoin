from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import lakeapi
import pandas as pd

from prepare_cryptolake_5s import make_5s_bars


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def prepare_cache_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for child in ("login", "contents"):
        (path / child).mkdir(parents=True, exist_ok=True)


def month_ranges(start: str, end: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    if end_ts <= start_ts:
        raise ValueError("--end must be after --start")

    ranges = []
    current = start_ts
    while current < end_ts:
        next_month = current.to_period("M").to_timestamp() + pd.offsets.MonthBegin(1)
        stop = min(pd.Timestamp(next_month), end_ts)
        ranges.append((current, stop))
        current = stop
    return ranges


def normalize_loaded_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    if isinstance(frame.index, pd.DatetimeIndex):
        frame.index = pd.to_datetime(frame.index, utc=True).tz_convert(None)
        return frame.sort_index()

    for col in ("timestamp", "origin_time", "received_time", "time", "datetime"):
        if col in frame.columns:
            frame[col] = pd.to_datetime(frame[col], utc=True, errors="coerce").dt.tz_convert(None)
            frame = frame.dropna(subset=[col]).set_index(col)
            return frame.sort_index()

    raise KeyError(
        "Could not find a datetime index or timestamp column in CryptoLake output."
    )


def download_month(
    table: str,
    exchange: str,
    symbol: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    freq: str,
) -> pd.DataFrame:
    frame = lakeapi.load_data(
        table=table,
        start=start.to_pydatetime(),
        end=end.to_pydatetime(),
        symbols=[symbol],
        exchanges=[exchange],
    )
    if frame.empty:
        return frame

    frame = frame.rename(columns={col: str(col).strip().lower() for col in frame.columns})
    frame = normalize_loaded_frame(frame)
    return make_5s_bars(frame, freq=freq, fill_missing_bars=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download CryptoLake trades in chunks and save compact 5-second bars."
    )
    parser.add_argument("--table", default="trades")
    parser.add_argument("--exchange", default="BINANCE")
    parser.add_argument("--symbol", default="BTC-USDT")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2026-08-11", help="Exclusive end date.")
    parser.add_argument("--freq", default="5s")
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/cryptolake_5s"))
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".lake_cache"),
        help="CryptoLake cache directory to clear when --clear-cache-after-month is used.",
    )
    parser.add_argument(
        "--clear-cache-after-month",
        action="store_true",
        help="Delete the local CryptoLake cache after each saved month to save disk space.",
    )
    args = parser.parse_args()

    load_env_file(args.env_file)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prepare_cache_dir(args.cache_dir)

    total_rows = 0
    for start, end in month_ranges(args.start, args.end):
        out_name = (
            f"{args.exchange}_{args.symbol}_{args.table}_"
            f"{start:%Y%m%d}_{end:%Y%m%d}_{args.freq}.parquet"
        ).replace("/", "-")
        out_path = args.output_dir / out_name

        if out_path.exists() and not args.overwrite:
            existing = pd.read_parquet(out_path, columns=["close"])
            total_rows += len(existing)
            print(f"skip_existing {out_path} rows={len(existing):,}")
            continue

        print(f"download {args.table} {args.exchange} {args.symbol} {start.date()} to {end.date()}")
        bars = download_month(
            table=args.table,
            exchange=args.exchange,
            symbol=args.symbol,
            start=start,
            end=end,
            freq=args.freq,
        )
        if bars.empty:
            print(f"empty {start.date()} to {end.date()}")
            continue

        bars.to_parquet(out_path)
        total_rows += len(bars)
        print(f"saved {out_path} rows={len(bars):,}")
        if args.clear_cache_after_month and args.cache_dir.exists():
            shutil.rmtree(args.cache_dir)
            prepare_cache_dir(args.cache_dir)
            print(f"cleared_cache {args.cache_dir}")

    print(f"done total_5s_rows={total_rows:,}")


if __name__ == "__main__":
    main()
