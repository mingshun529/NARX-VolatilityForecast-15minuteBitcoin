from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

import lakeapi


PUBLIC_FIRST_DATES = {
    ("BINANCE", "trades"): "2017-08-17",
    ("BINANCE", "candles"): "2017-08-17",
    ("BINANCE", "book"): "2022-11-14",
    ("BINANCE", "deep_book_1m"): "2023-12-31",
    ("BINANCE_FUTURES", "trades"): "2020-01-01",
    ("BINANCE_FUTURES", "candles"): "2020-01-01",
    ("BINANCE_FUTURES", "book"): "2022-11-14",
    ("BINANCE_FUTURES", "funding"): "2020-01-01",
    ("BINANCE_FUTURES", "open_interest"): "2021-12-01",
    ("BINANCE_FUTURES", "liquidations"): "2023-01-12",
}


def parse_dt(value: str | None) -> datetime | None:
    if value is None:
        return None
    return datetime.fromisoformat(value)


def relevant_env_keys() -> list[str]:
    tokens = ("LAKE", "CRYPTOLAKE", "AWS_ACCESS_KEY", "AWS_SECRET", "AWS_SESSION", "S3")
    return sorted(key for key in os.environ if any(token in key.upper() for token in tokens))


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for file in path.rglob("*"):
        if file.is_file():
            total += file.stat().st_size
    return total


def human_gb(size_bytes: int) -> str:
    return f"{size_bytes / (1024 ** 3):.3f} GB"


def check_available_dates(
    table: str,
    exchange: str,
    symbol: str,
    start: datetime | None,
    end: datetime | None,
) -> None:
    print(f"query={table} exchange={exchange} symbol={symbol}")
    public_first = PUBLIC_FIRST_DATES.get((exchange, table))
    if public_first:
        print(f"public_first_date={public_first}")

    rows = lakeapi.list_data(
        table=table,
        start=start,
        end=end,
        symbols=[symbol],
        exchanges=[exchange],
    )
    dates = sorted({row.get("dt") for row in rows if row.get("dt")})
    print(f"partitions={len(rows):,}")
    if dates:
        print(f"first_available_dt={dates[0]}")
        print(f"last_available_dt={dates[-1]}")
        years = sorted({date[:4] for date in dates})
        print(f"available_years={','.join(years)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check CryptoLake date availability for a symbol without downloading full data."
    )
    parser.add_argument("--table", default="trades")
    parser.add_argument("--exchange", default="BINANCE")
    parser.add_argument("--symbol", default="BTC-USDT")
    parser.add_argument("--start", default="2017-01-01")
    parser.add_argument("--end", default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path(".lake_cache"))
    args = parser.parse_args()

    keys = relevant_env_keys()
    print(f"credential_env_vars_found={','.join(keys) if keys else 'none'}")
    print(f"local_cache={args.cache_dir} size={human_gb(dir_size_bytes(args.cache_dir))}")
    print("quota_note=remaining monthly quota is account-specific; check CryptoLake Manage subscription.")

    check_available_dates(
        table=args.table,
        exchange=args.exchange,
        symbol=args.symbol,
        start=parse_dt(args.start),
        end=parse_dt(args.end),
    )


if __name__ == "__main__":
    main()
