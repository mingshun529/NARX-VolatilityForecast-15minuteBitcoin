from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_FEATURE_WINDOWS = ("15min", "30min", "1h", "3h", "6h", "1d", "1w")
DEFAULT_TARGET_HORIZONS = ("15min",)
DATE_RANGE_PATTERN = re.compile(r"_(\d{8})_(\d{8})_")

TIMESTAMP_CANDIDATES = (
    "timestamp",
    "time",
    "datetime",
    "date",
    "close_time",
    "open_time",
    "local_timestamp",
    "exchange_timestamp",
    "receipt_timestamp",
)


def clean_column_name(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def file_date_range(path: Path) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    match = DATE_RANGE_PATTERN.search(path.name)
    if match is None:
        return None
    return pd.Timestamp(match.group(1)), pd.Timestamp(match.group(2))


def overlaps_requested_range(
    path: Path,
    start: str | None = None,
    end: str | None = None,
) -> bool:
    if start is None and end is None:
        return True

    date_range = file_date_range(path)
    if date_range is None:
        return True

    file_start, file_end = date_range
    requested_start = pd.Timestamp(start) if start else pd.Timestamp.min
    requested_end = pd.Timestamp(end) if end else pd.Timestamp.max
    return file_start < requested_end and file_end > requested_start


def input_files(
    path: Path,
    start: str | None = None,
    end: str | None = None,
) -> list[Path]:
    files = sorted(
        list(path.glob("*.csv"))
        + list(path.glob("*.csv.gz"))
        + list(path.glob("*.parquet"))
    )
    if start or end:
        files = [file for file in files if overlaps_requested_range(file, start, end)]
    return files


def read_market_data(
    path: Path,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    if path.is_dir():
        files = input_files(path, start=start, end=end)
        if not files:
            raise FileNotFoundError(f"No csv/csv.gz/parquet files found in {path}")
        print(f"loading_files={len(files)} from {path}", flush=True)
        frames = []
        for file in files:
            print(f"read={file.name}", flush=True)
            frames.append(read_market_data(file))
        return pd.concat(frames, axis=0).sort_index()

    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".parquet"):
        frame = pd.read_parquet(path)
    elif suffixes.endswith(".csv") or suffixes.endswith(".csv.gz"):
        frame = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported input format: {path}")

    frame = frame.rename(columns={col: clean_column_name(str(col)) for col in frame.columns})
    return frame


def find_timestamp_column(frame: pd.DataFrame, timestamp_col: str | None = None) -> str:
    if timestamp_col:
        timestamp_col = clean_column_name(timestamp_col)
        if timestamp_col not in frame.columns:
            raise KeyError(f"Timestamp column '{timestamp_col}' is not in the input data")
        return timestamp_col

    for candidate in TIMESTAMP_CANDIDATES:
        if candidate in frame.columns:
            return candidate

    raise KeyError(
        "Could not find a timestamp column. Pass --timestamp-col with the column name."
    )


def to_datetime_mixed_units(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, utc=True).dt.tz_convert(None)

    numeric = pd.to_numeric(series, errors="coerce")
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    numeric_mask = numeric.notna()

    if numeric_mask.any():
        values = numeric[numeric_mask]
        abs_values = values.abs()

        seconds = abs_values < 10**11
        milliseconds = (abs_values >= 10**11) & (abs_values < 10**14)
        microseconds = (abs_values >= 10**14) & (abs_values < 10**17)
        nanoseconds = abs_values >= 10**17

        parsed.loc[values[seconds].index] = pd.to_datetime(values[seconds], unit="s", utc=True).dt.tz_convert(None)
        parsed.loc[values[milliseconds].index] = pd.to_datetime(values[milliseconds], unit="ms", utc=True).dt.tz_convert(None)
        parsed.loc[values[microseconds].index] = pd.to_datetime(values[microseconds], unit="us", utc=True).dt.tz_convert(None)
        parsed.loc[values[nanoseconds].index] = pd.to_datetime(values[nanoseconds], unit="ns", utc=True).dt.tz_convert(None)

    string_mask = ~numeric_mask
    if string_mask.any():
        parsed.loc[string_mask] = pd.to_datetime(series[string_mask], utc=True, errors="coerce").dt.tz_convert(None)

    return parsed


def load_cryptolake_data(
    input_path: Path,
    timestamp_col: str | None = None,
    start: str | None = None,
    end: str | None = None,
) -> pd.DataFrame:
    frame = read_market_data(input_path, start=start, end=end)

    if timestamp_col is None and isinstance(frame.index, pd.DatetimeIndex):
        frame.index = pd.to_datetime(frame.index, utc=True).tz_convert(None)
        frame = frame.sort_index()
    else:
        ts_col = find_timestamp_column(frame, timestamp_col)
        frame[ts_col] = to_datetime_mixed_units(frame[ts_col])
        frame = frame.dropna(subset=[ts_col])
        frame = frame.set_index(ts_col).sort_index()

    frame = frame[~frame.index.duplicated(keep="last")]

    if start:
        frame = frame.loc[frame.index >= pd.Timestamp(start)]
    if end:
        frame = frame.loc[frame.index < pd.Timestamp(end)]

    for column in frame.columns:
        converted = pd.to_numeric(frame[column], errors="coerce")
        non_missing = frame[column].notna()
        if non_missing.any() and converted[non_missing].notna().all():
            frame[column] = converted
    return frame


def first_existing(columns: pd.Index, candidates: tuple[str, ...]) -> str | None:
    for candidate in candidates:
        if candidate in columns:
            return candidate
    return None


def make_5s_bars(
    frame: pd.DataFrame,
    freq: str = "5s",
    fill_missing_bars: bool = False,
) -> pd.DataFrame:
    columns = frame.columns
    price_col = first_existing(columns, ("price", "close", "mid_price"))
    amount_col = first_existing(columns, ("amount", "quantity", "qty", "size", "volume"))
    side_col = first_existing(columns, ("side", "trade_side"))

    if {"open", "high", "low", "close"}.issubset(columns):
        agg = {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
        }
        for col in ("volume", "base_volume", "quote_volume", "trades", "trade_count", "buy_volume", "sell_volume"):
            if col in columns:
                agg[col] = "sum"
        bars = frame.resample(freq, label="right", closed="right").agg(agg)
    elif price_col:
        ohlc = frame[price_col].resample(freq, label="right", closed="right").ohlc()
        bars = ohlc.rename(columns=str.lower)
        if amount_col:
            bars["volume"] = frame[amount_col].resample(freq, label="right", closed="right").sum()
            bars["quote_volume"] = (
                frame[price_col] * frame[amount_col]
            ).resample(freq, label="right", closed="right").sum()
        if side_col and amount_col:
            side = frame[side_col].astype(str).str.lower()
            buy_amount = frame[amount_col].where(side.isin(["buy", "b", "1"]), 0.0)
            sell_amount = frame[amount_col].where(side.isin(["sell", "s", "-1"]), 0.0)
            bars["buy_volume"] = buy_amount.resample(freq, label="right", closed="right").sum()
            bars["sell_volume"] = sell_amount.resample(freq, label="right", closed="right").sum()
        bars["trades"] = frame[price_col].resample(freq, label="right", closed="right").count()
    else:
        raise KeyError(
            "Expected either OHLCV columns or a trade price column such as price/close."
        )

    bars = bars.dropna(subset=["close"])

    if fill_missing_bars:
        full_index = pd.date_range(bars.index.min(), bars.index.max(), freq=freq)
        bars = bars.reindex(full_index)
        bars["close"] = bars["close"].ffill()
        for col in ("open", "high", "low"):
            if col in bars.columns:
                bars[col] = bars[col].fillna(bars["close"])
        for col in ("volume", "base_volume", "quote_volume", "trades", "trade_count", "buy_volume", "sell_volume"):
            if col in bars.columns:
                bars[col] = bars[col].fillna(0.0)

    return bars


def horizon_to_steps(horizon: str, freq: str) -> int:
    horizon_delta = pd.Timedelta(horizon)
    freq_delta = pd.Timedelta(freq)
    if horizon_delta % freq_delta != pd.Timedelta(0):
        raise ValueError(f"{horizon=} must divide evenly by {freq=}")
    return int(horizon_delta / freq_delta)


def normalize_horizon(value: str) -> str:
    normalized = value.strip().lower().replace(" ", "")
    aliases = {
        "15minute": "15min",
        "15minutes": "15min",
        "30minute": "30min",
        "30minutes": "30min",
        "1hour": "1h",
        "1hours": "1h",
        "3hour": "3h",
        "3hours": "3h",
        "6hour": "6h",
        "6hours": "6h",
        "1day": "1d",
        "1days": "1d",
        "1week": "1w",
        "1weeks": "1w",
    }
    return aliases.get(normalized, normalized)


def parse_horizons(value: str) -> list[str]:
    return [normalize_horizon(item) for item in value.split(",") if item.strip()]


def forward_rolling_sum(series: pd.Series, window: int) -> pd.Series:
    shifted = series.shift(-1)
    return shifted.iloc[::-1].rolling(window, min_periods=window).sum().iloc[::-1]


def safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.replace(0, np.nan)


def log_positive(series: pd.Series) -> pd.Series:
    clean = series.where(series > 0)
    return np.log(clean).replace([np.inf, -np.inf], np.nan)


def add_lag_features(
    frame: pd.DataFrame,
    columns: list[str],
    lags: list[int],
) -> pd.DataFrame:
    lagged = {}
    for col in columns:
        if col not in frame.columns:
            continue
        for lag in lags:
            lagged[f"{col}_lag_{lag}"] = frame[col].shift(lag)

    if lagged:
        frame = pd.concat([frame, pd.DataFrame(lagged, index=frame.index)], axis=1)
    return frame


def add_seasonal_features(data: pd.DataFrame) -> pd.DataFrame:
    features = {}
    start_year = int(data.index.min().year)
    end_year = int(data.index.max().year)
    seconds_in_day = (
        data.index.hour * 3600
        + data.index.minute * 60
        + data.index.second
        + data.index.microsecond / 1_000_000
    )
    day_angle = 2 * np.pi * seconds_in_day / 86_400
    week_angle = 2 * np.pi * data.index.dayofweek / 7

    features["hour_of_day_sin"] = np.sin(day_angle)
    features["hour_of_day_cos"] = np.cos(day_angle)
    features["day_of_week_sin"] = np.sin(week_angle)
    features["day_of_week_cos"] = np.cos(week_angle)
    features["is_weekend"] = (data.index.dayofweek >= 5).astype(float)
    features["is_us_holiday"] = data.index.normalize().isin(
        us_holiday_dates(start_year, end_year)
    ).astype(float)

    return pd.concat([data, pd.DataFrame(features, index=data.index)], axis=1)


def us_holiday_dates(start_year: int, end_year: int) -> pd.DatetimeIndex:
    try:
        import holidays

        us_holidays = holidays.US(years=range(start_year, end_year + 1))
        return pd.to_datetime(list(us_holidays.keys()))
    except ImportError:
        from pandas.tseries.holiday import USFederalHolidayCalendar

        calendar = USFederalHolidayCalendar()
        return calendar.holidays(
            start=f"{start_year}-01-01",
            end=f"{end_year}-12-31",
        )


def add_multi_horizon_features(
    data: pd.DataFrame,
    squared_returns: pd.Series,
    feature_windows: list[str],
    target_horizons: list[str],
    freq: str,
) -> pd.DataFrame:
    features = {}
    rv_columns = []

    if {"high", "low", "close"}.issubset(data.columns):
        hl_range = np.log(data["high"] / data["low"]).replace([np.inf, -np.inf], np.nan)
        features["hl_range_5s"] = hl_range
    else:
        hl_range = None

    if {"open", "close"}.issubset(data.columns):
        features["bar_log_return_5s"] = (
            np.log(data["close"] / data["open"]).replace([np.inf, -np.inf], np.nan)
        )

    features["log_price"] = log_positive(data["close"])
    features["dist_from_ath"] = data["close"] / data["close"].cummax() - 1

    if {"buy_volume", "sell_volume"}.issubset(data.columns):
        total_side_volume = data["buy_volume"] + data["sell_volume"]
        features["buy_volume_share"] = safe_divide(data["buy_volume"], total_side_volume)
    elif {"taker_buy_base", "volume"}.issubset(data.columns):
        features["buy_volume_share"] = safe_divide(data["taker_buy_base"], data["volume"])

    if {"quote_volume", "trades"}.issubset(data.columns):
        features["avg_trade_size"] = safe_divide(data["quote_volume"], data["trades"])

    volume_col = first_existing(data.columns, ("volume", "base_volume"))
    trades_col = first_existing(data.columns, ("trades", "trade_count"))
    buy_col = first_existing(data.columns, ("buy_volume", "taker_buy_base"))

    all_windows = list(dict.fromkeys([*feature_windows, *target_horizons]))

    for horizon in all_windows:
        steps = horizon_to_steps(horizon, freq)
        rv = squared_returns.rolling(steps, min_periods=steps).sum()

        rv_col = f"log_RV_previous_{horizon}"
        rv_columns.append(rv_col)
        log_rv = log_positive(rv)

        features[f"horizon_steps_{horizon}"] = steps
        features[rv_col] = log_rv
        features[f"mom_{horizon}"] = (
            np.log(data["close"] / data["close"].shift(steps)).replace([np.inf, -np.inf], np.nan)
        )
        features[f"vol_{horizon}"] = data["ret_5s"].rolling(steps, min_periods=steps).std()
        downside_returns = data["ret_5s"].where(data["ret_5s"] < 0, 0.0)
        features[f"downside_vol_{horizon}"] = downside_returns.rolling(
            steps,
            min_periods=steps,
        ).std()
        features[f"log_rv_avg_{horizon}"] = log_rv.rolling(steps, min_periods=steps).mean()

        if volume_col:
            volume_avg = data[volume_col].rolling(steps, min_periods=steps).mean()
            if "quote_volume" in data.columns:
                features[f"log_dollar_vol_avg_{horizon}"] = log_positive(
                    data["quote_volume"].rolling(steps, min_periods=steps).mean()
                )
            features[f"volume_ratio_{horizon}"] = safe_divide(data[volume_col], volume_avg)
            features[f"volume_vol_{horizon}"] = data[volume_col].rolling(steps, min_periods=steps).std()

        if "quote_volume" in data.columns:
            amihud = safe_divide(data["ret_5s"].abs(), data["quote_volume"])
            features[f"amihud_illiq_{horizon}"] = amihud.rolling(steps, min_periods=steps).mean()

        if "high" in data.columns:
            features[f"dist_from_{horizon}_high"] = (
                data["close"] / data["high"].rolling(steps, min_periods=steps).max() - 1
            )
        if "low" in data.columns:
            features[f"dist_from_{horizon}_low"] = (
                data["close"] / data["low"].rolling(steps, min_periods=steps).min() - 1
            )
        if hl_range is not None:
            features[f"hl_range_avg_{horizon}"] = hl_range.rolling(steps, min_periods=steps).mean()

        if buy_col and volume_col:
            buy_sum = data[buy_col].rolling(steps, min_periods=steps).sum()
            volume_sum = data[volume_col].rolling(steps, min_periods=steps).sum()
            features[f"buy_volume_share_{horizon}"] = safe_divide(buy_sum, volume_sum)

        if trades_col:
            trade_avg = data[trades_col].rolling(steps, min_periods=steps).mean()
            features[f"trades_ratio_{horizon}"] = safe_divide(data[trades_col], trade_avg)

    for horizon in target_horizons:
        steps = horizon_to_steps(horizon, freq)
        target_rv = forward_rolling_sum(squared_returns, steps)
        features[f"target_log_RV_next_{horizon}"] = log_positive(target_rv)

    shortest = feature_windows[0]
    longest = feature_windows[-1]
    if f"vol_{shortest}" in features and f"vol_{longest}" in features:
        features[f"vol_ratio_{shortest}_to_{longest}"] = safe_divide(
            features[f"vol_{shortest}"],
            features[f"vol_{longest}"],
        )
    if f"log_RV_previous_{shortest}" in features and f"log_rv_avg_{longest}" in features:
        features[f"log_rv_ratio_{shortest}_to_{longest}"] = safe_divide(
            features[f"log_RV_previous_{shortest}"],
            features[f"log_rv_avg_{longest}"],
        )

    for rv_col in rv_columns:
        avg_col = rv_col.replace("log_RV_previous_", "log_rv_avg_")
        if avg_col in features:
            features[f"{rv_col}_minus_{avg_col}"] = features[rv_col] - features[avg_col]

    return pd.concat([data, pd.DataFrame(features, index=data.index)], axis=1).copy()


def categorize_15min_feature_columns(
    data: pd.DataFrame,
    feature_windows: list[str],
) -> tuple[list[str], list[str], list[str]]:
    seasonal_cols = [
        col
        for col in (
            "hour_of_day_sin",
            "hour_of_day_cos",
            "day_of_week_sin",
            "day_of_week_cos",
            "is_weekend",
            "is_us_holiday",
        )
        if col in data.columns
    ]

    raw_vol_patterns = (
        "log_RV_previous_",
        "vol_",
        "downside_vol_",
        "log_rv_avg_",
        "vol_ratio_",
        "log_rv_ratio_",
    )
    raw_vol_cols = [
        col
        for col in data.columns
        if col.startswith(raw_vol_patterns)
        and not col.startswith("target_")
        and not col.endswith(tuple(f"_lag_{lag}" for lag in (1, 2, 3, 6, 12, 36, 72, 180)))
    ]

    base_feature_cols = [
        "ret_5s",
        "hl_range_5s",
        "bar_log_return_5s",
        "log_price",
        "dist_from_ath",
        "buy_volume_share",
        "avg_trade_size",
    ]
    window_prefixes = (
        "mom_",
        "log_dollar_vol_avg_",
        "volume_ratio_",
        "volume_vol_",
        "amihud_illiq_",
        "dist_from_",
        "hl_range_avg_",
        "buy_volume_share_",
        "trades_ratio_",
    )
    zscore_like_cols = [
        col
        for col in data.columns
        if col in base_feature_cols
        or col.startswith(window_prefixes)
        or "_lag_" in col
    ]

    target_cols = [col for col in data.columns if col.startswith("target_log_RV_next_")]
    bookkeeping_cols = [col for col in data.columns if col.startswith("horizon_steps_")]
    raw_market_cols = [
        col
        for col in ("open", "high", "low", "close", "volume", "quote_volume", "trades", "trade_count")
        if col in data.columns
    ]
    excluded = set(target_cols + bookkeeping_cols + raw_market_cols)

    zscore_cols = [
        col
        for col in zscore_like_cols
        if col in data.columns and col not in excluded and col not in raw_vol_cols
    ]
    raw_vol_cols = [col for col in raw_vol_cols if col in data.columns and col not in excluded]

    return zscore_cols, raw_vol_cols, seasonal_cols


def normalize_features(
    data: pd.DataFrame,
    zscore_cols: list[str],
    zscore_window_steps: int,
) -> pd.DataFrame:
    data = data.sort_index().copy()
    normalized = {}

    for col in zscore_cols:
        if col not in data.columns:
            continue
        roll_mean = data[col].rolling(
            zscore_window_steps,
            min_periods=zscore_window_steps,
        ).mean()
        roll_std = data[col].rolling(
            zscore_window_steps,
            min_periods=zscore_window_steps,
        ).std()
        normalized[col] = (data[col] - roll_mean) / roll_std.replace(0, np.nan)

    if normalized:
        data[list(normalized)] = pd.DataFrame(normalized, index=data.index)
    return data


def finalize_15min_model_frame(
    data: pd.DataFrame,
    feature_windows: list[str],
    zscore_window_steps: int,
    target_col: str = "target_log_RV_next_15min",
) -> tuple[pd.DataFrame, list[str]]:
    if target_col not in data.columns:
        raise KeyError(f"Expected 15-minute target column '{target_col}'")

    data = add_seasonal_features(data.copy())
    zscore_cols, raw_vol_cols, seasonal_cols = categorize_15min_feature_columns(
        data,
        feature_windows,
    )

    data = normalize_features(data, zscore_cols, zscore_window_steps)

    fill_cols = [col for col in zscore_cols + seasonal_cols if col in data.columns]
    data[fill_cols] = data[fill_cols].fillna(0.0)

    required_cols = [target_col, *raw_vol_cols]
    required_cols = list(dict.fromkeys(col for col in required_cols if col in data.columns))
    data = data.dropna(subset=required_cols)

    feature_cols = list(dict.fromkeys(zscore_cols + raw_vol_cols + seasonal_cols))
    feature_cols = [col for col in feature_cols if col in data.columns and col != target_col]
    model_cols = ["timestamp", *feature_cols, target_col]

    data = data.reset_index(names="timestamp")
    return data[model_cols], feature_cols


def write_feature_metadata(
    output_path: Path,
    feature_cols: list[str],
    target_col: str,
    feature_windows: list[str],
    zscore_window: str,
    zscore_window_steps: int,
    freq: str,
    split_summary: dict[str, dict[str, str | int]] | None = None,
) -> None:
    feature_path = output_path.with_suffix(output_path.suffix + ".features.txt")
    metadata_path = output_path.with_suffix(output_path.suffix + ".metadata.json")

    feature_path.write_text("\n".join(feature_cols) + "\n", encoding="utf-8")
    metadata = {
        "target_col": target_col,
        "feature_count": len(feature_cols),
        "feature_windows": feature_windows,
        "zscore_window": zscore_window,
        "zscore_window_steps": zscore_window_steps,
        "frequency": freq,
        "feature_file": str(feature_path),
    }
    if split_summary is not None:
        metadata["splits"] = split_summary
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def split_panel(
    panel: pd.DataFrame,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if train_frac <= 0 or val_frac <= 0 or train_frac + val_frac >= 1:
        raise ValueError("Expected train_frac > 0, val_frac > 0, and train_frac + val_frac < 1")

    panel = panel.sort_values("timestamp").reset_index(drop=True)
    n = len(panel)
    train_end_idx = int(n * train_frac)
    val_end_idx = int(n * (train_frac + val_frac))

    train_panel = panel.iloc[:train_end_idx].copy()
    val_panel = panel.iloc[train_end_idx:val_end_idx].copy()
    test_panel = panel.iloc[val_end_idx:].copy()
    return train_panel, val_panel, test_panel


def split_output_path(output_path: Path, split_name: str) -> Path:
    return output_path.with_name(f"{output_path.stem}_{split_name}{output_path.suffix}")


def write_frame(frame: pd.DataFrame, output_path: Path) -> None:
    if output_path.suffix.lower() == ".parquet":
        frame.to_parquet(output_path, index=False)
    else:
        frame.to_csv(output_path, index=False)


def frame_time_summary(frame: pd.DataFrame, path: Path) -> dict[str, str | int]:
    if frame.empty:
        return {
            "rows": 0,
            "start": "",
            "end": "",
            "path": str(path),
        }
    return {
        "rows": len(frame),
        "start": str(frame["timestamp"].min()),
        "end": str(frame["timestamp"].max()),
        "path": str(path),
    }


def write_time_splits(
    model_frame: pd.DataFrame,
    output_path: Path,
    train_frac: float,
    val_frac: float,
) -> dict[str, dict[str, str | int]]:
    train_panel, val_panel, test_panel = split_panel(model_frame, train_frac, val_frac)
    split_frames = {
        "train": train_panel,
        "val": val_panel,
        "test": test_panel,
    }

    summary = {}
    for split_name, split_frame in split_frames.items():
        path = split_output_path(output_path, split_name)
        write_frame(split_frame, path)
        summary[split_name] = frame_time_summary(split_frame, path)
    return summary


def build_narx_dataset(
    bars: pd.DataFrame,
    freq: str = "5s",
    feature_windows: list[str] | None = None,
    target_horizons: list[str] | None = None,
    return_scale: float = 100.0,
    lags: list[int] | None = None,
    drop_incomplete_targets: bool = True,
) -> pd.DataFrame:
    feature_windows = feature_windows or list(DEFAULT_FEATURE_WINDOWS)
    target_horizons = target_horizons or list(DEFAULT_TARGET_HORIZONS)
    lags = lags or [1, 2, 3, 6, 12, 36, 72, 180]

    data = bars.copy()
    data["ret_5s"] = return_scale * np.log(data["close"] / data["close"].shift(1))
    data["ret_5s"] = data["ret_5s"].replace([np.inf, -np.inf], np.nan)

    squared_returns = data["ret_5s"].pow(2)
    data = add_multi_horizon_features(
        data,
        squared_returns,
        feature_windows,
        target_horizons,
        freq,
    )

    lag_columns = [
        "ret_5s",
        "volume",
        "quote_volume",
        "trades",
        "trade_count",
        "hl_range_5s",
        "bar_log_return_5s",
        "buy_volume_share",
        "avg_trade_size",
        *[f"log_RV_previous_{window}" for window in feature_windows],
    ]
    data = add_lag_features(data, lag_columns, lags)

    required = [f"log_RV_previous_{window}" for window in feature_windows]
    if drop_incomplete_targets:
        required += [f"target_log_RV_next_{horizon}" for horizon in target_horizons]
    data = data.dropna(subset=required)
    return data


def parse_lags(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare 5-second CryptoLake data for NARX volatility forecasts."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input csv/parquet file or directory.")
    parser.add_argument("--output", required=True, type=Path, help="Output prepared csv/parquet path.")
    parser.add_argument("--timestamp-col", default=None, help="Timestamp column if auto-detection fails.")
    parser.add_argument("--start", default=None, help="Optional inclusive start timestamp.")
    parser.add_argument("--end", default=None, help="Optional exclusive end timestamp.")
    parser.add_argument("--freq", default="5s", help="Data interval. Default: 5s.")
    parser.add_argument(
        "--feature-windows",
        default=",".join(DEFAULT_FEATURE_WINDOWS),
        help="Comma-separated lookback windows for input features. Default: 15min,30min,1h,3h,6h,1d,1w.",
    )
    parser.add_argument(
        "--target-horizons",
        default=",".join(DEFAULT_TARGET_HORIZONS),
        help="Comma-separated future volatility targets. Default: 15min.",
    )
    parser.add_argument("--return-scale", default=100.0, type=float)
    parser.add_argument("--lags", default="1,2,3,6,12,36,72,180")
    parser.add_argument(
        "--zscore-window",
        default="1w",
        help="Rolling window used to Z-score selected features. Default: 1w.",
    )
    parser.add_argument("--train-frac", default=0.8, type=float)
    parser.add_argument("--val-frac", default=0.1, type=float)
    parser.add_argument(
        "--skip-splits",
        action="store_true",
        help="Only write the full model table, without train/val/test files.",
    )
    parser.add_argument(
        "--keep-partial-targets",
        action="store_true",
        help="Keep rows even if some future target horizons are unavailable.",
    )
    parser.add_argument("--fill-missing-bars", action="store_true")
    args = parser.parse_args()

    print("stage=load_data", flush=True)
    raw = load_cryptolake_data(args.input, args.timestamp_col, args.start, args.end)
    print(f"raw_rows={len(raw):,}", flush=True)

    print("stage=make_5s_bars", flush=True)
    bars = make_5s_bars(raw, freq=args.freq, fill_missing_bars=args.fill_missing_bars)
    print(f"bar_rows={len(bars):,}", flush=True)

    feature_windows = parse_horizons(args.feature_windows)
    target_horizons = parse_horizons(args.target_horizons)
    print("stage=build_features", flush=True)
    dataset = build_narx_dataset(
        bars,
        freq=args.freq,
        feature_windows=feature_windows,
        target_horizons=target_horizons,
        return_scale=args.return_scale,
        lags=parse_lags(args.lags),
        drop_incomplete_targets=not args.keep_partial_targets,
    )
    target_col = "target_log_RV_next_15min"
    zscore_window = normalize_horizon(args.zscore_window)
    zscore_window_steps = horizon_to_steps(zscore_window, args.freq)
    print("stage=normalize_and_clean", flush=True)
    model_frame, feature_cols = finalize_15min_model_frame(
        dataset,
        feature_windows=feature_windows,
        zscore_window_steps=zscore_window_steps,
        target_col=target_col,
    )

    print("stage=write_outputs", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_frame(model_frame, args.output)
    split_summary = None
    if not args.skip_splits:
        split_summary = write_time_splits(
            model_frame,
            args.output,
            train_frac=args.train_frac,
            val_frac=args.val_frac,
        )
    write_feature_metadata(
        args.output,
        feature_cols,
        target_col,
        feature_windows,
        zscore_window,
        zscore_window_steps,
        args.freq,
        split_summary=split_summary,
    )

    print(f"rows={len(model_frame):,}")
    print(f"feature_columns={len(feature_cols):,}")
    print(f"target={target_col}")
    print(f"zscore_window_steps={zscore_window_steps}")
    print(f"saved={args.output}")
    print(f"features={args.output.with_suffix(args.output.suffix + '.features.txt')}")
    print(f"metadata={args.output.with_suffix(args.output.suffix + '.metadata.json')}")
    if split_summary is not None:
        for split_name, split in split_summary.items():
            print(
                f"{split_name}: {split['start']} to {split['end']} "
                f"({split['rows']:,} rows) saved={split['path']}"
            )
    for window in feature_windows:
        print(f"feature_window_steps_{window}={horizon_to_steps(window, args.freq)}")
    for horizon in target_horizons:
        print(f"target_horizon_steps_{horizon}={horizon_to_steps(horizon, args.freq)}")


if __name__ == "__main__":
    main()
