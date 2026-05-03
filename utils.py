from __future__ import annotations

from pathlib import Path
from typing import Iterable

import polars as pl


REQUIRED_MOVEMENT_COLUMNS = {
    "store", "upc", "week", "move", "price", "qty", "profit", "sale", "ok"
}

DEFAULT_UPC_COLUMNS = [
    "upc", "descrip", "size", "case", "nitem", "com_code"
]


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalize_columns(df: pl.DataFrame) -> pl.DataFrame:
    rename_map = {}
    for c in df.columns:
        normalized = c.strip().lower().replace(" ", "_")
        rename_map[c] = normalized
    return df.rename(rename_map)


def assert_required_columns(df: pl.DataFrame, required: Iterable[str], df_name: str) -> None:
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"{df_name} is missing required columns: {missing}")


def standardize_sale_column(df: pl.DataFrame, sale_col: str = "sale") -> pl.DataFrame:
    cleaned = (
        pl.col(sale_col)
        .cast(pl.Utf8, strict=False)
        .str.strip_chars()
        .str.to_uppercase()
        .replace("", None)
    )

    known_codes = ["B", "C", "S"]

    return (
        df.with_columns(cleaned.alias("sale_code"))
        .with_columns(
            pl.when(pl.col("sale_code").is_not_null()).then(1).otherwise(0).alias("promo_any"),
            (pl.col("sale_code") == "B").cast(pl.Int8).alias("promo_bonus_buy"),
            (pl.col("sale_code") == "C").cast(pl.Int8).alias("promo_coupon"),
            (pl.col("sale_code") == "S").cast(pl.Int8).alias("promo_simple_reduction"),
            (
                pl.col("sale_code").is_not_null() &
                (~pl.col("sale_code").is_in(known_codes))
            ).cast(pl.Int8).alias("promo_other"),
        )
    )


def print_section(title: str) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def write_csv(df: pl.DataFrame, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    df.write_csv(path)


def write_parquet(df: pl.DataFrame, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    df.write_parquet(path)

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl


def build_week_decode(
    max_week: int,
    first_start_date: str = "09/14/89",
    date_format: str = "%m/%d/%y",
) -> pl.DataFrame:
    start_dt = datetime.strptime(first_start_date, date_format)

    rows = []
    for week in range(1, max_week + 1):
        week_start = start_dt + timedelta(days=7 * (week - 1))
        week_end = week_start + timedelta(days=6)

        rows.append({
            "week": week,
            "start_date": week_start.date(),
            "end_date": week_end.date(),
            "year": week_start.year,
            "quarter": (week_start.month - 1) // 3 + 1,
            "month": week_start.month,
        })

    return pl.DataFrame(rows)
