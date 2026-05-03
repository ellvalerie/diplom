from __future__ import annotations

import argparse
import sys
from pathlib import Path


import polars as pl

from utils import (
    DEFAULT_UPC_COLUMNS,
    REQUIRED_MOVEMENT_COLUMNS,
    assert_required_columns,
    ensure_dir,
    normalize_columns,
    print_section,
    standardize_sale_column,
    write_csv,
    write_parquet,
)


def read_upc(upc_path: str | Path) -> pl.DataFrame:
    upc = pl.read_csv(upc_path, encoding="utf8-lossy", infer_schema_length=10000)
    upc = normalize_columns(upc)
    if "upc" not in upc.columns:
        raise ValueError("UPC file must contain an 'upc' column.")
    return upc


def read_movement(movement_path: str | Path) -> pl.DataFrame:
    movement = pl.read_csv(
        movement_path,
        encoding="utf8-lossy",
        infer_schema_length=10000,
        schema_overrides={
            "STORE": pl.Int64,
            "UPC": pl.Int64,
            "WEEK": pl.Int64,
            "MOVE": pl.Float64,
            "PRICE": pl.Float64,
            "QTY": pl.Float64,
            "PROFIT": pl.Float64,
            "SALE": pl.String,
            "OK": pl.Int64,
        },
    )
    movement = normalize_columns(movement)
    assert_required_columns(movement, REQUIRED_MOVEMENT_COLUMNS, "movement")
    return movement


def audit_duplicates(df: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    dupes = (
        df.group_by(["store", "upc", "week"])
        .len()
        .filter(pl.col("len") > 1)
        .sort("len", descending=True)
    )
    n_dup_rows = 0 if dupes.is_empty() else int(dupes["len"].sum() - dupes.height)
    return dupes, n_dup_rows


def clean_movement(movement: pl.DataFrame):
    raw_n = movement.height

    movement = movement.with_columns(
        pl.col("store").cast(pl.Int64, strict=False),
        pl.col("upc").cast(pl.Int64, strict=False),
        pl.col("week").cast(pl.Int64, strict=False),
        pl.col("move").cast(pl.Float64, strict=False),
        pl.col("price").cast(pl.Float64, strict=False),
        pl.col("qty").cast(pl.Float64, strict=False),
        pl.col("profit").cast(pl.Float64, strict=False),
        pl.col("ok").cast(pl.Int64, strict=False),
    )

    movement = standardize_sale_column(movement)

    dupes, n_dup_rows = audit_duplicates(movement)

    cleaned = (
        movement
        .filter(pl.col("ok") == 1)
        .filter(pl.col("qty") > 0)
        .filter(pl.col("price") > 0)
        .with_columns((pl.col("price") / pl.col("qty")).alias("unit_price"))
        .filter(pl.col("move") > 0)
        .filter(pl.col("unit_price") > 0)
        .with_columns(
            (pl.col("unit_price") * pl.col("move")).alias("sales_value"),
            pl.col("move").log().alias("log_move"),
            pl.col("unit_price").log().alias("log_unit_price"),
        )
    )

    stats = {
        "rows_raw": raw_n,
        "rows_clean": cleaned.height,
        "rows_removed": raw_n - cleaned.height,
        "duplicate_keys": dupes.height,
        "duplicate_extra_rows": n_dup_rows,
    }
    return cleaned, stats, dupes


def join_upc(cleaned_movement: pl.DataFrame, upc: pl.DataFrame) -> pl.DataFrame:
    available_upc_cols = [c for c in DEFAULT_UPC_COLUMNS if c in upc.columns]
    joined = cleaned_movement.join(
        upc.select(available_upc_cols).unique(subset=["upc"]),
        on="upc",
        how="left",
    )
    return joined


def build_dataset(upc_path: str | Path, movement_path: str | Path):
    upc = read_upc(upc_path)
    movement = read_movement(movement_path)
    cleaned, stats, dupes = clean_movement(movement)
    df = join_upc(cleaned, upc)
    stats["n_stores"] = df["store"].n_unique()
    stats["n_weeks"] = df["week"].n_unique()
    stats["n_upcs"] = df["upc"].n_unique()
    return df, stats, dupes

def main_loader(out_dir, upc_path, movement_path) -> None: 
    out_dir = ensure_dir(out_dir)
    df, stats, dupes = build_dataset(upc_path, movement_path)
    
    print_section("CLEANING SUMMARY")
    for k, v in stats.items():
        print(f"{k}: {v}")

    print_section("RANGE CHECKS")
    print(
        df.select(
            pl.col("move").min().alias("move_min"),
            pl.col("move").max().alias("move_max"),
            pl.col("unit_price").min().alias("unit_price_min"),
            pl.col("unit_price").max().alias("unit_price_max"),
            pl.col("sales_value").min().alias("sales_value_min"),
            pl.col("sales_value").max().alias("sales_value_max"),
            pl.col("week").min().alias("week_min"),
            pl.col("week").max().alias("week_max"),
        )
    )

    print_section("TOP SKUS BY TOTAL UNITS")
    top_skus = (
        df.group_by(["upc", "descrip", "size"])
        .agg(
            pl.col("move").sum().alias("total_units"),
            pl.col("sales_value").sum().alias("total_revenue"),
            pl.col("store").n_unique().alias("n_stores"),
            pl.col("week").n_unique().alias("n_weeks"),
            pl.col("unit_price").mean().alias("avg_unit_price"),
            pl.col("unit_price").std().alias("sd_unit_price"),
            (pl.col("unit_price").std() / pl.col("unit_price").mean()).alias("cv"),
            pl.col("promo_any").mean().alias("promo_share"),
        )
        .sort("total_units", descending=True)
    )
    print(top_skus.head(15))

    write_parquet(df, out_dir / "clean_panel.parquet")
    write_csv(top_skus, out_dir / "top_skus.csv")

    if not dupes.is_empty():
        write_csv(dupes, out_dir / "duplicate_store_upc_week_keys.csv")
        print("\nSaved duplicate key report to duplicate_store_upc_week_keys.csv")

    print(f"\nSaved cleaned data to: {out_dir / 'clean_panel.parquet'}")