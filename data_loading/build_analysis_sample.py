from __future__ import annotations

import argparse

import polars as pl

from ..utils import ensure_dir, print_section, write_csv, write_parquet


def select_candidate_skus(
    df: pl.DataFrame,
    top_n: int = 15,
    exclude_display_like: bool = True,
) -> pl.DataFrame:
    sku_stats = (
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

    if exclude_display_like and "descrip" in sku_stats.columns:
        sku_stats = sku_stats.filter(
            ~pl.col("descrip").fill_null("").str.contains("DISPLAY|CASE CODE|FULL CASE", literal=False)
        )

    return sku_stats.head(top_n)


def filter_sample(df: pl.DataFrame, sku_list: list[int]) -> pl.DataFrame:
    return df.filter(pl.col("upc").is_in(sku_list)).sort(["store", "week", "upc"])


def build_store_week_wide(df: pl.DataFrame) -> pl.DataFrame:
    measures = ["move", "unit_price", "sales_value", "promo_any"]

    parts = []
    for measure in measures:
        tmp = (
            df.select(["store", "week", "upc", measure])
            .with_columns(pl.col("upc").cast(pl.Utf8).alias("upc_str"))
            .pivot(index=["store", "week"], on="upc_str", values=measure, aggregate_function="first")
        )
        rename_map = {c: f"{measure}_{c}" for c in tmp.columns if c not in {"store", "week"}}
        parts.append(tmp.rename(rename_map))

    wide = parts[0]
    for p in parts[1:]:
        wide = wide.join(p, on=["store", "week"], how="outer_coalesce")
    return wide.sort(["store", "week"])

def main_sample_builder(out_dir, clean_data, sku_list=None, top_n=15) -> None:
    out_dir = ensure_dir(out_dir)
    df = pl.read_parquet(clean_data)

    candidate_skus = select_candidate_skus(df, top_n=top_n)
    write_csv(candidate_skus, out_dir / "candidate_skus.csv")

    print_section("CANDIDATE SKUS")
    print(candidate_skus)

    if sku_list is not None and len(sku_list) > 0:
        sample = filter_sample(df, sku_list)
        wide = build_store_week_wide(sample)

        print_section("FINAL SAMPLE SUMMARY")
        print(
            sample.select(
                pl.len().alias("rows"),
                pl.col("store").n_unique().alias("n_stores"),
                pl.col("week").n_unique().alias("n_weeks"),
                pl.col("upc").n_unique().alias("n_upcs"),
                pl.col("promo_any").mean().alias("promo_share"),
            )
        )

        write_parquet(sample, out_dir / "analysis_sample_long.parquet")
        write_parquet(wide, out_dir / "analysis_sample_wide.parquet")
        print(f"\nSaved:\n- {out_dir / 'analysis_sample_long.parquet'}\n- {out_dir / 'analysis_sample_wide.parquet'}")
    else:
        print("\nNo sku_list supplied, so I only saved candidate_skus.csv.")