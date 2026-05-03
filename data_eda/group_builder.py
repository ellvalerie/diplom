from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl


def _rule_to_expr(rule: dict[str, Any]) -> pl.Expr:
    expr = pl.lit(True)
    for col, value in rule.items():
        expr = expr & (pl.col(col) == value)
    return expr


def build_group_lookup(df: pl.DataFrame, group_config: dict[str, list[dict[str, Any]]]) -> pl.DataFrame:
    """
    Строит lookup-таблицу:
    upc, descrip, size -> product_group
    """
    product_info = (
        df.select(["upc", "descrip", "size"])
        .unique()
        .sort(["descrip", "size", "upc"])
    )

    expr = pl.lit(None, dtype=pl.Utf8)

    for group_name, rules in group_config.items():
        group_expr = None
        for rule in rules:
            rule_expr = _rule_to_expr(rule)
            group_expr = rule_expr if group_expr is None else (group_expr | rule_expr)

        expr = pl.when(group_expr).then(pl.lit(group_name)).otherwise(expr)

    lookup = product_info.with_columns(expr.alias("product_group"))
    return lookup


def build_group_expected_counts(
    df: pl.DataFrame,
    group_config: dict[str, list[dict[str, Any]]],
) -> pl.DataFrame:
    """
    Считает, сколько уникальных UPC должно входить в каждую группу
    согласно реально найденным товарам в данных.
    """
    lookup = build_group_lookup(df, group_config)

    expected = (
        lookup
        .filter(pl.col("product_group").is_not_null())
        .group_by("product_group")
        .agg(
            pl.col("upc").n_unique().alias("expected_n_upcs")
        )
        .sort("product_group")
    )
    return expected


def attach_product_group(
    df: pl.DataFrame,
    group_config: dict[str, list[dict[str, Any]]],
    drop_unmatched: bool = True,
) -> pl.DataFrame:
    """
    Добавляет колонку product_group в исходный long panel.
    """
    lookup = build_group_lookup(df, group_config)

    out = df.join(
        lookup.select(["upc", "product_group"]),
        on="upc",
        how="left",
    )

    if drop_unmatched:
        out = out.filter(pl.col("product_group").is_not_null())

    return out


def filter_full_group_composition(
    grouped_df: pl.DataFrame,
    expected_counts: pl.DataFrame,
) -> pl.DataFrame:
    """
    Оставляет только те store × week × product_group,
    где внутри группы присутствуют все ожидаемые SKU.
    """
    observed = (
        grouped_df.group_by(["store", "week", "product_group"])
        .agg(
            pl.col("upc").n_unique().alias("n_upcs_in_group")
        )
        .join(expected_counts, on="product_group", how="left")
        .with_columns(
            (pl.col("n_upcs_in_group") == pl.col("expected_n_upcs")).alias("full_group_composition")
        )
    )

    full_keys = (
        observed
        .filter(pl.col("full_group_composition"))
        .select(["store", "week", "product_group"])
    )

    out = grouped_df.join(
        full_keys,
        on=["store", "week", "product_group"],
        how="inner",
    )

    return out


def build_group_panel(
    df: pl.DataFrame,
    group_config: dict[str, list[dict[str, Any]]],
    drop_unmatched: bool = True,
    require_full_group_composition: bool = True,
) -> pl.DataFrame:
    """
    Агрегирует long panel на уровень:
    store × week × product_group

    Если require_full_group_composition=True, то перед агрегацией
    оставляются только те наблюдения группы, где присутствуют все SKU,
    входящие в соответствующую product_group.
    """
    grouped_df = attach_product_group(
        df=df,
        group_config=group_config,
        drop_unmatched=drop_unmatched,
    )

    expected_counts = build_group_expected_counts(df, group_config)

    if require_full_group_composition:
        grouped_df = filter_full_group_composition(grouped_df, expected_counts)

    agg_exprs = [
        pl.col("move").sum().alias("group_move"),
        pl.col("sales_value").sum().alias("group_sales_value"),
        pl.col("promo_any").max().alias("promo_any"),
        pl.len().alias("n_rows_in_group"),
        pl.col("upc").n_unique().alias("n_upcs_in_group"),
    ]

    optional_promo_cols = [
        "promo_bonus_buy",
        "promo_coupon",
        "promo_simple_reduction",
        "promo_other",
    ]
    for col in optional_promo_cols:
        if col in grouped_df.columns:
            agg_exprs.append(pl.col(col).max().alias(col))

    panel = (
        grouped_df.group_by(["store", "week", "product_group"])
        .agg(agg_exprs)
        .join(expected_counts, on="product_group", how="left")
        .with_columns(
            (pl.col("group_sales_value") / pl.col("group_move")).alias("group_unit_price")
        )
        .with_columns(
            pl.col("group_move").log().alias("log_group_move"),
            pl.col("group_unit_price").log().alias("log_group_unit_price"),
        )
        .sort(["store", "week", "product_group"])
    )

    return panel


def build_group_summary(group_panel: pl.DataFrame) -> pl.DataFrame:
    return (
        group_panel.group_by("product_group")
        .agg(
            pl.len().alias("n_obs"),
            pl.col("store").n_unique().alias("n_stores"),
            pl.col("week").n_unique().alias("n_weeks"),
            pl.col("group_move").mean().alias("mean_group_move"),
            pl.col("group_move").median().alias("median_group_move"),
            pl.col("group_move").std().alias("sd_group_move"),
            pl.col("group_unit_price").mean().alias("mean_group_unit_price"),
            pl.col("group_unit_price").median().alias("median_group_unit_price"),
            pl.col("group_unit_price").std().alias("sd_group_unit_price"),
            (pl.col("group_unit_price").std() / pl.col("group_unit_price").mean()).alias("cv_group_unit_price"),
            pl.col("group_sales_value").sum().alias("total_group_revenue"),
            pl.col("promo_any").mean().alias("promo_share"),
            pl.col("expected_n_upcs").max().alias("expected_n_upcs"),
            pl.col("n_upcs_in_group").min().alias("min_n_upcs_in_group"),
            pl.col("n_upcs_in_group").max().alias("max_n_upcs_in_group"),
        )
        .sort("total_group_revenue", descending=True)
    )


def build_group_wide(group_panel: pl.DataFrame) -> pl.DataFrame:
    """
    Строит wide panel на уровне store × week для дальнейших регрессий.
    """
    measures = ["group_move", "group_unit_price", "group_sales_value", "promo_any"]

    parts = []
    for measure in measures:
        tmp = (
            group_panel.select(["store", "week", "product_group", measure])
            .pivot(
                index=["store", "week"],
                on="product_group",
                values=measure,
                aggregate_function="first",
            )
        )
        rename_map = {
            c: f"{measure}_{c}"
            for c in tmp.columns
            if c not in {"store", "week"}
        }
        parts.append(tmp.rename(rename_map))

    wide = parts[0]
    for p in parts[1:]:
        wide = wide.join(p, on=["store", "week"], how="outer_coalesce")

    return wide.sort(["store", "week"])


def save_group_outputs(
    df: pl.DataFrame,
    group_config: dict[str, list[dict[str, Any]]],
    out_dir: str | Path,
    drop_unmatched: bool = True,
    require_full_group_composition: bool = True,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    group_panel = build_group_panel(
        df,
        group_config,
        drop_unmatched=drop_unmatched,
        require_full_group_composition=require_full_group_composition,
    )
    group_summary = build_group_summary(group_panel)
    group_wide = build_group_wide(group_panel)

    group_panel.write_parquet(out_dir / "group_panel.parquet")
    group_summary.write_csv(out_dir / "group_summary.csv")
    group_wide.write_parquet(out_dir / "group_wide.parquet")

    lookup = build_group_lookup(df, group_config)
    lookup.write_csv(out_dir / "group_lookup.csv")

    expected_counts = build_group_expected_counts(df, group_config)
    expected_counts.write_csv(out_dir / "group_expected_counts.csv")

    return group_panel, group_summary, group_wide