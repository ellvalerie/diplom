from __future__ import annotations

import polars as pl


REQUIRED_AIDS_COLUMNS = {
    "store",
    "week",
    "product_group",
    "group_move",
    "group_sales_value",
    "group_unit_price",
}


OPTIONAL_PROMO_COLUMNS = [
    "promo_any",
    "promo_share",
]


def _check_required_columns(df: pl.DataFrame, required: set[str]) -> None:
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def prepare_aids_data(
    group_panel: pl.DataFrame,
    group_col: str = "product_group",
    require_full_panel: bool = True,
    cf_terms: pl.DataFrame | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Готовит данные для LA/AIDS из group_panel.

    Parameters
    ----------
    group_panel : pl.DataFrame
        Датасет уровня store × week × product_group.
    group_col : str
        Имя колонки с группой товара.
    require_full_panel : bool
        Если True, оставляет только те store-week, где присутствуют все группы.
    cf_terms : pl.DataFrame | None
        Опциональная таблица control-function terms:
        store, week, product_group, cf_resid
        (и, если есть, log_price_hat)

    Returns
    -------
    aids_long : pl.DataFrame
        Long-format датасет для LA/AIDS.
    aids_wide_prices : pl.DataFrame
        Wide-format матрица лог-цен по store × week.
    aids_meta : pl.DataFrame
        Краткая диагностика структуры панели.
    """
    _check_required_columns(group_panel, REQUIRED_AIDS_COLUMNS)

    df = group_panel.clone()

    promo_cols_present = [c for c in OPTIONAL_PROMO_COLUMNS if c in df.columns]

    groups = (
        df.select(group_col)
        .unique()
        .sort(group_col)
        .get_column(group_col)
        .to_list()
    )
    n_groups = len(groups)

    sw_counts = (
        df.group_by(["store", "week"])
        .agg(pl.col(group_col).n_unique().alias("n_groups_present"))
        .with_columns(
            (pl.col("n_groups_present") == n_groups).alias("is_full_panel")
        )
    )

    if require_full_panel:
        full_sw = sw_counts.filter(pl.col("is_full_panel")).select(["store", "week"])
        df = df.join(full_sw, on=["store", "week"], how="inner")

    totals = (
        df.group_by(["store", "week"])
        .agg(
            pl.col("group_sales_value").sum().alias("category_expenditure"),
            pl.col(group_col).n_unique().alias("n_groups_present"),
        )
    )

    df = df.join(totals, on=["store", "week"], how="left")

    df = df.with_columns(
        (pl.col("group_sales_value") / pl.col("category_expenditure")).alias("budget_share"),
        pl.when(pl.col("group_unit_price") > 0)
        .then(pl.col("group_unit_price").log())
        .otherwise(None)
        .alias("log_price"),
        pl.when(pl.col("category_expenditure") > 0)
        .then(pl.col("category_expenditure").log())
        .otherwise(None)
        .alias("log_category_expenditure"),
    )

    stone = (
        df.group_by(["store", "week"])
        .agg(
            (pl.col("budget_share") * pl.col("log_price")).sum().alias("log_stone_price_index")
        )
    )

    df = df.join(stone, on=["store", "week"], how="left")

    df = df.with_columns(
        (pl.col("log_category_expenditure") - pl.col("log_stone_price_index")).alias("log_real_expenditure")
    )

    group_index_df = pl.DataFrame({
        group_col: groups,
        "group_index": list(range(n_groups)),
    })

    df = df.join(group_index_df, on=group_col, how="left")

    if cf_terms is not None:
        needed_cf_cols = {"store", "week", group_col, "cf_resid"}
        missing_cf = sorted(needed_cf_cols - set(cf_terms.columns))
        if missing_cf:
            raise ValueError(f"cf_terms is missing required columns: {missing_cf}")

        keep_cf_cols = [
            c for c in ["store", "week", group_col, "cf_resid", "log_price_hat"]
            if c in cf_terms.columns
        ]

        df = df.join(
            cf_terms.select(keep_cf_cols),
            on=["store", "week", group_col],
            how="left",
        )
    else:
        df = df.with_columns(
            pl.lit(None).cast(pl.Float64).alias("cf_resid")
        )

    long_cols = [
        "store",
        "week",
        group_col,
        "group_index",
        "group_move",
        "group_sales_value",
        "group_unit_price",
        "category_expenditure",
        "budget_share",
        "log_price",
        "log_stone_price_index",
        "log_real_expenditure",
        "cf_resid",
    ] + promo_cols_present

    if "log_price_hat" in df.columns:
        long_cols.append("log_price_hat")

    aids_long = (
        df.select(long_cols)
        .sort(["store", "week", group_col])
    )

    aids_wide_prices = (
        aids_long.select(["store", "week", group_col, "log_price"])
        .pivot(
            index=["store", "week"],
            on=group_col,
            values="log_price",
            aggregate_function="first",
        )
        .sort(["store", "week"])
    )

    total_sw = sw_counts.height
    full_sw_count = sw_counts.filter(pl.col("is_full_panel")).height

    group_presence = (
        group_panel.group_by(group_col)
        .agg(
            pl.len().alias("n_obs"),
            pl.col("store").n_unique().alias("n_stores"),
            pl.col("week").n_unique().alias("n_weeks"),
        )
        .sort(group_col)
        .with_columns(pl.lit("group_presence").alias("metric_block"))
    )

    panel_rows = [
        ("n_groups", float(n_groups)),
        ("n_store_week_total", float(total_sw)),
        ("n_store_week_full", float(full_sw_count)),
        ("share_full_store_week", float(full_sw_count / total_sw) if total_sw > 0 else None),
        ("n_rows_aids_long", float(aids_long.height)),
        (
            "mean_budget_share_sum_check",
            float(
                aids_long.group_by(["store", "week"])
                .agg(pl.col("budget_share").sum().alias("share_sum"))
                .select(pl.col("share_sum").mean())
                .item()
            ) if aids_long.height > 0 else None
        ),
        ("has_promo_any", float("promo_any" in promo_cols_present)),
        ("has_promo_share", float("promo_share" in promo_cols_present)),
    ]

    if "promo_any" in aids_long.columns:
        promo_any_mean = aids_long.select(pl.col("promo_any").mean()).item()
        panel_rows.append(("mean_promo_any", float(promo_any_mean) if promo_any_mean is not None else None))

    if "promo_share" in aids_long.columns:
        promo_share_mean = aids_long.select(pl.col("promo_share").mean()).item()
        panel_rows.append(("mean_promo_share", float(promo_share_mean) if promo_share_mean is not None else None))

    if "cf_resid" in aids_long.columns:
        cf_nonnull_share = aids_long.select(pl.col("cf_resid").is_not_null().mean()).item()
        panel_rows.append(
            ("share_nonnull_cf_resid", float(cf_nonnull_share) if cf_nonnull_share is not None else None)
        )

    panel_meta = pl.DataFrame({
        "metric_block": ["panel_summary"] * len(panel_rows),
        "metric": [x[0] for x in panel_rows],
        "value": [x[1] for x in panel_rows],
    })

    group_meta_long = (
        group_presence
        .melt(
            id_vars=[group_col, "metric_block"],
            variable_name="metric",
            value_name="value",
        )
        .with_columns(
            (pl.col("metric") + " | " + pl.col(group_col).cast(pl.Utf8)).alias("metric"),
            pl.col("value").cast(pl.Float64),
        )
        .select(["metric_block", "metric", "value"])
    )

    aids_meta = pl.concat([panel_meta, group_meta_long], how="vertical")

    return aids_long, aids_wide_prices, aids_meta