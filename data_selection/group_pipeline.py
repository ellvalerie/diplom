from __future__ import annotations

from itertools import combinations
from typing import Iterable

import polars as pl
import matplotlib.pyplot as plt
import numpy as np

from selection_utils import build_product_info, pairwise_corr_polars, median_offdiag_corr


# =========================================================
# Config -> groups
# =========================================================

def build_group_lookup_from_labels(
    config: dict[str, list[str]]
) -> pl.DataFrame:
    rows = []
    for group_name, labels in config.items():
        for lbl in labels:
            rows.append({
                "product_label": lbl,
                "product_group": group_name,
            })
    return pl.DataFrame(rows)


def attach_product_groups_from_config(
    df: pl.DataFrame,
    config: dict[str, list[str]],
    drop_unmatched: bool = True,
    other_group_name: str | None = None,
) -> pl.DataFrame:
    product_info = build_product_info(df)
    group_lookup = build_group_lookup_from_labels(config)

    label_map = (
        product_info
        .select(["upc", "descrip", "size", "product_label"])
        .join(group_lookup, on="product_label", how="left")
        .select(["upc", "product_label", "product_group"])
    )

    out = df.join(label_map, on="upc", how="left")

    if other_group_name is not None:
        out = out.with_columns(
            pl.col("product_group").fill_null(other_group_name)
        )
    elif drop_unmatched:
        out = out.filter(pl.col("product_group").is_not_null())

    return out


def add_dominicks_unit_costs(
    df: pl.DataFrame,
    price_col: str = "price",
    qty_col: str = "qty",
    move_col: str = "move",
    profit_col: str = "profit",
) -> pl.DataFrame:
    """
    Dominick's raw movement logic:
    - price = bundle price
    - qty = bundle size
    - move = actual item units sold
    - profit = gross margin percent

    Строим unit-level retail price и unit AAC cost.
    """
    out = df.with_columns([
        (pl.col(price_col) / pl.col(qty_col)).alias("unit_price"),
        (pl.col(price_col) * pl.col(move_col) / pl.col(qty_col)).alias("sales_value"),
        (pl.col(profit_col) / 100.0).alias("gross_margin_pct"),
    ])

    out = out.with_columns([
        (pl.col("unit_price") * (1.0 - pl.col("gross_margin_pct"))).alias("unit_aac_cost"),
        (pl.col("unit_price") * pl.col("gross_margin_pct")).alias("unit_margin_dollars"),
    ])

    out = out.with_columns([
        (pl.col("unit_aac_cost") * pl.col(move_col)).alias("aac_cost_value"),
        (pl.col("unit_margin_dollars") * pl.col(move_col)).alias("margin_value"),
    ])

    return out

def build_group_panel_from_config(
    df: pl.DataFrame,
    config: dict[str, list[str]],
    drop_unmatched: bool = True,
    other_group_name: str | None = None
) -> pl.DataFrame:
    grouped_df = attach_product_groups_from_config(
        df=df,
        config=config,
        drop_unmatched=drop_unmatched,
        other_group_name=other_group_name,
    )

    expected_group_sizes = (
        grouped_df.select(["product_group", "upc"])
        .unique()
        .group_by("product_group")
        .agg(pl.col("upc").n_unique().alias("expected_n_upcs"))
    )

    agg_exprs = [
        pl.col("move").sum().alias("group_move"),
        pl.col("sales_value").sum().alias("group_sales_value"),

        pl.col("aac_cost_value").sum().alias("group_aac_cost_value"),
        pl.col("margin_value").sum().alias("group_margin_value"),

        pl.col("promo_any").max().alias("promo_any"),
        pl.col("promo_any").mean().alias("promo_share"),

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
        grouped_df
        .group_by(["store", "week", "product_group"])
        .agg(agg_exprs)
        .join(expected_group_sizes, on="product_group", how="left")
        .with_columns([
            pl.when(pl.col("group_move") > 0)
            .then(pl.col("group_sales_value") / pl.col("group_move"))
            .otherwise(None)
            .alias("group_unit_price"),

            pl.when(pl.col("group_move") > 0)
            .then(pl.col("group_aac_cost_value") / pl.col("group_move"))
            .otherwise(None)
            .alias("group_unit_aac_cost"),

            pl.when(pl.col("group_move") > 0)
            .then(pl.col("group_margin_value") / pl.col("group_move"))
            .otherwise(None)
            .alias("group_unit_margin_dollars"),
        ])
        .with_columns([
            pl.when(pl.col("group_unit_price") > 0)
            .then(
                1.0 - pl.col("group_unit_aac_cost") / pl.col("group_unit_price")
            )
            .otherwise(None)
            .alias("group_margin_pct"),

            pl.when(pl.col("group_move") > 0)
            .then(pl.col("group_move").log())
            .otherwise(None)
            .alias("log_group_move"),

            pl.when(pl.col("group_unit_price") > 0)
            .then(pl.col("group_unit_price").log())
            .otherwise(None)
            .alias("log_group_unit_price"),

            pl.when(pl.col("group_unit_aac_cost") > 0)
            .then(pl.col("group_unit_aac_cost").log())
            .otherwise(None)
            .alias("log_group_unit_aac_cost"),

            pl.when(pl.col("group_unit_margin_dollars") > 0)
            .then(pl.col("group_unit_margin_dollars").log())
            .otherwise(None)
            .alias("log_group_unit_margin_dollars"),

            (pl.col("n_upcs_in_group") == pl.col("expected_n_upcs")).alias("is_full_group_observed"),
        ])
        .sort(["store", "week", "product_group"])
    )

    return panel

def add_group_cost_iv(
    group_panel: pl.DataFrame,
    cost_col: str = "group_unit_aac_cost",
    group_col: str = "product_group",
    store_col: str = "store",
    week_col: str = "week",
    tier_col: str = "price_tier",
    zone_col: str = "zone",
) -> pl.DataFrame:
    out = group_panel.clone()

    totals = (
        out.group_by([group_col, week_col])
        .agg([
            pl.col(cost_col).sum().alias("sum_cost_all"),
            pl.col(store_col).n_unique().alias("n_store_all"),
        ])
    )

    out = out.join(totals, on=[group_col, week_col], how="left").with_columns([
        pl.when(pl.col("n_store_all") > 1)
        .then((pl.col("sum_cost_all") - pl.col(cost_col)) / (pl.col("n_store_all") - 1))
        .otherwise(None)
        .alias("other_store_group_aac_cost")
    ])

    out = out.sort([store_col, group_col, week_col]).with_columns([
        pl.col(cost_col).shift(1).over([store_col, group_col]).alias("lag_group_aac_cost")
    ])

    if zone_col in out.columns:
        same_zone = (
            out.filter(pl.col(zone_col).is_not_null())
            .group_by([group_col, week_col, zone_col])
            .agg([
                pl.col(cost_col).sum().alias("sum_cost_same_zone"),
                pl.col(store_col).n_unique().alias("n_same_zone"),
            ])
        )
        all_zone = (
            out.filter(pl.col(zone_col).is_not_null())
            .group_by([group_col, week_col])
            .agg([
                pl.col(cost_col).sum().alias("sum_cost_all_zones"),
                pl.col(store_col).n_unique().alias("n_all_zones"),
            ])
        )

        out = (
            out.join(same_zone, on=[group_col, week_col, zone_col], how="left")
               .join(all_zone, on=[group_col, week_col], how="left")
               .with_columns([
                   pl.when((pl.col("n_all_zones") - pl.col("n_same_zone")) > 0)
                   .then(
                       (pl.col("sum_cost_all_zones") - pl.col("sum_cost_same_zone")) /
                       (pl.col("n_all_zones") - pl.col("n_same_zone"))
                   )
                   .otherwise(None)
                   .alias("other_zone_group_aac_cost")
               ])
        )

    log_exprs = []
    for c in [
        "group_unit_aac_cost",
        "other_store_group_aac_cost",
        "other_zone_group_aac_cost",
        "lag_group_aac_cost",
    ]:
        if c in out.columns:
            log_exprs.append(
                pl.when(pl.col(c) > 0)
                .then(pl.col(c).log())
                .otherwise(None)
                .alias(f"log_{c}")
            )

    if log_exprs:
        out = out.with_columns(log_exprs)

    return out


# =========================================================
# Group summaries
# =========================================================

def build_group_summary(group_panel: pl.DataFrame) -> pl.DataFrame:
    return (
        group_panel
        .group_by("product_group")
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
            pl.col("is_full_group_observed").mean().alias("share_full_group_observed"),
            pl.col("expected_n_upcs").max().alias("expected_n_upcs"),
        )
        .sort("total_group_revenue", descending=True)
    )


def build_group_price_variation(group_panel: pl.DataFrame) -> pl.DataFrame:
    all_stats = (
        group_panel.group_by("product_group")
        .agg(
            pl.col("group_unit_price").mean().alias("mean_price"),
            pl.col("group_unit_price").std().alias("sd_price"),
            (pl.col("group_unit_price").std() / pl.col("group_unit_price").mean()).alias("cv_price"),
            pl.col("group_unit_price").n_unique().alias("n_distinct_prices"),
            pl.col("promo_any").mean().alias("promo_share"),
        )
    )

    regular = (
        group_panel.filter(pl.col("promo_any") == 0)
        .group_by("product_group")
        .agg(
            pl.len().alias("n_regular_obs"),
            pl.col("group_unit_price").mean().alias("mean_price_regular"),
            pl.col("group_unit_price").std().alias("sd_price_regular"),
            (pl.col("group_unit_price").std() / pl.col("group_unit_price").mean()).alias("cv_price_regular"),
        )
    )

    return all_stats.join(regular, on="product_group", how="left")


# =========================================================
# Group overlap / basket
# =========================================================

def build_group_presence_wide(group_panel: pl.DataFrame) -> pl.DataFrame:
    tmp = (
        group_panel
        .select(["store", "week", "product_group"])
        .with_columns(pl.lit(1).alias("present"))
        .pivot(
            index=["store", "week"],
            on="product_group",
            values="present",
            aggregate_function="first",
        )
        .sort(["store", "week"])
    )

    fill_exprs = [
        pl.col(c).fill_null(0)
        for c in tmp.columns
        if c not in {"store", "week"}
    ]
    return tmp.with_columns(fill_exprs)


def build_group_overlap_table(group_panel: pl.DataFrame) -> pl.DataFrame:
    presence = build_group_presence_wide(group_panel)
    group_cols = [c for c in presence.columns if c not in {"store", "week"}]

    rows = []
    for g1, g2 in combinations(group_cols, 2):
        both = presence.filter((pl.col(g1) == 1) & (pl.col(g2) == 1)).height
        rows.append({
            "group_i": g1,
            "group_j": g2,
            "n_store_week_both_present": both,
        })

    return pl.DataFrame(rows).sort("n_store_week_both_present", descending=True)


def evaluate_group_basket(
    group_panel: pl.DataFrame,
    basket_groups: list[str],
) -> pl.DataFrame:
    presence = build_group_presence_wide(
        group_panel.filter(pl.col("product_group").is_in(basket_groups))
    )
    group_cols = [c for c in presence.columns if c not in {"store", "week"}]

    out = presence.with_columns(
        pl.sum_horizontal([pl.col(c) for c in group_cols]).alias("n_present")
    )

    full_present = out.filter(pl.col("n_present") == len(group_cols)).height
    total_store_week = out.height

    return pl.DataFrame([{
        "basket_size": len(group_cols),
        "basket_groups": " || ".join(group_cols),
        "n_store_week_total": total_store_week,
        "n_store_week_full": full_present,
        "share_full_store_week": (full_present / total_store_week) if total_store_week > 0 else None,
    }])


# =========================================================
# Group wide panel
# =========================================================

def build_group_wide(group_panel: pl.DataFrame) -> pl.DataFrame:
    measures = ["group_move", "group_unit_price", "group_sales_value", "promo_any"]

    parts = []
    for measure in measures:
        tmp = (
            group_panel
            .select(["store", "week", "product_group", measure])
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


# =========================================================
# Group heterogeneity
# =========================================================

def build_group_price_corr_matrix(group_panel: pl.DataFrame) -> pl.DataFrame:
    wide = (
        group_panel
        .select(["store", "week", "product_group", "group_unit_price"])
        .pivot(
            index=["store", "week"],
            on="product_group",
            values="group_unit_price",
            aggregate_function="first",
        )
        .sort(["store", "week"])
    )

    group_cols = [c for c in wide.columns if c not in {"store", "week"}]
    return pairwise_corr_polars(wide, group_cols, id_col="product_group")


# =========================================================
# Group plots
# =========================================================

def plot_group_avg_price_by_week(
    group_panel: pl.DataFrame,
    groups: list[str] | None = None,
    figsize: tuple[int, int] = (12, 6),
):
    plot_df = group_panel
    if groups is not None:
        plot_df = plot_df.filter(pl.col("product_group").is_in(groups))

    weekly = (
        plot_df
        .group_by(["week", "product_group"])
        .agg(pl.col("group_unit_price").mean().alias("avg_group_price"))
        .sort(["product_group", "week"])
    )

    plt.figure(figsize=figsize)
    for g in weekly["product_group"].unique().to_list():
        sub = weekly.filter(pl.col("product_group") == g)
        plt.plot(sub["week"].to_list(), sub["avg_group_price"].to_list(), label=g)

    plt.xlabel("Week")
    plt.ylabel("Average group unit price")
    plt.title("Average group price by week")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.show()


def plot_group_avg_move_by_week(
    group_panel: pl.DataFrame,
    groups: list[str] | None = None,
    figsize: tuple[int, int] = (12, 6),
):
    plot_df = group_panel
    if groups is not None:
        plot_df = plot_df.filter(pl.col("product_group").is_in(groups))

    weekly = (
        plot_df
        .group_by(["week", "product_group"])
        .agg(pl.col("group_move").mean().alias("avg_group_move"))
        .sort(["product_group", "week"])
    )

    plt.figure(figsize=figsize)
    for g in weekly["product_group"].unique().to_list():
        sub = weekly.filter(pl.col("product_group") == g)
        plt.plot(sub["week"].to_list(), sub["avg_group_move"].to_list(), label=g)

    plt.xlabel("Week")
    plt.ylabel("Average group move")
    plt.title("Average group sales by week")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.show()


def plot_group_promo_share(
    group_panel: pl.DataFrame,
    figsize: tuple[int, int] = (12, 5),
):
    promo = (
        group_panel
        .group_by("product_group")
        .agg(pl.col("promo_any").mean().alias("promo_share"))
        .sort("promo_share", descending=True)
    )

    plt.figure(figsize=figsize)
    plt.bar(promo["product_group"].to_list(), promo["promo_share"].to_list())
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Promo share")
    plt.title("Promo share by group")
    plt.tight_layout()
    plt.show()


# =========================================================
# Main wrapper
# =========================================================

def run_group_screening(
    df: pl.DataFrame,
    config: dict[str, list[str]],
) -> dict[str, pl.DataFrame]:
    group_panel = build_group_panel_from_config(df, config)
    group_summary = build_group_summary(group_panel)
    group_price_variation = build_group_price_variation(group_panel)
    group_wide = build_group_wide(group_panel)
    group_overlap = build_group_overlap_table(group_panel)
    group_price_corr = build_group_price_corr_matrix(group_panel)

    return {
        "group_panel": group_panel,
        "group_summary": group_summary,
        "group_price_variation": group_price_variation,
        "group_wide": group_wide,
        "group_overlap": group_overlap,
        "group_price_corr": group_price_corr,
    }

def plot_group_price_corr_matrix(
    group_panel: pl.DataFrame,
    groups: list[str] | None = None,
    price_col: str = "group_unit_price",
    use_log_price: bool = True,
    figsize: tuple[int, int] = (8, 7),
    annotate: bool = True,
    decimals: int = 2,
):
    """
    Рисует матрицу корреляций групповых цен между product_group.

    Корреляции считаются по store-week observations:
    строки = store-week,
    колонки = product_group,
    значения = group_unit_price или log(group_unit_price).
    """
    plot_df = group_panel

    if groups is not None:
        plot_df = plot_df.filter(pl.col("product_group").is_in(groups))

    value_col = price_col

    if use_log_price:
        value_col = f"log_{price_col}_for_corr"
        plot_df = plot_df.with_columns(
            pl.when(pl.col(price_col) > 0)
            .then(pl.col(price_col).log())
            .otherwise(None)
            .alias(value_col)
        )

    wide = (
        plot_df
        .select(["store", "week", "product_group", value_col])
        .pivot(
            index=["store", "week"],
            on="product_group",
            values=value_col,
            aggregate_function="first",
        )
        .sort(["store", "week"])
    )

    group_cols = [c for c in wide.columns if c not in {"store", "week"}]

    if len(group_cols) == 0:
        raise ValueError("No product groups found for correlation matrix.")

    pdf = wide.select(group_cols).to_pandas()
    corr = pdf.corr()

    fig, ax = plt.subplots(figsize=figsize)

    im = ax.imshow(
        corr.values,
        vmin=-1,
        vmax=1,
        aspect="auto",
    )

    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.index)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.index)

    title_price = "log group price" if use_log_price else "group price"
    ax.set_title(f"Correlation matrix of {title_price}")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Correlation")

    if annotate:
        for i in range(corr.shape[0]):
            for j in range(corr.shape[1]):
                val = corr.values[i, j]
                if not np.isnan(val):
                    ax.text(
                        j,
                        i,
                        f"{val:.{decimals}f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                    )

    plt.tight_layout()
    plt.show()

    return corr