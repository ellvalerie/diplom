from __future__ import annotations

from dataclasses import dataclass
import polars as pl
import numpy as np


@dataclass
class GroupAidsPrecheckResult:
    panel_summary: pl.DataFrame
    group_composition: pl.DataFrame
    price_corr: pl.DataFrame
    price_variation: pl.DataFrame
    overlap_summary: pl.DataFrame
    overlap_pairs: pl.DataFrame


def _median_offdiag_from_corr(corr_df: pl.DataFrame, id_col: str = "product_group") -> float | None:
    cols = [c for c in corr_df.columns if c != id_col]
    vals = []
    for row in corr_df.to_dicts():
        rname = row[id_col]
        for c in cols:
            if c != rname and row[c] is not None:
                vals.append(float(row[c]))
    return float(np.median(vals)) if vals else None


def build_group_composition_table(
    group_panel: pl.DataFrame,
    config: dict[str, list[str]] | None = None,
) -> pl.DataFrame:
    base = (
        group_panel
        .group_by("product_group")
        .agg(
            pl.col("expected_n_upcs").max().alias("expected_n_upcs"),
            pl.col("n_upcs_in_group").mean().alias("mean_n_upcs_observed"),
            pl.col("n_upcs_in_group").median().alias("median_n_upcs_observed"),
            pl.col("is_full_group_observed").mean().alias("share_full_group_observed"),
        )
        .sort("product_group")
    )

    if config is not None:
        cfg_df = pl.DataFrame({
            "product_group": list(config.keys()),
            "config_n_labels": [len(v) for v in config.values()],
            "group_labels": [" || ".join(v) for v in config.values()],
        })
        base = cfg_df.join(base, on="product_group", how="left")

    return base


def build_group_price_corr(group_panel: pl.DataFrame) -> pl.DataFrame:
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

    rows = []
    for g1 in group_cols:
        row = {"product_group": g1}
        for g2 in group_cols:
            if g1 == g2:
                row[g2] = 1.0
                continue
            pair = wide.select(
                pl.col(g1).alias("x"),
                pl.col(g2).alias("y"),
            ).drop_nulls()
            row[g2] = pair.select(pl.corr("x", "y")).item() if pair.height >= 2 else None
        rows.append(row)

    return pl.DataFrame(rows)


def build_group_price_variation_precheck(group_panel: pl.DataFrame) -> pl.DataFrame:
    all_stats = (
        group_panel
        .group_by("product_group")
        .agg(
            pl.len().alias("n_obs"),
            pl.col("group_unit_price").mean().alias("mean_price"),
            pl.col("group_unit_price").std().alias("sd_price"),
            (pl.col("group_unit_price").std() / pl.col("group_unit_price").mean()).alias("cv_price"),
            pl.col("promo_any").mean().alias("promo_share"),
            pl.col("group_unit_price").n_unique().alias("n_distinct_prices"),
        )
    )

    regular = (
        group_panel
        .filter(pl.col("promo_any") == 0)
        .group_by("product_group")
        .agg(
            pl.len().alias("n_regular_obs"),
            pl.col("group_unit_price").mean().alias("mean_price_regular"),
            pl.col("group_unit_price").std().alias("sd_price_regular"),
            (pl.col("group_unit_price").std() / pl.col("group_unit_price").mean()).alias("cv_price_regular"),
            pl.col("group_unit_price").n_unique().alias("n_distinct_regular_prices"),
        )
    )

    promo = (
        group_panel
        .filter(pl.col("promo_any") == 1)
        .group_by("product_group")
        .agg(
            pl.len().alias("n_promo_obs"),
            pl.col("group_unit_price").mean().alias("mean_price_promo"),
            pl.col("group_unit_price").std().alias("sd_price_promo"),
        )
    )

    return (
        all_stats
        .join(regular, on="product_group", how="left")
        .join(promo, on="product_group", how="left")
        .sort("product_group")
    )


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


def build_group_overlap_pairs(group_panel: pl.DataFrame) -> pl.DataFrame:
    presence = build_group_presence_wide(group_panel)
    group_cols = [c for c in presence.columns if c not in {"store", "week"}]

    rows = []
    for i, g1 in enumerate(group_cols):
        for g2 in group_cols[i + 1:]:
            both = presence.filter((pl.col(g1) == 1) & (pl.col(g2) == 1)).height
            rows.append({
                "group_i": g1,
                "group_j": g2,
                "n_store_week_both_present": both,
            })

    return pl.DataFrame(rows).sort("n_store_week_both_present", descending=True)


def build_group_panel_summary(group_panel: pl.DataFrame) -> pl.DataFrame:
    presence = build_group_presence_wide(group_panel)
    group_cols = [c for c in presence.columns if c not in {"store", "week"}]

    total_store_week = presence.height
    full_store_week = (
        presence
        .with_columns(pl.sum_horizontal([pl.col(c) for c in group_cols]).alias("n_present"))
        .filter(pl.col("n_present") == len(group_cols))
        .height
    )

    price_corr = build_group_price_corr(group_panel)
    median_price_corr = _median_offdiag_from_corr(price_corr, id_col="product_group")

    price_var = build_group_price_variation_precheck(group_panel)
    mean_cv_regular = price_var.select(pl.col("cv_price_regular").mean()).item()
    mean_promo_share = price_var.select(pl.col("promo_share").mean()).item()

    composition = build_group_composition_table(group_panel)
    mean_full_group_obs = composition.select(pl.col("share_full_group_observed").mean()).item()

    return pl.DataFrame([{
        "n_groups": len(group_cols),
        "n_store_week_total": total_store_week,
        "n_store_week_full": full_store_week,
        "share_full_store_week": (full_store_week / total_store_week) if total_store_week > 0 else None,
        "median_group_price_corr": median_price_corr,
        "mean_cv_price_regular": mean_cv_regular,
        "mean_promo_share": mean_promo_share,
        "mean_share_full_group_observed": mean_full_group_obs,
    }])


def precheck_group_aids_readiness(
    group_panel: pl.DataFrame,
    config: dict[str, list[str]] | None = None,
) -> GroupAidsPrecheckResult:
    panel_summary = build_group_panel_summary(group_panel)
    group_composition = build_group_composition_table(group_panel, config=config)
    price_corr = build_group_price_corr(group_panel)
    price_variation = build_group_price_variation_precheck(group_panel)

    overlap_pairs = build_group_overlap_pairs(group_panel)

    presence = build_group_presence_wide(group_panel)
    group_cols = [c for c in presence.columns if c not in {"store", "week"}]
    total_store_week = presence.height
    full_store_week = (
        presence
        .with_columns(pl.sum_horizontal([pl.col(c) for c in group_cols]).alias("n_present"))
        .filter(pl.col("n_present") == len(group_cols))
        .height
    )

    overlap_summary = pl.DataFrame([{
        "n_groups": len(group_cols),
        "n_store_week_total": total_store_week,
        "n_store_week_full": full_store_week,
        "share_full_store_week": (full_store_week / total_store_week) if total_store_week > 0 else None,
    }])

    return GroupAidsPrecheckResult(
        panel_summary=panel_summary,
        group_composition=group_composition,
        price_corr=price_corr,
        price_variation=price_variation,
        overlap_summary=overlap_summary,
        overlap_pairs=overlap_pairs,
    )