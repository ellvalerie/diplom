from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import polars as pl
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf


# =========================================================
# Base helpers
# =========================================================

def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def cast_upc_list_to_df_type(df: pl.DataFrame, upcs: Iterable[int | str]) -> list[int | str]:
    upc_dtype = df.schema["upc"]
    if upc_dtype in (pl.Int64, pl.Int32, pl.UInt64, pl.UInt32):
        return [int(x) for x in upcs]
    return [str(x) for x in upcs]


def pairwise_corr_polars(df: pl.DataFrame, cols: list[str], id_col: str = "variable") -> pl.DataFrame:
    rows = []
    for c1 in cols:
        row = {id_col: c1}
        for c2 in cols:
            if c1 == c2:
                row[c2] = 1.0
                continue
            pair = df.select(
                pl.col(c1).alias("x"),
                pl.col(c2).alias("y"),
            ).drop_nulls()
            row[c2] = pair.select(pl.corr("x", "y")).item() if pair.height >= 2 else None
        rows.append(row)
    return pl.DataFrame(rows)


def median_offdiag_corr(corr_df: pl.DataFrame, id_col: str = "variable") -> float | None:
    cols = [c for c in corr_df.columns if c != id_col]
    vals = []
    for row in corr_df.to_dicts():
        row_name = row[id_col]
        for c in cols:
            if c != row_name and row[c] is not None:
                vals.append(float(row[c]))
    return float(np.median(vals)) if vals else None


# =========================================================
# Product labels
# =========================================================

def build_product_info(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.select(["upc", "descrip", "size"])
        .unique()
        .with_columns(
            pl.concat_str(
                [
                    pl.col("descrip").fill_null("").cast(pl.Utf8),
                    pl.lit(" | "),
                    pl.col("size").fill_null("").cast(pl.Utf8),
                    pl.lit(" | "),
                    pl.col("upc").cast(pl.Utf8),
                ]
            ).alias("product_label")
        )
    )


def attach_product_labels(
    df: pl.DataFrame,
    product_info: pl.DataFrame,
    upc_col: str = "upc",
) -> pl.DataFrame:
    info = product_info.select(["upc", "descrip", "size", "product_label"])
    return df.join(
        info.rename({"upc": upc_col}),
        on=upc_col,
        how="left",
    )


def attach_upc_pair_labels(
    pairs_df: pl.DataFrame,
    product_info: pl.DataFrame,
    left_col: str = "upc_i",
    right_col: str = "upc_j",
) -> pl.DataFrame:
    info = (
        product_info
        .select(["upc", "descrip", "size", "product_label"])
        .with_columns(pl.col("upc").cast(pl.Utf8))
    )

    out = (
        pairs_df
        .with_columns(
            pl.col(left_col).cast(pl.Utf8),
            pl.col(right_col).cast(pl.Utf8),
        )
        .join(
            info.rename({
                "upc": left_col,
                "descrip": "descrip_i",
                "size": "size_i",
                "product_label": "product_label_i",
            }),
            on=left_col,
            how="left",
        )
        .join(
            info.rename({
                "upc": right_col,
                "descrip": "descrip_j",
                "size": "size_j",
                "product_label": "product_label_j",
            }),
            on=right_col,
            how="left",
        )
    )
    return out


# =========================================================
# Stage 0. High price-correlation SKU pairs
# =========================================================

def build_price_wide_by_upc(
    df: pl.DataFrame,
    upcs: Iterable[int | str],
    value_col: str = "unit_price",
    index_cols: list[str] | None = None,
) -> pl.DataFrame:
    if index_cols is None:
        index_cols = ["store", "week"]

    upcs = cast_upc_list_to_df_type(df, upcs)

    return (
        df.filter(pl.col("upc").is_in(upcs))
        .select(index_cols + ["upc", value_col])
        .with_columns(pl.col("upc").cast(pl.Utf8).alias("upc_str"))
        .pivot(
            index=index_cols,
            on="upc_str",
            values=value_col,
            aggregate_function="first",
        )
        .sort(index_cols)
    )


def build_upc_price_corr_matrix(
    df: pl.DataFrame,
    upc_pool: Iterable[int | str],
    min_pair_overlap: int = 30,
) -> pl.DataFrame:
    wide = build_price_wide_by_upc(df, upc_pool, value_col="unit_price", index_cols=["store", "week"])
    upc_cols = [c for c in wide.columns if c not in {"store", "week"}]

    rows = []
    for c1 in upc_cols:
        row = {"upc": c1}
        for c2 in upc_cols:
            if c1 == c2:
                row[c2] = 1.0
                continue
            pair = wide.select(
                pl.col(c1).alias("x"),
                pl.col(c2).alias("y"),
            ).drop_nulls()
            row[c2] = pair.select(pl.corr("x", "y")).item() if pair.height >= min_pair_overlap else None
        rows.append(row)

    return pl.DataFrame(rows)


def find_high_corr_price_pairs(
    corr_df: pl.DataFrame,
    threshold: float = 0.995,
    id_col: str = "upc",
) -> pl.DataFrame:
    cols = [c for c in corr_df.columns if c != id_col]
    rows = []

    for row in corr_df.to_dicts():
        upc_i = row[id_col]
        for upc_j in cols:
            if upc_i >= upc_j:
                continue
            val = row[upc_j]
            if val is not None and float(val) >= threshold:
                rows.append({
                    "upc_i": upc_i,
                    "upc_j": upc_j,
                    "price_corr": float(val),
                })

    if not rows:
        return pl.DataFrame({"upc_i": [], "upc_j": [], "price_corr": []})

    return pl.DataFrame(rows).sort("price_corr", descending=True)


# =========================================================
# Stage 1. Candidate pool
# =========================================================

def build_candidate_pool(
    df: pl.DataFrame,
    min_obs: int = 3000,
    min_stores: int = 50,
    min_weeks: int = 150,
) -> pl.DataFrame:
    return (
        df.group_by(["upc", "descrip", "size"])
        .agg(
            pl.len().alias("n_obs"),
            pl.col("store").n_unique().alias("n_stores"),
            pl.col("week").n_unique().alias("n_weeks"),
            pl.col("sales_value").sum().alias("total_revenue"),
            pl.col("move").sum().alias("total_units"),
        )
        .with_columns(
            pl.concat_str(
                [
                    pl.col("descrip").fill_null("").cast(pl.Utf8),
                    pl.lit(" | "),
                    pl.col("size").fill_null("").cast(pl.Utf8),
                    pl.lit(" | "),
                    pl.col("upc").cast(pl.Utf8),
                ]
            ).alias("product_label")
        )
        .filter(
            (pl.col("n_obs") >= min_obs) &
            (pl.col("n_stores") >= min_stores) &
            (pl.col("n_weeks") >= min_weeks)
        )
        .sort("total_revenue", descending=True)
    )


# =========================================================
# Stage 2-3. Price / promo variation
# =========================================================

def build_price_variation_table(
    df: pl.DataFrame,
    candidate_upcs: Iterable[int | str],
) -> pl.DataFrame:
    candidate_upcs = cast_upc_list_to_df_type(df, candidate_upcs)
    base = df.filter(pl.col("upc").is_in(candidate_upcs))
    product_info = build_product_info(base)

    all_stats = (
        base.group_by("upc")
        .agg(
            pl.col("unit_price").mean().alias("mean_price"),
            pl.col("unit_price").std().alias("sd_price"),
            (pl.col("unit_price").std() / pl.col("unit_price").mean()).alias("cv_price"),
            pl.col("unit_price").n_unique().alias("n_distinct_prices"),
            pl.col("promo_any").mean().alias("promo_share"),
        )
    )

    regular = (
        base.filter(pl.col("promo_any") == 0)
        .group_by("upc")
        .agg(
            pl.len().alias("n_regular_obs"),
            pl.col("unit_price").mean().alias("mean_price_regular"),
            pl.col("unit_price").std().alias("sd_price_regular"),
            (pl.col("unit_price").std() / pl.col("unit_price").mean()).alias("cv_price_regular"),
            pl.col("unit_price").n_unique().alias("n_distinct_regular_prices"),
        )
    )

    promo = (
        base.filter(pl.col("promo_any") == 1)
        .group_by("upc")
        .agg(
            pl.len().alias("n_promo_obs"),
            pl.col("unit_price").mean().alias("mean_price_promo"),
            pl.col("unit_price").std().alias("sd_price_promo"),
        )
    )

    out = (
        all_stats
        .join(regular, on="upc", how="left")
        .join(promo, on="upc", how="left")
    )

    return attach_product_labels(out, product_info, upc_col="upc")


# =========================================================
# Stage 4. Heterogeneity
# =========================================================

def build_store_price_wide_for_upc(
    df: pl.DataFrame,
    upc: int | str,
    min_obs_per_store: int = 30,
) -> pl.DataFrame:
    upc = cast_upc_list_to_df_type(df, [upc])[0]
    sku_df = df.filter(pl.col("upc") == upc)

    stores = (
        sku_df.group_by("store")
        .agg(pl.len().alias("n_obs"))
        .filter(pl.col("n_obs") >= min_obs_per_store)
        .get_column("store")
        .to_list()
    )

    return (
        sku_df.filter(pl.col("store").is_in(stores))
        .select(["week", "store", "unit_price"])
        .with_columns(pl.col("store").cast(pl.Utf8).alias("store_str"))
        .pivot(index="week", on="store_str", values="unit_price", aggregate_function="first")
        .sort("week")
    )


def city_price_deviation_wide(
    df: pl.DataFrame,
    upc: int | str,
    top_n_cities: int = 10,
) -> pl.DataFrame:
    upc = cast_upc_list_to_df_type(df, [upc])[0]

    cities = (
        df.filter((pl.col("upc") == upc) & pl.col("city").is_not_null())
        .group_by("city")
        .agg(pl.len().alias("n_obs"))
        .sort("n_obs", descending=True)
        .head(top_n_cities)
        .get_column("city")
        .to_list()
    )

    chain_avg = (
        df.filter(pl.col("upc") == upc)
        .group_by("week")
        .agg(pl.col("unit_price").mean().alias("chain_avg_price"))
    )

    plot_df = (
        df.filter((pl.col("upc") == upc) & pl.col("city").is_in(cities))
        .group_by(["week", "city"])
        .agg(pl.col("unit_price").mean().alias("avg_price"))
        .join(chain_avg, on="week", how="left")
        .with_columns((pl.col("avg_price") - pl.col("chain_avg_price")).alias("price_dev"))
    )

    return (
        plot_df
        .pivot(index="week", on="city", values="price_dev", aggregate_function="first")
        .sort("week")
    )


def compute_heterogeneity_metrics_for_upc(
    df: pl.DataFrame,
    upc: int | str,
    min_obs_per_store: int = 30,
) -> dict:
    upc = cast_upc_list_to_df_type(df, [upc])[0]

    out = {
        "upc": upc,
        "median_store_price_corr": None,
        "median_city_dev_corr": None,
    }

    try:
        store_wide = build_store_price_wide_for_upc(df, upc=upc, min_obs_per_store=min_obs_per_store)
        store_cols = [c for c in store_wide.columns if c != "week"]
        if len(store_cols) >= 2:
            store_corr = pairwise_corr_polars(store_wide, store_cols, id_col="store")
            out["median_store_price_corr"] = median_offdiag_corr(store_corr, id_col="store")
    except Exception:
        pass

    try:
        city_wide = city_price_deviation_wide(df, upc=upc, top_n_cities=10)
        city_cols = [c for c in city_wide.columns if c != "week"]
        if len(city_cols) >= 2:
            city_corr = pairwise_corr_polars(city_wide, city_cols, id_col="city")
            out["median_city_dev_corr"] = median_offdiag_corr(city_corr, id_col="city")
    except Exception:
        pass

    return out


def build_heterogeneity_table(
    df: pl.DataFrame,
    candidate_upcs: Iterable[int | str],
) -> pl.DataFrame:
    candidate_upcs = cast_upc_list_to_df_type(df, candidate_upcs)
    product_info = build_product_info(df.filter(pl.col("upc").is_in(candidate_upcs)))
    rows = [compute_heterogeneity_metrics_for_upc(df, upc) for upc in candidate_upcs]
    out = pl.DataFrame(rows)
    return attach_product_labels(out, product_info, upc_col="upc")


# =========================================================
# Stage 5. IV diagnostics
# =========================================================

def attach_week_calendar(df: pl.DataFrame, week_map: pl.DataFrame | None = None) -> pl.DataFrame:
    if week_map is None:
        return df
    keep = [c for c in ["week", "year", "quarter", "month"] if c in week_map.columns]
    return df.join(week_map.select(keep), on="week", how="left")


def build_sku_iv_panel(df: pl.DataFrame, upc: int | str) -> pl.DataFrame:
    upc = cast_upc_list_to_df_type(df, [upc])[0]

    sku = (
        df.filter(pl.col("upc") == upc)
        .sort(["store", "week"])
        .with_columns(
            pl.when(pl.col("unit_price") > 0).then(pl.col("unit_price").log()).otherwise(None).alias("log_price"),
            pl.when(pl.col("move") > 0).then(pl.col("move").log()).otherwise(None).alias("log_move"),
            pl.col("unit_price").shift(1).over("store").alias("own_lag_price"),
        )
    )

    totals = (
        sku.group_by("week")
        .agg(
            pl.col("unit_price").sum().alias("sum_price_all"),
            pl.col("store").n_unique().alias("n_stores_all"),
        )
    )

    sku = sku.join(totals, on="week", how="left").with_columns(
        pl.when(pl.col("n_stores_all") > 1)
        .then((pl.col("sum_price_all") - pl.col("unit_price")) / (pl.col("n_stores_all") - 1))
        .otherwise(None)
        .alias("other_store_price")
    )

    if "price_tier" in sku.columns:
        tier_totals = (
            sku.filter(pl.col("price_tier").is_not_null())
            .group_by(["week", "price_tier"])
            .agg(
                pl.col("unit_price").sum().alias("sum_price_same_tier"),
                pl.col("store").n_unique().alias("n_same_tier"),
            )
        )
        all_tier_totals = (
            sku.filter(pl.col("price_tier").is_not_null())
            .group_by("week")
            .agg(
                pl.col("unit_price").sum().alias("sum_price_all_tiers"),
                pl.col("store").n_unique().alias("n_all_tiers"),
            )
        )
        sku = (
            sku.join(tier_totals, on=["week", "price_tier"], how="left")
               .join(all_tier_totals, on="week", how="left")
               .with_columns(
                    pl.when((pl.col("n_all_tiers") - pl.col("n_same_tier")) > 0)
                    .then((pl.col("sum_price_all_tiers") - pl.col("sum_price_same_tier")) / (pl.col("n_all_tiers") - pl.col("n_same_tier")))
                    .otherwise(None)
                    .alias("other_tier_price")
               )
        )

    if "zone" in sku.columns:
        zone_totals = (
            sku.filter(pl.col("zone").is_not_null())
            .group_by(["week", "zone"])
            .agg(
                pl.col("unit_price").sum().alias("sum_price_same_zone"),
                pl.col("store").n_unique().alias("n_same_zone"),
            )
        )
        all_zone_totals = (
            sku.filter(pl.col("zone").is_not_null())
            .group_by("week")
            .agg(
                pl.col("unit_price").sum().alias("sum_price_all_zones"),
                pl.col("store").n_unique().alias("n_all_zones"),
            )
        )
        sku = (
            sku.join(zone_totals, on=["week", "zone"], how="left")
               .join(all_zone_totals, on="week", how="left")
               .with_columns(
                    pl.when((pl.col("n_all_zones") - pl.col("n_same_zone")) > 0)
                    .then((pl.col("sum_price_all_zones") - pl.col("sum_price_same_zone")) / (pl.col("n_all_zones") - pl.col("n_same_zone")))
                    .otherwise(None)
                    .alias("other_zone_price")
               )
        )

    exprs = []
    for c in ["other_store_price", "other_tier_price", "other_zone_price", "own_lag_price"]:
        if c in sku.columns:
            exprs.append(
                pl.when(pl.col(c) > 0).then(pl.col(c).log()).otherwise(None).alias(f"log_{c}")
            )
    if exprs:
        sku = sku.with_columns(exprs)

    return sku


def run_first_stage_single(sku_iv: pl.DataFrame, instrument_var: str) -> pd.DataFrame:
    pdf = sku_iv.to_pandas()

    needed = ["log_price", "promo_any", instrument_var]
    for c in ["year", "quarter"]:
        if c in pdf.columns:
            needed.append(c)

    pdf = pdf.dropna(subset=needed)
    if len(pdf) == 0:
        return pd.DataFrame([{
            "instrument": instrument_var,
            "n_obs": 0,
            "fs_r_squared": np.nan,
            "fs_coef": np.nan,
            "fs_t": np.nan,
            "fs_p": np.nan,
        }])

    formula = f"log_price ~ {instrument_var} + promo_any"
    if "year" in pdf.columns:
        formula += " + C(year)"
    if "quarter" in pdf.columns:
        formula += " + C(quarter)"

    model = smf.ols(formula, data=pdf).fit(cov_type="HC1")

    return pd.DataFrame([{
        "instrument": instrument_var,
        "n_obs": int(model.nobs),
        "fs_r_squared": model.rsquared,
        "fs_coef": model.params.get(instrument_var, np.nan),
        "fs_t": model.tvalues.get(instrument_var, np.nan),
        "fs_p": model.pvalues.get(instrument_var, np.nan),
    }])


def run_reduced_form_smell_test(
    first_stage_df,
    group_col: str = "upc",
    dep_var: str = "log_move",
    instrument_vars: list[str] | None = None,
    include_promo: bool = True,
    include_time: bool = True,
) -> dict[str, object]:
    if instrument_vars is None:
        instrument_vars = ["log_other_store_price"]

    pdf = first_stage_df.to_pandas() if hasattr(first_stage_df, "to_pandas") else first_stage_df.copy()
    results = {}
    groups = sorted(pdf[group_col].dropna().unique())

    for g in groups:
        sub = pdf[pdf[group_col] == g].copy()

        needed = [dep_var] + instrument_vars
        if include_promo:
            needed.append("promo_any")
        if include_time:
            needed += ["year", "quarter"]

        sub = sub.dropna(subset=needed)
        if len(sub) == 0:
            continue

        rhs = instrument_vars.copy()
        if include_promo:
            rhs.append("promo_any")
        if include_time:
            rhs.extend(["C(year)", "C(quarter)"])

        formula = f"{dep_var} ~ " + " + ".join(rhs)
        model = smf.ols(formula, data=sub).fit(cov_type="HC1")
        results[g] = model

    return results


def summarize_reduced_form_smell_test(
    results: dict[str, object],
    instrument_name: str = "log_other_store_price",
) -> pd.DataFrame:
    rows = []
    for group, model in results.items():
        rows.append({
            "upc": group,
            "rf_coef": model.params.get(instrument_name, np.nan),
            "rf_t": model.tvalues.get(instrument_name, np.nan),
            "rf_p": model.pvalues.get(instrument_name, np.nan),
            "rf_r_squared": model.rsquared,
            "rf_n_obs": model.nobs,
        })
    return pd.DataFrame(rows)


def compute_iv_metrics_for_upc(
    df: pl.DataFrame,
    upc: int | str,
    week_map: pl.DataFrame | None = None,
) -> dict:
    upc = cast_upc_list_to_df_type(df, [upc])[0]

    out = {
        "upc": upc,
        "corr_store_vs_tier": None,
        "corr_store_vs_zone": None,
        "corr_tier_vs_zone": None,
        "fs_r_squared": None,
        "fs_coef": None,
        "fs_t": None,
        "rf_r_squared": None,
        "rf_coef": None,
        "rf_t": None,
    }

    try:
        sku_iv = build_sku_iv_panel(df, upc=upc)
        sku_iv = attach_week_calendar(sku_iv, week_map)

        iv_cols = [c for c in [
            "log_other_store_price",
            "log_other_tier_price",
            "log_other_zone_price",
            "log_own_lag_price",
        ] if c in sku_iv.columns]

        if len(iv_cols) >= 2:
            corr = pairwise_corr_polars(sku_iv, iv_cols)
            rows = corr.to_dicts()
            try:
                out["corr_store_vs_tier"] = next(r["log_other_tier_price"] for r in rows if r["variable"] == "log_other_store_price")
            except StopIteration:
                pass
            try:
                out["corr_store_vs_zone"] = next(r["log_other_zone_price"] for r in rows if r["variable"] == "log_other_store_price")
            except StopIteration:
                pass
            try:
                out["corr_tier_vs_zone"] = next(r["log_other_zone_price"] for r in rows if r["variable"] == "log_other_tier_price")
            except StopIteration:
                pass

        if "log_other_store_price" in sku_iv.columns:
            fs = run_first_stage_single(sku_iv, "log_other_store_price")
            out["fs_r_squared"] = float(fs.loc[0, "fs_r_squared"])
            out["fs_coef"] = float(fs.loc[0, "fs_coef"])
            out["fs_t"] = float(fs.loc[0, "fs_t"])

            rf_results = run_reduced_form_smell_test(
                sku_iv,
                group_col="upc",
                dep_var="log_move",
                instrument_vars=["log_other_store_price"],
                include_promo=True,
                include_time=True,
            )
            if len(rf_results) > 0:
                rf = summarize_reduced_form_smell_test(rf_results, "log_other_store_price")
                out["rf_r_squared"] = float(rf.loc[0, "rf_r_squared"])
                out["rf_coef"] = float(rf.loc[0, "rf_coef"])
                out["rf_t"] = float(rf.loc[0, "rf_t"])
    except Exception:
        pass

    return out


def build_iv_screening_table(
    df: pl.DataFrame,
    candidate_upcs: Iterable[int | str],
    week_map: pl.DataFrame | None = None,
) -> pl.DataFrame:
    candidate_upcs = cast_upc_list_to_df_type(df, candidate_upcs)
    product_info = build_product_info(df.filter(pl.col("upc").is_in(candidate_upcs)))
    rows = [compute_iv_metrics_for_upc(df, upc, week_map=week_map) for upc in candidate_upcs]
    out = pl.DataFrame(rows)
    return attach_product_labels(out, product_info, upc_col="upc")


# =========================================================
# Stage 6. Presence / overlap / basket
# =========================================================

def build_presence_wide(
    df: pl.DataFrame,
    upcs: Iterable[int | str],
) -> pl.DataFrame:
    upcs = cast_upc_list_to_df_type(df, upcs)

    tmp = (
        df.filter(pl.col("upc").is_in(upcs))
        .select(["store", "week", "upc"])
        .with_columns(
            pl.lit(1).alias("present"),
            pl.col("upc").cast(pl.Utf8).alias("upc_str"),
        )
        .pivot(
            index=["store", "week"],
            on="upc_str",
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


def build_pairwise_overlap_table(
    df: pl.DataFrame,
    upcs: Iterable[int | str],
) -> pl.DataFrame:
    upcs_cast = cast_upc_list_to_df_type(df, upcs)
    presence = build_presence_wide(df, upcs_cast)
    upc_cols = [c for c in presence.columns if c not in {"store", "week"}]

    rows = []
    for c1, c2 in combinations(upc_cols, 2):
        both = presence.filter((pl.col(c1) == 1) & (pl.col(c2) == 1)).height
        rows.append({
            "upc_i": c1,
            "upc_j": c2,
            "n_store_week_both_present": both,
        })

    out = pl.DataFrame(rows).sort("n_store_week_both_present", descending=True)
    product_info = build_product_info(df.filter(pl.col("upc").is_in(upcs_cast)))
    return attach_upc_pair_labels(out, product_info)


def evaluate_candidate_basket(
    df: pl.DataFrame,
    basket_upcs: list[int | str],
) -> pl.DataFrame:
    basket_upcs = cast_upc_list_to_df_type(df, basket_upcs)
    presence = build_presence_wide(df, basket_upcs)
    upc_cols = [c for c in presence.columns if c not in {"store", "week"}]

    out = presence.with_columns(
        pl.sum_horizontal([pl.col(c) for c in upc_cols]).alias("n_present")
    )

    full_present = out.filter(pl.col("n_present") == len(upc_cols)).height
    total_store_week = out.height

    product_info = build_product_info(df.filter(pl.col("upc").is_in(basket_upcs)))
    basket_labels = product_info.select("product_label").to_series().to_list()

    return pl.DataFrame([{
        "basket_size": len(upc_cols),
        "basket_upcs": ", ".join([str(x) for x in basket_upcs]),
        "basket_labels": " || ".join(basket_labels),
        "n_store_week_total": total_store_week,
        "n_store_week_full": full_present,
        "share_full_store_week": (full_present / total_store_week) if total_store_week > 0 else None,
    }])


# =========================================================
# Main SKU screening wrapper
# =========================================================

def build_sku_screening_table(
    df: pl.DataFrame,
    week_map: pl.DataFrame | None = None,
    min_obs: int = 3000,
    min_stores: int = 50,
    min_weeks: int = 150,
    high_corr_threshold: float = 0.995,
) -> dict[str, pl.DataFrame]:
    product_info = build_product_info(df)

    candidate_pool = build_candidate_pool(
        df,
        min_obs=min_obs,
        min_stores=min_stores,
        min_weeks=min_weeks,
    )

    candidate_upcs = candidate_pool["upc"].to_list()

    price_corr = build_upc_price_corr_matrix(df, candidate_upcs)
    high_corr_pairs = attach_upc_pair_labels(
        find_high_corr_price_pairs(price_corr, threshold=high_corr_threshold, id_col="upc"),
        product_info,
    )

    price_variation = build_price_variation_table(df, candidate_upcs)
    heterogeneity = build_heterogeneity_table(df, candidate_upcs)
    iv_metrics = build_iv_screening_table(df, candidate_upcs, week_map=week_map)

    screening = (
        candidate_pool
        .join(
            price_variation.drop(["descrip", "size", "product_label"], strict=False),
            on="upc",
            how="left",
        )
        .join(
            heterogeneity.drop(["descrip", "size", "product_label"], strict=False),
            on="upc",
            how="left",
        )
        .join(
            iv_metrics.drop(["descrip", "size", "product_label"], strict=False),
            on="upc",
            how="left",
        )
        .sort("total_revenue", descending=True)
    )

    return {
        "screening_table": screening,
        "candidate_pool": candidate_pool,
        "price_corr_matrix": price_corr,
        "high_corr_pairs": high_corr_pairs,
        "price_variation": price_variation,
        "heterogeneity": heterogeneity,
        "iv_metrics": iv_metrics,
    }