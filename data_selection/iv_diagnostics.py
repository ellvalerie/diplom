from __future__ import annotations

import pandas as pd
import polars as pl
import statsmodels.formula.api as smf
import numpy as np


# =========================================================
# 1. Build candidate IV panel on grouped data
# =========================================================

def build_group_iv_candidates(
    group_panel: pl.DataFrame,
    store_meta: pl.DataFrame | None = None,
    add_price_iv: bool = True,
    add_cost_iv: bool = True,
) -> pl.DataFrame:
    """
    Строит candidate instruments на grouped panel.

    Price-based:
    - other_store_price
    - other_store_lag_price
    - own_lag_price

    Cost-based:
    - other_store_group_aac_cost
    - other_zone_group_aac_cost
    - other_tier_group_aac_cost
    - other_city_group_aac_cost
    - lag_group_aac_cost
    """
    df = group_panel.clone()

    # Подтягиваем метаданные магазинов, если их еще нет
    if store_meta is not None:
        meta_cols = [c for c in ["store", "city", "price_tier", "zone"] if c in store_meta.columns]
        meta_cols = [c for c in meta_cols if c not in df.columns or c == "store"]
        if len(meta_cols) > 1:
            df = df.join(
                store_meta.select(meta_cols).unique(),
                on="store",
                how="left",
            )

    df = df.sort(["product_group", "store", "week"])

    exprs = []

    # -------------------------
    # own lagged price
    # -------------------------
    if add_price_iv and "group_unit_price" in df.columns:
        exprs.append(
            pl.col("group_unit_price")
            .shift(1)
            .over(["store", "product_group"])
            .alias("own_lag_price")
        )

    # -------------------------
    # own lagged group AAC cost
    # -------------------------
    if add_cost_iv and "group_unit_aac_cost" in df.columns:
        exprs.append(
            pl.col("group_unit_aac_cost")
            .shift(1)
            .over(["store", "product_group"])
            .alias("lag_group_aac_cost")
        )

    if exprs:
        df = df.with_columns(exprs)

    # -------------------------
    # same-week other-store price
    # -------------------------
    if add_price_iv and "group_unit_price" in df.columns:
        totals_price = (
            df.group_by(["product_group", "week"])
            .agg(
                pl.col("group_unit_price").sum().alias("sum_price_all_stores"),
                pl.col("store").n_unique().alias("n_stores_present"),
            )
        )

        df = df.join(totals_price, on=["product_group", "week"], how="left")

        df = df.with_columns(
            pl.when(pl.col("n_stores_present") > 1)
            .then(
                (pl.col("sum_price_all_stores") - pl.col("group_unit_price")) /
                (pl.col("n_stores_present") - 1)
            )
            .otherwise(None)
            .alias("other_store_price")
        )

        other_store_lag = (
            df.select(["store", "week", "product_group", "other_store_price"])
            .sort(["store", "product_group", "week"])
            .with_columns(
                pl.col("other_store_price")
                .shift(1)
                .over(["store", "product_group"])
                .alias("other_store_lag_price")
            )
            .select(["store", "week", "product_group", "other_store_lag_price"])
        )

        df = df.join(
            other_store_lag,
            on=["store", "week", "product_group"],
            how="left",
        )

    # -------------------------
    # same-week other-store AAC cost
    # -------------------------
    if add_cost_iv and "group_unit_aac_cost" in df.columns:
        totals_cost = (
            df.group_by(["product_group", "week"])
            .agg(
                pl.col("group_unit_aac_cost").sum().alias("sum_cost_all_stores"),
                pl.col("store").n_unique().alias("n_stores_cost_present"),
            )
        )

        df = df.join(totals_cost, on=["product_group", "week"], how="left")

        df = df.with_columns(
            pl.when(pl.col("n_stores_cost_present") > 1)
            .then(
                (pl.col("sum_cost_all_stores") - pl.col("group_unit_aac_cost")) /
                (pl.col("n_stores_cost_present") - 1)
            )
            .otherwise(None)
            .alias("other_store_group_aac_cost")
        )

    # -------------------------
    # same-week other-zone AAC cost
    # -------------------------
    if add_cost_iv and "group_unit_aac_cost" in df.columns and "zone" in df.columns:
        zone_same = (
            df.filter(pl.col("zone").is_not_null())
            .group_by(["product_group", "week", "zone"])
            .agg(
                pl.col("group_unit_aac_cost").sum().alias("sum_cost_same_zone"),
                pl.col("store").n_unique().alias("n_same_zone"),
            )
        )

        zone_all = (
            df.filter(pl.col("zone").is_not_null())
            .group_by(["product_group", "week"])
            .agg(
                pl.col("group_unit_aac_cost").sum().alias("sum_cost_all_zones"),
                pl.col("store").n_unique().alias("n_all_zones"),
            )
        )

        df = (
            df.join(zone_same, on=["product_group", "week", "zone"], how="left")
              .join(zone_all, on=["product_group", "week"], how="left")
              .with_columns(
                  pl.when((pl.col("n_all_zones") - pl.col("n_same_zone")) > 0)
                  .then(
                      (pl.col("sum_cost_all_zones") - pl.col("sum_cost_same_zone")) /
                      (pl.col("n_all_zones") - pl.col("n_same_zone"))
                  )
                  .otherwise(None)
                  .alias("other_zone_group_aac_cost")
              )
        )

    # -------------------------
    # same-week other-tier AAC cost
    # -------------------------
    if add_cost_iv and "group_unit_aac_cost" in df.columns and "price_tier" in df.columns:
        tier_same = (
            df.filter(pl.col("price_tier").is_not_null())
            .group_by(["product_group", "week", "price_tier"])
            .agg(
                pl.col("group_unit_aac_cost").sum().alias("sum_cost_same_tier"),
                pl.col("store").n_unique().alias("n_same_tier"),
            )
        )

        tier_all = (
            df.filter(pl.col("price_tier").is_not_null())
            .group_by(["product_group", "week"])
            .agg(
                pl.col("group_unit_aac_cost").sum().alias("sum_cost_all_tiers"),
                pl.col("store").n_unique().alias("n_all_tiers"),
            )
        )

        df = (
            df.join(tier_same, on=["product_group", "week", "price_tier"], how="left")
              .join(tier_all, on=["product_group", "week"], how="left")
              .with_columns(
                  pl.when((pl.col("n_all_tiers") - pl.col("n_same_tier")) > 0)
                  .then(
                      (pl.col("sum_cost_all_tiers") - pl.col("sum_cost_same_tier")) /
                      (pl.col("n_all_tiers") - pl.col("n_same_tier"))
                  )
                  .otherwise(None)
                  .alias("other_tier_group_aac_cost")
              )
        )

    # -------------------------
    # same-week other-city AAC cost
    # -------------------------
    if add_cost_iv and "group_unit_aac_cost" in df.columns and "city" in df.columns:
        city_same = (
            df.filter(pl.col("city").is_not_null())
            .group_by(["product_group", "week", "city"])
            .agg(
                pl.col("group_unit_aac_cost").sum().alias("sum_cost_same_city"),
                pl.col("store").n_unique().alias("n_same_city"),
            )
        )

        city_all = (
            df.filter(pl.col("city").is_not_null())
            .group_by(["product_group", "week"])
            .agg(
                pl.col("group_unit_aac_cost").sum().alias("sum_cost_all_cities"),
                pl.col("store").n_unique().alias("n_all_cities"),
            )
        )

        df = (
            df.join(city_same, on=["product_group", "week", "city"], how="left")
              .join(city_all, on=["product_group", "week"], how="left")
              .with_columns(
                  pl.when((pl.col("n_all_cities") - pl.col("n_same_city")) > 0)
                  .then(
                      (pl.col("sum_cost_all_cities") - pl.col("sum_cost_same_city")) /
                      (pl.col("n_all_cities") - pl.col("n_same_city"))
                  )
                  .otherwise(None)
                  .alias("other_city_group_aac_cost")
              )
        )

    return df


# =========================================================
# 2. Prepare first-stage dataframe
# =========================================================

def prepare_group_first_stage_data(
    iv_panel: pl.DataFrame,
    week_map: pl.DataFrame | None = None,
) -> pl.DataFrame:
    df = iv_panel.clone()

    if week_map is not None:
        keep = [c for c in ["week", "year", "quarter", "month"] if c in week_map.columns]
        df = df.join(
            week_map.select(keep),
            on="week",
            how="left",
        )

    maybe_log = [
        "group_unit_price",
        "group_unit_aac_cost",
        "other_store_price",
        "other_store_lag_price",
        "own_lag_price",
        "other_store_group_aac_cost",
        "other_zone_group_aac_cost",
        "other_tier_group_aac_cost",
        "other_city_group_aac_cost",
        "lag_group_aac_cost",
        "group_move",
    ]

    log_exprs = []
    for c in maybe_log:
        if c in df.columns:
            log_exprs.append(
                pl.when(pl.col(c) > 0)
                .then(pl.col(c).log())
                .otherwise(None)
                .alias(f"log_{c}")
            )

    if log_exprs:
        df = df.with_columns(log_exprs)

    rename_map = {}
    if "log_group_unit_price" in df.columns:
        rename_map["log_group_unit_price"] = "log_price"

    if rename_map:
        df = df.rename(rename_map)

    return df


# =========================================================
# 3. First stage: one group, one instrument
# =========================================================

def run_first_stage_single_instrument(
    first_stage_df: pl.DataFrame,
    instrument_var: str,
    group_col: str = "product_group",
    include_promo: bool = True,
    include_time: bool = True,
) -> dict[str, object]:
    pdf = first_stage_df.to_pandas()
    results = {}

    groups = sorted(pdf[group_col].dropna().unique())

    for g in groups:
        sub = pdf[pdf[group_col] == g].copy()

        needed = ["log_price", instrument_var]
        if include_promo and "promo_any" in sub.columns:
            needed.append("promo_any")
        if include_time:
            for c in ["year", "quarter"]:
                if c in sub.columns:
                    needed.append(c)

        sub = sub.dropna(subset=needed)

        formula = f"log_price ~ {instrument_var}"
        if include_promo and "promo_any" in sub.columns:
            formula += " + promo_any"
        if include_time and "year" in sub.columns:
            formula += " + C(year)"
        if include_time and "quarter" in sub.columns:
            formula += " + C(quarter)"

        if len(sub) == 0:
            results[g] = None
            continue

        model = smf.ols(formula, data=sub).fit(cov_type="HC1")
        results[g] = model

    return results


def summarize_first_stage_results(
    results: dict[str, object],
    instrument_name: str,
) -> pd.DataFrame:
    rows = []

    for group, model in results.items():
        if model is None:
            rows.append({
                "product_group": group,
                "instrument": instrument_name,
                "n_obs": np.nan,
                "r_squared": np.nan,
                "coef_instrument": np.nan,
                "t_instrument": np.nan,
                "p_instrument": np.nan,
            })
            continue

        rows.append({
            "product_group": group,
            "instrument": instrument_name,
            "n_obs": int(model.nobs),
            "r_squared": model.rsquared,
            "coef_instrument": model.params.get(instrument_name, np.nan),
            "t_instrument": model.tvalues.get(instrument_name, np.nan),
            "p_instrument": model.pvalues.get(instrument_name, np.nan),
        })

    return pd.DataFrame(rows).sort_values(["instrument", "product_group"])


# =========================================================
# 4. Reduced form smell test
# =========================================================

def run_reduced_form_smell_test(
    first_stage_df,
    instrument_vars: list[str],
    group_col: str = "product_group",
    dep_var: str = "log_group_move",
    include_promo: bool = True,
    include_time: bool = True,
) -> dict[str, object]:
    pdf = first_stage_df.to_pandas() if hasattr(first_stage_df, "to_pandas") else first_stage_df.copy()
    results = {}

    groups = sorted(pdf[group_col].dropna().unique())

    for g in groups:
        sub = pdf[pdf[group_col] == g].copy()

        needed = [dep_var] + instrument_vars
        if include_promo and "promo_any" in sub.columns:
            needed.append("promo_any")
        if include_time:
            for c in ["year", "quarter"]:
                if c in sub.columns:
                    needed.append(c)

        sub = sub.dropna(subset=needed)

        rhs = instrument_vars.copy()
        if include_promo and "promo_any" in sub.columns:
            rhs.append("promo_any")
        if include_time and "year" in sub.columns:
            rhs.append("C(year)")
        if include_time and "quarter" in sub.columns:
            rhs.append("C(quarter)")

        if len(sub) == 0:
            results[g] = None
            continue

        formula = f"{dep_var} ~ " + " + ".join(rhs)
        model = smf.ols(formula, data=sub).fit(cov_type="HC1")
        results[g] = model

    return results


def summarize_reduced_form_smell_test(
    results: dict[str, object],
    instrument_name: str,
) -> pd.DataFrame:
    rows = []

    for group, model in results.items():
        if model is None:
            rows.append({
                "product_group": group,
                "instrument": instrument_name,
                "coef_instrument": np.nan,
                "t_instrument": np.nan,
                "p_instrument": np.nan,
                "r_squared": np.nan,
                "n_obs": np.nan,
            })
            continue

        rows.append({
            "product_group": group,
            "instrument": instrument_name,
            "coef_instrument": model.params.get(instrument_name, np.nan),
            "t_instrument": model.tvalues.get(instrument_name, np.nan),
            "p_instrument": model.pvalues.get(instrument_name, np.nan),
            "r_squared": model.rsquared,
            "n_obs": model.nobs,
        })

    return pd.DataFrame(rows).sort_values(["instrument", "product_group"])


# =========================================================
# 5. Master wrapper
# =========================================================

def run_group_iv_diagnostics(
    group_panel: pl.DataFrame,
    store_meta: pl.DataFrame | None = None,
    week_map: pl.DataFrame | None = None,
    instruments: list[str] | None = None,
    include_promo: bool = True,
    include_time: bool = True,
    add_price_iv: bool = True,
    add_cost_iv: bool = True,
) -> dict[str, object]:
    iv_panel = build_group_iv_candidates(
        group_panel=group_panel,
        store_meta=store_meta,
        add_price_iv=add_price_iv,
        add_cost_iv=add_cost_iv,
    )
    fs_df = prepare_group_first_stage_data(iv_panel, week_map=week_map)

    if instruments is None:
        candidates = [
            "log_other_store_price",
            "log_other_store_lag_price",
            "log_own_lag_price",
            "log_other_store_group_aac_cost",
            "log_other_zone_group_aac_cost",
            "log_other_tier_group_aac_cost",
            "log_other_city_group_aac_cost",
            "log_lag_group_aac_cost",
        ]
        instruments = [c for c in candidates if c in fs_df.columns]

    first_stage_tables = []
    reduced_form_tables = []

    for inst in instruments:
        fs_res = run_first_stage_single_instrument(
            fs_df,
            instrument_var=inst,
            include_promo=include_promo,
            include_time=include_time,
        )
        first_stage_tables.append(
            summarize_first_stage_results(fs_res, instrument_name=inst)
        )

        rf_res = run_reduced_form_smell_test(
            fs_df,
            instrument_vars=[inst],
            include_promo=include_promo,
            include_time=include_time,
        )
        reduced_form_tables.append(
            summarize_reduced_form_smell_test(rf_res, instrument_name=inst)
        )

    first_stage_summary = (
        pd.concat(first_stage_tables, ignore_index=True)
        if first_stage_tables else pd.DataFrame()
    )
    reduced_form_summary = (
        pd.concat(reduced_form_tables, ignore_index=True)
        if reduced_form_tables else pd.DataFrame()
    )

    return {
        "iv_panel": iv_panel,
        "first_stage_df": fs_df,
        "first_stage_summary": first_stage_summary,
        "reduced_form_summary": reduced_form_summary,
    }

def build_group_price_control_function_terms(
    first_stage_df: pl.DataFrame | pd.DataFrame,
    instrument_vars: list[str],
    group_col: str = "product_group",
    include_promo: bool = True,
    include_time: bool = True,
    dep_var: str = "log_price",
    resid_col: str = "cf_resid",
) -> pl.DataFrame:
    if hasattr(first_stage_df, "to_pandas"):
        pdf = first_stage_df.to_pandas().copy()
    else:
        pdf = first_stage_df.copy()

    results = []

    groups = sorted(pdf[group_col].dropna().unique())

    for g in groups:
        sub = pdf[pdf[group_col] == g].copy()

        rhs = instrument_vars.copy()

        if include_promo and "promo_any" in sub.columns:
            rhs.append("promo_any")

        if include_time and "year" in sub.columns:
            rhs.append("C(year)")
        if include_time and "quarter" in sub.columns:
            rhs.append("C(quarter)")

        needed = [dep_var] + [v for v in instrument_vars if v in sub.columns]
        if include_promo and "promo_any" in sub.columns:
            needed.append("promo_any")
        if include_time:
            if "year" in sub.columns:
                needed.append("year")
            if "quarter" in sub.columns:
                needed.append("quarter")

        sub = sub.dropna(subset=needed)

        if len(sub) == 0:
            continue

        formula = f"{dep_var} ~ " + " + ".join(rhs)
        model = smf.ols(formula, data=sub).fit(cov_type="HC1")

        sub = sub.copy()
        sub[resid_col] = model.resid

        keep_cols = ["store", "week", group_col, resid_col]
        results.append(sub[keep_cols])

    if not results:
        return pl.DataFrame({
            "store": [],
            "week": [],
            group_col: [],
            resid_col: [],
        })

    out = pd.concat(results, ignore_index=True)
    return pl.from_pandas(out)