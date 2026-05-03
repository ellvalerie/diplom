# category_screening.py
from __future__ import annotations

from pathlib import Path
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import polars as pl
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf

def run_reduced_form_smell_test(
    first_stage_df,
    group_col: str = "product_group",
    dep_var: str = "log_group_move",
    instrument_vars: list[str] | None = None,
    include_promo: bool = True,
    include_time: bool = True,
) -> dict[str, object]:
    if instrument_vars is None:
        instrument_vars = ["log_other_store_price"]

    if hasattr(first_stage_df, "to_pandas"):
        pdf = first_stage_df.to_pandas()
    else:
        pdf = first_stage_df.copy()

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

        rhs = instrument_vars.copy()
        if include_promo:
            rhs.append("promo_any")
        if include_time:
            rhs.append("C(year)")
            rhs.append("C(quarter)")

        formula = f"{dep_var} ~ " + " + ".join(rhs)
        model = smf.ols(formula, data=sub).fit(cov_type="HC1")
        results[g] = model

    return results

def summarize_reduced_form_smell_test(results: dict[str, object], instrument_name: str = "log_other_store_price") -> pd.DataFrame:
    rows = []
    for group, model in results.items():
        rows.append({
            "product_group": group,
            "coef_instrument": model.params.get(instrument_name, np.nan),
            "t_instrument": model.tvalues.get(instrument_name, np.nan),
            "p_instrument": model.pvalues.get(instrument_name, np.nan),
            "r_squared": model.rsquared,
            "n_obs": model.nobs,
        })
    return pd.DataFrame(rows).sort_values("product_group")


# =========================
# Helpers
# =========================

def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_plot(path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def pairwise_corr_polars(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    rows = []
    for c1 in cols:
        row = {"variable": c1}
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


def attach_week_calendar(
    df: pl.DataFrame,
    week_map: pl.DataFrame | None = None,
) -> pl.DataFrame:
    if week_map is None:
        return df
    needed = [c for c in ["week", "year", "quarter", "month", "start_date", "end_date"] if c in week_map.columns]
    return df.join(week_map.select(needed), on="week", how="left")


def top_skus(
    df: pl.DataFrame,
    top_n: int = 12,
    revenue_based: bool = True,
) -> pl.DataFrame:
    sort_col = "total_revenue" if revenue_based else "total_units"
    out = (
        df.group_by(["upc", "descrip", "size"])
        .agg(
            pl.len().alias("n_obs"),
            pl.col("store").n_unique().alias("n_stores"),
            pl.col("week").n_unique().alias("n_weeks"),
            pl.col("move").sum().alias("total_units"),
            pl.col("sales_value").sum().alias("total_revenue"),
            pl.col("unit_price").mean().alias("mean_price"),
            pl.col("unit_price").std().alias("sd_price"),
            (pl.col("unit_price").std() / pl.col("unit_price").mean()).alias("cv_price"),
            pl.col("promo_any").mean().alias("promo_share"),
        )
        .sort(sort_col, descending=True)
        .head(top_n)
    )
    return out


def category_summary(df: pl.DataFrame) -> pl.DataFrame:
    return df.select(
        pl.len().alias("rows"),
        pl.col("store").n_unique().alias("n_stores"),
        pl.col("week").n_unique().alias("n_weeks"),
        pl.col("upc").n_unique().alias("n_upcs"),
        pl.col("unit_price").mean().alias("mean_unit_price"),
        pl.col("unit_price").std().alias("sd_unit_price"),
        (pl.col("unit_price").std() / pl.col("unit_price").mean()).alias("cv_unit_price"),
        pl.col("promo_any").mean().alias("promo_share"),
        pl.col("move").mean().alias("mean_move"),
        pl.col("sales_value").sum().alias("total_revenue"),
    )


# =========================
# Price-correlation block
# =========================

def top_sku_price_corr(
    df: pl.DataFrame,
    top_upcs: Iterable[int],
) -> pl.DataFrame:
    wide = (
        df.filter(pl.col("upc").is_in(list(top_upcs)))
        .select(["store", "week", "upc", "unit_price"])
        .with_columns(pl.col("upc").cast(pl.Utf8).alias("upc_str"))
        .pivot(index=["store", "week"], on="upc_str", values="unit_price", aggregate_function="first")
        .sort(["store", "week"])
    )
    cols = [c for c in wide.columns if c not in {"store", "week"}]
    return pairwise_corr_polars(wide, cols)


def weekly_price_by_sku(
    df: pl.DataFrame,
    top_upcs: Iterable[int],
) -> pl.DataFrame:
    return (
        df.filter(pl.col("upc").is_in(list(top_upcs)))
        .group_by(["week", "descrip"])
        .agg(pl.col("unit_price").mean().alias("avg_price"))
        .sort(["descrip", "week"])
    )


def plot_weekly_price_top_skus(
    df: pl.DataFrame,
    top_upcs: Iterable[int],
    out_path: str | Path | None = None,
) -> None:
    weekly = weekly_price_by_sku(df, top_upcs)
    plt.figure(figsize=(12, 6))
    for name in weekly["descrip"].unique().to_list():
        sub = weekly.filter(pl.col("descrip") == name)
        plt.plot(sub["week"].to_list(), sub["avg_price"].to_list(), label=str(name))
    plt.xlabel("Week")
    plt.ylabel("Average unit price")
    plt.title("Top SKU prices by week")
    plt.legend(fontsize=8, ncol=2)
    if out_path is not None:
        save_plot(out_path)
    else:
        plt.show()


# =========================
# City / tier / zone diagnostics
# =========================

def top_cities_for_upc(df: pl.DataFrame, upc: int, top_n: int = 10) -> list[str]:
    return (
        df.filter((pl.col("upc") == upc) & pl.col("city").is_not_null())
        .group_by("city")
        .agg(pl.len().alias("n_obs"))
        .sort("n_obs", descending=True)
        .head(top_n)
        .get_column("city")
        .to_list()
    )


def weekly_price_by_city(df: pl.DataFrame, upc: int, cities: list[str]) -> pl.DataFrame:
    return (
        df.filter((pl.col("upc") == upc) & pl.col("city").is_in(cities))
        .group_by(["week", "city"])
        .agg(pl.col("unit_price").mean().alias("avg_price"))
        .sort(["city", "week"])
    )


def city_price_deviation_wide(df: pl.DataFrame, upc: int, top_n: int = 10) -> pl.DataFrame:
    cities = top_cities_for_upc(df, upc=upc, top_n=top_n)

    chain_avg = (
        df.filter(pl.col("upc") == upc)
        .group_by("week")
        .agg(pl.col("unit_price").mean().alias("chain_avg_price"))
    )

    plot_df = (
        weekly_price_by_city(df, upc, cities)
        .join(chain_avg, on="week", how="left")
        .with_columns((pl.col("avg_price") - pl.col("chain_avg_price")).alias("price_dev"))
    )

    return (
        plot_df.pivot(index="week", on="city", values="price_dev", aggregate_function="first")
        .sort("week")
    )


def plot_weekly_price_by_city(
    df: pl.DataFrame,
    upc: int,
    top_n: int = 10,
    out_path: str | Path | None = None,
) -> None:
    cities = top_cities_for_upc(df, upc=upc, top_n=top_n)
    plot_df = weekly_price_by_city(df, upc=upc, cities=cities)

    plt.figure(figsize=(12, 6))
    for city in cities:
        sub = plot_df.filter(pl.col("city") == city)
        plt.plot(sub["week"].to_list(), sub["avg_price"].to_list(), label=str(city))
    plt.xlabel("Week")
    plt.ylabel("Average unit price")
    plt.title(f"UPC {upc}: average price by week and city")
    plt.legend(fontsize=8, ncol=2)
    if out_path is not None:
        save_plot(out_path)
    else:
        plt.show()


def weekly_price_by_tier(df: pl.DataFrame, upc: int) -> pl.DataFrame:
    return (
        df.filter((pl.col("upc") == upc) & pl.col("price_tier").is_not_null())
        .group_by(["week", "price_tier"])
        .agg(pl.col("unit_price").mean().alias("avg_price"))
        .sort(["price_tier", "week"])
    )


def weekly_price_by_zone(df: pl.DataFrame, upc: int) -> pl.DataFrame:
    return (
        df.filter((pl.col("upc") == upc) & pl.col("zone").is_not_null())
        .group_by(["week", "zone"])
        .agg(pl.col("unit_price").mean().alias("avg_price"))
        .sort(["zone", "week"])
    )


# =========================
# Quick IV screening at SKU level
# =========================

def build_sku_iv_panel(df: pl.DataFrame, upc: int) -> pl.DataFrame:
    sku = (
        df.filter(pl.col("upc") == upc)
        .sort(["store", "week"])
        .with_columns(
            pl.col("unit_price").log().alias("log_price"),
            pl.col("move").log().alias("log_move"),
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
        sku = sku.join(tier_totals, on=["week", "price_tier"], how="left")
        sku = sku.join(all_tier_totals, on="week", how="left")
        sku = sku.with_columns(
            pl.when((pl.col("n_all_tiers") - pl.col("n_same_tier")) > 0)
            .then((pl.col("sum_price_all_tiers") - pl.col("sum_price_same_tier")) / (pl.col("n_all_tiers") - pl.col("n_same_tier")))
            .otherwise(None)
            .alias("other_tier_price")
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
        sku = sku.join(zone_totals, on=["week", "zone"], how="left")
        sku = sku.join(all_zone_totals, on="week", how="left")
        sku = sku.with_columns(
            pl.when((pl.col("n_all_zones") - pl.col("n_same_zone")) > 0)
            .then((pl.col("sum_price_all_zones") - pl.col("sum_price_same_zone")) / (pl.col("n_all_zones") - pl.col("n_same_zone")))
            .otherwise(None)
            .alias("other_zone_price")
        )

    log_exprs = []
    for c in ["other_store_price", "own_lag_price", "other_tier_price", "other_zone_price"]:
        if c in sku.columns:
            log_exprs.append(pl.col(c).log().alias(f"log_{c}"))
    if log_exprs:
        sku = sku.with_columns(log_exprs)

    return sku


def run_first_stage_single(
    sku_iv: pl.DataFrame,
    instrument_var: str,
) -> pd.DataFrame:
    pdf = sku_iv.to_pandas()

    needed = ["log_price", "promo_any", instrument_var]
    for c in ["year", "quarter"]:
        if c in pdf.columns:
            needed.append(c)

    pdf = pdf.dropna(subset=needed)

    formula = f"log_price ~ {instrument_var} + promo_any"
    if "year" in pdf.columns:
        formula += " + C(year)"
    if "quarter" in pdf.columns:
        formula += " + C(quarter)"

    model = smf.ols(formula, data=pdf).fit(cov_type="HC1")

    return pd.DataFrame([{
        "instrument": instrument_var,
        "n_obs": int(model.nobs),
        "r_squared": model.rsquared,
        "coef_instrument": model.params.get(instrument_var, np.nan),
        "t_instrument": model.tvalues.get(instrument_var, np.nan),
        "p_instrument": model.pvalues.get(instrument_var, np.nan),
    }])


# =========================
# Scorecard
# =========================

def median_offdiag_corr(corr_df: pl.DataFrame) -> float | None:
    cols = [c for c in corr_df.columns if c != "variable"]
    vals = []
    rows = corr_df.to_dicts()
    for r in rows:
        vname = r["variable"]
        for c in cols:
            if c != vname and r[c] is not None:
                vals.append(float(r[c]))
    return float(np.median(vals)) if vals else None


def build_scorecard(
    summary_df: pl.DataFrame,
    top_sku_summary: pl.DataFrame,
    sku_corr: pl.DataFrame,
    city_dev_corr: pl.DataFrame | None = None,
) -> pl.DataFrame:
    median_price_corr = median_offdiag_corr(sku_corr)
    median_city_dev_corr = median_offdiag_corr(city_dev_corr) if city_dev_corr is not None else None

    return pl.DataFrame([{
        "rows": summary_df["rows"][0],
        "n_stores": summary_df["n_stores"][0],
        "n_weeks": summary_df["n_weeks"][0],
        "n_upcs": summary_df["n_upcs"][0],
        "mean_top_cv_price": float(top_sku_summary["cv_price"].mean()),
        "mean_top_promo_share": float(top_sku_summary["promo_share"].mean()),
        "median_top_sku_price_corr": median_price_corr,
        "median_city_dev_corr_focal_sku": median_city_dev_corr,
    }])


# =========================
# Main screening wrapper
# =========================

@dataclass
class ScreeningResult:
    category_summary: pl.DataFrame
    top_sku_summary: pl.DataFrame
    top_sku_price_corr: pl.DataFrame
    focal_city_dev_corr: pl.DataFrame | None
    first_stage_summary: pd.DataFrame | None
    scorecard: pl.DataFrame


def run_category_screening(
    df: pl.DataFrame,
    out_dir: str | Path,
    category_name: str,
    week_map: pl.DataFrame | None = None,
    top_n_skus: int = 10,
    focal_top_rank: int = 1,
) -> ScreeningResult:
    out_dir = ensure_dir(out_dir)
    df = attach_week_calendar(df, week_map)

    # basic summaries
    cat_sum = category_summary(df)
    sku_sum = top_skus(df, top_n=top_n_skus, revenue_based=True)

    top_upcs = sku_sum["upc"].to_list()
    sku_corr = top_sku_price_corr(df, top_upcs=top_upcs)

    # focal sku = best-selling top-rank sku
    focal_upc = int(sku_sum["upc"][focal_top_rank - 1])

    focal_city_dev_corr = None
    if "city" in df.columns:
        city_dev_wide = city_price_deviation_wide(df, upc=focal_upc, top_n=10)
        focal_city_dev_corr = pairwise_corr_polars(
            city_dev_wide,
            [c for c in city_dev_wide.columns if c != "week"],
        )

    # first-stage quick check for focal sku
    first_stage_summary = None
    sku_iv = build_sku_iv_panel(df, upc=focal_upc)
    fs_parts = []

    for col in [
        "log_other_store_price",
        "log_other_tier_price",
        "log_other_zone_price",
        "log_own_lag_price",
    ]:
        if col in sku_iv.columns:
            try:
                fs_parts.append(run_first_stage_single(sku_iv, col))
            except Exception:
                pass

    if fs_parts:
        first_stage_summary = pd.concat(fs_parts, ignore_index=True)

    # plots
    plot_weekly_price_top_skus(df, top_upcs, out_dir / "figures" / f"{category_name}_top_skus_prices.png")
    if "city" in df.columns:
        plot_weekly_price_by_city(df, focal_upc, top_n=10, out_path=out_dir / "figures" / f"{category_name}_focal_city_prices.png")

    # save
    # cat_sum.write_csv(out_dir / "tables" / f"{category_name}_category_summary.csv")
    # sku_sum.write_csv(out_dir / "tables" / f"{category_name}_top_sku_summary.csv")
    # sku_corr.write_csv(out_dir / "tables" / f"{category_name}_top_sku_price_corr.csv")
    # if focal_city_dev_corr is not None:
    #     focal_city_dev_corr.write_csv(out_dir / "tables" / f"{category_name}_focal_city_dev_corr.csv")
    # if first_stage_summary is not None:
    #     first_stage_summary.to_csv(out_dir / "tables" / f"{category_name}_focal_first_stage.csv", index=False)

    scorecard = build_scorecard(cat_sum, sku_sum, sku_corr, focal_city_dev_corr)
    scorecard = scorecard.with_columns(pl.lit(category_name).alias("category"))
    # scorecard.write_csv(out_dir / "tables" / f"{category_name}_scorecard.csv")

    return ScreeningResult(
        category_summary=cat_sum,
        top_sku_summary=sku_sum,
        top_sku_price_corr=sku_corr,
        focal_city_dev_corr=focal_city_dev_corr,
        first_stage_summary=first_stage_summary,
        scorecard=scorecard,
    )

def summarize_first_stage_screening(
    first_stage_summary: pd.DataFrame,
    category_name: str,
) -> pd.DataFrame:
    out = first_stage_summary.copy()
    out["category"] = category_name
    return out[[
        "category",
        "instrument",
        "n_obs",
        "r_squared",
        "coef_instrument",
        "t_instrument",
        "p_instrument",
    ]]

def summarize_iv_plausibility_screening(
    category_name: str,
    instrument_corr_df: pl.DataFrame | None = None,
    rf_summary_df: pd.DataFrame | None = None,
    city_dev_corr_df: pl.DataFrame | None = None,
) -> pd.DataFrame:
    row = {"category": category_name}

    if instrument_corr_df is not None:
        ic = instrument_corr_df.to_dicts()
        # ожидаем строки variable + колонки
        try:
            row["corr_store_vs_tier"] = next(r["log_other_tier_price"] for r in ic if r["variable"] == "log_other_store_price")
        except Exception:
            row["corr_store_vs_tier"] = None
        try:
            row["corr_store_vs_zone"] = next(r["log_other_zone_price"] for r in ic if r["variable"] == "log_other_store_price")
        except Exception:
            row["corr_store_vs_zone"] = None
        try:
            row["corr_tier_vs_zone"] = next(r["log_other_zone_price"] for r in ic if r["variable"] == "log_other_tier_price")
        except Exception:
            row["corr_tier_vs_zone"] = None

    if rf_summary_df is not None and len(rf_summary_df) > 0:
        row["rf_n_obs"] = rf_summary_df.loc[0, "n_obs"] if "n_obs" in rf_summary_df.columns else None
        row["rf_r_squared"] = rf_summary_df.loc[0, "r_squared"] if "r_squared" in rf_summary_df.columns else None
        row["rf_coef_instrument"] = rf_summary_df.loc[0, "coef_instrument"] if "coef_instrument" in rf_summary_df.columns else None
        row["rf_t_instrument"] = rf_summary_df.loc[0, "t_instrument"] if "t_instrument" in rf_summary_df.columns else None

    if city_dev_corr_df is not None:
        row["median_city_dev_corr"] = median_offdiag_corr(city_dev_corr_df)
    else:
        row["median_city_dev_corr"] = None

    return pd.DataFrame([row])

def compute_focal_iv_diagnostics_for_category(
    df: pl.DataFrame,
    week_map: pl.DataFrame,
    top_n_skus: int = 10,
    focal_top_rank: int = 1,
):
    sku_sum = top_skus(df, top_n=top_n_skus, revenue_based=True)
    focal_upc = int(sku_sum["upc"][focal_top_rank - 1])

    sku_iv = build_sku_iv_panel(df, upc=focal_upc)
    sku_iv = attach_week_calendar(sku_iv, week_map)

    # лог-инструменты
    exprs = []
    for c in ["other_store_price", "other_tier_price", "other_zone_price", "own_lag_price"]:
        if c in sku_iv.columns:
            exprs.append(pl.col(c).log().alias(f"log_{c}"))
    if exprs:
        sku_iv = sku_iv.with_columns(exprs)

    # корреляции между альтернативными IV
    iv_cols = [c for c in [
        "log_other_store_price",
        "log_other_tier_price",
        "log_other_zone_price",
        "log_own_lag_price",
    ] if c in sku_iv.columns]

    instrument_corr = pairwise_corr_polars(sku_iv, iv_cols) if len(iv_cols) >= 2 else None

    # reduced-form smell test для базового other_store_price
    rf_summary = None
    if "log_other_store_price" in sku_iv.columns:
        rf_results = run_reduced_form_smell_test(
            sku_iv,
            group_col="upc",
            dep_var="log_move",
            instrument_vars=["log_other_store_price"],
            include_promo=True,
            include_time=True,
        )
        # там один upc, берём summary
        rf_summary = summarize_reduced_form_smell_test(
            rf_results,
            instrument_name="log_other_store_price",
        )

    return {
        "focal_upc": focal_upc,
        "sku_summary": sku_sum,
        "instrument_corr": instrument_corr,
        "rf_summary": rf_summary,
    }

def run_multi_sku_iv_diagnostics(
    df: pl.DataFrame,
    week_map: pl.DataFrame,
    sku_df: pl.DataFrame,
    label: str,
):
    rows = []

    for row in sku_df.to_dicts():
        upc = int(row["upc"])
        descrip = row.get("descrip", None)

        sku_iv = build_sku_iv_panel(df, upc=upc)
        sku_iv = attach_week_calendar(sku_iv, week_map)

        exprs = []
        for c in ["other_store_price", "other_tier_price", "other_zone_price", "own_lag_price"]:
            if c in sku_iv.columns:
                exprs.append(pl.col(c).log().alias(f"log_{c}"))
        if exprs:
            sku_iv = sku_iv.with_columns(exprs)

        # first stage summaries
        fs_rows = []
        for col in ["log_other_store_price", "log_other_tier_price", "log_other_zone_price", "log_own_lag_price"]:
            if col in sku_iv.columns:
                try:
                    fs = run_first_stage_single(sku_iv, col)
                    fs_rows.append(fs)
                except Exception:
                    pass

        fs_summary = pd.concat(fs_rows, ignore_index=True) if fs_rows else None

        # instrument correlation
        iv_cols = [c for c in [
            "log_other_store_price",
            "log_other_tier_price",
            "log_other_zone_price",
            "log_own_lag_price",
        ] if c in sku_iv.columns]
        instrument_corr = pairwise_corr_polars(sku_iv, iv_cols) if len(iv_cols) >= 2 else None

        # reduced form
        rf_summary = None
        if "log_other_store_price" in sku_iv.columns:
            try:
                rf_results = run_reduced_form_smell_test(
                    sku_iv,
                    group_col="upc",
                    dep_var="log_move",
                    instrument_vars=["log_other_store_price"],
                    include_promo=True,
                    include_time=True,
                )
                rf_summary = summarize_reduced_form_smell_test(
                    rf_results,
                    instrument_name="log_other_store_price",
                )
            except Exception:
                pass

        # city deviation corr
        city_dev_corr = None
        try:
            if "city" in df.columns:
                city_dev_wide = city_price_deviation_wide(df, upc=upc, top_n=10)
                city_cols = [c for c in city_dev_wide.columns if c != "week"]
                if len(city_cols) >= 2:
                    city_dev_corr = pairwise_corr_polars(city_dev_wide, city_cols)
        except Exception:
            pass

        row_out = {
            "screening_set": label,
            "upc": upc,
            "descrip": descrip,
            "n_obs": row["n_obs"],
            "n_stores": row["n_stores"],
            "n_weeks": row["n_weeks"],
            "total_revenue": row["total_revenue"],
            "median_city_dev_corr": median_offdiag_corr(city_dev_corr) if city_dev_corr is not None else None,
        }

        if instrument_corr is not None:
            ic = instrument_corr.to_dicts()
            try:
                row_out["corr_store_vs_tier"] = next(r["log_other_tier_price"] for r in ic if r["variable"] == "log_other_store_price")
            except Exception:
                row_out["corr_store_vs_tier"] = None
            try:
                row_out["corr_store_vs_zone"] = next(r["log_other_zone_price"] for r in ic if r["variable"] == "log_other_store_price")
            except Exception:
                row_out["corr_store_vs_zone"] = None
            try:
                row_out["corr_tier_vs_zone"] = next(r["log_other_zone_price"] for r in ic if r["variable"] == "log_other_tier_price")
            except Exception:
                row_out["corr_tier_vs_zone"] = None

        if rf_summary is not None and len(rf_summary) > 0:
            row_out["rf_r_squared"] = rf_summary.loc[0, "r_squared"]
            row_out["rf_coef_instrument"] = rf_summary.loc[0, "coef_instrument"]
            row_out["rf_t_instrument"] = rf_summary.loc[0, "t_instrument"]

        if fs_summary is not None and len(fs_summary) > 0:
            base_fs = fs_summary.loc[fs_summary["instrument"] == "log_other_store_price"]
            if len(base_fs) > 0:
                row_out["fs_r_squared"] = base_fs.iloc[0]["r_squared"]
                row_out["fs_coef"] = base_fs.iloc[0]["coef_instrument"]
                row_out["fs_t"] = base_fs.iloc[0]["t_instrument"]

        rows.append(row_out)

    return pd.DataFrame(rows)

import polars as pl
import numpy as np

def get_screening_skus(
    df: pl.DataFrame,
    top_n: int = 5,
    random_n: int = 5,
    min_stores: int = 40,
    min_weeks: int = 100,
    min_obs: int = 1000,
    seed: int = 42,
):
    sku_pool = (
        df.group_by(["upc", "descrip", "size"])
        .agg(
            pl.len().alias("n_obs"),
            pl.col("store").n_unique().alias("n_stores"),
            pl.col("week").n_unique().alias("n_weeks"),
            pl.col("sales_value").sum().alias("total_revenue"),
            pl.col("move").sum().alias("total_units"),
        )
        .filter(
            (pl.col("n_obs") >= min_obs) &
            (pl.col("n_stores") >= min_stores) &
            (pl.col("n_weeks") >= min_weeks)
        )
        .sort("total_revenue", descending=True)
    )

    top_skus = sku_pool.head(top_n)

    remaining = sku_pool.filter(~pl.col("upc").is_in(top_skus["upc"].to_list()))

    if remaining.height > 0:
        random_skus = remaining.sample(
            n=min(random_n, remaining.height),
            seed=seed,
            with_replacement=False,
            shuffle=True,
        )
    else:
        random_skus = remaining

    return {
        "pool": sku_pool,
        "top_skus": top_skus,
        "random_skus": random_skus,
    }