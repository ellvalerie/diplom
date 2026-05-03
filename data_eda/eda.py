from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from utils import ensure_dir, print_section, write_csv
import numpy as np


def save_plot(path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def load_eda_data(data_path: str | Path) -> pl.DataFrame:
    return pl.read_parquet(data_path)


def eda_summary(df: pl.DataFrame) -> pl.DataFrame:
    return df.select(
        pl.len().alias("rows"),
        pl.col("store").n_unique().alias("n_stores"),
        pl.col("week").n_unique().alias("n_weeks"),
        pl.col("upc").n_unique().alias("n_upcs"),
        pl.col("unit_price").mean().alias("mean_unit_price"),
        pl.col("move").mean().alias("mean_move"),
        pl.col("promo_any").mean().alias("promo_share"),
    )


def make_sku_summary(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.group_by(["upc", "descrip", "size"])
        .agg(
            pl.len().alias("n_obs"),
            pl.col("store").n_unique().alias("n_stores"),
            pl.col("week").n_unique().alias("n_weeks"),
            pl.col("move").mean().alias("mean_move"),
            pl.col("move").median().alias("median_move"),
            pl.col("move").std().alias("sd_move"),
            pl.col("unit_price").mean().alias("mean_unit_price"),
            pl.col("unit_price").median().alias("median_unit_price"),
            pl.col("unit_price").std().alias("sd_unit_price"),
            (pl.col("unit_price").std() / pl.col("unit_price").mean()).alias("cv_unit_price"),
            pl.col("sales_value").sum().alias("total_revenue"),
            pl.col("promo_any").mean().alias("promo_share"),
        )
        .sort("total_revenue", descending=True)
    )


def make_week_summary(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.group_by("week")
        .agg(
            pl.col("unit_price").mean().alias("mean_price_all_skus"),
            pl.col("move").sum().alias("total_units_all_skus"),
            pl.col("sales_value").sum().alias("total_revenue_all_skus"),
        )
        .sort("week")
    )


def make_promo_summary(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.group_by("descrip")
        .agg(pl.col("promo_any").mean().alias("promo_share"))
        .sort("promo_share", descending=True)
    )

def make_price_correlation_by_name(df: pl.DataFrame) -> pl.DataFrame:
    """
    Строит pairwise-матрицу корреляций цен,
    где строки и столбцы подписаны названиями товаров (descrip), а не SKU.
    """

    # соответствие upc -> descrip
    name_map = (
        df.select(["upc", "descrip"])
        .unique()
        .drop_nulls(subset=["upc", "descrip"])
        .with_columns(pl.col("upc").cast(pl.Utf8).alias("upc_str"))
        .select(["upc_str", "descrip"])
    )

    upc_to_name = dict(zip(name_map["upc_str"].to_list(), name_map["descrip"].to_list()))

    # wide price table
    wide_price = (
        df.select(["store", "week", "upc", "unit_price"])
        .with_columns(pl.col("upc").cast(pl.Utf8).alias("upc_str"))
        .pivot(
            index=["store", "week"],
            on="upc_str",
            values="unit_price",
            aggregate_function="first"
        )
        .sort(["store", "week"])
    )

    upc_cols = [c for c in wide_price.columns if c not in ["store", "week"]]
    rows = []

    for col_i in upc_cols:
        row_name = upc_to_name.get(col_i, col_i)
        row = {"product": row_name}

        for col_j in upc_cols:
            col_name = upc_to_name.get(col_j, col_j)

            if col_i == col_j:
                row[col_name] = 1.0
            else:
                pair = wide_price.select([col_i, col_j]).drop_nulls()

                if pair.height >= 2:
                    row[col_name] = pair.select(pl.corr(col_i, col_j)).item()
                else:
                    row[col_name] = None

        rows.append(row)

    value_cols = [upc_to_name.get(c, c) for c in upc_cols]
    return pl.DataFrame(rows).select(["product"] + value_cols)


def plot_price_correlation_heatmap(
    corr_df: pl.DataFrame,
    out_path: str | Path | None = None,
    show: bool = True,
    figsize: tuple[int, int] = (9, 7),
    annotate: bool = True,
) -> None:
    """
    Рисует heatmap для матрицы корреляций цен.
    Ожидает DataFrame, где:
    - первая колонка = 'product'
    - остальные колонки = названия товаров
    """

    row_labels = corr_df["product"].to_list()
    col_labels = [c for c in corr_df.columns if c != "product"]
    mat = corr_df.select(col_labels).to_numpy()

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(mat, aspect="auto", vmin=-1, vmax=1)

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(col_labels, rotation=45, ha="right")
    ax.set_yticklabels(row_labels)

    ax.set_title("Price Correlation Matrix")
    ax.set_xlabel("Product")
    ax.set_ylabel("Product")

    if annotate:
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    txt = ""
                else:
                    txt = f"{val:.2f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Correlation")

    plt.tight_layout()

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_path, dpi=200, bbox_inches="tight")

    if show:
        plt.show()
    else:
        plt.close()


def make_and_plot_price_correlation(
    df: pl.DataFrame,
    out_path: str | Path | None = None,
    show: bool = True,
) -> pl.DataFrame:
    """
    Строит матрицу корреляций цен по названиям товаров и сразу рисует heatmap.
    """
    corr_df = make_price_correlation_by_name(df)
    plot_price_correlation_heatmap(corr_df, out_path=out_path, show=show)
    return corr_df


def save_summary_tables(df: pl.DataFrame, out_dir: str | Path) -> None:
    out_dir = ensure_dir(out_dir)

    write_csv(make_sku_summary(df), Path(out_dir) / "tables" / "sku_summary.csv")
    write_csv(make_week_summary(df), Path(out_dir) / "tables" / "week_summary.csv")
    write_csv(make_promo_summary(df), Path(out_dir) / "tables" / "promo_share_by_sku.csv")
    make_price_correlation(df).write_csv(Path(out_dir) / "tables" / "price_correlation_matrix.csv")


def plot_avg_price_by_week(
    df: pl.DataFrame,
    sku_names: list[str] | None = None,
    out_dir: str | Path | None = None,
    show: bool = True,
) -> None:
    """
    Рисует среднюю цену по неделям для выбранных товаров.

    Parameters
    ----------
    df : pl.DataFrame
        Исходный long-format датафрейм.
    sku_names : list[str] | None
        Список названий товаров из колонки 'descrip', которые нужно рисовать.
        Если None, рисуются все товары.
    out_dir : str | Path | None
        Папка для сохранения графика. Если None, файл не сохраняется.
    show : bool
        Показывать ли график в notebook.
    """
    plot_df = df

    if sku_names is not None:
        plot_df = plot_df.filter(pl.col("descrip").is_in(sku_names))

    weekly = (
        plot_df.group_by(["week", "descrip"])
        .agg(pl.col("unit_price").mean().alias("avg_unit_price"))
        .sort(["descrip", "week"])
    )

    plt.figure(figsize=(11, 6))

    for desc in weekly["descrip"].unique().to_list():
        sub = weekly.filter(pl.col("descrip") == desc)
        plt.plot(
            sub["week"].to_list(),
            sub["avg_unit_price"].to_list(),
            label=str(desc),
        )

    plt.xlabel("Week")
    plt.ylabel("Average unit price")
    plt.title("Average unit price by week and SKU")
    plt.legend(fontsize=8)

    if out_dir is not None:
        save_plot(Path(out_dir) / "figures" / "avg_price_by_week.png")
    elif show:
        plt.show()


def plot_avg_move_by_week(df: pl.DataFrame, out_dir: str | Path | None = None, show: bool = True) -> None:
    weekly = (
        df.group_by(["week", "descrip"])
        .agg(pl.col("move").mean().alias("avg_move"))
        .sort(["descrip", "week"])
    )

    plt.figure(figsize=(11, 6))
    for desc in weekly["descrip"].unique().to_list():
        sub = weekly.filter(pl.col("descrip") == desc)
        plt.plot(sub["week"].to_list(), sub["avg_move"].to_list(), label=str(desc))

    plt.xlabel("Week")
    plt.ylabel("Average units sold")
    plt.title("Average sales by week and SKU")
    plt.legend(fontsize=8)

    if out_dir is not None:
        save_plot(Path(out_dir) / "figures" / "avg_move_by_week.png")
    elif show:
        plt.show()


def plot_price_boxplot(df: pl.DataFrame, out_dir: str | Path | None = None, show: bool = True) -> None:
    sku_order = (
        df.group_by("descrip")
        .agg(pl.col("sales_value").sum().alias("revenue"))
        .sort("revenue", descending=True)["descrip"].to_list()
    )

    data = [df.filter(pl.col("descrip") == d)["unit_price"].to_list() for d in sku_order]

    plt.figure(figsize=(12, 6))
    plt.boxplot(data, tick_labels=sku_order, vert=True)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Unit price")
    plt.title("Distribution of unit prices by SKU")

    if out_dir is not None:
        save_plot(Path(out_dir) / "figures" / "price_boxplot.png")
    elif show:
        plt.show()


def plot_move_histograms(df: pl.DataFrame, out_dir: str | Path | None = None, show: bool = True) -> None:
    plt.figure(figsize=(9, 5))
    plt.hist(df["move"].to_list(), bins=50)
    plt.xlabel("Units sold")
    plt.ylabel("Frequency")
    plt.title("Distribution of weekly sales volume")

    if out_dir is not None:
        save_plot(Path(out_dir) / "figures" / "move_histogram.png")
    elif show:
        plt.show()

    plt.figure(figsize=(9, 5))
    log_move = df["log_move"].drop_nulls().to_list()
    plt.hist(log_move, bins=50)
    plt.xlabel("log(move)")
    plt.ylabel("Frequency")
    plt.title("Distribution of log weekly sales volume")

    if out_dir is not None:
        save_plot(Path(out_dir) / "figures" / "log_move_histogram.png")
    elif show:
        plt.show()


def plot_promo_share(df: pl.DataFrame, out_dir: str | Path | None = None, show: bool = True) -> None:
    promo = make_promo_summary(df)

    plt.figure(figsize=(10, 5))
    plt.bar(promo["descrip"].to_list(), promo["promo_share"].to_list())
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Promo share")
    plt.title("Share of observations with promo code by SKU")

    if out_dir is not None:
        save_plot(Path(out_dir) / "figures" / "promo_share_by_sku.png")
    elif show:
        plt.show()


def run_all_plots(df: pl.DataFrame, out_dir: str | Path | None = None, show: bool = True) -> None:
    plot_avg_price_by_week(df, out_dir=out_dir, show=show)
    plot_avg_move_by_week(df, out_dir=out_dir, show=show)
    plot_price_boxplot(df, out_dir=out_dir, show=show)
    plot_move_histograms(df, out_dir=out_dir, show=show)
    plot_promo_share(df, out_dir=out_dir, show=show)


def run_eda(df: pl.DataFrame, out_dir: str | Path | None = None, save_tables: bool = True, show_plots: bool = True) -> None:
    if out_dir is not None:
        out_dir = ensure_dir(out_dir)

    print_section("EDA SAMPLE SUMMARY")
    print(eda_summary(df))

    if save_tables and out_dir is not None:
        save_summary_tables(df, out_dir)

    run_all_plots(df, out_dir=out_dir, show=show_plots)