from __future__ import annotations

import numpy as np
import polars as pl


def get_group_order(aids_long: pl.DataFrame, group_col: str = "product_group") -> list[str]:
    return (
        aids_long.select(group_col)
        .unique()
        .sort(group_col)
        .get_column(group_col)
        .to_list()
    )


def _build_time_matrix(
    aids_long: pl.DataFrame,
    time_vars: list[str],
) -> tuple[np.ndarray, list[str]]:
    """
    Строит wide матрицу time controls на уровне store-week.
    Для категориальных переменных делает one-hot и drop-first в каждом блоке.
    """
    base = aids_long.select(["store", "week"]).unique().sort(["store", "week"])
    blocks: list[pl.DataFrame] = []
    col_names: list[str] = []

    sw_unique = aids_long.select(["store", "week"] + time_vars).unique().sort(["store", "week"])

    for var in time_vars:
        vals = (
            sw_unique.select(var)
            .unique()
            .drop_nulls()
            .sort(var)
            .get_column(var)
            .to_list()
        )

        vals_use = vals[1:]  # baseline drop-first

        for v in vals_use:
            cname = f"{var}_{v}"
            block = (
                sw_unique.select(["store", "week", var])
                .with_columns((pl.col(var) == v).cast(pl.Float64).alias(cname))
                .select(["store", "week", cname])
            )
            blocks.append(block)
            col_names.append(cname)

    if not blocks:
        return np.empty((base.height, 0)), []

    merged = base
    for b in blocks:
        merged = merged.join(b, on=["store", "week"], how="left")

    merged = merged.fill_null(0.0).sort(["store", "week"])
    return merged.select(col_names).to_numpy(), col_names


def build_aids_matrices(
    aids_long: pl.DataFrame,
    group_col: str = "product_group",
    include_promo: bool = False,
    promo_col: str = "promo_any",
    time_vars: list[str] | None = None,
    control_function_resid_col: str | None = None,
) -> dict[str, np.ndarray | list[str]]:
    groups = get_group_order(aids_long, group_col=group_col)
    base = aids_long.select(["store", "week"]).unique().sort(["store", "week"])

    shares = (
        aids_long.select(["store", "week", group_col, "budget_share"])
        .pivot(index=["store", "week"], on=group_col, values="budget_share", aggregate_function="first")
        .sort(["store", "week"])
    )

    log_prices = (
        aids_long.select(["store", "week", group_col, "log_price"])
        .pivot(index=["store", "week"], on=group_col, values="log_price", aggregate_function="first")
        .sort(["store", "week"])
    )

    real_exp = (
        aids_long.select(["store", "week", "log_real_expenditure"])
        .unique()
        .sort(["store", "week"])
    )

    out: dict[str, np.ndarray | list[str]] = {
        "groups": groups,
        "shares": shares.select(groups).to_numpy(),
        "log_prices": log_prices.select(groups).to_numpy(),
        "log_real_exp": real_exp.get_column("log_real_expenditure").to_numpy(),
        "store_week_index": base.to_numpy(),
    }

    if include_promo:
        promo = (
            aids_long.select(["store", "week", group_col, promo_col])
            .pivot(index=["store", "week"], on=group_col, values=promo_col, aggregate_function="first")
            .sort(["store", "week"])
        )
        out["promo"] = promo.select(groups).to_numpy()

    if time_vars is not None and len(time_vars) > 0:
        time_mat, time_col_names = _build_time_matrix(aids_long, time_vars)
        out["time_controls"] = time_mat
        out["time_control_names"] = time_col_names

    if control_function_resid_col is not None:
        if control_function_resid_col not in aids_long.columns:
            raise ValueError(
                f"Column '{control_function_resid_col}' not found in aids_long."
            )

        cf_resids = (
            aids_long.select(["store", "week", group_col, control_function_resid_col])
            .pivot(
                index=["store", "week"],
                on=group_col,
                values=control_function_resid_col,
                aggregate_function="first",
            )
            .sort(["store", "week"])
        )

        out["cf_resids"] = cf_resids.select(groups).to_numpy()

    return out


def unpack_core_params(theta_core: np.ndarray, G: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = G - 1

    alpha_free = theta_core[:k]
    idx = k

    alpha = np.zeros(G)
    alpha[:k] = alpha_free
    alpha[k] = 1.0 - alpha_free.sum()

    beta_free = theta_core[idx:idx + k]
    idx += k

    beta = np.zeros(G)
    beta[:k] = beta_free
    beta[k] = -beta_free.sum()

    n_gamma_free = k * (k + 1) // 2
    gamma_free = theta_core[idx:idx + n_gamma_free]

    gamma = np.zeros((G, G))
    t = 0
    for i in range(k):
        for j in range(i, k):
            gamma[i, j] = gamma_free[t]
            gamma[j, i] = gamma_free[t]
            t += 1

    for i in range(k):
        gamma[i, k] = -gamma[i, :k].sum()

    for j in range(k):
        gamma[k, j] = gamma[j, k]

    gamma[k, k] = -gamma[k, :k].sum()

    return alpha, beta, gamma


def n_core_free_params(G: int) -> int:
    k = G - 1
    return k + k + (k * (k + 1) // 2)


def unpack_params(
    theta: np.ndarray,
    G: int,
    include_promo: bool = False,
    n_time_controls: int = 0,
    include_cf: bool = False,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    n_core = n_core_free_params(G)
    theta_core = theta[:n_core]

    alpha, beta, gamma = unpack_core_params(theta_core, G)
    idx = n_core

    rho = None
    if include_promo:
        rho = theta[idx:idx + G * G].reshape(G, G)
        idx += G * G

    tau = None
    if n_time_controls > 0:
        tau = theta[idx:idx + G * n_time_controls].reshape(G, n_time_controls)
        idx += G * n_time_controls

    delta = None
    if include_cf:
        delta = theta[idx:idx + G]
        idx += G

    return alpha, beta, gamma, rho, tau, delta


def predict_shares(
    theta: np.ndarray,
    log_prices: np.ndarray,
    log_real_exp: np.ndarray,
    promo: np.ndarray | None = None,
    include_promo: bool = False,
    time_controls: np.ndarray | None = None,
    cf_resids: np.ndarray | None = None,
    include_cf: bool = False,
) -> np.ndarray:
    N, G = log_prices.shape
    n_time_controls = 0 if time_controls is None else time_controls.shape[1]

    alpha, beta, gamma, rho, tau, delta = unpack_params(
        theta,
        G,
        include_promo=include_promo,
        n_time_controls=n_time_controls,
        include_cf=include_cf,
    )

    pred = np.zeros((N, G))
    for i in range(G):
        pred[:, i] = (
            alpha[i]
            + log_prices @ gamma[i, :]
            + beta[i] * log_real_exp
        )

        if include_promo and promo is not None:
            pred[:, i] += promo @ rho[i, :]

        if time_controls is not None and tau is not None:
            pred[:, i] += time_controls @ tau[i, :]

        if include_cf and cf_resids is not None and delta is not None:
            pred[:, i] += delta[i] * cf_resids[:, i]

    return pred


def initial_theta_from_data(
    shares: np.ndarray,
    G: int,
    include_promo: bool = False,
    n_time_controls: int = 0,
    include_cf: bool = False,
) -> np.ndarray:
    k = G - 1
    mean_shares = shares.mean(axis=0)

    alpha_free = mean_shares[:k]
    beta_free = np.zeros(k)
    gamma_free = np.zeros(k * (k + 1) // 2)

    pieces = [alpha_free, beta_free, gamma_free]

    if include_promo:
        rho0 = np.zeros((G, G)).ravel()
        pieces.append(rho0)

    if n_time_controls > 0:
        tau0 = np.zeros((G, n_time_controls)).ravel()
        pieces.append(tau0)

    if include_cf:
        delta0 = np.zeros(G)
        pieces.append(delta0)

    return np.concatenate(pieces)