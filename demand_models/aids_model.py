from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from aids_spec import (
    build_aids_matrices,
    initial_theta_from_data,
    predict_shares,
    unpack_params,
)


def aids_objective(
    theta: np.ndarray,
    shares: np.ndarray,
    log_prices: np.ndarray,
    log_real_exp: np.ndarray,
    promo: np.ndarray | None = None,
    include_promo: bool = False,
    time_controls: np.ndarray | None = None,
    cf_resids: np.ndarray | None = None,
    include_cf: bool = False,
) -> float:
    pred = predict_shares(
        theta,
        log_prices=log_prices,
        log_real_exp=log_real_exp,
        promo=promo,
        include_promo=include_promo,
        time_controls=time_controls,
        cf_resids=cf_resids,
        include_cf=include_cf,
    )
    resid = shares - pred
    return float(np.sum(resid ** 2))


def fit_aids(
    aids_long,
    group_col: str = "product_group",
    include_promo: bool = False,
    promo_col: str = "promo_any",
    time_vars: list[str] | None = None,
    include_cf: bool = False,
    control_function_resid_col: str | None = None,
    theta_start: np.ndarray | None = None,
    use_numeric_grad: bool = True,
    progress_every: int = 50,
    verbose: bool = True,
    maxiter: int = 5000,
    maxfun: int = 500000,
    ftol: float = 1e-6,
) -> dict:
    mats = build_aids_matrices(
        aids_long,
        group_col=group_col,
        include_promo=include_promo,
        promo_col=promo_col,
        time_vars=time_vars,
        control_function_resid_col=control_function_resid_col,
    )

    shares = mats["shares"]
    log_prices = mats["log_prices"]
    log_real_exp = mats["log_real_exp"]
    groups = mats["groups"]
    promo = mats.get("promo", None)
    time_controls = mats.get("time_controls", None)
    time_control_names = mats.get("time_control_names", [])
    cf_resids = mats.get("cf_resids", None)

    G = len(groups)
    n_time_controls = 0 if time_controls is None else time_controls.shape[1]

    if include_cf and cf_resids is None:
        raise ValueError(
            "include_cf=True, but build_aids_matrices did not return cf_resids. "
            "Check control_function_resid_col and aids_spec.build_aids_matrices."
        )

    if theta_start is None:
        theta0 = initial_theta_from_data(
            shares,
            G,
            include_promo=include_promo,
            n_time_controls=n_time_controls,
            include_cf=include_cf,
        )
    else:
        theta0 = np.asarray(theta_start, dtype=float)

    call_state = {
        "n_calls": 0,
        "best_obj": np.inf,
    }

    def objective_with_progress(theta: np.ndarray) -> float:
        val = aids_objective(
            theta,
            shares=shares,
            log_prices=log_prices,
            log_real_exp=log_real_exp,
            promo=promo,
            include_promo=include_promo,
            time_controls=time_controls,
            cf_resids=cf_resids,
            include_cf=include_cf,
        )

        call_state["n_calls"] += 1
        if val < call_state["best_obj"]:
            call_state["best_obj"] = val

        if verbose and (call_state["n_calls"] % progress_every == 0):
            print(
                f"[objective call {call_state['n_calls']}] "
                f"current={val:.6f}, best={call_state['best_obj']:.6f}"
            )

        return val

    jac = None
    if not use_numeric_grad:
        jac = None

    result = minimize(
        objective_with_progress,
        x0=theta0,
        jac=jac,
        method="L-BFGS-B",
        options={
            "maxiter": maxiter,
            "maxfun": maxfun,
            "ftol": ftol,
        }
    )

    alpha, beta, gamma, rho, tau, delta = unpack_params(
        result.x,
        G,
        include_promo=include_promo,
        n_time_controls=n_time_controls,
        include_cf=include_cf,
    )

    pred = predict_shares(
        result.x,
        log_prices=log_prices,
        log_real_exp=log_real_exp,
        promo=promo,
        include_promo=include_promo,
        time_controls=time_controls,
        cf_resids=cf_resids,
        include_cf=include_cf,
    )
    resid = shares - pred

    rmse = float(np.sqrt(np.mean(resid ** 2)))
    mae = float(np.mean(np.abs(resid)))

    return {
        "groups": groups,
        "theta_hat": result.x,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "rho": rho,
        "tau": tau,
        "delta": delta,
        "time_control_names": time_control_names,
        "shares": shares,
        "log_prices": log_prices,
        "log_real_exp": log_real_exp,
        "promo": promo,
        "time_controls": time_controls,
        "cf_resids": cf_resids,
        "predicted_shares": pred,
        "residuals": resid,
        "objective_value": result.fun,
        "success": result.success,
        "message": result.message,
        "optimizer_result": result,
        "store_week_index": mats["store_week_index"],
        "include_promo": include_promo,
        "promo_col": promo_col,
        "time_vars": time_vars,
        "include_cf": include_cf,
        "control_function_resid_col": control_function_resid_col,
        "n_objective_calls": call_state["n_calls"],
        "rmse": rmse,
        "mae": mae,
    }