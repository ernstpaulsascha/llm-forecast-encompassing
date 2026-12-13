#!/usr/bin/env python3
"""
analyze.py — Complete statistical analysis for:
  "Do LLM Forecasts Add Information Beyond Prediction-Market Prices?"

Implements all analyses specified in analysis_plan.md:
  - Sample flow, descriptive statistics, and missingness (§3.8, §4.3)
  - H1 (Primary): Forecast-encompassing logistic regression + H1-joint + LODO-CV + Power/MDE (§6)
  - H2: Paired Diebold-Mariano tests (Brier & Log score, Holm-adjusted) + skill scores (§7.1)
  - H3: Anchoring regression + cluster-bootstrap comparison of w_LLM vs w* (§7.2)
  - H4: CORP reliability diagrams, Murphy decomposition (BS & LS), cluster-bootstrap CIs, binned ECE (§7.3)
  - H5: Market calibration regression + joint test + LODO-CV recalibrated market comparison (§7.4)
  - Robustness checks 1-7, including score wild cluster bootstrap (9,999 Rademacher draws) (§8)
  - Exploratory analyses E1 (Betting), E2 (Heterogeneity), E3 (Lead time),
    E4 (Test-retest noise), E5 (Second model M2 & M1+M2 ensemble) (§9)

Usage:
  .venv/bin/python analyze.py --outcomes real --out-dir results
  .venv/bin/python analyze.py --outcomes permuted --out-dir results_permuted
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import isotonic_regression

SEED = 20261201
warnings.filterwarnings("ignore", category=FutureWarning)


# ---------------------------------------------------------------------------
# Core mathematical helpers (§5)
# ---------------------------------------------------------------------------

def clip_prob(p: np.ndarray, eps: float = 0.01) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)


def logit(p: np.ndarray, eps: float = 0.01) -> np.ndarray:
    pc = clip_prob(p, eps=eps)
    return np.log(pc / (1.0 - pc))


def expit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))


def brier_score(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    return (p - y) ** 2


def log_score(p: np.ndarray, y: np.ndarray, eps: float = 0.01) -> np.ndarray:
    pc = clip_prob(p, eps=eps)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def log_score_unclipped(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact log score with 0 * log(0) = 0, used for PAV isotonic probabilities."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    out = np.zeros_like(y, dtype=float)
    m1 = y == 1.0
    m0 = y == 0.0
    out[m1] = -np.log(np.clip(p[m1], 1e-15, 1.0))
    out[m0] = -np.log(np.clip(1.0 - p[m0], 1e-15, 1.0))
    return out


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def fast_logit_mle(X: np.ndarray, y: np.ndarray, max_iter: int = 25, tol: float = 1e-10) -> np.ndarray:
    """Fast Newton-Raphson MLE for logistic regression (used inside bootstraps)."""
    beta = np.zeros(X.shape[1], dtype=float)
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30.0, 30.0)
        p = expit(eta)
        w = np.clip(p * (1.0 - p), 1e-12, None)
        grad = X.T @ (y - p)
        H = (X.T * w) @ X
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    return beta


def cluster_mean_test(d: np.ndarray, dates: np.ndarray) -> dict[str, float]:
    """OLS of d on constant with date-clustered CR1 SEs (Diebold-Mariano / paired mean test)."""
    d = np.asarray(d, dtype=float)
    groups = pd.factorize(dates)[0]
    X = np.ones((len(d), 1), dtype=float)
    res = sm.OLS(d, X).fit(cov_type="cluster", cov_kwds={"groups": groups, "use_correction": True})
    mean_d = float(res.params[0])
    se = float(res.bse[0])
    z = float(res.tvalues[0])
    pval = float(res.pvalues[0])
    ci_lo, ci_hi = float(res.conf_int()[0, 0]), float(res.conf_int()[0, 1])
    return {
        "n": int(len(d)),
        "n_clusters": int(len(np.unique(groups))),
        "mean": mean_d,
        "se": se,
        "z": z,
        "p_value": pval,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
    }


def fit_logit_clustered(
    y: np.ndarray,
    X_df: pd.DataFrame,
    dates: np.ndarray,
    cov_type: str = "cluster",
) -> Any:
    """Fit statsmodels Logit with CR1 date-clustered (or HC1) standard errors."""
    y_arr = np.asarray(y, dtype=float)
    X_arr = X_df.astype(float)
    if cov_type == "cluster":
        groups = pd.factorize(dates)[0]
        return sm.Logit(y_arr, X_arr).fit(
            disp=False,
            cov_type="cluster",
            cov_kwds={"groups": groups, "use_correction": True},
        )
    return sm.Logit(y_arr, X_arr).fit(disp=False, cov_type=cov_type)


def wald_joint_test(params: np.ndarray, cov: np.ndarray, target: np.ndarray) -> dict[str, float]:
    diff = np.asarray(params, dtype=float) - np.asarray(target, dtype=float)
    cov = np.asarray(cov, dtype=float)
    stat = float(diff.T @ np.linalg.inv(cov) @ diff)
    df = len(diff)
    pval = float(1.0 - stats.chi2.cdf(stat, df=df))
    return {"wald_chi2": stat, "df": int(df), "p_value": pval}


def score_wild_cluster_bootstrap_logit(
    y: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    dates: np.ndarray,
    n_boot: int = 9999,
    seed: int = SEED,
) -> dict[str, float]:
    """
    Score wild cluster bootstrap (Kline & Santos, 2012) for H0: beta_2 = 0
    in logit(pi) = beta_0 + beta_1 * x + beta_2 * z, Rademacher weights.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    z = np.asarray(z, dtype=float)
    X0 = np.column_stack([np.ones_like(x), x])

    # Restricted MLE under H0: beta_2 = 0
    beta0 = fast_logit_mle(X0, y)
    pi0 = expit(X0 @ beta0)
    w = pi0 * (1.0 - pi0)
    u = y - pi0

    # Residualize z against X0 with working weights w
    Xw = X0 * w[:, None]
    gamma = np.linalg.solve(X0.T @ Xw, Xw.T @ z)
    z_tilde = z - X0 @ gamma

    # Individual score contributions
    s_i = u * z_tilde

    # Aggregate by cluster
    groups = pd.factorize(dates)[0]
    G = int(groups.max() + 1)
    S_g = np.bincount(groups, weights=s_i, minlength=G)

    # Observed studentized score statistic
    denom_obs = math.sqrt((G / (G - 1)) * float(np.sum((S_g - S_g.mean()) ** 2)))
    t_obs = float(S_g.sum()) / denom_obs

    rng = np.random.default_rng(seed)
    # Rademacher weights (+1 / -1), shape (n_boot, G)
    v = rng.choice(np.array([-1.0, 1.0]), size=(n_boot, G))
    S_boot = v * S_g[None, :]
    num = S_boot.sum(axis=1)
    centered = S_boot - S_boot.mean(axis=1, keepdims=True)
    denom = np.sqrt((G / (G - 1)) * np.sum(centered ** 2, axis=1))
    valid = denom > 1e-12
    t_boot = np.zeros(n_boot, dtype=float)
    t_boot[valid] = num[valid] / denom[valid]

    pval = float((1 + np.sum(np.abs(t_boot) >= abs(t_obs))) / (n_boot + 1))
    return {
        "n_boot": int(n_boot),
        "n_clusters": int(G),
        "score_t_obs": t_obs,
        "p_value": pval,
    }


# ---------------------------------------------------------------------------
# CORP Reliability & Murphy Decomposition (§7.3)
# ---------------------------------------------------------------------------

def pav_isotonic(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact Pool-Adjacent-Violators isotonic regression (0.0 diff vs sklearn, ~50x faster)."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(p, kind="mergesort")
    _, idx, counts = np.unique(p[order], return_inverse=True, return_counts=True)
    y_sum = np.bincount(idx, weights=y[order])
    res = isotonic_regression(y_sum / counts, weights=counts)
    out = np.empty_like(p, dtype=float)
    out[order] = np.clip(res.x[idx], 0.0, 1.0)
    return out


def murphy_decomposition(p: np.ndarray, y: np.ndarray, eps: float = 0.01) -> dict[str, Any]:
    """
    Exact CORP (PAV isotonic) Murphy decomposition for both Brier score and Log score.
    S_bar = MCB - DSC + UNC
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    p_iso = pav_isotonic(p, y)

    y_bar = float(np.mean(y))
    y_bar_arr = np.full_like(y, y_bar)

    # Brier score
    bs_raw = float(np.mean(brier_score(p, y)))
    bs_iso = float(np.mean(brier_score(p_iso, y)))
    bs_unc = float(np.mean(brier_score(y_bar_arr, y)))
    bs_mcb = bs_raw - bs_iso
    bs_dsc = bs_unc - bs_iso

    # Log score (using clipped raw p as defined in §5, and exact unclipped PAV for iso)
    ls_raw = float(np.mean(log_score(p, y, eps=eps)))
    ls_iso = float(np.mean(log_score_unclipped(p_iso, y)))
    ls_unc = float(np.mean(log_score_unclipped(y_bar_arr, y)))
    ls_mcb = ls_raw - ls_iso
    ls_dsc = ls_unc - ls_iso

    return {
        "p_iso": p_iso,
        "brier": {"score": bs_raw, "mcb": bs_mcb, "dsc": bs_dsc, "unc": bs_unc, "iso_score": bs_iso},
        "log": {"score": ls_raw, "mcb": ls_mcb, "dsc": ls_dsc, "unc": ls_unc, "iso_score": ls_iso},
    }


def corp_consistency_bands(
    p: np.ndarray,
    n_boot: int = 1000,
    level: float = 0.90,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    90% consistency bands under H0 of perfect calibration (Dimitriadis et al., 2021).
    Returns sorted unique p, lower band, upper band.
    """
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="mergesort")
    p_sorted = p[order]
    uniq_p, inv_idx, counts = np.unique(p_sorted, return_inverse=True, return_counts=True)

    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, len(uniq_p)), dtype=float)
    for b in range(n_boot):
        y_sim = rng.binomial(1, p_sorted).astype(float)
        y_sum = np.bincount(inv_idx, weights=y_sim)
        draws[b] = np.clip(isotonic_regression(y_sum / counts, weights=counts).x, 0.0, 1.0)

    alpha = (1.0 - level) / 2.0
    lo = np.quantile(draws, alpha, axis=0)
    hi = np.quantile(draws, 1.0 - alpha, axis=0)
    return uniq_p, lo, hi


def binned_ece(p: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(p)
    for k in range(n_bins):
        if k < n_bins - 1:
            mask = (p >= edges[k]) & (p < edges[k + 1])
        else:
            mask = (p >= edges[k]) & (p <= edges[k + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


# ---------------------------------------------------------------------------
# Analysis stages
# ---------------------------------------------------------------------------

def load_data(data_dir: Path, outcomes_mode: str, sample_filter: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    csv_path = data_dir / f"analysis_dataset_{outcomes_mode}.csv"
    long_path = data_dir / "forecasts_long.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found. Run `collect.py export --outcomes {outcomes_mode}` first.")

    df = pd.read_csv(csv_path)
    long_df = pd.read_csv(long_path) if long_path.exists() else pd.DataFrame()

    # Sample flow from raw JSONL files
    flow: dict[str, Any] = {}
    games_path = data_dir / "games.jsonl"
    outcomes_path = data_dir / "outcomes.jsonl"
    if games_path.exists() and outcomes_path.exists():
        with games_path.open() as f:
            all_games = [json.loads(line) for line in f if line.strip()]
        with outcomes_path.open() as f:
            out_map = {o["market_ticker"]: o for o in (json.loads(line) for line in f if line.strip())}
        status_counts = Counter(
            g["status"] if g["status"] != "excluded" else f"excluded:{g['exclusion_reason']}"
            for g in all_games
        )
        selected = [g for g in all_games if g["status"] == "selected"]
        binary_settled = [g for g in selected if (out_map.get(g["market_ticker"]) or {}).get("result") in ("yes", "no")]
        flow = {
            "total_examined": len(all_games),
            "counts": dict(sorted(status_counts.items())),
            "selected": len(selected),
            "selected_void_or_scalar": len(selected) - len(binary_settled),
            "analyzed_exported": len(binary_settled),
        }

    if sample_filter != "all":
        df = df[df["sample"] == sample_filter].copy()

    # Normalize boolean fallback columns
    for col in df.columns:
        if col.startswith("fallback_"):
            df[col] = df[col].map(lambda v: True if v is True or str(v).lower() == "true" else False)

    return df.reset_index(drop=True), long_df, flow


def valid_mask(df: pd.DataFrame, model_key: str, cond: str, include_fallback: bool = False) -> pd.Series:
    p_col = f"p_{cond}_{model_key}"
    s_col = f"status_{cond}_{model_key}"
    fb_col = f"fallback_{cond}_{model_key}"
    m = df[p_col].notna() & (df[s_col] == "ok")
    if not include_fallback and fb_col in df.columns:
        m = m & (~df[fb_col])
    return m


def compute_descriptives(df: pd.DataFrame, flow: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"sample_flow": flow}
    out["n_games"] = int(len(df))
    out["n_dates"] = int(df["date"].nunique())
    out["date_min"] = str(df["date"].min())
    out["date_max"] = str(df["date"].max())
    out["mean_y"] = float(df["y"].mean())
    out["mean_mid"] = float(df["mid"].mean())
    out["median_spread"] = float(df["spread"].median())
    out["mean_spread"] = float(df["spread"].mean())
    out["median_vol_24h"] = float(df["vol_24h"].median())
    out["mean_vol_24h"] = float(df["vol_24h"].mean())

    # Missingness by model, condition, league_group
    missing: dict[str, Any] = {}
    for mk in ["M1", "M2"]:
        if f"p_blind_{mk}" not in df.columns:
            continue
        missing[mk] = {}
        for cond in ["blind", "market"]:
            ok = valid_mask(df, mk, cond, include_fallback=False)
            fb_cnt = int(df[f"fallback_{cond}_{mk}"].sum()) if f"fallback_{cond}_{mk}" in df.columns else 0
            by_lg = {}
            for lg, grp in df.groupby("league_group"):
                lg_ok = ok.loc[grp.index]
                by_lg[str(lg)] = {
                    "n_total": int(len(grp)),
                    "n_ok": int(lg_ok.sum()),
                    "n_missing": int((~lg_ok).sum()),
                    "missing_rate": float((~lg_ok).mean()),
                }
            missing[mk][cond] = {
                "n_total": int(len(df)),
                "n_ok": int(ok.sum()),
                "n_missing": int((~ok).sum()),
                "missing_rate": float((~ok).mean()),
                "n_fallback": fb_cnt,
                "served_models": dict(Counter(df.loc[ok, f"served_{cond}_{mk}"].dropna())),
                "by_league_group": by_lg,
            }
    out["missingness"] = missing

    # By league group summary
    lg_rows = []
    for lg, grp in df.groupby("league_group"):
        m1b = valid_mask(grp, "M1", "blind")
        m1m = valid_mask(grp, "M1", "market")
        lg_rows.append({
            "league_group": str(lg),
            "n_games": int(len(grp)),
            "n_m1_blind_ok": int(m1b.sum()),
            "n_m1_market_ok": int(m1m.sum()),
            "mean_y": float(grp["y"].mean()),
            "mean_mid": float(grp["mid"].mean()),
            "mean_spread": float(grp["spread"].mean()),
            "median_vol_24h": float(grp["vol_24h"].median()),
            "mean_p_blind_M1": float(grp.loc[m1b, "p_blind_M1"].mean()),
            "mean_p_market_M1": float(grp.loc[m1m, "p_market_M1"].mean()),
        })
    out["by_league_group"] = lg_rows

    # By series counts
    out["by_series"] = {str(k): int(v) for k, v in df["series"].value_counts().items()}
    return out


def run_h1(
    df: pd.DataFrame,
    p_blind_col: str = "p_blind_M1",
    q_col: str = "mid",
    eps: float = 0.01,
    cov_type: str = "cluster",
    run_cv: bool = True,
    run_wcb: bool = False,
) -> dict[str, Any]:
    sub = df.dropna(subset=["y", q_col, p_blind_col]).copy()
    sub = sub[(sub[q_col] > 0.0) & (sub[q_col] < 1.0)].copy()

    y = sub["y"].to_numpy(dtype=float)
    q = sub[q_col].to_numpy(dtype=float)
    pb = sub[p_blind_col].to_numpy(dtype=float)
    dates = sub["date"].to_numpy()

    x = logit(q, eps=eps)
    z = logit(pb, eps=eps)
    X_df = pd.DataFrame({"const": 1.0, "x_market": x, "z_blind": z})

    res = fit_logit_clustered(y, X_df, dates, cov_type=cov_type)
    params = res.params.to_dict()
    bse = res.bse.to_dict()
    zvals = res.tvalues.to_dict()
    pvals = res.pvalues.to_dict()
    ci = res.conf_int()

    corr_xz = float(np.corrcoef(x, z)[0, 1])
    vif_z = float(1.0 / (1.0 - corr_xz ** 2))

    # H1-joint: (beta_0, beta_1, beta_2) = (0, 1, 0)
    joint = wald_joint_test(res.params.to_numpy(), res.cov_params().to_numpy(), np.array([0.0, 1.0, 0.0]))

    # §6.3 Power / MDE
    pi_hat = res.predict(X_df).to_numpy(dtype=float)
    w_bar = float(np.mean(pi_hat * (1.0 - pi_hat)))
    # Residual variance of z given x
    slope_zx = np.cov(x, z, ddof=1)[0, 1] / np.var(x, ddof=1)
    z_resid = z - (np.mean(z) + slope_zx * (x - np.mean(x)))
    var_z_given_x = float(np.var(z_resid, ddof=1))
    se_analytic = float(1.0 / math.sqrt(len(sub) * w_bar * var_z_given_x))
    z_crit = float(stats.norm.ppf(0.975) + stats.norm.ppf(0.80))
    mde_analytic = z_crit * se_analytic
    mde_clustered = z_crit * float(bse["z_blind"])

    out: dict[str, Any] = {
        "n": int(len(sub)),
        "n_clusters": int(sub["date"].nunique()),
        "eps": float(eps),
        "cov_type": cov_type,
        "params": {k: float(v) for k, v in params.items()},
        "se": {k: float(v) for k, v in bse.items()},
        "z": {k: float(v) for k, v in zvals.items()},
        "p_value": {k: float(v) for k, v in pvals.items()},
        "ci_95": {k: [float(ci.loc[k, 0]), float(ci.loc[k, 1])] for k in X_df.columns},
        "corr_xz": corr_xz,
        "vif_z": vif_z,
        "pseudo_r2": float(res.prsquared),
        "llf": float(res.llf),
        "h1_joint": joint,
        "power_mde": {
            "w_bar": w_bar,
            "sd_z": float(np.std(z, ddof=1)),
            "var_z_given_x": var_z_given_x,
            "se_analytic": se_analytic,
            "se_clustered": float(bse["z_blind"]),
            "mde_80_analytic": mde_analytic,
            "mde_80_clustered": mde_clustered,
        },
    }

    # §6.2 Leave-one-date-out CV
    if run_cv:
        uniq_dates = sorted(sub["date"].unique())
        pred_a = np.empty(len(sub), dtype=float)
        pred_b = np.empty(len(sub), dtype=float)
        Xa_all = np.column_stack([np.ones(len(sub)), x])
        Xb_all = np.column_stack([np.ones(len(sub)), x, z])
        for d in uniq_dates:
            test_mask = (dates == d)
            train_mask = ~test_mask
            ba = fast_logit_mle(Xa_all[train_mask], y[train_mask])
            bb = fast_logit_mle(Xb_all[train_mask], y[train_mask])
            pred_a[test_mask] = expit(Xa_all[test_mask] @ ba)
            pred_b[test_mask] = expit(Xb_all[test_mask] @ bb)
        ls_a = log_score(pred_a, y, eps=eps)
        ls_b = log_score(pred_b, y, eps=eps)
        bs_a = brier_score(pred_a, y)
        bs_b = brier_score(pred_b, y)
        out["lodo_cv"] = {
            "mean_ls_market_recal": float(np.mean(ls_a)),
            "mean_ls_combined": float(np.mean(ls_b)),
            "ls_diff_b_minus_a": cluster_mean_test(ls_b - ls_a, dates),
            "mean_bs_market_recal": float(np.mean(bs_a)),
            "mean_bs_combined": float(np.mean(bs_b)),
            "bs_diff_b_minus_a": cluster_mean_test(bs_b - bs_a, dates),
        }

    if run_wcb:
        out["wild_cluster_bootstrap"] = score_wild_cluster_bootstrap_logit(y, x, z, dates, n_boot=9999, seed=SEED)

    return out


def run_h2(
    df: pd.DataFrame,
    model_key: str = "M1",
    q_col: str = "mid",
    eps: float = 0.01,
    include_fallback: bool = False,
    p_blind_override: str | None = None,
    p_market_override: str | None = None,
) -> dict[str, Any]:
    """Paired Diebold-Mariano tests for BLIND and MARKET vs market price (BS & LS), Holm-adjusted."""
    results: dict[str, Any] = {}
    raw_pvals: list[float] = []
    keys_order: list[tuple[str, str]] = []

    for cond in ["blind", "market"]:
        if cond == "blind" and p_blind_override is not None:
            p_col = p_blind_override
            mask = df[p_col].notna()
        elif cond == "market" and p_market_override is not None:
            p_col = p_market_override
            mask = df[p_col].notna()
        else:
            p_col = f"p_{cond}_{model_key}"
            mask = valid_mask(df, model_key, cond, include_fallback=include_fallback)

        sub = df[mask & df[q_col].notna() & (df[q_col] > 0.0) & (df[q_col] < 1.0)].copy()
        y = sub["y"].to_numpy(dtype=float)
        q = sub[q_col].to_numpy(dtype=float)
        p = sub[p_col].to_numpy(dtype=float)
        dates = sub["date"].to_numpy()

        bs_p = brier_score(p, y)
        bs_q = brier_score(q, y)
        ls_p = log_score(p, y, eps=eps)
        ls_q = log_score(q, y, eps=eps)

        dm_bs = cluster_mean_test(bs_p - bs_q, dates)
        dm_ls = cluster_mean_test(ls_p - ls_q, dates)

        dm_bs["mean_llm"] = float(np.mean(bs_p))
        dm_bs["mean_market"] = float(np.mean(bs_q))
        dm_bs["skill_score"] = float(1.0 - np.mean(bs_p) / np.mean(bs_q))
        dm_bs["sd_diff"] = float(np.std(bs_p - bs_q, ddof=1))
        dm_bs["mde_80"] = float((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) * dm_bs["se"])

        dm_ls["mean_llm"] = float(np.mean(ls_p))
        dm_ls["mean_market"] = float(np.mean(ls_q))
        dm_ls["skill_score"] = float(1.0 - np.mean(ls_p) / np.mean(ls_q))
        dm_ls["sd_diff"] = float(np.std(ls_p - ls_q, ddof=1))

        results[cond] = {"brier": dm_bs, "log": dm_ls}
        raw_pvals.extend([dm_bs["p_value"], dm_ls["p_value"]])
        keys_order.extend([(cond, "brier"), (cond, "log")])

    adj_pvals = holm_bonferroni(raw_pvals)
    for (cond, metric), p_adj in zip(keys_order, adj_pvals):
        results[cond][metric]["p_holm"] = float(p_adj)

    return results


def run_h3(
    df: pd.DataFrame,
    model_key: str = "M1",
    eps: float = 0.01,
    n_boot: int = 2000,
    seed: int = SEED,
) -> dict[str, Any]:
    """Anchoring regression m = a + b*x + c*z + e and cluster bootstrap for w_LLM - w*."""
    mask = valid_mask(df, model_key, "blind") & valid_mask(df, model_key, "market")
    sub = df[mask].copy()

    y = sub["y"].to_numpy(dtype=float)
    q = sub["mid"].to_numpy(dtype=float)
    pb = sub[f"p_blind_{model_key}"].to_numpy(dtype=float)
    pm = sub[f"p_market_{model_key}"].to_numpy(dtype=float)
    dates = sub["date"].to_numpy()
    groups = pd.factorize(dates)[0]

    x = logit(q, eps=eps)
    z = logit(pb, eps=eps)
    m = logit(pm, eps=eps)

    X_df = pd.DataFrame({"const": 1.0, "x_market": x, "z_blind": z})
    ols = sm.OLS(m, X_df).fit(cov_type="cluster", cov_kwds={"groups": groups, "use_correction": True})
    lgt = fit_logit_clustered(y, X_df, dates, cov_type="cluster")

    b_hat = float(ols.params["x_market"])
    c_hat = float(ols.params["z_blind"])
    w_llm = b_hat / (b_hat + c_hat)

    beta1 = float(lgt.params["x_market"])
    beta2 = float(lgt.params["z_blind"])
    w_star = beta1 / (beta1 + beta2)
    diff_w = w_llm - w_star

    # Cluster bootstrap over dates (2,000 replicates)
    uniq_g = np.unique(groups)
    G = len(uniq_g)
    idx_by_g = [np.where(groups == g)[0] for g in uniq_g]
    X_mat = X_df.to_numpy(dtype=float)

    rng = np.random.default_rng(seed)
    boot_w_llm = np.empty(n_boot, dtype=float)
    boot_w_star = np.empty(n_boot, dtype=float)
    boot_diff = np.empty(n_boot, dtype=float)

    for b_idx in range(n_boot):
        sampled_g = rng.integers(0, G, size=G)
        rows = np.concatenate([idx_by_g[g] for g in sampled_g])
        Xb = X_mat[rows]
        mb = m[rows]
        yb = y[rows]
        # OLS
        coef_ols = np.linalg.lstsq(Xb, mb, rcond=None)[0]
        wl = coef_ols[1] / (coef_ols[1] + coef_ols[2])
        # Logit
        coef_lgt = fast_logit_mle(Xb, yb)
        ws = coef_lgt[1] / (coef_lgt[1] + coef_lgt[2])
        boot_w_llm[b_idx] = wl
        boot_w_star[b_idx] = ws
        boot_diff[b_idx] = wl - ws

    ci_w_llm = [float(np.quantile(boot_w_llm, 0.025)), float(np.quantile(boot_w_llm, 0.975))]
    ci_w_star = [float(np.quantile(boot_w_star, 0.025)), float(np.quantile(boot_w_star, 0.975))]
    ci_diff = [float(np.quantile(boot_diff, 0.025)), float(np.quantile(boot_diff, 0.975))]

    ci_ols = ols.conf_int()
    return {
        "n": int(len(sub)),
        "n_clusters": int(G),
        "ols_params": {k: float(v) for k, v in ols.params.to_dict().items()},
        "ols_se": {k: float(v) for k, v in ols.bse.to_dict().items()},
        "ols_p_value": {k: float(v) for k, v in ols.pvalues.to_dict().items()},
        "ols_ci_95": {k: [float(ci_ols.loc[k, 0]), float(ci_ols.loc[k, 1])] for k in X_df.columns},
        "ols_r2": float(ols.rsquared),
        "w_llm": float(w_llm),
        "w_llm_ci_95": ci_w_llm,
        "beta1": beta1,
        "beta2": beta2,
        "w_star": float(w_star),
        "w_star_ci_95": ci_w_star,
        "w_diff_llm_minus_star": float(diff_w),
        "w_diff_ci_95": ci_diff,
        "note_beta2_nonpositive": bool(beta2 <= 0),
        "descriptive": {
            "mean_abs_pm_minus_q": float(np.mean(np.abs(pm - q))),
            "median_abs_pm_minus_q": float(np.median(np.abs(pm - q))),
            "mean_abs_pb_minus_q": float(np.mean(np.abs(pb - q))),
            "median_abs_pb_minus_q": float(np.median(np.abs(pb - q))),
            "copying_rate_le_001": float(np.mean(np.abs(pm - q) <= 0.01)),
            "copying_rate_le_002": float(np.mean(np.abs(pm - q) <= 0.02)),
            "corr_pm_q": float(np.corrcoef(pm, q)[0, 1]),
            "corr_pb_q": float(np.corrcoef(pb, q)[0, 1]),
        },
    }


def run_h4(
    df: pd.DataFrame,
    model_key: str = "M1",
    eps: float = 0.01,
    n_boot: int = 2000,
    seed: int = SEED,
) -> dict[str, Any]:
    """CORP Murphy decomposition (BS & LS), binned ECE (5, 10, 20), and cluster bootstrap for MCB/DSC diffs."""
    mask = valid_mask(df, model_key, "blind") & valid_mask(df, model_key, "market")
    sub = df[mask].copy()
    y = sub["y"].to_numpy(dtype=float)
    q = sub["mid"].to_numpy(dtype=float)
    pb = sub[f"p_blind_{model_key}"].to_numpy(dtype=float)
    pm = sub[f"p_market_{model_key}"].to_numpy(dtype=float)
    dates = sub["date"].to_numpy()
    groups = pd.factorize(dates)[0]

    series_map = {"market": q, "blind": pb, "market_llm": pm}
    point: dict[str, Any] = {}
    for name, p in series_map.items():
        md = murphy_decomposition(p, y, eps=eps)
        point[name] = {
            "brier": md["brier"],
            "log": md["log"],
            "ece_5": binned_ece(p, y, n_bins=5),
            "ece_10": binned_ece(p, y, n_bins=10),
            "ece_20": binned_ece(p, y, n_bins=20),
        }

    # Cluster bootstrap over dates for MCB and DSC differences vs market
    uniq_g = np.unique(groups)
    G = len(uniq_g)
    idx_by_g = [np.where(groups == g)[0] for g in uniq_g]
    rng = np.random.default_rng(seed)

    diffs_boot = {
        cond: {
            metric: {"mcb": np.empty(n_boot), "dsc": np.empty(n_boot)}
            for metric in ["brier", "log"]
        }
        for cond in ["blind", "market_llm"]
    }

    for b_idx in range(n_boot):
        sampled_g = rng.integers(0, G, size=G)
        rows = np.concatenate([idx_by_g[g] for g in sampled_g])
        yb = y[rows]
        md_q = murphy_decomposition(q[rows], yb, eps=eps)
        md_b = murphy_decomposition(pb[rows], yb, eps=eps)
        md_m = murphy_decomposition(pm[rows], yb, eps=eps)
        for cond, md_c in [("blind", md_b), ("market_llm", md_m)]:
            for metric in ["brier", "log"]:
                diffs_boot[cond][metric]["mcb"][b_idx] = md_c[metric]["mcb"] - md_q[metric]["mcb"]
                diffs_boot[cond][metric]["dsc"][b_idx] = md_c[metric]["dsc"] - md_q[metric]["dsc"]

    diffs_summary: dict[str, Any] = {}
    for cond in ["blind", "market_llm"]:
        diffs_summary[cond] = {}
        for metric in ["brier", "log"]:
            diffs_summary[cond][metric] = {}
            for comp in ["mcb", "dsc"]:
                est = point[cond][metric][comp] - point["market"][metric][comp]
                arr = diffs_boot[cond][metric][comp]
                diffs_summary[cond][metric][comp] = {
                    "diff_vs_market": float(est),
                    "ci_95": [float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))],
                    "se_boot": float(np.std(arr, ddof=1)),
                }

    return {
        "n_common": int(len(sub)),
        "n_clusters": int(G),
        "n_boot": int(n_boot),
        "forecasters": point,
        "diffs_vs_market": diffs_summary,
    }


def run_h5(df: pd.DataFrame, eps: float = 0.01) -> dict[str, Any]:
    """Market calibration logit P(y=1) = alpha + gamma * x, joint test, and LODO-CV recalibrated market."""
    sub = df.dropna(subset=["y", "mid"]).copy()
    y = sub["y"].to_numpy(dtype=float)
    q = sub["mid"].to_numpy(dtype=float)
    dates = sub["date"].to_numpy()
    x = logit(q, eps=eps)

    X_df = pd.DataFrame({"const": 1.0, "x_market": x})
    res = fit_logit_clustered(y, X_df, dates, cov_type="cluster")
    ci = res.conf_int()
    joint = wald_joint_test(res.params.to_numpy(), res.cov_params().to_numpy(), np.array([0.0, 1.0]))

    # LODO-CV recalibrated market
    uniq_dates = sorted(sub["date"].unique())
    q_recal = np.empty(len(sub), dtype=float)
    X_mat = X_df.to_numpy(dtype=float)
    for d in uniq_dates:
        te = dates == d
        tr = ~te
        coef = fast_logit_mle(X_mat[tr], y[tr])
        q_recal[te] = expit(X_mat[te] @ coef)

    sub["q_recal_cv"] = q_recal

    # Compare recalibrated market vs raw market, M1 blind, M1 market
    comparisons: dict[str, Any] = {}
    comparisons["recal_vs_raw_market"] = {
        "brier": cluster_mean_test(brier_score(q_recal, y) - brier_score(q, y), dates),
        "log": cluster_mean_test(log_score(q_recal, y, eps=eps) - log_score(q, y, eps=eps), dates),
        "mean_bs_recal": float(np.mean(brier_score(q_recal, y))),
        "mean_bs_raw": float(np.mean(brier_score(q, y))),
        "mean_ls_recal": float(np.mean(log_score(q_recal, y, eps=eps))),
        "mean_ls_raw": float(np.mean(log_score(q, y, eps=eps))),
    }
    for cond in ["blind", "market"]:
        m = valid_mask(sub, "M1", cond)
        s = sub[m]
        ys = s["y"].to_numpy(dtype=float)
        ps = s[f"p_{cond}_M1"].to_numpy(dtype=float)
        qr = s["q_recal_cv"].to_numpy(dtype=float)
        ds = s["date"].to_numpy()
        comparisons[f"M1_{cond}_vs_recal_market"] = {
            "brier": cluster_mean_test(brier_score(ps, ys) - brier_score(qr, ys), ds),
            "log": cluster_mean_test(log_score(ps, ys, eps=eps) - log_score(qr, ys, eps=eps), ds),
        }

    return {
        "n": int(len(sub)),
        "n_clusters": int(sub["date"].nunique()),
        "alpha": float(res.params["const"]),
        "alpha_se": float(res.bse["const"]),
        "alpha_p": float(res.pvalues["const"]),
        "alpha_ci_95": [float(ci.loc["const", 0]), float(ci.loc["const", 1])],
        "gamma": float(res.params["x_market"]),
        "gamma_se": float(res.bse["x_market"]),
        "gamma_p_vs_0": float(res.pvalues["x_market"]),
        "gamma_p_vs_1": float(2.0 * (1.0 - stats.norm.cdf(abs((res.params["x_market"] - 1.0) / res.bse["x_market"])))),
        "gamma_ci_95": [float(ci.loc["x_market", 0]), float(ci.loc["x_market", 1])],
        "joint_test_0_1": joint,
        "lodo_recalibrated_comparisons": comparisons,
    }


def run_robustness(df: pd.DataFrame, primary_h1: dict[str, Any]) -> dict[str, Any]:
    """Robustness checks 1-7 from §8 applied to H1 and H2."""
    m1_ok = valid_mask(df, "M1", "blind")
    df_m1 = df[m1_ok].copy()

    checks: dict[str, Any] = {}

    # 1. Last trade price instead of midpoint
    df_lp = df_m1[df_m1["last_price"].notna() & (df_m1["last_price"] > 0.0) & (df_m1["last_price"] < 1.0)].copy()
    checks["1_last_trade_price"] = {
        "h1": run_h1(df_lp, q_col="last_price", run_cv=False),
        "h2": run_h2(df, q_col="last_price"),
    }

    # 2. HC1 standard errors + Wild cluster bootstrap
    h1_hc1 = run_h1(df_m1, cov_type="HC1", run_cv=False)
    h1_wcb = score_wild_cluster_bootstrap_logit(
        df_m1["y"].to_numpy(dtype=float),
        logit(df_m1["mid"].to_numpy(dtype=float)),
        logit(df_m1["p_blind_M1"].to_numpy(dtype=float)),
        df_m1["date"].to_numpy(),
        n_boot=9999,
        seed=SEED,
    )
    checks["2_hc1_and_wild_bootstrap"] = {
        "h1_hc1": h1_hc1,
        "wild_cluster_bootstrap": h1_wcb,
    }

    # 3. Spread up to 0.10 instead of 0.05
    checks["3_spread_up_to_010"] = {
        "status": "not_applicable_pre_filtered",
        "note": "Only 4 games had spread in (0.05, 0.10] and were excluded during market collection prior to LLM forecasting.",
    }

    # 4. Clipping eps in {0.005, 0.02}
    checks["4a_clip_0005"] = {
        "h1": run_h1(df_m1, eps=0.005, run_cv=False),
        "h2": run_h2(df, eps=0.005),
    }
    checks["4b_clip_002"] = {
        "h1": run_h1(df_m1, eps=0.02, run_cv=False),
        "h2": run_h2(df, eps=0.02),
    }

    # 5. Excluding NCAAMB
    df_no_ncaamb = df[df["series"] != "KXNCAAMBGAME"].copy()
    checks["5_exclude_ncaamb"] = {
        "h1": run_h1(df_no_ncaamb[valid_mask(df_no_ncaamb, "M1", "blind")], run_cv=False),
        "h2": run_h2(df_no_ncaamb),
    }

    # 6. Including fallback rows
    n_fb = int(df["fallback_blind_M1"].sum() + df["fallback_market_M1"].sum())
    checks["6_include_fallbacks"] = {
        "n_fallback_rows": n_fb,
        "note": "Identical to primary specification because 0 fallback rows occurred in M1.",
    }

    # 7. Sample B / Pooled
    samples_present = sorted(df["sample"].dropna().unique().tolist())
    checks["7_sample_b_and_pooled"] = {
        "samples_present": samples_present,
        "note": "Only Sample A (Nov 1-30, 2026) is collected so far; Sample B (Dec 11-31) will be collected Jan 1-2.",
    }

    # Robustness verdict per §8
    prim_sign = 1 if primary_h1["params"]["z_blind"] > 0 else -1
    prim_sig = primary_h1["p_value"]["z_blind"] < 0.05
    comparable = [
        ("1_last_trade_price", checks["1_last_trade_price"]["h1"]["params"]["z_blind"], checks["1_last_trade_price"]["h1"]["p_value"]["z_blind"]),
        ("2_hc1", h1_hc1["params"]["z_blind"], h1_hc1["p_value"]["z_blind"]),
        ("2_wild_bootstrap", primary_h1["params"]["z_blind"], h1_wcb["p_value"]),
        ("4a_clip_0005", checks["4a_clip_0005"]["h1"]["params"]["z_blind"], checks["4a_clip_0005"]["h1"]["p_value"]["z_blind"]),
        ("4b_clip_002", checks["4b_clip_002"]["h1"]["params"]["z_blind"], checks["4b_clip_002"]["h1"]["p_value"]["z_blind"]),
        ("5_exclude_ncaamb", checks["5_exclude_ncaamb"]["h1"]["params"]["z_blind"], checks["5_exclude_ncaamb"]["h1"]["p_value"]["z_blind"]),
    ]
    all_match = all(((1 if b > 0 else -1) == prim_sign) and ((p < 0.05) == prim_sig) for _, b, p in comparable)
    checks["verdict"] = {
        "primary_beta2": primary_h1["params"]["z_blind"],
        "primary_sig_005": prim_sig,
        "all_applicable_checks_1_to_5_match": all_match,
    }
    return checks


def run_e1_betting(df: pd.DataFrame, model_key: str = "M1", n_boot: int = 2000, seed: int = SEED) -> dict[str, Any]:
    """
    E1: 3-way betting profitability comparison ($1 stake, Yes at ask, No at 1 - bid, before fees).
    Compares on the common valid sample:
      1. market_price: betting using the market midpoint q
      2. market:       LLM knowing the market price (p^M)
      3. blind:        LLM not knowing the market price (p^B)
    Across four betting rules:
      - favorite_rule:    bet $1 on Yes if p > 0.5, No if p < 0.5, else abstain
      - kelly_allocation: stake clip(p) on Yes at ask and 1 - clip(p) on No at 1 - bid
      - edge_rule:        buy Yes if p > ask, buy No if p < bid, else abstain (Market = cash benchmark)
      - paper_rule:       buy Yes if p > mid, buy No if p < mid, else abstain (Market = cash benchmark)
    """
    common_mask = (
        valid_mask(df, model_key, "blind")
        & valid_mask(df, model_key, "market")
        & df["mid"].notna()
        & df["bid"].notna()
        & df["ask"].notna()
        & (df["ask"] > 0.0)
        & (df["bid"] < 1.0)
    )
    sub = df[common_mask].copy().sort_values(["date", "T_ref", "market_ticker"]).reset_index(drop=True)

    y = sub["y"].to_numpy(dtype=float)
    bid = sub["bid"].to_numpy(dtype=float)
    ask = sub["ask"].to_numpy(dtype=float)
    mid = sub["mid"].to_numpy(dtype=float)
    p_blind = sub[f"p_blind_{model_key}"].to_numpy(dtype=float)
    p_market = sub[f"p_market_{model_key}"].to_numpy(dtype=float)
    dates = sub["date"].to_numpy()
    groups = pd.factorize(dates)[0]
    uniq_g = np.unique(groups)
    G = len(uniq_g)
    idx_by_g = [np.where(groups == g)[0] for g in uniq_g]
    uniq_dates_sorted = sorted(sub["date"].unique().tolist())

    # Pre-draw shared cluster-bootstrap indices so paired differences use identical resamples
    rng = np.random.default_rng(seed)
    boot_rows = [
        np.concatenate([idx_by_g[g] for g in rng.integers(0, G, size=G)])
        for _ in range(n_boot)
    ]

    strategies_p = {
        "market_price": mid,
        "market": p_market,
        "blind": p_blind,
    }
    rules = ["favorite_rule", "kelly_allocation", "edge_rule", "paper_rule"]

    def compute_rule_returns(p: np.ndarray, rule: str) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        if rule == "favorite_rule":
            buy_yes = p > 0.5
            buy_no = p < 0.5
            bet_mask = buy_yes | buy_no
            ret = np.zeros_like(y)
            ret[buy_yes] = y[buy_yes] / ask[buy_yes] - 1.0
            ret[buy_no] = (1.0 - y[buy_no]) / (1.0 - bid[buy_no]) - 1.0
            return ret, bet_mask, None
        if rule == "edge_rule":
            buy_yes = p > ask
            buy_no = p < bid
            bet_mask = buy_yes | buy_no
            ret = np.zeros_like(y)
            ret[buy_yes] = y[buy_yes] / ask[buy_yes] - 1.0
            ret[buy_no] = (1.0 - y[buy_no]) / (1.0 - bid[buy_no]) - 1.0
            return ret, bet_mask, None
        if rule == "paper_rule":
            buy_yes = p > mid
            buy_no = p < mid
            bet_mask = buy_yes | buy_no
            ret = np.zeros_like(y)
            ret[buy_yes] = y[buy_yes] / ask[buy_yes] - 1.0
            ret[buy_no] = (1.0 - y[buy_no]) / (1.0 - bid[buy_no]) - 1.0
            return ret, bet_mask, None
        if rule == "kelly_allocation":
            pc = clip_prob(p, eps=0.01)
            wealth = pc * (y / ask) + (1.0 - pc) * ((1.0 - y) / (1.0 - bid))
            ret = wealth - 1.0
            log_ret = np.log(np.clip(wealth, 1e-12, None))
            return ret, np.ones(len(y), dtype=bool), log_ret
        raise ValueError(f"Unknown rule: {rule}")

    def eval_strategy(ret_per_game: np.ndarray, bet_mask: np.ndarray, log_ret: np.ndarray | None = None) -> dict[str, Any]:
        bet_rate = float(np.mean(bet_mask))
        n_bets = int(np.sum(bet_mask))
        total_profit = float(np.sum(ret_per_game))
        mean_ret_all = float(np.mean(ret_per_game))
        mean_ret_bet = float(np.mean(ret_per_game[bet_mask])) if n_bets > 0 else float("nan")
        mean_lr = float(np.mean(log_ret)) if log_ret is not None else None

        # Daily mean return Sharpe ratio across dates
        daily_means = np.array([float(np.mean(ret_per_game[dates == d])) for d in uniq_dates_sorted], dtype=float)
        daily_sd = float(np.std(daily_means, ddof=1)) if len(daily_means) > 1 else 0.0
        daily_sharpe = float(np.mean(daily_means) / daily_sd) if daily_sd > 1e-12 else float("nan")

        b_ret_bet = np.empty(n_boot, dtype=float)
        b_ret_all = np.empty(n_boot, dtype=float)
        b_lr = np.empty(n_boot, dtype=float) if log_ret is not None else None
        for i, rows in enumerate(boot_rows):
            bm = bet_mask[rows]
            rb = ret_per_game[rows]
            b_ret_all[i] = float(np.mean(rb))
            b_ret_bet[i] = float(np.mean(rb[bm])) if np.any(bm) else np.nan
            if log_ret is not None and b_lr is not None:
                b_lr[i] = float(np.mean(log_ret[rows]))

        ci_bet = (
            [float(np.nanquantile(b_ret_bet, 0.025)), float(np.nanquantile(b_ret_bet, 0.975))]
            if np.any(~np.isnan(b_ret_bet))
            else [float("nan"), float("nan")]
        )
        res = {
            "n_games": int(len(y)),
            "n_bets": n_bets,
            "bet_rate": bet_rate,
            "total_staked": float(n_bets),
            "total_profit": total_profit,
            "mean_return_per_dollar_staked": mean_ret_bet,
            "ci_95_return_per_dollar_staked": ci_bet,
            "mean_return_per_game": mean_ret_all,
            "ci_95_return_per_game": [float(np.quantile(b_ret_all, 0.025)), float(np.quantile(b_ret_all, 0.975))],
            "daily_sharpe": daily_sharpe,
        }
        if mean_lr is not None and b_lr is not None:
            res["mean_log_return"] = mean_lr
            res["ci_95_log_return"] = [float(np.quantile(b_lr, 0.025)), float(np.quantile(b_lr, 0.975))]
            res["cumulative_log_return"] = float(np.sum(log_ret))
        return res

    def compare_pair(r_a: np.ndarray, r_b: np.ndarray) -> dict[str, Any]:
        diff = r_a - r_b
        if np.allclose(diff, 0.0):
            return {
                "mean_diff": 0.0,
                "se": 0.0,
                "z": 0.0,
                "p_value": 1.0,
                "ci_95_clustered": [0.0, 0.0],
                "ci_95_boot": [0.0, 0.0],
            }
        ct = cluster_mean_test(diff, dates)
        b_diff = np.array([float(np.mean(diff[rows])) for rows in boot_rows], dtype=float)
        return {
            "mean_diff": ct["mean"],
            "se": ct["se"],
            "z": ct["z"],
            "p_value": ct["p_value"],
            "ci_95_clustered": [ct["ci_lo"], ct["ci_hi"]],
            "ci_95_boot": [float(np.quantile(b_diff, 0.025)), float(np.quantile(b_diff, 0.975))],
        }

    # Compute returns for all (strategy, rule) combinations
    raw_returns: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]]] = {
        strat: {rule: compute_rule_returns(p, rule) for rule in rules}
        for strat, p in strategies_p.items()
    }

    out: dict[str, Any] = {
        "n_common": int(len(sub)),
        "n_clusters": int(G),
        "model_key": model_key,
    }
    for strat in ["market_price", "market", "blind"]:
        out[strat] = {
            rule: eval_strategy(*raw_returns[strat][rule])
            for rule in rules
        }

    # Pairwise 3-way comparisons (on return_per_game, plus log_return for Kelly)
    pairwise: dict[str, Any] = {}
    ranking: dict[str, Any] = {}
    daily_cum_pnl: dict[str, Any] = {"dates": uniq_dates_sorted}

    for rule in rules:
        r_mkt_p, _, lr_mkt_p = raw_returns["market_price"][rule]
        r_mkt_l, _, lr_mkt_l = raw_returns["market"][rule]
        r_blind, _, lr_blind = raw_returns["blind"][rule]

        pw_rule: dict[str, Any] = {
            "blind_minus_market_price": compare_pair(r_blind, r_mkt_p),
            "market_llm_minus_market_price": compare_pair(r_mkt_l, r_mkt_p),
            "market_llm_minus_blind": compare_pair(r_mkt_l, r_blind),
        }
        if rule == "kelly_allocation" and lr_mkt_p is not None and lr_mkt_l is not None and lr_blind is not None:
            pw_rule["log_return"] = {
                "blind_minus_market_price": compare_pair(lr_blind, lr_mkt_p),
                "market_llm_minus_market_price": compare_pair(lr_mkt_l, lr_mkt_p),
                "market_llm_minus_blind": compare_pair(lr_mkt_l, lr_blind),
            }
        pairwise[rule] = pw_rule

        # Rank strategies by mean_return_per_game descending
        ordered = sorted(
            ["market_price", "market", "blind"],
            key=lambda s: out[s][rule]["mean_return_per_game"],
            reverse=True,
        )
        ranking[rule] = {
            "order_by_return_per_game": ordered,
            "best_strategy": ordered[0],
            "best_mean_return_per_game": out[ordered[0]][rule]["mean_return_per_game"],
            "best_total_profit": out[ordered[0]][rule]["total_profit"],
        }
        if rule == "kelly_allocation":
            ordered_lr = sorted(
                ["market_price", "market", "blind"],
                key=lambda s: out[s][rule]["mean_log_return"],
                reverse=True,
            )
            ranking[rule]["order_by_log_return"] = ordered_lr
            ranking[rule]["best_strategy_log_return"] = ordered_lr[0]

        # Daily cumulative P&L ($ on $1/game)
        daily_cum_pnl[rule] = {}
        for strat, r_vec in [("market_price", r_mkt_p), ("market", r_mkt_l), ("blind", r_blind)]:
            daily_sum = [float(np.sum(r_vec[dates == d])) for d in uniq_dates_sorted]
            daily_cum_pnl[rule][strat] = np.cumsum(daily_sum).tolist()

    out["pairwise_comparisons"] = pairwise
    out["ranking"] = ranking
    out["daily_cumulative_pnl"] = daily_cum_pnl
    return out


def run_e2_heterogeneity(df: pd.DataFrame, eps: float = 0.01) -> dict[str, Any]:
    """E2: Interactions of z with league_group, favorite strength |x|, and spread, plus subgroup H1."""
    sub = df[valid_mask(df, "M1", "blind")].copy()
    y = sub["y"].to_numpy(dtype=float)
    x = logit(sub["mid"].to_numpy(dtype=float), eps=eps)
    z = logit(sub["p_blind_M1"].to_numpy(dtype=float), eps=eps)
    dates = sub["date"].to_numpy()
    abs_x = np.abs(x)
    spread = sub["spread"].to_numpy(dtype=float)

    out: dict[str, Any] = {}

    # (a) Interaction with league_group (reference: basketball)
    lg_dummies = pd.get_dummies(sub["league_group"], drop_first=False, dtype=float)
    other_lgs = [c for c in ["american_football", "hockey", "soccer"] if c in lg_dummies.columns]
    X_lg = pd.DataFrame({"const": 1.0, "x_market": x, "z_blind": z}, index=sub.index)
    for lg in other_lgs:
        X_lg[f"lg_{lg}"] = lg_dummies[lg]
        X_lg[f"z_x_{lg}"] = z * lg_dummies[lg]
    res_lg = fit_logit_clustered(y, X_lg, dates)
    out["interaction_league_group"] = {
        "reference": "basketball",
        "params": {k: float(v) for k, v in res_lg.params.to_dict().items()},
        "se": {k: float(v) for k, v in res_lg.bse.to_dict().items()},
        "p_value": {k: float(v) for k, v in res_lg.pvalues.to_dict().items()},
    }

    # Subgroup H1 by league group
    subgroups = {}
    for lg, grp in sub.groupby("league_group"):
        subgroups[str(lg)] = run_h1(grp, run_cv=False)
    out["subgroup_h1_by_league"] = subgroups

    # (b) Interaction with favorite strength |x|
    X_fav = pd.DataFrame({"const": 1.0, "x_market": x, "z_blind": z, "abs_x": abs_x, "z_x_abs_x": z * abs_x})
    res_fav = fit_logit_clustered(y, X_fav, dates)
    out["interaction_favorite_strength"] = {
        "params": {k: float(v) for k, v in res_fav.params.to_dict().items()},
        "se": {k: float(v) for k, v in res_fav.bse.to_dict().items()},
        "p_value": {k: float(v) for k, v in res_fav.pvalues.to_dict().items()},
    }

    # (c) Interaction with spread
    X_sp = pd.DataFrame({"const": 1.0, "x_market": x, "z_blind": z, "spread": spread, "z_x_spread": z * spread})
    res_sp = fit_logit_clustered(y, X_sp, dates)
    out["interaction_spread"] = {
        "params": {k: float(v) for k, v in res_sp.params.to_dict().items()},
        "se": {k: float(v) for k, v in res_sp.bse.to_dict().items()},
        "p_value": {k: float(v) for k, v in res_sp.pvalues.to_dict().items()},
    }
    return out


def run_e3_lead_time(df: pd.DataFrame, eps: float = 0.01) -> dict[str, Any]:
    """E3: Repeat H1 and H2 with q at T-27h, T-15h, T-5h (both available and common sample)."""
    m1_ok = valid_mask(df, "M1", "blind")
    common_mask = (
        m1_ok
        & df["mid_T27"].notna() & (df["mid_T27"] > 0) & (df["mid_T27"] < 1)
        & df["mid"].notna() & (df["mid"] > 0) & (df["mid"] < 1)
        & df["mid_T5"].notna() & (df["mid_T5"] > 0) & (df["mid_T5"] < 1)
    )
    df_common = df[common_mask].copy()

    out: dict[str, Any] = {"n_common": int(len(df_common)), "common_sample": {}, "all_available": {}}
    for label, col in [("T-27h", "mid_T27"), ("T-15h", "mid"), ("T-5h", "mid_T5")]:
        out["common_sample"][label] = {
            "h1": run_h1(df_common, q_col=col, eps=eps, run_cv=False),
            "h2_blind": run_h2(df_common, q_col=col, eps=eps)["blind"],
        }
        sub_all = df[m1_ok & df[col].notna() & (df[col] > 0) & (df[col] < 1)].copy()
        out["all_available"][label] = {
            "h1": run_h1(sub_all, q_col=col, eps=eps, run_cv=False),
            "h2_blind": run_h2(sub_all, q_col=col, eps=eps)["blind"],
        }
    return out


def run_e4_retest(df: pd.DataFrame, long_df: pd.DataFrame, eps: float = 0.01) -> dict[str, Any]:
    """E4: Test-retest noise (ICC of z across 4 BLIND draws, and score improvement from averaging)."""
    if long_df.empty:
        return {"status": "no_forecasts_long_csv"}

    out: dict[str, Any] = {}
    y_map = dict(zip(df["market_ticker"], df["y"]))
    date_map = dict(zip(df["market_ticker"], df["date"]))

    for mk in ["M1", "M2"]:
        sub = long_df[
            (long_df["model_key"] == mk)
            & (long_df["condition"] == "blind")
            & (long_df["status"] == "ok")
            & (long_df["market_ticker"].isin(y_map))
        ].copy()
        # Keep latest ok per (market_ticker, rep)
        sub = sub.drop_duplicates(subset=["market_ticker", "rep"], keep="last")
        piv = sub.pivot(index="market_ticker", columns="rep", values="probability")
        if not all(r in piv.columns for r in [0, 1, 2, 3]):
            continue
        complete = piv[[0, 1, 2, 3]].dropna()
        n_games = len(complete)
        k = 4
        P = complete.to_numpy(dtype=float)
        Z = logit(P, eps=eps)

        # One-way random-effects ICC(1,1) on Z
        row_means = Z.mean(axis=1)
        grand_mean = Z.mean()
        ss_between = k * float(np.sum((row_means - grand_mean) ** 2))
        ss_within = float(np.sum((Z - row_means[:, None]) ** 2))
        ms_between = ss_between / (n_games - 1)
        ms_within = ss_within / (n_games * (k - 1))
        icc_1 = (ms_between - ms_within) / (ms_between + (k - 1) * ms_within)

        # Score improvement: single draw (rep 0) vs average of 4 draws (prob avg and logit avg)
        y = np.array([y_map[t] for t in complete.index], dtype=float)
        dates = np.array([date_map[t] for t in complete.index])
        p_single = P[:, 0]
        p_avg_prob = P.mean(axis=1)
        p_avg_logit = expit(Z.mean(axis=1))

        out[mk] = {
            "n_retest_games": int(n_games),
            "icc_1_1_logit": float(icc_1),
            "within_game_sd_logit": float(math.sqrt(ms_within)),
            "within_game_sd_prob": float(np.mean(np.std(P, axis=1, ddof=1))),
            "single_draw": {
                "brier": float(np.mean(brier_score(p_single, y))),
                "log": float(np.mean(log_score(p_single, y, eps=eps))),
            },
            "avg_4_prob": {
                "brier": float(np.mean(brier_score(p_avg_prob, y))),
                "log": float(np.mean(log_score(p_avg_prob, y, eps=eps))),
                "dm_brier_vs_single": cluster_mean_test(brier_score(p_avg_prob, y) - brier_score(p_single, y), dates),
                "dm_log_vs_single": cluster_mean_test(log_score(p_avg_prob, y, eps=eps) - log_score(p_single, y, eps=eps), dates),
            },
            "avg_4_logit": {
                "brier": float(np.mean(brier_score(p_avg_logit, y))),
                "log": float(np.mean(log_score(p_avg_logit, y, eps=eps))),
                "dm_brier_vs_single": cluster_mean_test(brier_score(p_avg_logit, y) - brier_score(p_single, y), dates),
                "dm_log_vs_single": cluster_mean_test(log_score(p_avg_logit, y, eps=eps) - log_score(p_single, y, eps=eps), dates),
            },
        }
    return out


def run_e5_second_model_and_ensemble(df: pd.DataFrame, eps: float = 0.01) -> dict[str, Any]:
    """E5: Repeat H1, H2, H3 for M2 (Qwen3.8-Max) and M1+M2 log-odds ensemble."""
    out: dict[str, Any] = {}
    if "p_blind_M2" not in df.columns:
        return {"status": "M2_not_present"}

    m2_b = valid_mask(df, "M2", "blind")
    out["M2"] = {
        "h1": run_h1(df[m2_b].copy(), p_blind_col="p_blind_M2", eps=eps, run_cv=True),
        "h2": run_h2(df, model_key="M2", eps=eps),
        "h3": run_h3(df, model_key="M2", eps=eps, n_boot=2000, seed=SEED + 1),
    }

    # Ensemble: average of M1 and M2 in log-odds
    ens_df = df.copy()
    both_b = valid_mask(df, "M1", "blind") & valid_mask(df, "M2", "blind")
    both_m = valid_mask(df, "M1", "market") & valid_mask(df, "M2", "market")
    ens_df["p_blind_ENS"] = np.nan
    ens_df["p_market_ENS"] = np.nan
    ens_df.loc[both_b, "p_blind_ENS"] = expit(
        0.5 * (logit(df.loc[both_b, "p_blind_M1"], eps=eps) + logit(df.loc[both_b, "p_blind_M2"], eps=eps))
    )
    ens_df.loc[both_m, "p_market_ENS"] = expit(
        0.5 * (logit(df.loc[both_m, "p_market_M1"], eps=eps) + logit(df.loc[both_m, "p_market_M2"], eps=eps))
    )

    out["Ensemble_M1_M2"] = {
        "corr_z_M1_M2": float(np.corrcoef(
            logit(df.loc[both_b, "p_blind_M1"], eps=eps),
            logit(df.loc[both_b, "p_blind_M2"], eps=eps),
        )[0, 1]),
        "h1": run_h1(ens_df[both_b].copy(), p_blind_col="p_blind_ENS", eps=eps, run_cv=True),
        "h2": run_h2(ens_df, p_blind_override="p_blind_ENS", p_market_override="p_market_ENS", eps=eps),
    }
    return out


# ---------------------------------------------------------------------------
# Plotting (Presentation-Ready Figures)
# ---------------------------------------------------------------------------

def set_plot_style() -> None:
    plt.rcParams.update({
        "font.size": 11,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
    })


def plot_fig1_corp_reliability(df: pd.DataFrame, h4: dict[str, Any], fig_dir: Path) -> None:
    mask = valid_mask(df, "M1", "blind") & valid_mask(df, "M1", "market")
    sub = df[mask].copy()
    y = sub["y"].to_numpy(dtype=float)

    panels = [
        ("Market Price ($q$)", sub["mid"].to_numpy(dtype=float), "market", "#1f77b4"),
        ("M1 BLIND ($p^B$)", sub["p_blind_M1"].to_numpy(dtype=float), "blind", "#d62728"),
        ("M1 MARKET ($p^M$)", sub["p_market_M1"].to_numpy(dtype=float), "market_llm", "#2ca02c"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for ax, (title, p, key, color) in zip(axes, panels):
        order = np.argsort(p)
        p_s = p[order]
        md = murphy_decomposition(p, y)
        p_iso_s = md["p_iso"][order]
        uniq_p, lo, hi = corp_consistency_bands(p, n_boot=1000, level=0.90, seed=SEED)

        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1.1, label="Perfect calibration")
        ax.fill_between(uniq_p, lo, hi, color=color, alpha=0.16, label="90% consistency band")
        ax.step(p_s, p_iso_s, where="post", color=color, lw=2.0, label="CORP (PAV)")

        # Inset histogram at bottom
        ax_hist = ax.inset_axes([0.0, 0.0, 1.0, 0.16])
        ax_hist.hist(p, bins=20, range=(0, 1), color=color, alpha=0.25, edgecolor="none")
        ax_hist.set_xlim(0, 1)
        ax_hist.axis("off")

        b = h4["forecasters"][key]["brier"]
        ece10 = h4["forecasters"][key]["ece_10"]
        txt = (
            f"BS = {b['score']:.4f}\n"
            f"MCB = {b['mcb']:.4f}\n"
            f"DSC = {b['dsc']:.4f}\n"
            f"ECE(10) = {ece10:.4f}"
        )
        ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left",
                fontsize=9.5, bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.88, edgecolor="#cccccc"))
        ax.set_title(title)
        ax.set_xlabel("Forecast probability")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    axes[0].set_ylabel("Conditional event probability (PAV)")
    fig.suptitle(f"CORP Reliability Diagrams & Murphy Decomposition (Sample A, N = {len(sub):,})", y=1.02, fontsize=14, fontweight="bold")
    fig.savefig(fig_dir / "fig1_reliability_corp.png")
    plt.close(fig)


def plot_fig2_lead_time(e3: dict[str, Any], fig_dir: Path) -> None:
    labels = ["T-27h", "T-15h", "T-5h"]
    x_pos = np.arange(len(labels))
    cs = e3["common_sample"]

    bs_mkt = [cs[l]["h2_blind"]["brier"]["mean_market"] for l in labels]
    bs_llm = [cs[l]["h2_blind"]["brier"]["mean_llm"] for l in labels]
    b2 = [cs[l]["h1"]["params"]["z_blind"] for l in labels]
    b2_lo = [cs[l]["h1"]["ci_95"]["z_blind"][0] for l in labels]
    b2_hi = [cs[l]["h1"]["ci_95"]["z_blind"][1] for l in labels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    ax1.plot(x_pos, bs_mkt, "o-", color="#1f77b4", lw=2.2, ms=7, label="Market midpoint")
    ax1.plot(x_pos, bs_llm, "s--", color="#d62728", lw=2.2, ms=7, label="M1 BLIND (fixed)")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["27h before ref\n(~24h pre-game)", "15h before ref\n(~12h pre-game)", "5h before ref\n(~2h pre-game)"])
    ax1.set_ylabel("Mean Brier Score (lower is better)")
    ax1.set_title("Accuracy Across Market Lead Times")
    ax1.legend(frameon=True)

    yerr = [np.array(b2) - np.array(b2_lo), np.array(b2_hi) - np.array(b2)]
    ax2.errorbar(x_pos, b2, yerr=yerr, fmt="o-", color="#2c3e50", lw=2, ms=7, capsize=5)
    ax2.axhline(0, color="gray", ls="--", lw=1.1)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(["T-27h", "T-15h", "T-5h"])
    ax2.set_ylabel(r"Encompassing $\hat{\beta}_2$ (95% CI)")
    ax2.set_title("Incremental LLM Information by Lead Time")

    fig.suptitle(f"Lead-Time Dynamics (Common Sample, N = {e3['n_common']:,})", y=1.02, fontsize=13.5, fontweight="bold")
    fig.savefig(fig_dir / "fig2_lead_time.png")
    plt.close(fig)


def plot_fig3_anchoring(df: pd.DataFrame, h3: dict[str, Any], fig_dir: Path) -> None:
    mask = valid_mask(df, "M1", "blind") & valid_mask(df, "M1", "market")
    sub = df[mask].copy()
    q = sub["mid"].to_numpy(dtype=float)
    pb = sub["p_blind_M1"].to_numpy(dtype=float)
    pm = sub["p_market_M1"].to_numpy(dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    axes[0].scatter(q, pb, s=14, alpha=0.35, color="#d62728", edgecolors="none")
    axes[0].plot([0, 1], [0, 1], "--", color="black", lw=1.1)
    axes[0].set_title(f"M1 BLIND vs Market (r = {h3['descriptive']['corr_pb_q']:.2f})")
    axes[0].set_xlabel("Market midpoint ($q$)")
    axes[0].set_ylabel("M1 BLIND ($p^B$)")
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)

    axes[1].scatter(q, pm, s=14, alpha=0.35, color="#2ca02c", edgecolors="none")
    axes[1].plot([0, 1], [0, 1], "--", color="black", lw=1.1)
    copy_pct = 100.0 * h3["descriptive"]["copying_rate_le_001"]
    axes[1].set_title(f"M1 MARKET vs Market (r = {h3['descriptive']['corr_pm_q']:.2f})")
    axes[1].set_xlabel("Market midpoint ($q$)")
    axes[1].set_ylabel("M1 MARKET ($p^M$)")
    axes[1].text(0.05, 0.92, f"|p^M - q| ≤ 0.01: {copy_pct:.1f}%\nMean |p^M - q| = {h3['descriptive']['mean_abs_pm_minus_q']:.3f}",
                 transform=axes[1].transAxes, va="top", fontsize=9.5,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9, edgecolor="#ccc"))
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)

    # Panel 3: Weight on market (w_LLM vs w*)
    vals = [h3["w_llm"], h3["w_star"]]
    los = [h3["w_llm"] - h3["w_llm_ci_95"][0], h3["w_star"] - h3["w_star_ci_95"][0]]
    his = [h3["w_llm_ci_95"][1] - h3["w_llm"], h3["w_star_ci_95"][1] - h3["w_star"]]
    axes[2].bar([0, 1], vals, color=["#2ca02c", "#1f77b4"], width=0.5, alpha=0.85)
    axes[2].errorbar([0, 1], vals, yerr=[los, his], fmt="none", ecolor="black", capsize=6, lw=1.6)
    axes[2].axhline(1.0, color="gray", ls="--", lw=1.0)
    axes[2].set_xticks([0, 1])
    axes[2].set_xticklabels([r"LLM weight ($w_{\mathrm{LLM}}$)", r"Optimal weight ($w^*$)"], fontsize=10.5)
    axes[2].set_ylabel("Weight on Market Log-Odds")
    axes[2].set_title("Anchoring: Actual vs Optimal Weight")
    axes[2].set_ylim(0, max(1.32, max(v + h for v, h in zip(vals, his)) + 0.12))
    for idx, (v, h) in enumerate(zip(vals, his)):
        axes[2].text(idx, v + h + 0.03, f"{v:.3f}", ha="center", va="bottom", fontweight="bold")

    fig.suptitle("How Strongly Does the LLM Anchor on Market Prices? (H3)", y=1.02, fontsize=13.5, fontweight="bold")
    fig.savefig(fig_dir / "fig3_anchoring.png")
    plt.close(fig)


def plot_fig4_scores_comparison(h2_m1: dict[str, Any], h5: dict[str, Any], e5: dict[str, Any], fig_dir: Path) -> None:
    rows = [
        ("M1 BLIND", h2_m1["blind"]["brier"], h2_m1["blind"]["log"]),
        ("M1 MARKET", h2_m1["market"]["brier"], h2_m1["market"]["log"]),
    ]
    if "M2" in e5:
        rows.append(("M2 BLIND", e5["M2"]["h2"]["blind"]["brier"], e5["M2"]["h2"]["blind"]["log"]))
        rows.append(("M2 MARKET", e5["M2"]["h2"]["market"]["brier"], e5["M2"]["h2"]["market"]["log"]))
    if "Ensemble_M1_M2" in e5:
        rows.append(("Ens. BLIND", e5["Ensemble_M1_M2"]["h2"]["blind"]["brier"], e5["Ensemble_M1_M2"]["h2"]["blind"]["log"]))
        rows.append(("Ens. MARKET", e5["Ensemble_M1_M2"]["h2"]["market"]["brier"], e5["Ensemble_M1_M2"]["h2"]["market"]["log"]))
    rows.append(("Recal. Market\n(LODO-CV)", h5["lodo_recalibrated_comparisons"]["recal_vs_raw_market"]["brier"],
                 h5["lodo_recalibrated_comparisons"]["recal_vs_raw_market"]["log"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    y_pos = np.arange(len(rows))[::-1]
    labels = [r[0] for r in rows]

    for ax, idx, title in [(ax1, 1, "Brier Score Difference vs Market"), (ax2, 2, "Log Score Difference vs Market")]:
        means = [r[idx]["mean"] for r in rows]
        lo = [r[idx]["mean"] - r[idx]["ci_lo"] for r in rows]
        hi = [r[idx]["ci_hi"] - r[idx]["mean"] for r in rows]
        colors = ["#2ca02c" if m < 0 else "#d62728" for m in means]
        ax.axvline(0, color="black", ls="--", lw=1.1)
        for yp, m, l, h, c in zip(y_pos, means, lo, hi, colors):
            ax.errorbar(m, yp, xerr=[[l], [h]], fmt="o", color=c, capsize=4, lw=1.8, ms=7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Mean paired difference (LLM − Market; < 0 favors forecaster)")
        ax.set_title(title)

    fig.suptitle("Paired Diebold–Mariano Score Differences vs Market Midpoint (95% Clustered CIs)", y=1.02, fontsize=13.5, fontweight="bold")
    fig.savefig(fig_dir / "fig4_scores_and_models.png")
    plt.close(fig)


def plot_fig5_robustness_and_heterogeneity(
    h1: dict[str, Any],
    rob: dict[str, Any],
    e2: dict[str, Any],
    e5: dict[str, Any],
    fig_dir: Path,
) -> None:
    items = [
        ("Primary (M1, CR1 cluster)", h1["params"]["z_blind"], h1["ci_95"]["z_blind"]),
        ("1. Last trade price", rob["1_last_trade_price"]["h1"]["params"]["z_blind"], rob["1_last_trade_price"]["h1"]["ci_95"]["z_blind"]),
        ("2. HC1 SEs", rob["2_hc1_and_wild_bootstrap"]["h1_hc1"]["params"]["z_blind"], rob["2_hc1_and_wild_bootstrap"]["h1_hc1"]["ci_95"]["z_blind"]),
        ("4a. Clip ε = 0.005", rob["4a_clip_0005"]["h1"]["params"]["z_blind"], rob["4a_clip_0005"]["h1"]["ci_95"]["z_blind"]),
        ("4b. Clip ε = 0.02", rob["4b_clip_002"]["h1"]["params"]["z_blind"], rob["4b_clip_002"]["h1"]["ci_95"]["z_blind"]),
        ("5. Excl. NCAAMB", rob["5_exclude_ncaamb"]["h1"]["params"]["z_blind"], rob["5_exclude_ncaamb"]["h1"]["ci_95"]["z_blind"]),
    ]
    if "M2" in e5:
        items.append(("E5. Model M2 (Qwen)", e5["M2"]["h1"]["params"]["z_blind"], e5["M2"]["h1"]["ci_95"]["z_blind"]))
    if "Ensemble_M1_M2" in e5:
        items.append(("E5. M1+M2 Ensemble", e5["Ensemble_M1_M2"]["h1"]["params"]["z_blind"], e5["Ensemble_M1_M2"]["h1"]["ci_95"]["z_blind"]))

    lg_items = []
    for lg in ["basketball", "american_football", "hockey", "soccer"]:
        if lg in e2["subgroup_h1_by_league"]:
            r = e2["subgroup_h1_by_league"][lg]
            lg_items.append((f"{lg.replace('_', ' ').title()} (n={r['n']})", r["params"]["z_blind"], r["ci_95"]["z_blind"]))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))

    for ax, data_list, title in [
        (ax1, items, "Robustness & Models: Encompassing β₂"),
        (ax2, lg_items, "Subgroup Heterogeneity by Sport: β₂"),
    ]:
        y_pos = np.arange(len(data_list))[::-1]
        ax.axvline(0, color="black", ls="--", lw=1.1)
        for yp, (lbl, est, ci) in zip(y_pos, data_list):
            sig = (ci[0] > 0) or (ci[1] < 0)
            c = "#1f77b4" if sig else "#555555"
            ax.errorbar(est, yp, xerr=[[est - ci[0]], [ci[1] - est]], fmt="o", color=c, capsize=4, lw=1.8, ms=7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([d[0] for d in data_list])
        ax.set_xlabel(r"$\hat{\beta}_2$ (95% CI)")
        ax.set_title(title)

    fig.suptitle("Primary Encompassing Coefficient β₂ Across Specifications and Sports", y=1.02, fontsize=13.5, fontweight="bold")
    fig.savefig(fig_dir / "fig5_robustness_and_heterogeneity.png")
    plt.close(fig)


def plot_fig6_betting_comparison(e1: dict[str, Any], fig_dir: Path) -> None:
    """3-way betting profitability comparison: Market Price vs LLM MARKET vs LLM BLIND."""
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    strategies = [
        ("market_price", "Market Price ($q$)", "#1f77b4", "o"),
        ("market", "M1 MARKET ($p^M$)", "#2ca02c", "s"),
        ("blind", "M1 BLIND ($p^B$)", "#d62728", "^"),
    ]
    rule_specs = [
        ("favorite_rule", "Favorite\n($p > 0.5$)"),
        ("kelly_allocation", "Kelly\n(log-utility)"),
        ("edge_rule", "Edge\n($p >$ ask / $<$ bid)"),
        ("paper_rule", "Paper rule\n($p$ vs mid)"),
    ]

    # Panel 1: Mean return per game (%) with 95% cluster-bootstrap CIs
    ax = axes[0]
    y_base = np.arange(len(rule_specs))[::-1]
    offsets = [0.22, 0.0, -0.22]
    ax.axvline(0.0, color="black", ls="--", lw=1.1)
    for (s_key, s_lbl, color, marker), off in zip(strategies, offsets):
        means = [100.0 * e1[s_key][r]["mean_return_per_game"] for r, _ in rule_specs]
        lo = [100.0 * (e1[s_key][r]["mean_return_per_game"] - e1[s_key][r]["ci_95_return_per_game"][0]) for r, _ in rule_specs]
        hi = [100.0 * (e1[s_key][r]["ci_95_return_per_game"][1] - e1[s_key][r]["mean_return_per_game"]) for r, _ in rule_specs]
        ax.errorbar(
            means,
            y_base + off,
            xerr=[lo, hi],
            fmt=marker,
            color=color,
            capsize=3.5,
            lw=1.6,
            ms=6.5,
            label=s_lbl,
        )
    ax.set_yticks(y_base)
    ax.set_yticklabels([lbl for _, lbl in rule_specs])
    ax.set_ylim(-0.85, len(rule_specs) - 0.5)
    ax.set_xlabel("Mean return per game (%, 95% CI)")
    ax.set_title("Return per Game Across Rules")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel 2 & 3: Cumulative P&L ($ on $1/game) over dates for Favorite rule & Edge rule
    dates = e1["daily_cumulative_pnl"]["dates"]
    x_days = np.arange(len(dates))
    tick_idx = np.linspace(0, len(dates) - 1, 5, dtype=int)
    tick_lbls = [dates[i][5:] for i in tick_idx]
    line_styles = {"market_price": "-", "market": "--", "blind": "-"}

    for ax_p, rule, title in [
        (axes[1], "favorite_rule", "Cumulative P&L: Favorite Rule ($1/game)"),
        (axes[2], "edge_rule", "Cumulative P&L: Edge Rule ($1/game)"),
    ]:
        ax_p.axhline(0.0, color="black", ls=":", lw=1.0)
        for s_key, s_lbl, color, _ in strategies:
            cum = e1["daily_cumulative_pnl"][rule][s_key]
            final_val = cum[-1]
            sign = "+" if final_val >= 0 else "-"
            ax_p.plot(
                x_days,
                cum,
                color=color,
                ls=line_styles[s_key],
                lw=2.1,
                label=f"{s_lbl} ({sign}$\\${abs(final_val):.1f}$)",
            )
        ax_p.set_xticks(tick_idx)
        ax_p.set_xticklabels(tick_lbls)
        ax_p.set_xlabel("Date (Nov 2026)")
        ax_p.set_ylabel("Cumulative profit ($)")
        ax_p.set_title(title)
        ax_p.legend(loc="best", fontsize=8.5, frameon=True)

    fig.suptitle(
        f"3-Way Betting Profitability: Market Price vs. LLM MARKET vs. LLM BLIND (N = {e1['n_common']:,}, bid/ask before fees)",
        y=1.02,
        fontsize=13.5,
        fontweight="bold",
    )
    fig.savefig(fig_dir / "fig6_betting_comparison.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Markdown report generator
# ---------------------------------------------------------------------------

def fmt_p(p: float) -> str:
    if p < 0.0001:
        return f"{p:.2e}"
    return f"{p:.4f}"


def write_markdown_report(res: dict[str, Any], out_path: Path) -> None:
    d = res["descriptives"]
    h1 = res["H1_primary"]
    h2 = res["H2_accuracy"]
    h3 = res["H3_anchoring"]
    h4 = res["H4_calibration_murphy"]
    h5 = res["H5_market_calibration"]
    rob = res["robustness"]
    e1 = res["E1_betting"]
    e2 = res["E2_heterogeneity"]
    e3 = res["E3_lead_time"]
    e4 = res["E4_retest"]
    e5 = res["E5_second_model_and_ensemble"]

    lines: list[str] = []
    a = lines.append

    a(f"# Analysis Results ({res['meta']['outcomes_mode'].upper()} outcomes, Sample {res['meta']['sample']})")
    a("")
    a(f"- **Games analyzed:** {d['n_games']:,} across {d['n_dates']} dates ({d['date_min']} to {d['date_max']})")
    a(f"- **Primary model (M1):** DeepSeek-V4-Pro-0813 | **Exploratory model (M2):** Qwen3.8-Max")
    a(f"- **Fixed seed:** `{SEED}`")
    a("")

    # 1. Sample flow & descriptives
    a("## 1. Sample Flow, Missingness & Descriptives")
    a("")
    sf = d["sample_flow"]
    if sf:
        a(f"- Examined: **{sf['total_examined']:,}** → Capped (`league_day_cap`): **{sf['counts'].get('capped', 0):,}** → Excluded: **invalid_quote={sf['counts'].get('excluded:invalid_quote', 0)}**, **no_quote_at_t_star={sf['counts'].get('excluded:no_quote_at_t_star', 0)}**, **spread_gt_0.05={sf['counts'].get('excluded:spread_gt_0.05', 0)}** → Selected: **{sf['selected']:,}** → Void/scalar settlement: **{sf['selected_void_or_scalar']}** → Binary-settled analyzed: **{sf['analyzed_exported']:,}**.")
    a("")
    a("| League group | Games | M1 BLIND ok | M1 MARKET ok | Mean $y$ | Mean $q$ | Mean spread | Median 24h vol | Mean $p^B$ | Mean $p^M$ |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in d["by_league_group"]:
        a(f"| {r['league_group']} | {r['n_games']} | {r['n_m1_blind_ok']} | {r['n_m1_market_ok']} | {r['mean_y']:.3f} | {r['mean_mid']:.3f} | {r['mean_spread']:.4f} | {r['median_vol_24h']:,.0f} | {r['mean_p_blind_M1']:.3f} | {r['mean_p_market_M1']:.3f} |")
    a("")
    a("**Missingness & Fallbacks:**")
    for mk, conds in d["missingness"].items():
        for cond, info in conds.items():
            a(f"- `{mk} {cond}`: {info['n_ok']}/{info['n_total']} ok ({100*info['missing_rate']:.2f}% missing), fallbacks = {info['n_fallback']}, served = {info['served_models']}")
    a("")

    # 2. H1 Primary
    a("## 2. Primary Analysis — H1: Forecast-Encompassing Regression (§6)")
    a("")
    a(f"Model: $\\text{{logit}}\\,\\pi_i = \\beta_0 + \\beta_1 x_i + \\beta_2 z_i$ on Sample {res['meta']['sample']}, M1 ($N = {h1['n']:,}$, {h1['n_clusters']} date clusters, CR1 SEs).")
    a("")
    a("| Parameter | Estimate | Clustered SE | z-stat | p-value | 95% CI |")
    a("|---|---:|---:|---:|---:|---|")
    for k, lbl in [("const", "β₀ (intercept)"), ("x_market", "β₁ (market log-odds)"), ("z_blind", "**β₂ (BLIND LLM log-odds)**")]:
        ci = h1["ci_95"][k]
        a(f"| {lbl} | {h1['params'][k]:.4f} | {h1['se'][k]:.4f} | {h1['z'][k]:.3f} | {fmt_p(h1['p_value'][k])} | [{ci[0]:.4f}, {ci[1]:.4f}] |")
    a("")
    a(f"- **Collinearity:** $\\text{{corr}}(x, z) = {h1['corr_xz']:.4f}$, $\\text{{VIF}}(z) = {h1['vif_z']:.3f}$")
    a(f"- **H1-joint** $H_0: (\\beta_0, \\beta_1, \\beta_2) = (0, 1, 0)$: $\\chi^2_3 = {h1['h1_joint']['wald_chi2']:.3f}$, $p = {fmt_p(h1['h1_joint']['p_value'])}$")
    a(f"- **Power / MDE (80%, α=0.05):** analytic SE = {h1['power_mde']['se_analytic']:.4f} (MDE = {h1['power_mde']['mde_80_analytic']:.4f}); realized clustered SE = {h1['power_mde']['se_clustered']:.4f} (MDE = {h1['power_mde']['mde_80_clustered']:.4f})")
    cv = h1["lodo_cv"]
    a(f"- **LODO-CV (§6.2):** Recalibrated market LS = {cv['mean_ls_market_recal']:.5f}, Combined (x+z) LS = {cv['mean_ls_combined']:.5f}, diff (b − a) = **{cv['ls_diff_b_minus_a']['mean']:+.5f}** (SE = {cv['ls_diff_b_minus_a']['se']:.5f}, p = {fmt_p(cv['ls_diff_b_minus_a']['p_value'])}, 95% CI [{cv['ls_diff_b_minus_a']['ci_lo']:+.5f}, {cv['ls_diff_b_minus_a']['ci_hi']:+.5f}]). Brier diff = {cv['bs_diff_b_minus_a']['mean']:+.5f} (p = {fmt_p(cv['bs_diff_b_minus_a']['p_value'])}).")
    a("")

    # 3. H2 Accuracy
    a("## 3. Secondary Analysis — H2: Paired Diebold–Mariano Accuracy (§7.1)")
    a("")
    a("| Condition | Score | N | LLM Mean | Market Mean | Diff (LLM − Mkt) | Clustered SE | p (raw) | p (Holm) | 95% CI | Skill |")
    a("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for cond in ["blind", "market"]:
        for metric in ["brier", "log"]:
            r = h2[cond][metric]
            a(f"| M1 {cond.upper()} | {metric.upper()} | {r['n']} | {r['mean_llm']:.5f} | {r['mean_market']:.5f} | {r['mean']:+.5f} | {r['se']:.5f} | {fmt_p(r['p_value'])} | **{fmt_p(r['p_holm'])}** | [{r['ci_lo']:+.5f}, {r['ci_hi']:+.5f}] | {r['skill_score']:+.4f} |")
    a("")
    a(f"- Realized BS MDE (80% power): BLIND = {h2['blind']['brier']['mde_80']:.5f}, MARKET = {h2['market']['brier']['mde_80']:.5f}")
    a("")

    # 4. H3 Anchoring
    a("## 4. Secondary Analysis — H3: Anchoring (§7.2)")
    a("")
    a(f"OLS: $m_i = {h3['ols_params']['const']:.4f} + {h3['ols_params']['x_market']:.4f}\\,x_i + {h3['ols_params']['z_blind']:.4f}\\,z_i$ ($R^2 = {h3['ols_r2']:.4f}$, $N = {h3['n']:,}$).")
    a("")
    a(f"- **Implied LLM weight on market:** $w_{{\\text{{LLM}}}} = {h3['w_llm']:.4f}$ (95% cluster-bootstrap CI [{h3['w_llm_ci_95'][0]:.4f}, {h3['w_llm_ci_95'][1]:.4f}])")
    a(f"- **Optimal weight from H1:** $w^* = {h3['w_star']:.4f}$ (95% CI [{h3['w_star_ci_95'][0]:.4f}, {h3['w_star_ci_95'][1]:.4f}])" + (" *(note: $\\hat\\beta_2 \\le 0$, so $w^* \\ge 1$, descriptive only)*" if h3["note_beta2_nonpositive"] else ""))
    a(f"- **Difference ($w_{{\\text{{LLM}}}} - w^*$):** {h3['w_diff_llm_minus_star']:+.4f} (95% CI [{h3['w_diff_ci_95'][0]:+.4f}, {h3['w_diff_ci_95'][1]:+.4f}])")
    desc = h3["descriptive"]
    a(f"- **Descriptive:** Mean $|p^M - q| = {desc['mean_abs_pm_minus_q']:.4f}$ vs Mean $|p^B - q| = {desc['mean_abs_pb_minus_q']:.4f}$; **copying rate** ($|p^M - q| \\le 0.01$) = **{100*desc['copying_rate_le_001']:.1f}%** ($\\le 0.02$: {100*desc['copying_rate_le_002']:.1f}%).")
    a("")

    # 5. H4 Calibration & Murphy
    a("## 5. Secondary Analysis — H4: CORP Calibration, Murphy Decomposition & Binned ECE (§7.3)")
    a("")
    a(f"Common sample $N = {h4['n_common']:,}$. Decomposition: $\\bar S = \\text{{MCB}} - \\text{{DSC}} + \\text{{UNC}}$.")
    a("")
    a("| Forecaster | BS | BS MCB | BS DSC | BS UNC | LS | LS MCB | LS DSC | ECE(5) | ECE(10) | ECE(20) |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, lbl in [("market", "Market ($q$)"), ("blind", "M1 BLIND ($p^B$)"), ("market_llm", "M1 MARKET ($p^M$)")]:
        f = h4["forecasters"][key]
        a(f"| {lbl} | {f['brier']['score']:.5f} | {f['brier']['mcb']:.5f} | {f['brier']['dsc']:.5f} | {f['brier']['unc']:.5f} | {f['log']['score']:.5f} | {f['log']['mcb']:.5f} | {f['log']['dsc']:.5f} | {f['ece_5']:.4f} | {f['ece_10']:.4f} | {f['ece_20']:.4f} |")
    a("")
    a("**Cluster-bootstrap differences vs Market (2,000 replicates, 95% CIs):**")
    for cond, lbl in [("blind", "M1 BLIND − Market"), ("market_llm", "M1 MARKET − Market")]:
        bm = h4["diffs_vs_market"][cond]["brier"]["mcb"]
        bd = h4["diffs_vs_market"][cond]["brier"]["dsc"]
        lm = h4["diffs_vs_market"][cond]["log"]["mcb"]
        ld = h4["diffs_vs_market"][cond]["log"]["dsc"]
        a(f"- **{lbl}:** BS ΔMCB = {bm['diff_vs_market']:+.5f} [{bm['ci_95'][0]:+.5f}, {bm['ci_95'][1]:+.5f}], BS ΔDSC = {bd['diff_vs_market']:+.5f} [{bd['ci_95'][0]:+.5f}, {bd['ci_95'][1]:+.5f}] | LS ΔMCB = {lm['diff_vs_market']:+.5f} [{lm['ci_95'][0]:+.5f}, {lm['ci_95'][1]:+.5f}], LS ΔDSC = {ld['diff_vs_market']:+.5f} [{ld['ci_95'][0]:+.5f}, {ld['ci_95'][1]:+.5f}]")
    a("")

    # 6. H5 Market calibration
    a("## 6. Secondary Analysis — H5: Market Calibration (§7.4)")
    a("")
    a(f"- $\\hat\\alpha = {h5['alpha']:.4f}$ (SE = {h5['alpha_se']:.4f}, p = {fmt_p(h5['alpha_p'])}, 95% CI [{h5['alpha_ci_95'][0]:.4f}, {h5['alpha_ci_95'][1]:.4f}])")
    a(f"- $\\hat\\gamma = {h5['gamma']:.4f}$ (SE = {h5['gamma_se']:.4f}, p vs 1 = {fmt_p(h5['gamma_p_vs_1'])}, 95% CI [{h5['gamma_ci_95'][0]:.4f}, {h5['gamma_ci_95'][1]:.4f}])")
    a(f"- Joint Wald test $H_0: (\\alpha, \\gamma) = (0, 1)$: $\\chi^2_2 = {h5['joint_test_0_1']['wald_chi2']:.3f}$, $p = {fmt_p(h5['joint_test_0_1']['p_value'])}$")
    rc = h5["lodo_recalibrated_comparisons"]
    a(f"- **LODO-CV Recalibrated Market vs Raw Market:** BS diff = {rc['recal_vs_raw_market']['brier']['mean']:+.5f} (p = {fmt_p(rc['recal_vs_raw_market']['brier']['p_value'])}), LS diff = {rc['recal_vs_raw_market']['log']['mean']:+.5f} (p = {fmt_p(rc['recal_vs_raw_market']['log']['p_value'])})")
    for cond in ["blind", "market"]:
        c = rc[f"M1_{cond}_vs_recal_market"]
        a(f"- **M1 {cond.upper()} vs Recalibrated Market:** BS diff = {c['brier']['mean']:+.5f} (p = {fmt_p(c['brier']['p_value'])}), LS diff = {c['log']['mean']:+.5f} (p = {fmt_p(c['log']['p_value'])})")
    a("")

    # 7. Robustness
    a("## 7. Robustness Checks (§8)")
    a("")
    a("| Check | N | $\\hat\\beta_2$ | SE | p-value | 95% CI |")
    a("|---|---:|---:|---:|---:|---|")
    a(f"| Primary (CR1 cluster) | {h1['n']} | {h1['params']['z_blind']:.4f} | {h1['se']['z_blind']:.4f} | {fmt_p(h1['p_value']['z_blind'])} | [{h1['ci_95']['z_blind'][0]:.4f}, {h1['ci_95']['z_blind'][1]:.4f}] |")
    for lbl, r in [
        ("1. Last trade price", rob["1_last_trade_price"]["h1"]),
        ("2a. HC1 SEs", rob["2_hc1_and_wild_bootstrap"]["h1_hc1"]),
        ("4a. Clip ε = 0.005", rob["4a_clip_0005"]["h1"]),
        ("4b. Clip ε = 0.02", rob["4b_clip_002"]["h1"]),
        ("5. Excl. NCAAMB", rob["5_exclude_ncaamb"]["h1"]),
    ]:
        a(f"| {lbl} | {r['n']} | {r['params']['z_blind']:.4f} | {r['se']['z_blind']:.4f} | {fmt_p(r['p_value']['z_blind'])} | [{r['ci_95']['z_blind'][0]:.4f}, {r['ci_95']['z_blind'][1]:.4f}] |")
    wcb = rob["2_hc1_and_wild_bootstrap"]["wild_cluster_bootstrap"]
    a(f"| 2b. Score Wild Cluster Bootstrap (9,999 Rademacher) | {h1['n']} | {h1['params']['z_blind']:.4f} | — | {fmt_p(wcb['p_value'])} | score t = {wcb['score_t_obs']:.3f} |")
    a("")
    a(f"- **Check 3 (spread ≤ 0.10):** {rob['3_spread_up_to_010']['note']}")
    a(f"- **Check 6 (fallbacks):** {rob['6_include_fallbacks']['note']}")
    a(f"- **Check 7 (Sample B / pooled):** {rob['7_sample_b_and_pooled']['note']}")
    a(f"- **Robustness verdict (§8):** All applicable checks 1–5 match primary sign & α=0.05 decision = **{rob['verdict']['all_applicable_checks_1_to_5_match']}**.")
    a("")

    # 8. Exploratory E1-E5
    a("## 8. Exploratory Analyses (§9 — No Confirmatory Claims)")
    a("")
    a(f"### E1. 3-Way Betting Profitability Comparison ($1 stake, Yes at ask, No at 1 − bid, before fees; common N = {e1['n_common']:,})")
    a("")
    a("| Rule | Strategy | Bet rate | Total P&L ($) | Mean return / $ staked (95% CI) | Mean return / game (95% CI) | Daily Sharpe | Mean log return (95% CI) |")
    a("|---|---|---:|---:|---|---|---:|---|")
    strat_labels = [
        ("market_price", "Market Price ($q$)"),
        ("market", "M1 MARKET ($p^M$)"),
        ("blind", "M1 BLIND ($p^B$)"),
    ]
    rule_labels = [
        ("favorite_rule", "Favorite ($p > 0.5$)"),
        ("kelly_allocation", "Kelly (log-utility)"),
        ("edge_rule", "Edge ($p >$ ask / $<$ bid)"),
        ("paper_rule", "Paper's rule ($p$ vs mid)"),
    ]
    for r_key, r_lbl in rule_labels:
        for s_key, s_lbl in strat_labels:
            s = e1[s_key][r_key]
            ret_staked_str = (
                f"{100*s['mean_return_per_dollar_staked']:+.2f}% [{100*s['ci_95_return_per_dollar_staked'][0]:+.2f}%, {100*s['ci_95_return_per_dollar_staked'][1]:+.2f}%]"
                if not math.isnan(s["mean_return_per_dollar_staked"])
                else "— (abstain)"
            )
            ret_game_str = f"{100*s['mean_return_per_game']:+.2f}% [{100*s['ci_95_return_per_game'][0]:+.2f}%, {100*s['ci_95_return_per_game'][1]:+.2f}%]"
            sharpe_str = f"{s['daily_sharpe']:+.3f}" if not math.isnan(s["daily_sharpe"]) else "—"
            lr_str = f"{s['mean_log_return']:+.4f} [{s['ci_95_log_return'][0]:+.4f}, {s['ci_95_log_return'][1]:+.4f}]" if "mean_log_return" in s else "—"
            a(f"| {r_lbl} | {s_lbl} | {100*s['bet_rate']:.1f}% | {s['total_profit']:+.2f} | {ret_staked_str} | {ret_game_str} | {sharpe_str} | {lr_str} |")
    a("")
    a("**Paired 3-Way Return Differences per Game (CR1 date-clustered SEs & 95% cluster-bootstrap CIs):**")
    a("")
    a("| Rule | Comparison | Diff / game | Clustered SE | p-value | 95% Boot CI | Most profitable |")
    a("|---|---|---:|---:|---:|---|---|")
    pair_labels = [
        ("blind_minus_market_price", "M1 BLIND − Market ($q$)"),
        ("market_llm_minus_market_price", "M1 MARKET − Market ($q$)"),
        ("market_llm_minus_blind", "M1 MARKET − M1 BLIND"),
    ]
    strat_name_map = {"market_price": "Market ($q$)", "market": "M1 MARKET", "blind": "M1 BLIND"}
    for r_key, r_lbl in rule_labels:
        best_lbl = strat_name_map[e1["ranking"][r_key]["best_strategy"]]
        for idx_p, (p_key, p_lbl) in enumerate(pair_labels):
            c = e1["pairwise_comparisons"][r_key][p_key]
            best_col = f"**{best_lbl}**" if idx_p == 0 else ""
            a(f"| {r_lbl if idx_p == 0 else ''} | {p_lbl} | {100*c['mean_diff']:+.2f}% | {100*c['se']:.2f}% | {fmt_p(c['p_value'])} | [{100*c['ci_95_boot'][0]:+.2f}%, {100*c['ci_95_boot'][1]:+.2f}%] | {best_col} |")
    # Kelly log-return pairwise differences
    if "log_return" in e1["pairwise_comparisons"]["kelly_allocation"]:
        a("")
        a("**Kelly Mean Log-Return Pairwise Differences (growth-rate optimality):**")
        for p_key, p_lbl in pair_labels:
            c = e1["pairwise_comparisons"]["kelly_allocation"]["log_return"][p_key]
            a(f"- **{p_lbl}:** Δlog-ret = {c['mean_diff']:+.5f} (SE = {c['se']:.5f}, p = {fmt_p(c['p_value'])}, 95% boot CI [{c['ci_95_boot'][0]:+.5f}, {c['ci_95_boot'][1]:+.5f}])")
    a("")

    a("### E2. Heterogeneity (Subgroup H1 by Sport & Interactions)")
    a("")
    a("| Sport | N | $\\hat\\beta_2$ | Clustered SE | p-value | 95% CI | corr(x, z) |")
    a("|---|---:|---:|---:|---:|---|---:|")
    for lg, r in e2["subgroup_h1_by_league"].items():
        a(f"| {lg} | {r['n']} | {r['params']['z_blind']:.4f} | {r['se']['z_blind']:.4f} | {fmt_p(r['p_value']['z_blind'])} | [{r['ci_95']['z_blind'][0]:.4f}, {r['ci_95']['z_blind'][1]:.4f}] | {r['corr_xz']:.3f} |")
    a("")
    a(f"- Interaction $z \\times |x|$ (favorite strength): coef = {e2['interaction_favorite_strength']['params']['z_x_abs_x']:.4f} (SE = {e2['interaction_favorite_strength']['se']['z_x_abs_x']:.4f}, p = {fmt_p(e2['interaction_favorite_strength']['p_value']['z_x_abs_x'])})")
    a(f"- Interaction $z \\times \\text{{spread}}$: coef = {e2['interaction_spread']['params']['z_x_spread']:.4f} (SE = {e2['interaction_spread']['se']['z_x_spread']:.4f}, p = {fmt_p(e2['interaction_spread']['p_value']['z_x_spread'])})")
    a("")

    a(f"### E3. Lead Time (Common sample N = {e3['n_common']:,})")
    a("")
    a("| Lead Time | Market BS | M1 BLIND BS | DM Diff (BS) | DM p | $\\hat\\beta_2$ | Clustered SE | p-value |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|")
    for lbl in ["T-27h", "T-15h", "T-5h"]:
        r1 = e3["common_sample"][lbl]["h1"]
        r2 = e3["common_sample"][lbl]["h2_blind"]["brier"]
        a(f"| {lbl} | {r2['mean_market']:.5f} | {r2['mean_llm']:.5f} | {r2['mean']:+.5f} | {fmt_p(r2['p_value'])} | {r1['params']['z_blind']:.4f} | {r1['se']['z_blind']:.4f} | {fmt_p(r1['p_value']['z_blind'])} |")
    a("")

    a("### E4. Test–Retest Noise (4 BLIND Draws on 10% Subsample)")
    a("")
    for mk, r in e4.items():
        if not isinstance(r, dict) or "icc_1_1_logit" not in r:
            continue
        a(f"- **{mk}** ($N = {r['n_retest_games']}$ games): ICC(1,1) on $z$ = **{r['icc_1_1_logit']:.4f}** (within-game SD: {r['within_game_sd_logit']:.4f} logit / {r['within_game_sd_prob']:.4f} prob). Single draw BS = {r['single_draw']['brier']:.5f} → 4-draw prob avg BS = {r['avg_4_prob']['brier']:.5f} (diff = {r['avg_4_prob']['dm_brier_vs_single']['mean']:+.5f}, p = {fmt_p(r['avg_4_prob']['dm_brier_vs_single']['p_value'])}); 4-draw logit avg BS = {r['avg_4_logit']['brier']:.5f} (diff = {r['avg_4_logit']['dm_brier_vs_single']['mean']:+.5f}, p = {fmt_p(r['avg_4_logit']['dm_brier_vs_single']['p_value'])}).")
    a("")

    a("### E5. Second Model (M2: Qwen3.8-Max) and M1+M2 Log-Odds Ensemble")
    a("")
    if "M2" in e5:
        m2h1 = e5["M2"]["h1"]
        m2h2 = e5["M2"]["h2"]
        m2h3 = e5["M2"]["h3"]
        ens1 = e5["Ensemble_M1_M2"]["h1"]
        ens2 = e5["Ensemble_M1_M2"]["h2"]
        a(f"- **M2 H1:** $\\hat\\beta_2 = {m2h1['params']['z_blind']:.4f}$ (SE = {m2h1['se']['z_blind']:.4f}, p = {fmt_p(m2h1['p_value']['z_blind'])}, 95% CI [{m2h1['ci_95']['z_blind'][0]:.4f}, {m2h1['ci_95']['z_blind'][1]:.4f}]), corr(x, z) = {m2h1['corr_xz']:.4f}, LODO-CV LS diff = {m2h1['lodo_cv']['ls_diff_b_minus_a']['mean']:+.5f} (p = {fmt_p(m2h1['lodo_cv']['ls_diff_b_minus_a']['p_value'])})")
        a(f"- **M2 H2:** BLIND BS = {m2h2['blind']['brier']['mean_llm']:.5f} (diff {m2h2['blind']['brier']['mean']:+.5f}, p_Holm = {fmt_p(m2h2['blind']['brier']['p_holm'])}); MARKET BS = {m2h2['market']['brier']['mean_llm']:.5f} (diff {m2h2['market']['brier']['mean']:+.5f}, p_Holm = {fmt_p(m2h2['market']['brier']['p_holm'])})")
        a(f"- **M2 H3 (Anchoring):** $w_{{\\text{{LLM}}}} = {m2h3['w_llm']:.4f}$, copying rate ($|p^M - q| \\le 0.01$) = {100*m2h3['descriptive']['copying_rate_le_001']:.1f}%")
        a(f"- **M1+M2 Ensemble** (corr($z_{{M1}}, z_{{M2}}$) = {e5['Ensemble_M1_M2']['corr_z_M1_M2']:.4f}): $\\hat\\beta_2 = {ens1['params']['z_blind']:.4f}$ (SE = {ens1['se']['z_blind']:.4f}, p = {fmt_p(ens1['p_value']['z_blind'])}, 95% CI [{ens1['ci_95']['z_blind'][0]:.4f}, {ens1['ci_95']['z_blind'][1]:.4f}]); BLIND BS = {ens2['blind']['brier']['mean_llm']:.5f} (diff {ens2['blind']['brier']['mean']:+.5f}); MARKET BS = {ens2['market']['brier']['mean_llm']:.5f} (diff {ens2['market']['brier']['mean']:+.5f})")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run full statistical analysis per analysis_plan.md")
    parser.add_argument("--data-dir", default="data", help="Directory containing exported CSVs and JSONL files")
    parser.add_argument("--outcomes", choices=["real", "permuted"], default="real", help="Which exported dataset to analyze")
    parser.add_argument("--sample", choices=["A", "B", "all"], default="A", help="Sample window to analyze (default: A)")
    parser.add_argument("--out-dir", default="results", help="Output directory for JSON, Markdown report, and figures")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating PNG figures")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_plots:
        fig_dir.mkdir(parents=True, exist_ok=True)

    df, long_df, flow = load_data(data_dir, args.outcomes, args.sample)
    print(f"Loaded {len(df):,} games ({args.outcomes} outcomes, Sample {args.sample}, {df['date'].nunique()} dates).")

    print("Running descriptives & missingness...")
    descriptives = compute_descriptives(df, flow)

    print("Running H1 (Primary encompassing regression + LODO-CV + power)...")
    m1_blind_df = df[valid_mask(df, "M1", "blind")].copy()
    h1 = run_h1(m1_blind_df, run_cv=True, run_wcb=False)

    print("Running H2 (Paired Diebold-Mariano tests, Holm-adjusted)...")
    h2 = run_h2(df, model_key="M1")

    print("Running H3 (Anchoring regression + 2,000 cluster bootstraps)...")
    h3 = run_h3(df, model_key="M1", n_boot=2000, seed=SEED)

    print("Running H4 (CORP Murphy decomposition + 2,000 cluster bootstraps + binned ECE)...")
    h4 = run_h4(df, model_key="M1", n_boot=2000, seed=SEED)

    print("Running H5 (Market calibration + LODO-CV recalibrated market)...")
    h5 = run_h5(df)

    print("Running Robustness checks (§8, incl. 9,999 score wild cluster bootstraps)...")
    rob = run_robustness(df, h1)

    print("Running Exploratory analyses E1-E5 (§9)...")
    e1 = run_e1_betting(df, model_key="M1", n_boot=2000, seed=SEED)
    e2 = run_e2_heterogeneity(df)
    e3 = run_e3_lead_time(df)
    e4 = run_e4_retest(df, long_df)
    e5 = run_e5_second_model_and_ensemble(df)

    results = {
        "meta": {
            "outcomes_mode": args.outcomes,
            "sample": args.sample,
            "seed": SEED,
        },
        "descriptives": descriptives,
        "H1_primary": h1,
        "H2_accuracy": h2,
        "H3_anchoring": h3,
        "H4_calibration_murphy": h4,
        "H5_market_calibration": h5,
        "robustness": rob,
        "E1_betting": e1,
        "E2_heterogeneity": e2,
        "E3_lead_time": e3,
        "E4_retest": e4,
        "E5_second_model_and_ensemble": e5,
    }

    json_path = out_dir / "results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    md_path = out_dir / "results_summary.md"
    write_markdown_report(results, md_path)

    if not args.no_plots:
        print("Generating presentation figures...")
        set_plot_style()
        plot_fig1_corp_reliability(df, h4, fig_dir)
        plot_fig2_lead_time(e3, fig_dir)
        plot_fig3_anchoring(df, h3, fig_dir)
        plot_fig4_scores_comparison(h2, h5, e5, fig_dir)
        plot_fig5_robustness_and_heterogeneity(h1, rob, e2, e5, fig_dir)
        plot_fig6_betting_comparison(e1, fig_dir)

    print(f"\nDone! Wrote:")
    print(f"  - {md_path}")
    print(f"  - {json_path}")
    if not args.no_plots:
        print(f"  - {fig_dir}/fig1..fig6.png")


if __name__ == "__main__":
    main()
