"""Spectral-tempered infinitesimal dynamic SuSiE fine-mapping solver."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import minimize

from . import _native
from ._spectral import (
    SpectralLD,
    active_spectral_mask,
    apply_isolated_ld_variance,
    logsumexp_1d,
    pool_nullspace_energy,
    prepare_spectral_ld,
    sigmoid,
    softmax_1d,
    spectral_variance,
    validate_optional_n,
    validate_runtime_args,
    validate_z_R,
)
from ._types import FineMapResult

_CHI2_1_MEDIAN = 0.454936423119572


def _ser_step(
    a: np.ndarray,
    c: np.ndarray,
    log_pi: np.ndarray,
    use_native: bool = True,
    n_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Exact empirical-Bayes single-effect regression in precision-weighted coordinates.

    Returns (alpha, mu, mu2, lbf_var, lbf_model, V_opt).
    """
    p = a.shape[0]
    a_safe = np.maximum(a, 0.0)
    pos = (a_safe > 1e-12) & np.isfinite(log_pi) & (log_pi > -1e9)
    if not np.any(pos):
        alpha = softmax_1d(log_pi)
        zeros = np.zeros(p, dtype=np.float64)
        return alpha, zeros, zeros, zeros, 0.0, 0.0

    # Data-driven upper scale for prior variance V from sufficient statistics
    z2_eff = np.zeros(p, dtype=np.float64)
    z2_eff[pos] = (c[pos] * c[pos]) / a_safe[pos]
    v_mle = np.zeros(p, dtype=np.float64)
    v_mle[pos] = np.maximum(0.0, z2_eff[pos] - 1.0) / a_safe[pos]
    v_max = float(np.max(v_mle))
    if v_max <= 1e-12:
        alpha = softmax_1d(log_pi)
        zeros = np.zeros(p, dtype=np.float64)
        return alpha, zeros, zeros, zeros, 0.0, 0.0

    v_hi = max(v_max * 4.0, 1.0 / max(float(np.min(a_safe[pos])), 1e-6))
    v_lo = max(1e-6, v_hi * 1e-8)

    # Coarse log-grid over V > 0
    v_grid = np.geomspace(v_lo, v_hi, 25)
    ap = a_safe[pos][None, :]      # (1, m)
    z2p = z2_eff[pos][None, :]     # (1, m)
    lp = log_pi[pos][None, :]      # (1, m)
    lp_norm = logsumexp_1d(lp[0])
    obj_g = _native.ser_grid(a_safe[pos], z2_eff[pos], log_pi[pos], v_grid, lp_norm, n_threads) if use_native else None
    if obj_g is None:
        av = v_grid[:, None] * ap
        shifted = lp + 0.5 * (-np.log1p(av) + z2p * (av / (1.0 + av)))
        mx = np.max(shifted, axis=1, keepdims=True)
        obj_g = (mx[:, 0] + np.log(np.sum(np.exp(shifted - mx), axis=1))) - lp_norm
    best_i = int(np.argmax(obj_g))
    best_obj = float(obj_g[best_i])
    best_v = float(v_grid[best_i])

    # Fine local log-grid refinement around best_v
    lo_i = max(0, best_i - 1)
    hi_i = min(len(v_grid) - 1, best_i + 1)
    v_fine = np.geomspace(float(v_grid[lo_i]), float(v_grid[hi_i]), 13)
    obj_f = _native.ser_grid(a_safe[pos], z2_eff[pos], log_pi[pos], v_fine, lp_norm, n_threads) if use_native else None
    if obj_f is None:
        av_f = v_fine[:, None] * ap
        lbf_f = 0.5 * (-np.log1p(av_f) + z2p * (av_f / (1.0 + av_f)))
        sh_f = lp + lbf_f
        mx_f = np.max(sh_f, axis=1, keepdims=True)
        obj_f = (mx_f[:, 0] + np.log(np.sum(np.exp(sh_f - mx_f), axis=1))) - lp_norm
    bf_i = int(np.argmax(obj_f))
    if float(obj_f[bf_i]) > best_obj:
        best_obj = float(obj_f[bf_i])
        best_v = float(v_fine[bf_i])

    # Compare against null V = 0 (lbf = 0)
    if best_obj <= 1e-10 or best_v <= 0.0:
        alpha = softmax_1d(log_pi)
        zeros = np.zeros(p, dtype=np.float64)
        return alpha, zeros, zeros, zeros, 0.0, 0.0

    av_opt = a_safe * best_v
    lbf_var = np.zeros(p, dtype=np.float64)
    lbf_var[pos] = 0.5 * (
        -np.log1p(av_opt[pos]) + z2_eff[pos] * (av_opt[pos] / (1.0 + av_opt[pos]))
    )
    post_var = np.zeros(p, dtype=np.float64)
    post_var[pos] = best_v / (1.0 + av_opt[pos])
    mu = post_var * c
    mu2 = mu * mu + post_var

    logit = np.where(pos, log_pi + lbf_var, -np.inf)
    alpha = softmax_1d(logit)
    lbf_model = logsumexp_1d(logit) - logsumexp_1d(np.where(pos, log_pi, -np.inf))
    return alpha, mu, mu2, lbf_var, float(lbf_model), float(best_v)


def _estimate_noise_params(
    lam: np.ndarray,
    q: np.ndarray,
    allow_tau: bool = True,
    robust_sigma: bool = False,
    is_isolated: np.ndarray | None = None,
    lam_min_raw: float = 0.0,
    use_native: bool = True,
    n_threads: int = 1,
) -> tuple[float, float, float]:
    """Exact profile marginal-likelihood MLE for (sigma2, s, tau2) with sigma2 >= 1."""
    p = lam.shape[0]
    if p <= 1:
        s2 = max(1.0, float(q[0])) if p == 1 else 1.0
        return s2, 0.0, 0.0

    lam_pool, q_pool, has_null_energy = pool_nullspace_energy(lam, q, lam_min_raw=lam_min_raw, is_isolated=is_isolated)
    active = active_spectral_mask(lam_pool, q_pool, lam_min_raw=lam_min_raw, is_isolated=is_isolated)
    if int(np.sum(active)) == 0:
        return 1.0, 0.0, 0.0
    la = lam_pool[active]
    qa = q_pool[active]
    la2 = la * la
    pos_in_act = la > 0.0
    null_in_act = ~pos_in_act
    n_pos = int(np.sum(pos_in_act))
    n_null = int(np.sum(null_in_act))
    m_tot = float(la.shape[0])
    la_r = la[pos_in_act] if n_pos > 0 else la
    qa_r = qa[pos_in_act] if n_pos > 0 else qa
    la2_r = la_r * la_r
    q0_bar = float(np.mean(qa[null_in_act])) if n_null > 0 else 0.0

    def eval_grid(s_vals: np.ndarray, g_vals: np.ndarray) -> tuple[float, float, float, float]:
        if robust_sigma:
            s3 = s_vals[:, None, None]
            g3 = g_vals[None, :, None]
            gk = np.maximum((1.0 - s3) * la_r[None, None, :] + s3 + g3 * la2_r[None, None, :], 1e-12)
            rk = qa_r[None, None, :] / gk
            ratio = np.median(rk, axis=2) / _CHI2_1_MEDIAN
            s2_floor = 1.0 / np.maximum(1e-3, 1.0 - s3[:, :, 0])
            s2 = np.maximum(s2_floor, ratio)
            if n_pos > 0:
                sum_pos = (
                    np.sum(np.log(gk), axis=2)
                    + float(n_pos) * np.log(s2)
                    + 4.0 * np.sum(np.log1p(rk / (3.0 * s2[:, :, None])), axis=2)
                )
            else:
                sum_pos = np.zeros_like(s2)
            if n_null > 0:
                # ker(R) carries zero sparse signal (R u_k = 0), so its exact distribution is Gaussian N(0, s2 * s)
                a0 = np.maximum(s2 * s_vals[:, None], 1e-12)
                sum_null = float(n_null) * (np.log(a0) + q0_bar / a0)
            else:
                sum_null = 0.0
            nll = (sum_pos + sum_null) / m_tot
        else:
            nat = _native.spectral_grid_gauss(la, qa, s_vals, g_vals, n_threads) if use_native else None
            if nat is not None:
                s2, nll = nat
            else:
                s3 = s_vals[:, None, None]
                g3 = g_vals[None, :, None]
                gk = np.maximum((1.0 - s3) * la[None, None, :] + s3 + g3 * la2[None, None, :], 1e-12)
                ratio = np.mean(qa[None, None, :] / gk, axis=2)
                s2 = np.maximum(1.0 / np.maximum(1e-3, 1.0 - s3[:, :, 0]), ratio)
                nll = np.mean(np.log(gk), axis=2) + np.log(s2) + ratio / s2
        flat_idx = int(np.argmin(nll))
        si, gi = divmod(flat_idx, len(g_vals))
        return (
            float(s2[si, gi]),
            float(s_vals[si]),
            float(g_vals[gi]),
            float(nll[si, gi]),
        )

    s_coarse = np.concatenate(([1e-5], np.geomspace(3e-5, 0.5, 11), [0.8, 0.99]))
    if allow_tau:
        g_coarse = np.concatenate(([0.0], np.geomspace(1e-5, 1e2, 11)))
    else:
        g_coarse = np.array([0.0], dtype=np.float64)

    s2_b, s_b, g_b, nll_b = eval_grid(s_coarse, g_coarse)

    # Fine zoom around coarse optimum
    si = int(np.argmin(np.abs(s_coarse - s_b)))
    s_lo = float(s_coarse[max(0, si - 1)])
    s_hi = float(s_coarse[min(len(s_coarse) - 1, si + 1)])
    s_fine = np.geomspace(max(1e-6, s_lo), min(0.999, s_hi), 9)

    if allow_tau:
        gi = int(np.argmin(np.abs(g_coarse - g_b)))
        if gi == 0:
            g_fine = np.concatenate(([0.0], np.geomspace(1e-7, float(g_coarse[1]), 6)))
        else:
            g_lo = max(1e-7, float(g_coarse[gi - 1]))
            g_hi = float(g_coarse[min(len(g_coarse) - 1, gi + 1)]) * (4.0 if gi == len(g_coarse) - 1 else 1.0)
            g_fine = np.geomspace(g_lo, g_hi, 7)
    else:
        g_fine = np.array([0.0], dtype=np.float64)

    s2_f, s_f, g_f, nll_f = eval_grid(s_fine, g_fine)
    if nll_f < nll_b:
        s2_b, s_b, g_b = s2_f, s_f, g_f

    # has_null_energy already computed rotation-invariantly above
    s_out = 0.0 if (s_b <= 2e-5 and not has_null_energy) else float(np.clip(s_b, 1e-5 if has_null_energy else 0.0, 1.0))
    tau2_out = 0.0 if (not allow_tau or g_b <= 0.0) else float(s2_b * g_b)
    return float(s2_b), s_out, tau2_out




def _estimate_robust_s_loo(
    spec: SpectralLD,
    uz: np.ndarray,
    sigma2_gc: float,
) -> float:
    """Unique root s_rob where median tagged-SNP LOO chi2 equals median chi2_1 * sigma2_gc."""
    p = spec.lam.shape[0]
    if p <= 2:
        return 1e-2
    U, U2, lam = spec.U, spec.U2, spec.lam

    def med_ratio(s_val: float) -> float:
        d = sigma2_gc * ((1.0 - s_val) * lam + s_val)
        inv_d = 1.0 / np.maximum(d, 1e-10)
        p_diag = U2 @ inv_d
        # Restrict to variants with meaningful LD tagging (r^2_loo > 0.3)
        tagged = (p_diag * sigma2_gc) > 1.4
        if int(np.sum(tagged)) < max(5, p // 20):
            return 0.0
        pr = U @ (uz * inv_d)
        t2 = (pr[tagged] * pr[tagged]) / p_diag[tagged]
        return float(np.median(t2)) / _CHI2_1_MEDIAN

    s_min, s_max = 2e-3, 0.95
    if med_ratio(s_min) <= 1.05:
        return s_min
    if med_ratio(s_max) >= 1.05:
        return s_max

    lo, hi = math.log(s_min), math.log(s_max)
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        if med_ratio(math.exp(mid)) > 1.05:
            lo = mid
        else:
            hi = mid
    return float(math.exp(hi))


def _score_corruption_against(
    spec: SpectralLD,
    z_test: np.ndarray,
    ur_ref: np.ndarray,
    p_diag: np.ndarray,
    a_c: np.ndarray,
    inv_d: np.ndarray,
    z_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact 4-state (clean, flip, outlier, causal) posterior for z_test given ref field.

    If z_ref is provided, evaluates z_test_j against the LOO prediction built from z_ref_{-j}
    so already-repaired neighbors do not contaminate clean variants.
    Returns (flip_prob, outlier_prob, pred).
    """
    p = z_test.shape[0]
    U, lam = spec.U, spec.lam
    pr_ref = U @ (ur_ref * inv_d)
    r_diff_ref = pr_ref / p_diag
    base = z_test if z_ref is None else z_ref
    pred = base - r_diff_ref
    diff_test = z_test - pred

    # Exact LOO log-likelihood ratios relative to clean N(pred_j, 1 / p_diag_j)
    # State 1: symmetric allele flip z_test_j -> -z_test_j
    llr_flip = -2.0 * z_test * pred * p_diag

    # State 2: localized outlier spike eta_j ~ N(0, V_out)
    v_out = max(36.0, float(np.percentile(z_test * z_test, 99.0)))
    pv = p_diag * v_out
    pr_test = diff_test * p_diag
    llr_out = 0.5 * (-np.log1p(pv) + (pr_test * pr_test) * v_out / (1.0 + pv))

    # State 3: true causal effect beta_j ~ N(0, V_c) (protects genuine causal variants)
    c_c = U @ ((lam * inv_d) * ur_ref)
    if z_ref is not None:
        # Adjust c_c for single-SNP swap z_ref_j -> z_test_j: delta_c_j = (R P)_{jj} * (z_test_j - z_ref_j)
        rp_diag = spec.U2 @ (lam * inv_d)
        c_c = c_c + rp_diag * (z_test - z_ref)
    v_c = max(16.0, float(np.max((c_c * c_c) / np.maximum(a_c * a_c, 1e-12))))
    av = a_c * v_c
    llr_cau = 0.5 * (-np.log1p(av) + (c_c * c_c) * v_c / (1.0 + av))

    # Conservative symmetric empirical-Bayes priors (1-step update without cascades)
    pi_f = 0.002
    pi_o = 0.002
    pi_c = min(0.02, 2.0 / p)
    pi_0 = 1.0 - pi_f - pi_o - pi_c
    logits = np.stack(
        [
            np.full(p, math.log(max(pi_0, 1e-12))),
            math.log(max(pi_f, 1e-12)) + llr_flip,
            math.log(max(pi_o, 1e-12)) + llr_out,
            math.log(max(pi_c, 1e-12)) + llr_cau,
        ],
        axis=1,
    )
    mx = np.max(logits, axis=1, keepdims=True)
    ex = np.exp(logits - mx)
    probs = ex / np.sum(ex, axis=1, keepdims=True)
    log_cor = np.maximum(logits[:, 1], logits[:, 2])
    log_ok = np.maximum(logits[:, 0], logits[:, 3])
    cor_odds = log_cor - log_ok
    return probs[:, 1], probs[:, 2], pred, cor_odds


def _corruption_estep(
    spec: SpectralLD,
    z: np.ndarray,
    ur: np.ndarray,
    sigma2: float,
    s_rob: float,
    tau2: float,
    score_only: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sequential, tie-safe coordinate repair of localized allele flips and outlier spikes.

    Updates one SNP (or exact tied equivalence class) per step so a single flipped variant
    cannot trigger false-positive outlier cascades across its LD neighbors.
    Returns (z_eff, flip_prob, outlier_prob, zeros_placeholder).
    """
    p = z.shape[0]
    zeros = np.zeros(p, dtype=np.float64)
    if p <= 2:
        return z.copy(), zeros, zeros, zeros

    U, U2, lam = spec.U, spec.U2, spec.lam
    d = spectral_variance(lam, sigma2, max(s_rob, 2e-3), tau2)
    inv_d = 1.0 / d
    p_diag = np.maximum(U2 @ inv_d, 1e-12)
    a_c = np.maximum(U2 @ ((lam * lam) * inv_d), 1e-12)

    if score_only:
        fp, op, _, _ = _score_corruption_against(spec, z, ur, p_diag, a_c, inv_d)
        return z.copy(), fp, op, zeros

    z_eff = z.copy()
    ur_cur = ur.copy()
    repaired = np.zeros(p, dtype=bool)
    max_repairs = max(1, p // 5)

    # Require genuine LD tagging (1 / (p_diag * sigma2) < 0.7) to repair
    tagged = (p_diag * max(1.0, sigma2)) > 1.4

    for _ in range(max_repairs):
        fp, op, pred, cor_odds = _score_corruption_against(spec, z_eff, ur_cur, p_diag, a_c, inv_d)
        score = np.where((~repaired) & tagged & ((fp + op) >= 0.5), cor_odds, -np.inf)
        best = float(np.max(score))
        if not np.isfinite(best) or best <= 0.0:
            break
        # Handle exact ties simultaneously (preserves exact permutation/collinear symmetry)
        ties = np.where(score >= best - 1e-7 * max(1.0, abs(best)))[0]
        for j in ties:
            if len(ties) > 1:
                coup = float(np.sum(np.abs(spec.R[j, ties]))) - 1.0
                damp = 1.0 / (1.0 + max(0.0, coup))
            else:
                damp = 1.0
            if fp[j] >= op[j]:
                target_j = -z_eff[j]
            else:
                target_j = pred[j]
            delta_j = damp * (target_j - z_eff[j])
            z_eff[j] += delta_j
            ur_cur += U[j] * delta_j
            repaired[j] = True

    # Score original z against the clean repaired neighborhood (calibrated, cascade-free)
    fp_out, op_out, _, _ = _score_corruption_against(
        spec, z, ur_cur, p_diag, a_c, inv_d, z_ref=z_eff
    )
    return z_eff, np.clip(fp_out, 0.0, 1.0), np.clip(op_out, 0.0, 1.0), zeros


def _sparse_ut_matvec(U: np.ndarray, alpha: np.ndarray, vals: np.ndarray) -> np.ndarray:
    """Compute U.T @ (alpha * vals) using exact non-negligible support when sparse."""
    p = alpha.shape[0]
    nz = np.flatnonzero(alpha > 1e-12)
    if nz.size == 0:
        return np.zeros(U.shape[1], dtype=np.float64)
    if nz.size == 1:
        j = int(nz[0])
        return U[j] * float(alpha[j] * vals[j])
    if nz.size < (p >> 2):
        return (alpha[nz] * vals[nz]) @ U[nz]
    return (alpha * vals) @ U


def _compute_expected_spectral_energy(
    U: np.ndarray,
    U2: np.ndarray,
    lam: np.ndarray,
    uz: np.ndarray,
    alphas: list[np.ndarray],
    mus: list[np.ndarray],
    mu2s: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact variational E_q[(U^T (z - R b))_k^2] and spectral residual ur."""
    p = lam.shape[0]
    ub_sum = np.zeros(p, dtype=np.float64)
    var_sum = np.zeros(p, dtype=np.float64)
    for alpha, mu, mu2 in zip(alphas, mus, mu2s):
        nz = np.flatnonzero(alpha > 1e-12)
        if nz.size == 0:
            continue
        if nz.size == 1:
            j = int(nz[0])
            aj = float(alpha[j])
            mj = float(mu[j])
            ub_l = U[j] * (aj * mj)
            eb2_l = U2[j] * (aj * float(mu2[j]))
        elif nz.size < (p >> 2):
            an = alpha[nz]
            ub_l = (an * mu[nz]) @ U[nz]
            eb2_l = (an * mu2[nz]) @ U2[nz]
        else:
            ub_l = (alpha * mu) @ U
            eb2_l = (alpha * mu2) @ U2
        ub_sum += ub_l
        var_sum += np.maximum(0.0, eb2_l - ub_l * ub_l)
    ur = uz - lam * ub_sum
    q = ur * ur + (lam * lam) * var_sum
    return q, ur


def _extract_credible_sets(
    R: np.ndarray,
    alphas: list[np.ndarray],
    lbfs: list[float],
    vs: list[float],
    q_active: list[float],
    coverage: float,
    lbf_min: float,
) -> list[dict[str, Any]]:
    """Build purity-filtered, deduplicated credible sets from active SER components."""
    css: list[dict[str, Any]] = []
    seen_sets: list[set[int]] = []
    p = R.shape[0]
    min_purity = 0.5

    for l_idx, (alpha, lbf, v_l, qa) in enumerate(zip(alphas, lbfs, vs, q_active)):
        if v_l <= 0.0 or lbf < lbf_min or qa < 0.5:
            continue
        order = np.argsort(-alpha, kind="mergesort")
        csum = np.cumsum(alpha[order])
        k = int(np.searchsorted(csum, coverage, side="left")) + 1
        k = min(k, p)
        # Include exact ties at the boundary for exact collinear/permutation symmetry
        if k < p:
            thresh = alpha[order[k - 1]]
            while k < p and (thresh - alpha[order[k]]) <= 1e-8:
                k += 1
        idx = sorted(int(i) for i in order[:k])
        cov_actual = float(np.sum(alpha[idx]))
        if len(idx) == 1:
            min_r = 1.0
            med_r = 1.0
            mean_r2 = 1.0
        else:
            sub = np.abs(R[np.ix_(idx, idx)])
            min_r = float(np.min(sub))
            tri = sub[np.triu_indices(len(idx), k=1)]
            med_r = float(np.median(tri))
            mean_r2 = float(np.mean(tri * tri))
        if min_r < min_purity:
            continue
        # Deduplicate substantially overlapping credible sets (keep stronger lbf)
        iset = set(idx)
        dup_of = -1
        for ci, prev in enumerate(seen_sets):
            inter = len(iset & prev)
            if inter > 0 and inter >= 0.5 * min(len(iset), len(prev)):
                dup_of = ci
                break
        entry = {
            "component": int(l_idx),
            "indices": idx,
            "coverage": cov_actual,
            "requested_coverage": float(coverage),
            "min_abs_corr": min_r,
            "median_abs_corr": med_r,
            "mean_r2": mean_r2,
            "lbf": float(lbf),
            "posterior_active": float(qa),
            "size": int(len(idx)),
        }
        if dup_of >= 0:
            if lbf > css[dup_of]["lbf"]:
                css[dup_of] = entry
                seen_sets[dup_of] = iset
        else:
            css.append(entry)
            seen_sets.append(iset)

    css.sort(key=lambda d: (-d["lbf"], d["indices"][0]))
    return css


def _gauss_mle_ll(lam: np.ndarray, q: np.ndarray, active: np.ndarray, is_isolated: np.ndarray | None = None, lam_min_raw: float = 0.0, use_native: bool = True, n_threads: int = 1) -> tuple[float, float, float, float]:
    """Return exact Gaussian profile log-likelihood (up to additive const) and (sigma2, s, tau2)."""
    s2, s, t2 = _estimate_noise_params(lam, q, allow_tau=True, robust_sigma=False, is_isolated=is_isolated, lam_min_raw=lam_min_raw, use_native=use_native, n_threads=n_threads)
    d = spectral_variance(lam[active], s2, max(s, 1e-5), t2)
    ll = -0.5 * float(np.sum(np.log(d) + np.maximum(q[active], 0.0) / d))
    return ll, s2, s, t2


def _clean_z_bayesian(
    spec: SpectralLD,
    z: np.ndarray,
    uz_raw: np.ndarray,
    use_native: bool = True,
    n_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Exact Bayesian model-averaged sequential repair of localized flips and outlier spikes.

    Compares the repaired model (with exact observed-data Jacobian and per-SNP localization
    prior) against the unrepaired global LD-mismatch model via exact Gaussian profile ML.
    """
    p = z.shape[0]
    lam = spec.lam
    q_raw = uz_raw * uz_raw

    s2_0, _, _ = _estimate_noise_params(lam, q_raw, allow_tau=False, robust_sigma=True, is_isolated=spec.is_isolated, lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=n_threads)
    sr_0 = _estimate_robust_s_loo(spec, uz_raw, s2_0)
    z_c1, fp1, op1, _ = _corruption_estep(spec, z, uz_raw, s2_0, sr_0, 0.0)
    uz_c1 = spec.U.T @ z_c1

    # Evaluate a second sequential pass whenever pass 1 modified at least one entry;
    # exact-Jacobian log_BF below selects strictly between pass 1 and pass 2.
    cands = [(z_c1, fp1, op1, uz_c1, sr_0, s2_0)]
    if float(np.max(np.abs(z_c1 - z))) > 1e-8:
        s2_1, _, _ = _estimate_noise_params(lam, uz_c1 * uz_c1, allow_tau=False, robust_sigma=True, is_isolated=spec.is_isolated, lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=n_threads)
        sr_1 = _estimate_robust_s_loo(spec, uz_c1, s2_1)
        z_c2, _, _, _ = _corruption_estep(spec, z_c1, uz_c1, s2_1, sr_1, 0.0)
        uz_c2 = spec.U.T @ z_c2
        # Score original z against final repaired field z_c2
        d2 = spectral_variance(lam, s2_1, max(sr_1, 2e-3), 0.0)
        inv_d2 = 1.0 / d2
        pd2 = np.maximum(spec.U2 @ inv_d2, 1e-12)
        ac2 = np.maximum(spec.U2 @ ((lam * lam) * inv_d2), 1e-12)
        fp2, op2, _, _ = _score_corruption_against(spec, z, uz_c2, pd2, ac2, inv_d2, z_ref=z_c2)
        cands.append((z_c2, np.clip(fp2, 0.0, 1.0), np.clip(op2, 0.0, 1.0), uz_c2, sr_1, s2_1))

    best_bf = -np.inf
    best_tuple = (z_c1, fp1, op1, sr_0, s2_0)
    v_out = max(36.0, float(np.percentile(z * z, 99.0)))

    for z_c, fp, op, uz_c, sr, s2 in cands:
        is_f = fp > 0.5
        is_o = (op > 0.5) & (~is_f)
        kf = int(np.sum(is_f))
        ko = int(np.sum(is_o))
        if kf + ko == 0:
            bf = 0.0
        else:
            q_c = uz_c * uz_c
            active = active_spectral_mask(lam, q_raw, spec.lam_min_raw, is_isolated=spec.is_isolated) | active_spectral_mask(lam, q_c, spec.lam_min_raw, is_isolated=spec.is_isolated)
            ll0, _, _, _ = _gauss_mle_ll(lam, q_raw, active, spec.is_isolated, spec.lam_min_raw, use_native, n_threads)
            ll1, s2_m1, s_m1, t2_m1 = _gauss_mle_ll(lam, q_c, active, spec.is_isolated, spec.lam_min_raw, use_native, n_threads)
            jac = 0.0
            if ko > 0:
                d1 = spectral_variance(lam, s2_m1, max(s_m1, 2e-3), t2_m1)
                pd = np.maximum(spec.U2 @ (1.0 / d1), 1e-12)
                diff_o = z[is_o] - z_c[is_o]
                jac = float(
                    np.sum(
                        0.5 * np.log1p(pd[is_o] * v_out)
                        + 0.5 * (diff_o * diff_o) / (v_out + 1.0 / pd[is_o])
                    )
                )
            # Exact per-SNP selection prior matching pi_f = pi_o = 0.002 -> log(p * 500)
            pen = (kf + ko) * (math.log(max(2, p)) + math.log(500.0)) + jac
            bf = float(ll1 - ll0 - pen)
        if bf > best_bf:
            best_bf = bf
            best_tuple = (z_c, fp, op, sr, s2)

    z_cand, fp, op, sr_f, s2_f = best_tuple
    if best_bf == 0.0 and int(np.sum((fp > 0.5) | (op > 0.5))) == 0:
        return z.copy(), fp, op, sr_f, s2_f, 0.0
    w_rep = sigmoid(best_bf)
    z_use = (1.0 - w_rep) * z + w_rep * z_cand
    return (
        z_use,
        fp * w_rep,
        op * w_rep,
        sr_f,
        s2_f,
        best_bf,
    )


def _compute_exact_elbo(
    lam: np.ndarray,
    active_m: np.ndarray,
    q_spec: np.ndarray,
    d_vec: np.ndarray,
    neg_kls: list[float],
    vs: list[float],
    log_prior_odds: float,
) -> float:
    """Exact SuSiE-inf variational ELBO plus per-component sparsity prior."""
    if not np.any(active_m):
        return 0.0
    da = d_vec[active_m]
    qa = np.maximum(q_spec[active_m], 0.0)
    ell = -0.5 * float(np.sum(np.log(da) + qa / da))
    n_act = sum(1 for vl in vs if vl > 0.0)
    return ell + float(sum(neg_kls)) - float(n_act) * log_prior_odds


def _run_ibss_fit(
    spec: SpectralLD,
    uz: np.ndarray,
    lp_full: np.ndarray,
    lp_init: np.ndarray,
    sigma2_init: float,
    s_init: float,
    tau2_init: float,
    active_m: np.ndarray,

    log_prior_odds: float,
    lbf_enter: float,
    max_components: int,
    max_phase1: int | None = None,
    max_phase2: int = 60,
    lock_noise_phase1: bool = False,
    lock_noise_phase2: bool = False,
    use_native: bool = True,
    n_threads: int = 1,
) -> dict[str, Any]:
    """Run two-phase dynamic IBSS: greedy growth under lp_init, then joint refinement under lp_full."""
    U, U2, lam = spec.U, spec.U2, spec.lam
    sigma2 = float(sigma2_init)
    s_mis = float(s_init)
    tau2 = float(tau2_init)

    lam_max_loc = max(1e-12, float(np.max(lam)))
    tol_lam_loc = max(1e-6 * lam_max_loc, 4.0 * max(0.0, -spec.lam_min_raw))
    lam_clean = np.where((lam > tol_lam_loc) | spec.is_isolated, lam, 0.0)
    def spectral_ops(s2_v: float, sm_v: float, t2_v: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dv = spectral_variance(lam_clean, s2_v, sm_v, t2_v)
        dv = apply_isolated_ld_variance(spec, dv, lam_clean, uz, s2_v, sm_v)
        inv_d = 1.0 / dv
        av = U2 @ ((lam_clean * lam_clean) * inv_d)
        wv = lam_clean * inv_d
        return lam_clean, dv, av, wv

    alphas: list[np.ndarray] = []
    mus: list[np.ndarray] = []
    mu2s: list[np.ndarray] = []
    lbf_vars: list[np.ndarray] = []
    lbfs: list[float] = []
    vs: list[float] = []
    neg_kls: list[float] = []

    ur = uz.copy()
    lam_hat, d_vec, a_vec, w_vec = spectral_ops(sigma2, s_mis, tau2)
    n_iter = 0
    converged = False

    def ser_neg_kl(al: np.ndarray, mu: np.ndarray, mu2: np.ndarray, c_v: np.ndarray, lm: float, vl: float) -> float:
        if vl <= 0.0:
            return 0.0
        ell_diff = float(np.sum(al * (c_v * mu - 0.5 * a_vec * mu2)))
        return float(lm - ell_diff)

    p1_cap = max_components if max_phase1 is None else min(max_components, max_phase1)
    for _ in range(p1_cap):
        c_new = U @ (w_vec * ur)
        al, mu, mu2, lv, lm, vl = _ser_step(a_vec, c_new, lp_init, use_native=use_native, n_threads=n_threads)
        if vl <= 0.0 or lm <= lbf_enter:
            break
        alphas.append(al)
        mus.append(mu)
        mu2s.append(mu2)
        lbf_vars.append(lv)
        lbfs.append(lm)
        vs.append(vl)
        neg_kls.append(ser_neg_kl(al, mu, mu2, c_new, lm, vl))
        ur = ur - lam_hat * (_sparse_ut_matvec(U, al, mu))

        # Coordinate-ascent sweep over existing components (every 2nd step beyond 6; Phase 2 converges all)
        if len(alphas) <= 6 or (len(alphas) % 2 == 0):
          for l_idx in range(len(alphas)):
              ur_l = ur + lam_hat * (_sparse_ut_matvec(U, alphas[l_idx], mus[l_idx]))
              c_l = U @ (w_vec * ur_l)
              al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(a_vec, c_l, lp_init, use_native=use_native, n_threads=n_threads)
              alphas[l_idx], mus[l_idx], mu2s[l_idx] = al_n, mu_n, mu2_n
              lbf_vars[l_idx], lbfs[l_idx], vs[l_idx] = lv_n, lm_n, vl_n
              neg_kls[l_idx] = ser_neg_kl(al_n, mu_n, mu2_n, c_l, lm_n, vl_n)
              ur = ur_l - lam_hat * (_sparse_ut_matvec(U, al_n, mu_n))
        n_iter += 1
        if not lock_noise_phase1:
            q_spec, ur = _compute_expected_spectral_energy(U, U2, lam_hat, uz, alphas, mus, mu2s)
            sigma2, s_mis, tau2 = _estimate_noise_params(lam, q_spec, allow_tau=False, robust_sigma=True, is_isolated=spec.is_isolated, lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=n_threads)
            lam_hat, d_vec, a_vec, w_vec = spectral_ops(sigma2, s_mis, tau2)
            _, ur = _compute_expected_spectral_energy(U, U2, lam_hat, uz, alphas, mus, mu2s)

    # Phase 2: joint IBSS + exact spectral noise EM under unmasked lp_full
    for _ in range(max_phase2):
        n_iter += 1
        max_diff = 0.0
        for l_idx in range(len(alphas)):
            ur_l = ur + lam_hat * (_sparse_ut_matvec(U, alphas[l_idx], mus[l_idx]))
            c_l = U @ (w_vec * ur_l)
            al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(a_vec, c_l, lp_full, use_native=use_native, n_threads=n_threads)
            diff = float(np.max(np.abs(al_n - alphas[l_idx])))
            if diff > max_diff:
                max_diff = diff
            alphas[l_idx], mus[l_idx], mu2s[l_idx] = al_n, mu_n, mu2_n
            lbf_vars[l_idx], lbfs[l_idx], vs[l_idx] = lv_n, lm_n, vl_n
            neg_kls[l_idx] = ser_neg_kl(al_n, mu_n, mu2_n, c_l, lm_n, vl_n)
            ur = ur_l - lam_hat * (_sparse_ut_matvec(U, al_n, mu_n))

        # Prune dead components
        keep = [i for i, vl in enumerate(vs) if vl > 0.0 and lbfs[i] > 1e-6]
        if len(keep) < len(alphas):
            alphas = [alphas[i] for i in keep]
            mus = [mus[i] for i in keep]
            mu2s = [mu2s[i] for i in keep]
            lbf_vars = [lbf_vars[i] for i in keep]
            lbfs = [lbfs[i] for i in keep]
            vs = [vs[i] for i in keep]
            neg_kls = [neg_kls[i] for i in keep]
            max_diff = max(max_diff, 1e-2)

        if not lock_noise_phase2:
            q_spec, ur = _compute_expected_spectral_energy(U, U2, lam_hat, uz, alphas, mus, mu2s)
            s2_n, sm_n, t2_n = _estimate_noise_params(lam, q_spec, allow_tau=True, robust_sigma=False, is_isolated=spec.is_isolated, lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=n_threads)
            noise_diff = (
                abs(s2_n - sigma2) / max(1.0, sigma2)
                + abs(sm_n - s_mis)
                + abs(t2_n - tau2) / max(1.0, tau2)
            )
            sigma2, s_mis, tau2 = s2_n, sm_n, t2_n
            lam_hat, d_vec, a_vec, w_vec = spectral_ops(sigma2, s_mis, tau2)
            _, ur = _compute_expected_spectral_energy(U, U2, lam_hat, uz, alphas, mus, mu2s)
        else:
            noise_diff = 0.0

        if max_diff < 1e-4 and noise_diff < 1e-3:
            if len(alphas) < max_components:
                c_new = U @ (w_vec * ur)
                al, mu, mu2, lv, lm, vl = _ser_step(a_vec, c_new, lp_full, use_native=use_native, n_threads=n_threads)
                if vl > 0.0 and lm > log_prior_odds:
                    alphas.append(al)
                    mus.append(mu)
                    mu2s.append(mu2)
                    lbf_vars.append(lv)
                    lbfs.append(lm)
                    vs.append(vl)
                    neg_kls.append(ser_neg_kl(al, mu, mu2, c_new, lm, vl))
                    ur = ur - lam_hat * (_sparse_ut_matvec(U, al, mu))
                    continue
            converged = True
            break

    q_final, ur_final = _compute_expected_spectral_energy(U, U2, lam_hat, uz, alphas, mus, mu2s)
    # Recompute exact neg_kls at converged (a_vec, ur_final) for strict ELBO comparability
    exact_nkls: list[float] = []
    for l_idx in range(len(alphas)):
        if vs[l_idx] <= 0.0:
            exact_nkls.append(0.0)
            continue
        ur_l = ur_final + lam_hat * (_sparse_ut_matvec(U, alphas[l_idx], mus[l_idx]))
        c_l = U @ (w_vec * ur_l)
        exact_nkls.append(ser_neg_kl(alphas[l_idx], mus[l_idx], mu2s[l_idx], c_l, lbfs[l_idx], vs[l_idx]))

    elbo = _compute_exact_elbo(lam, active_m, q_final, d_vec, exact_nkls, vs, log_prior_odds)
    return {
        "alphas": alphas,
        "mus": mus,
        "mu2s": mu2s,
        "lbf_vars": lbf_vars,
        "lbfs": lbfs,
        "vs": vs,
        "sigma2": sigma2,
        "s_mis": s_mis,
        "tau2": tau2,
        "elbo": elbo,
        "converged": converged,
        "n_iter": n_iter,
    }


def _solve_single_locus(
    z_in: np.ndarray,
    R_in: np.ndarray,
    log_pi: np.ndarray | None = None,
    coverage: float = 0.95,
    n: float | None = None,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
) -> FineMapResult:
    """Core single-locus dynamic spectral-tempered SuSiE-inf solver."""
    device, be, nt = validate_runtime_args(device, backend, n_threads)
    use_native = (be != "numpy")
    n = validate_optional_n(n)
    z, R_raw = validate_z_R(z_in, R_in)
    p = z.shape[0]
    spec = prepare_spectral_ld(R_raw, device=device)
    U, U2, lam = spec.U, spec.U2, spec.lam

    if log_pi is None:
        lp = np.full(p, -math.log(p), dtype=np.float64)
    else:
        lp = np.asarray(log_pi, dtype=np.float64).copy()
        if lp.shape != (p,):
            raise ValueError(f"log_pi shape {lp.shape} != ({p},)")
        lp = lp - logsumexp_1d(lp)
    prior_weights = softmax_1d(lp)

    # Data-driven multiplicity-calibrated component prior: p_comp = 1 / (2 + m_eff)
    log_prior_odds = math.log(1.0 + max(1.0, spec.m_eff))
    lbf_enter = 0.5

    if p == 1 or float(np.max(np.abs(z))) <= 1e-12:
        if p == 1 and abs(z[0]) > 1e-12:
            al, mu, mu2, lbf_v, lbf_m, v1 = _ser_step(np.array([1.0]), z.copy(), lp, use_native=use_native, n_threads=nt)
            qa = sigmoid(lbf_m - log_prior_odds)
            pip = np.array([qa * al[0]], dtype=np.float64)
            css = _extract_credible_sets(spec.R, [al], [lbf_m], [v1], [qa], coverage, log_prior_odds)
            return FineMapResult(
                pip=pip, alpha=al[None, :], mu=mu[None, :], mu2=mu2[None, :],
                lbf=np.array([lbf_m]), lbf_variable=lbf_v[None, :], credible_sets=css,
                prior_weights=prior_weights, beta_mean=al * mu * qa,
                sigma2=1.0, s_mismatch=0.0, tau2_inf=0.0,
                outlier_prob=np.zeros(1), flip_prob=np.zeros(1),
                elbo=float(lbf_m), converged=True, n_iter=1,
                diagnostics={"m_eff": 1.0, "n_active": 1 if v1 > 0 else 0, "lam_min_raw": spec.lam_min_raw},
            )
        return FineMapResult(
            pip=np.zeros(p, dtype=np.float64),
            alpha=np.zeros((0, p), dtype=np.float64), mu=np.zeros((0, p), dtype=np.float64),
            mu2=np.zeros((0, p), dtype=np.float64), lbf=np.zeros(0, dtype=np.float64),
            lbf_variable=np.zeros((0, p), dtype=np.float64), credible_sets=[],
            prior_weights=prior_weights, beta_mean=np.zeros(p, dtype=np.float64),
            sigma2=1.0, s_mismatch=0.0, tau2_inf=0.0,
            outlier_prob=np.zeros(p, dtype=np.float64), flip_prob=np.zeros(p, dtype=np.float64),
            elbo=0.0, converged=True, n_iter=1,
            diagnostics={"m_eff": spec.m_eff, "n_active": 0, "lam_min_raw": spec.lam_min_raw},
        )

    uz_raw = U.T @ z
    z_eff, flip_prob, outlier_prob, s_rob, s2_rob, log_bf_rep = _clean_z_bayesian(spec, z, uz_raw, use_native=use_native, n_threads=nt)
    uz = U.T @ z_eff

    # Common active eigen-subspace for exact ELBO comparability across refinement starts
    active_m = active_spectral_mask(lam, uz * uz, spec.lam_min_raw, is_isolated=spec.is_isolated)

    # Initial (sigma2, s_mis) via robust Student-t spectral profile ML (tau2=0 for greedy growth)
    s2_init, s_init, t2_init = _estimate_noise_params(lam, uz * uz, allow_tau=False, robust_sigma=True, is_isolated=spec.is_isolated, lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=nt)
    max_components = max(1, min(p, int(math.ceil(spec.m_eff * 2.0))))

    best = _run_ibss_fit(
        spec, uz, lp, lp, s2_init, s_init, t2_init, active_m,
        log_prior_odds, lbf_enter, max_components,
        use_native=use_native, n_threads=nt,
    )
    total_iter = best["n_iter"]
    n_refines = 0

    # Canonical drop-CS-and-refit refinement (escapes multi-SNP LD-tagging IBSS local optima).
    # Compares candidates strictly at identical (sigma2, s_mis, tau2) so refinement cannot swap
    # a real sparse signal for inflated tau2; masks the CS and its tight LD twins (|r| >= 0.90).
    for _rround in range(2):
        qa_cur = [sigmoid(lm - log_prior_odds) for lm in best["lbfs"]]
        css_cur = _extract_credible_sets(spec.R, best["alphas"], best["lbfs"], best["vs"], qa_cur, coverage, log_prior_odds)
        if not css_cur:
            break
        improved = False
        best_round = best
        tried_masks: set[bytes] = set()
        thrs = (0.90, 0.70)
        for cs in css_cur[: min(len(css_cur), 4)]:
            idx_cs = cs["indices"]
            if len(idx_cs) >= p:
                continue
            max_r_cs = np.max(np.abs(spec.R[:, idx_cs]), axis=1)
            for thr in thrs:
                mask_drop = max_r_cs >= thr
                if int(np.sum(~mask_drop)) < 1:
                    mask_drop = np.zeros(p, dtype=bool)
                    mask_drop[idx_cs] = True
                mkey = mask_drop.tobytes()
                if mkey in tried_masks:
                    continue
                tried_masks.add(mkey)
                lp_mask = lp.copy()
                lp_mask[mask_drop] = -np.inf
                if not np.any(np.isfinite(lp_mask)):
                    continue
                cand = _run_ibss_fit(
                    spec, uz, lp, lp_mask,
                    best["sigma2"], best["s_mis"], best["tau2"],
                    active_m, log_prior_odds, lbf_enter, max_components,
                    max_phase1=max(2, len(best["alphas"]) + 2),
                    max_phase2=30,
                    lock_noise_phase1=True,
                    lock_noise_phase2=True,
                    use_native=use_native, n_threads=nt,
                )
                total_iter += cand["n_iter"]
                if cand["elbo"] > best_round["elbo"] + 1e-3:
                    best_round = cand
                    improved = True
        if not improved:
            break
        best = best_round
        n_refines += 1
        # Warm-start polish of (sigma2, s_mis, tau2) and existing IBSS components on improved support
        tol_lc = max(1e-6 * max(1e-12, float(np.max(lam))), 4.0 * max(0.0, -spec.lam_min_raw))
        lh_b = np.where((lam > tol_lc) | spec.is_isolated, lam, 0.0)
        q_b, _ = _compute_expected_spectral_energy(U, U2, lh_b, uz, best["alphas"], best["mus"], best["mu2s"])
        s2_p, sm_p, t2_p = _estimate_noise_params(lam, q_b, allow_tau=True, robust_sigma=False, is_isolated=spec.is_isolated, lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=nt)
        best["sigma2"], best["s_mis"], best["tau2"] = s2_p, sm_p, t2_p
        lh_p = lh_b
        dv_p = spectral_variance(lh_p, s2_p, sm_p, t2_p)
        dv_p = apply_isolated_ld_variance(spec, dv_p, lh_p, uz, s2_p, sm_p)
        av_p = U2 @ ((lh_p * lh_p) / dv_p)
        wv_p = lh_p / dv_p
        _, ur_p = _compute_expected_spectral_energy(U, U2, lh_p, uz, best["alphas"], best["mus"], best["mu2s"])
        nk_p = [0.0] * len(best["alphas"])
        for _ in range(15):
            md_p = 0.0
            for li in range(len(best["alphas"])):
                ur_l = ur_p + lh_p * (_sparse_ut_matvec(U, best["alphas"][li], best["mus"][li]))
                c_l = U @ (wv_p * ur_l)
                al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(av_p, c_l, lp, use_native=use_native, n_threads=nt)
                md_p = max(md_p, float(np.max(np.abs(al_n - best["alphas"][li]))))
                best["alphas"][li], best["mus"][li], best["mu2s"][li] = al_n, mu_n, mu2_n
                best["lbf_vars"][li], best["lbfs"][li], best["vs"][li] = lv_n, lm_n, vl_n
                nk_p[li] = float(lm_n - np.sum(al_n * (c_l * mu_n - 0.5 * av_p * mu2_n))) if vl_n > 0.0 else 0.0
                ur_p = ur_l - lh_p * (_sparse_ut_matvec(U, al_n, mu_n))
            total_iter += 1
            if md_p < 1e-4:
                break
        qp_f, _ = _compute_expected_spectral_energy(U, U2, lh_p, uz, best["alphas"], best["mus"], best["mu2s"])
        best["elbo"] = _compute_exact_elbo(lam, active_m, qp_f, dv_p, nk_p, best["vs"], log_prior_odds)

    alphas = best["alphas"]
    mus = best["mus"]
    mu2s = best["mu2s"]
    lbf_vars = best["lbf_vars"]
    lbfs = best["lbfs"]
    vs = best["vs"]
    sigma2 = best["sigma2"]
    s_mis = best["s_mis"]
    tau2 = best["tau2"]

    # Sort components deterministically by descending lbf
    if alphas:
        order = sorted(range(len(alphas)), key=lambda i: (-lbfs[i], -vs[i]))
        alphas = [alphas[i] for i in order]
        mus = [mus[i] for i in order]
        mu2s = [mu2s[i] for i in order]
        lbf_vars = [lbf_vars[i] for i in order]
        lbfs = [lbfs[i] for i in order]
        vs = [vs[i] for i in order]

    q_active = [sigmoid(lm - log_prior_odds) for lm in lbfs]
    if alphas:
        alpha_arr = np.stack(alphas, axis=0)
        mu_arr = np.stack(mus, axis=0)
        mu2_arr = np.stack(mu2s, axis=0)
        lbf_var_arr = np.stack(lbf_vars, axis=0)
        lbf_arr = np.array(lbfs, dtype=np.float64)
        qa_arr = np.array(q_active, dtype=np.float64)[:, None]
        pip = np.clip(1.0 - np.prod(1.0 - np.clip(qa_arr * alpha_arr, 0.0, 1.0), axis=0), 0.0, 1.0)
        beta_mean = np.sum(qa_arr * alpha_arr * mu_arr, axis=0)
    else:
        alpha_arr = np.zeros((0, p), dtype=np.float64)
        mu_arr = np.zeros((0, p), dtype=np.float64)
        mu2_arr = np.zeros((0, p), dtype=np.float64)
        lbf_var_arr = np.zeros((0, p), dtype=np.float64)
        lbf_arr = np.zeros(0, dtype=np.float64)
        pip = np.zeros(p, dtype=np.float64)
        beta_mean = np.zeros(p, dtype=np.float64)

    css = _extract_credible_sets(spec.R, alphas, lbfs, vs, q_active, coverage, log_prior_odds)

    diag = {
        "m_eff": float(spec.m_eff),
        "rank_pos": int(spec.rank_pos),
        "lam_min_raw": float(spec.lam_min_raw),
        "n_components": int(len(alphas)),
        "n_cs": int(len(css)),
        "s_rob_loo": float(s_rob),
        "sigma2_rob_init": float(s2_rob),
        "log_bf_repair": float(log_bf_rep),
        "n_refines": int(n_refines),
        "n_flagged_flip": int(np.sum(flip_prob > 0.5)),
        "n_flagged_outlier": int(np.sum(outlier_prob > 0.5)),
        "max_prior_var": float(max(vs)) if vs else 0.0,
        "log_prior_odds": float(log_prior_odds),
        "n": float(n) if n is not None else None,
    }
    return FineMapResult(
        pip=pip,
        alpha=alpha_arr,
        mu=mu_arr,
        mu2=mu2_arr,
        lbf=lbf_arr,
        lbf_variable=lbf_var_arr,
        credible_sets=css,
        prior_weights=prior_weights,
        beta_mean=beta_mean,
        sigma2=float(sigma2),
        s_mismatch=float(s_mis),
        tau2_inf=float(tau2),
        outlier_prob=np.clip(outlier_prob, 0.0, 1.0),
        flip_prob=np.clip(flip_prob, 0.0, 1.0),
        elbo=float(np.clip(best["elbo"], -1e300, 1e300)) if math.isfinite(float(best["elbo"])) else (-1e300 if float(best["elbo"]) < 0 else 0.0),
        converged=bool(best["converged"]),
        n_iter=int(total_iter),
        diagnostics=diag,
    )


def _fit_ard_logistic_weights(
    A_list: list[np.ndarray],
    pip_list: list[np.ndarray],
    resp_list: list[list[tuple[float, np.ndarray]]] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Empirical-Bayes MacKay ARD + multiplicity-adjusted Laplace-BMA functional prior."""
    n_loci = len(A_list)
    q = A_list[0].shape[1] if n_loci > 0 else 0
    if q == 0:
        lps = [np.full(A.shape[0], -math.log(A.shape[0]), dtype=np.float64) for A in A_list]
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), lps

    A_cat = np.vstack([np.asarray(A, dtype=np.float64) for A in A_list])
    mean_f = np.mean(A_cat, axis=0)
    std_f = np.std(A_cat, axis=0)
    active = std_f > 1e-12
    safe_std = np.where(active, std_f, 1.0)
    A_std = [(np.asarray(A, dtype=np.float64) - mean_f[None, :]) / safe_std[None, :] for A in A_list]

    locus_w = np.zeros(n_loci, dtype=np.float64)
    emp_feat = np.zeros(q, dtype=np.float64)
    tot_w = 0.0
    if resp_list is not None:
        for b, rs in enumerate(resp_list):
            for wf, al in rs:
                if wf > 1e-4:
                    locus_w[b] += float(wf)
                    emp_feat += float(wf) * (al @ A_std[b])
                    tot_w += float(wf)
    else:
        for b, pip in enumerate(pip_list):
            pp = np.clip(np.asarray(pip, dtype=np.float64), 0.0, 1.0)
            wb = float(np.sum(pp))
            if wb > 1e-4:
                locus_w[b] += wb
                emp_feat += pp @ A_std[b]
                tot_w += wb

    if tot_w < 0.5 or not np.any(active):
        lps = [np.full(A.shape[0], -math.log(A.shape[0]), dtype=np.float64) for A in A_list]
        return np.zeros(q, dtype=np.float64), np.full(q, 1e12, dtype=np.float64), lps

    used = [b for b in range(n_loci) if locus_w[b] > 0.0]
    bounds = [(-6.0, 6.0) if active[f] else (0.0, 0.0) for f in range(q)]
    theta = np.zeros(q, dtype=np.float64)
    lam = np.where(active, 1.0, 1e12)
    H_data = np.zeros((q, q), dtype=np.float64)

    for _ in range(25):
        def nll_grad(th: np.ndarray) -> tuple[float, np.ndarray]:
            nll = -float(np.dot(emp_feat, th)) + 0.5 * float(np.sum(lam * th * th))
            exp_f = np.zeros(q, dtype=np.float64)
            for b in used:
                Ab = A_std[b]
                wb = locus_w[b]
                logits = Ab @ th
                mx = float(np.max(logits))
                ex = np.exp(logits - mx)
                se = float(np.sum(ex))
                nll += wb * (mx + math.log(max(se, 1e-300)))
                exp_f += (wb / max(se, 1e-300)) * (ex @ Ab)
            grad = exp_f - emp_feat + lam * th
            grad[~active] = 0.0
            return nll, grad

        opt = minimize(
            nll_grad, theta, method="L-BFGS-B", jac=True, bounds=bounds,
            options={"ftol": 1e-11, "gtol": 1e-7, "maxiter": 40},
        )
        theta = opt.x.copy()
        H_data = np.zeros((q, q), dtype=np.float64)
        for b in used:
            Ab = A_std[b]
            wb = locus_w[b]
            logits = Ab @ theta
            logits -= float(np.max(logits))
            ex = np.exp(logits)
            pb = ex / float(np.sum(ex))
            diff = Ab - (pb @ Ab)[None, :]
            H_data += wb * ((diff * pb[:, None]).T @ diff)
        H = H_data + np.diag(lam)
        try:
            cov = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            cov = np.linalg.pinv(H)
        diag_cov = np.maximum(np.diag(cov), 1e-12)
        lam_new = np.where(active, 1.0 / np.maximum(theta * theta + diag_cov, 1e-6), 1e12)
        lam_new = np.clip(lam_new, 1e-4, 1e12)
        if float(np.max(np.abs(np.log(lam_new) - np.log(lam)))) < 1e-3:
            lam = lam_new
            break
        lam = lam_new

    q_act = int(np.sum(active))
    log_odds_prior = math.log(max(1.0, float(q_act)))
    H_diag = np.maximum(np.diag(H_data), 1e-12)
    theta_bma = np.zeros(q, dtype=np.float64)
    for f in range(q):
        if not active[f] or lam[f] > 1e6:
            continue
        hd = float(H_diag[f])
        vf = 1.0 / float(lam[f])
        zf2 = (theta[f] * theta[f]) * ((hd + lam[f]) ** 2) / hd
        lbf_f = 0.5 * (zf2 * (hd * vf) / (1.0 + hd * vf) - math.log(1.0 + hd * vf))
        theta_bma[f] = sigmoid(lbf_f - log_odds_prior) * theta[f]

    theta_bma = np.clip(theta_bma, -6.0, 6.0)
    theta_raw = np.where(active, theta_bma / safe_std, 0.0)
    lps: list[np.ndarray] = []
    for Ab in A_std:
        sc = np.clip(Ab @ theta_bma, -15.0, 15.0)
        lps.append(sc - logsumexp_1d(sc))
    return theta_raw, lam, lps

def finemap(
    z: np.ndarray,
    R: np.ndarray,
    n: float | None = None,
    annotations: np.ndarray | None = None,
    coverage: float = 0.95,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
) -> FineMapResult:
    """Zero-tuning-knob single-locus fine-mapping via spectral-tempered dynamic SuSiE."""
    validate_runtime_args(device, backend, n_threads)
    n = validate_optional_n(n)
    if not (np.isfinite(float(coverage)) and 0.0 < float(coverage) < 1.0):
        raise ValueError(f"coverage must be in (0, 1), got {coverage}")
    res = _solve_single_locus(z, R, log_pi=None, coverage=float(coverage), n=n, device=device, backend=backend, n_threads=n_threads)
    if annotations is not None:
        A = np.asarray(annotations, dtype=np.float64)
        if A.ndim == 1:
            A = A[:, None]
        if A.shape[0] != res.pip.shape[0]:
            raise ValueError(f"annotations rows {A.shape[0]} != len(z) {res.pip.shape[0]}")
        if not np.all(np.isfinite(A)):
            raise ValueError("annotations contain non-finite values")
        if A.shape[1] > 0:
            # 2 EM iterations of single-locus ARD empirical Bayes
            for _ in range(2):
                _, _, lps = _fit_ard_logistic_weights([A], [res.pip])
                res = _solve_single_locus(z, R, log_pi=lps[0], coverage=float(coverage), n=n, device=device, backend=backend, n_threads=n_threads)
    return res


def finemap_batch(
    loci: list[dict[str, Any]],
    coverage: float = 0.95,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
) -> dict[str, Any]:
    """Batch fine-mapping with joint ARD empirical-Bayes functional prior learning."""
    validate_runtime_args(device, backend, n_threads)
    if not (np.isfinite(float(coverage)) and 0.0 < float(coverage) < 1.0):
        raise ValueError(f"coverage must be in (0, 1), got {coverage}")
    for i, loc in enumerate(loci):
        if not isinstance(loc, dict) or "z" not in loc or "R" not in loc:
            raise ValueError(f"loci[{i}] must be a dict containing 'z' and 'R'")
        validate_optional_n(loc.get("n"), name=f"loci[{i}]['n']")
    if len(loci) == 0:
        return {"results": [], "annotation_weights": None, "annotation_enrichment": None, "diagnostics": {"n_loci": 0}}

    has_ann = all("annotations" in loc and loc["annotations"] is not None for loc in loci)
    results = [
        _solve_single_locus(
            loc["z"], loc["R"], log_pi=None, coverage=float(coverage), n=loc.get("n"),
            device=device, backend=backend, n_threads=n_threads,
        )
        for loc in loci
    ]

    if not has_ann:
        return {
            "results": results,
            "annotation_weights": None,
            "annotation_enrichment": None,
            "diagnostics": {"n_loci": len(loci), "em_iters": 0, "has_annotations": False},
        }

    A_list = []
    for loc, r in zip(loci, results):
        A = np.asarray(loc["annotations"], dtype=np.float64)
        if A.ndim == 1:
            A = A[:, None]
        if A.shape[0] != r.pip.shape[0]:
            raise ValueError("annotations row count mismatch in finemap_batch")
        if not np.all(np.isfinite(A)):
            raise ValueError("annotations contain non-finite values")
        A_list.append(A)

    q = A_list[0].shape[1]
    theta_prev = np.zeros(q, dtype=np.float64)
    theta = np.zeros(q, dtype=np.float64)
    lam_ard = np.full(q, 1e6, dtype=np.float64)
    em_iters = 0

    if q == 0:
        return {"results": results, "annotation_weights": [], "annotation_enrichment": [], "diagnostics": {"n_loci": int(len(loci)), "n_annotations": 0, "em_iters": 0, "has_annotations": True, "max_abs_weight": 0.0, "min_ard_precision": 0.0}}
    if any(A.shape[1] != q for A in A_list):
        raise ValueError("annotations column count mismatch across loci in finemap_batch")
    for em_iters in range(1, 5):
        pips = [r.pip for r in results]
        resps = []
        for r in results:
            m_eff = float(r.diagnostics.get("m_eff", max(1.0, float(r.pip.shape[0]))))
            lo = math.log(1.0 + m_eff)
            resps.append([(sigmoid(float(r.lbf[k]) - lo), r.alpha[k]) for k in range(r.alpha.shape[0])])
        theta, lam_ard, lps = _fit_ard_logistic_weights(A_list, pips, resp_list=resps)
        if float(np.max(np.abs(theta))) < 1e-4:
            # All annotations shrunk cleanly to zero by ARD evidence; exact uniform prior
            break
        results = [
            _solve_single_locus(
                loc["z"], loc["R"], log_pi=lp, coverage=float(coverage), n=loc.get("n"), device=device, backend=backend, n_threads=n_threads
            )
            for loc, lp in zip(loci, lps)
        ]
        if float(np.max(np.abs(theta - theta_prev))) < 1e-2:
            break
        theta_prev = theta.copy()

    return {
        "results": results,
        "annotation_weights": theta.tolist(),
        "annotation_enrichment": np.exp(np.clip(theta, -15.0, 15.0)).tolist(),
        "diagnostics": {
            "n_loci": int(len(loci)),
            "n_annotations": int(q),
            "em_iters": int(em_iters),
            "has_annotations": True,
            "max_abs_weight": float(np.max(np.abs(theta))) if q else 0.0,
            "min_ard_precision": float(np.min(lam_ard)) if q else 0.0,
        },
    }
