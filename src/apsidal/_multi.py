"""Multi-ancestry joint fine-mapping with correlated heterogeneous effects."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ._finemap import (
    _compute_expected_spectral_energy,
    _clean_z_bayesian,
    _corruption_estep,
    _estimate_noise_params,
    _fit_ard_logistic_weights,
    _solve_single_locus,
)
from ._spectral import (
    SpectralLD,
    apply_isolated_ld_variance,
    logsumexp_1d,
    prepare_spectral_ld,
    sigmoid,
    softmax_1d,
    spectral_variance,
    validate_optional_n,
    validate_runtime_args,
    validate_z_R,
)
from ._types import FineMapResult


def _mv_ser_step(
    a_mat: np.ndarray,
    c_mat: np.ndarray,
    scale_vec: np.ndarray,
    log_pi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Exact O(M*p) multivariate SER with shared+independent prior W = v_sh s s^T + v_in diag(s^2).

    a_mat, c_mat: shape (M, p) (0 where masked/absent).
    Returns (alpha, mu_mat, mu2_mat, lbf_var, lbf_model, v_opt, rho_opt).
    """
    M, p = a_mat.shape
    a_safe = np.maximum(a_mat, 0.0)
    any_pos = np.any(a_safe > 1e-12, axis=0) & np.isfinite(log_pi) & (log_pi > -1e9)
    if not np.any(any_pos):
        alpha = softmax_1d(log_pi)
        return (
            alpha,
            np.zeros((M, p)),
            np.zeros((M, p)),
            np.zeros(p),
            0.0,
            0.0,
            0.0,
        )

    s = scale_vec[:, None]  # (M, 1)
    s2 = s * s
    ap = a_safe[:, any_pos] * s2  # (M, m_pos)
    cp = c_mat[:, any_pos] * s    # (M, m_pos)
    lp = log_pi[any_pos]          # (m_pos,)

    # Estimate upper bound for v_tot from univariate scaled sufficient stats
    valid_a = ap > 1e-12
    z2_u = np.where(valid_a, (cp * cp) / np.where(valid_a, ap, 1.0), 0.0)
    v_mle = np.where(valid_a, np.maximum(0.0, z2_u - 1.0) / np.where(valid_a, ap, 1.0), 0.0)
    v_max = float(np.max(v_mle))
    if v_max <= 1e-12:
        alpha = softmax_1d(log_pi)
        return (
            alpha,
            np.zeros((M, p)),
            np.zeros((M, p)),
            np.zeros(p),
            0.0,
            0.0,
            0.0,
        )

    v_hi = max(v_max * 4.0, 1.0)
    v_lo = max(1e-6, v_hi * 1e-7)
    v_grid = np.geomspace(v_lo, v_hi, 17)
    rho_grid = np.array([0.0, 0.4, 0.75, 0.95], dtype=np.float64)

    def eval_lbf(v_tot: float, rho: float) -> np.ndarray:
        v_sh = rho * v_tot
        v_in = (1.0 - rho) * v_tot
        d = 1.0 + v_in * ap                  # (M, m_pos)
        inv_d = 1.0 / d
        t_sum = np.sum(ap * inv_d, axis=0)   # (m_pos,)
        u_sum = np.sum(cp * inv_d, axis=0)   # (m_pos,)
        denom = 1.0 + v_sh * t_sum
        logdet = np.sum(np.log(d), axis=0) + np.log(denom)
        quad = np.sum(v_in * (cp * cp) * inv_d, axis=0) + v_sh * (u_sum * u_sum) / denom
        return 0.5 * (-logdet + quad)

    lp_norm = logsumexp_1d(lp)
    best_obj = 0.0
    best_v = 0.0
    best_rho = 0.75
    for rho in rho_grid:
        for vt in v_grid:
            lv = eval_lbf(float(vt), float(rho))
            obj = logsumexp_1d(lp + lv) - lp_norm
            if obj > best_obj:
                best_obj = obj
                best_v = float(vt)
                best_rho = float(rho)

    # Local refinement around best_v
    if best_v > 0.0:
        vi = int(np.argmin(np.abs(v_grid - best_v)))
        v_fine = np.geomspace(float(v_grid[max(0, vi - 1)]), float(v_grid[min(len(v_grid) - 1, vi + 1)]), 9)
        for vt in v_fine:
            lv = eval_lbf(float(vt), best_rho)
            obj = logsumexp_1d(lp + lv) - lp_norm
            if obj > best_obj:
                best_obj = obj
                best_v = float(vt)

    if best_obj <= 1e-10 or best_v <= 0.0:
        alpha = softmax_1d(log_pi)
        return alpha, np.zeros((M, p)), np.zeros((M, p)), np.zeros(p), 0.0, 0.0, 0.0

    lbf_var = np.zeros(p, dtype=np.float64)
    lbf_var[any_pos] = eval_lbf(best_v, best_rho)

    # Exact posterior mean and diagonal variance of beta_{m} | gamma=j via Woodbury
    v_sh = best_rho * best_v
    v_in = (1.0 - best_rho) * best_v
    mu_mat = np.zeros((M, p), dtype=np.float64)
    mu2_mat = np.zeros((M, p), dtype=np.float64)

    # Posterior mean and marginal variance in scaled coordinates beta_tilde = beta / s
    # via Woodbury: Cov(beta_tilde | y) = v_in D^{-1} + (v_sh / denom) (D^{-1} 1)(D^{-1} 1)^T,
    # where D = I + v_in A_tilde and denom = 1 + v_sh sum(a_tilde / d).
    d = 1.0 + v_in * ap
    inv_d = 1.0 / d
    denom = 1.0 + v_sh * np.sum(ap * inv_d, axis=0)  # (m_pos,)
    u_sum = np.sum(cp * inv_d, axis=0)               # (m_pos,)
    mu_tilde = v_in * cp * inv_d + (v_sh / denom)[None, :] * u_sum[None, :] * inv_d
    var_tilde = v_in * inv_d + (v_sh / denom)[None, :] * (inv_d * inv_d)
    mu_pos = mu_tilde * s
    var_pos = np.maximum(0.0, var_tilde * s2)
    mu_mat[:, any_pos] = mu_pos
    mu2_mat[:, any_pos] = mu_pos * mu_pos + var_pos

    logit = np.where(any_pos, log_pi + lbf_var, -np.inf)
    alpha = softmax_1d(logit)
    return alpha, mu_mat, mu2_mat, lbf_var, float(best_obj), float(best_v), float(best_rho)


def _extract_mv_cs(
    R_list: list[np.ndarray],
    masks: list[np.ndarray],
    alphas: list[np.ndarray],
    lbfs: list[float],
    vs: list[float],
    q_active: list[float],
    coverage: float,
    lbf_min: float,
) -> list[dict[str, Any]]:
    """Extract purity-filtered credible sets across ancestries (max pairwise |r| across ancestries)."""
    css: list[dict[str, Any]] = []
    seen_sets: list[set[int]] = []
    p = masks[0].shape[0]
    min_purity = 0.5

    for l_idx, (alpha, lbf, vl, qa) in enumerate(zip(alphas, lbfs, vs, q_active)):
        if vl <= 0.0 or lbf < lbf_min or qa < 0.5:
            continue
        order = np.argsort(-alpha, kind="mergesort")
        csum = np.cumsum(alpha[order])
        k = min(int(np.searchsorted(csum, coverage, side="left")) + 1, p)
        if k < p:
            thresh = alpha[order[k - 1]]
            while k < p and (thresh - alpha[order[k]]) <= 1e-8:
                k += 1
        idx = sorted(int(i) for i in order[:k])
        cov_actual = float(np.sum(alpha[idx]))
        if len(idx) == 1:
            min_r = 1.0
            med_r = 1.0
        else:
            # Pairwise maximum |r| across ancestries where both variants are present
            sub_max = np.zeros((len(idx), len(idx)), dtype=np.float64)
            idx_arr = np.array(idx, dtype=np.int64)
            for R_m, mask_m in zip(R_list, masks):
                present = mask_m[idx_arr]
                if not np.any(present):
                    continue
                both = np.outer(present, present)
                sub_m = np.abs(R_m[np.ix_(idx_arr, idx_arr)])
                sub_max = np.where(both, np.maximum(sub_max, sub_m), sub_max)
            np.fill_diagonal(sub_max, 1.0)
            min_r = float(np.min(sub_max))
            tri = sub_max[np.triu_indices(len(idx), k=1)]
            med_r = float(np.median(tri))
        if min_r < min_purity:
            continue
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


def _solve_multi_core(
    z_list: list[np.ndarray],
    R_list: list[np.ndarray],
    n_list: list[float] | None,
    masks: list[np.ndarray] | None,
    log_pi: np.ndarray | None,
    coverage: float,
    device: str | None,
    backend: str,
    n_threads: int,
) -> FineMapResult:
    use_native = (backend != "numpy")
    M = len(z_list)
    if M == 1:
        if masks is not None:
            if len(masks) != 1:
                raise ValueError("masks length mismatch")
            z0 = np.asarray(z_list[0], dtype=np.float64)
            R0 = np.asarray(R_list[0], dtype=np.float64)
            if z0.ndim != 1:
                raise ValueError(f"z must be 1D, got shape {z0.shape}")
            p = z0.shape[0]
            if p == 0:
                raise ValueError("z must be non-empty")
            if R0.ndim != 2 or R0.shape != (p, p):
                raise ValueError(f"R must have shape ({p}, {p}), got {R0.shape}")
            mk = np.asarray(masks[0], dtype=bool)
            if mk.shape != (p,):
                raise ValueError("Mask 0 shape mismatch")
            if not np.any(mk):
                return FineMapResult(
                    pip=np.zeros(p), alpha=np.zeros((0, p)), mu=np.zeros((0, p)), mu2=np.zeros((0, p)),
                    lbf=np.zeros(0), lbf_variable=np.zeros((0, p)), credible_sets=[],
                    prior_weights=np.full(p, 1.0 / p), beta_mean=np.zeros(p),
                    sigma2=1.0, s_mismatch=0.0, tau2_inf=0.0,
                    outlier_prob=np.zeros(p), flip_prob=np.zeros(p),
                    elbo=0.0, converged=True, n_iter=0, diagnostics={"n_ancestries": 1, "n_cs": 0},
                )
            if not np.all(mk):
                lp_sub = log_pi[mk] if log_pi is not None else None
                sub = _solve_single_locus(z0[mk], R0[np.ix_(mk, mk)], log_pi=lp_sub, coverage=float(coverage), n=n_list[0] if n_list else None, device=device, backend=backend, n_threads=n_threads)
                pip = np.zeros(p); pip[mk] = sub.pip
                bm = np.zeros(p); bm[mk] = sub.beta_mean
                fp = np.zeros(p); fp[mk] = sub.flip_prob
                op = np.zeros(p); op[mk] = sub.outlier_prob
                pw = np.zeros(p); pw[mk] = sub.prior_weights
                pos_idx = np.where(mk)[0]
                L = sub.alpha.shape[0]
                al = np.zeros((L, p)); al[:, mk] = sub.alpha
                mu = np.zeros((L, p)); mu[:, mk] = sub.mu
                mu2 = np.zeros((L, p)); mu2[:, mk] = sub.mu2
                lv = np.zeros((L, p)); lv[:, mk] = sub.lbf_variable
                css = []
                for cs in sub.credible_sets:
                    c2 = dict(cs)
                    c2["indices"] = [int(pos_idx[i]) for i in cs["indices"]]
                    css.append(c2)
                return FineMapResult(
                    pip=pip, alpha=al, mu=mu, mu2=mu2, lbf=sub.lbf, lbf_variable=lv,
                    credible_sets=css, prior_weights=pw, beta_mean=bm,
                    sigma2=sub.sigma2, s_mismatch=sub.s_mismatch, tau2_inf=sub.tau2_inf,
                    outlier_prob=op, flip_prob=fp, elbo=sub.elbo,
                    converged=sub.converged, n_iter=sub.n_iter, diagnostics=sub.diagnostics,
                )
        return _solve_single_locus(z_list[0], R_list[0], log_pi=log_pi, coverage=float(coverage), n=n_list[0] if n_list else None, device=device, backend=backend, n_threads=n_threads)

    p = np.asarray(z_list[0]).shape[0]
    if p == 0:
        raise ValueError("Empty z vector")

    if masks is None:
        mask_arrs = [np.ones(p, dtype=bool) for _ in range(M)]
    else:
        if len(masks) != M:
            raise ValueError("masks length mismatch")
        mask_arrs = [np.asarray(m, dtype=bool) for m in masks]

    z_full_list: list[np.ndarray] = []
    R_full_list: list[np.ndarray] = []
    specs: list[SpectralLD | None] = []
    uz_list: list[np.ndarray] = []
    uz_raw_list: list[np.ndarray] = []
    s_rob_list: list[float] = []
    s2_gc_list: list[float] = []
    w_rep_list: list[float] = []

    for m in range(M):
        zm = np.asarray(z_list[m], dtype=np.float64)
        Rm = np.asarray(R_list[m], dtype=np.float64)
        if zm.shape != (p,) or Rm.shape != (p, p):
            raise ValueError(f"Ancestry {m} shape mismatch")
        mk = mask_arrs[m]
        if mk.shape != (p,):
            raise ValueError(f"Mask {m} shape mismatch")
        if int(np.sum(mk)) == 0:
            z_full_list.append(np.zeros(p))
            R_full_list.append(np.eye(p))
            specs.append(None)
            uz_list.append(np.zeros(0))
            uz_raw_list.append(np.zeros(0))
            s_rob_list.append(0.0)
            s2_gc_list.append(1.0)
            w_rep_list.append(0.0)
            continue
        z_sub, R_sub = validate_z_R(zm[mk], Rm[np.ix_(mk, mk)])
        spec = prepare_spectral_ld(R_sub, device=device)
        uz_raw = spec.U.T @ z_sub
        z_eff, _, _, s_rob, s2_gc, lbf_rep = _clean_z_bayesian(spec, z_sub, uz_raw, use_native=use_native, n_threads=n_threads)
        z_full = np.zeros(p, dtype=np.float64)
        z_full[mk] = z_sub
        z_full_list.append(z_full)
        R_sym = 0.5 * (Rm + Rm.T)
        R_sym = np.where(np.isfinite(R_sym), R_sym, 0.0)
        np.fill_diagonal(R_sym, 1.0)
        R_full_list.append(R_sym)
        specs.append(spec)
        uz_list.append(spec.U.T @ z_eff)
        uz_raw_list.append(uz_raw)
        s_rob_list.append(s_rob)
        s2_gc_list.append(s2_gc)
        w_rep_list.append(sigmoid(lbf_rep) if lbf_rep != 0.0 else 0.0)

    if n_list is not None and len(n_list) == M and all(x is not None and float(x) > 0 for x in n_list):
        n_arr = np.asarray(n_list, dtype=np.float64)
        scale_vec = np.sqrt(n_arr / np.max(n_arr))
    else:
        scale_vec = np.ones(M, dtype=np.float64)

    if log_pi is None:
        lp = np.full(p, -math.log(p), dtype=np.float64)
    else:
        lp = log_pi - logsumexp_1d(log_pi)
    prior_weights = softmax_1d(lp)

    sigma2s = [1.0] * M
    s_miss = [0.0] * M
    tau2s = [0.0] * M
    for m, spec in enumerate(specs):
        if spec is not None:
            s2, sm, t2 = _estimate_noise_params(spec.lam, uz_list[m] ** 2, allow_tau=False, robust_sigma=True, is_isolated=spec.is_isolated, lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=n_threads)
            sigma2s[m], s_miss[m], tau2s[m] = s2, sm, t2

    def build_suff() -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        a_mat = np.zeros((M, p), dtype=np.float64)
        w_list: list[np.ndarray] = []
        d_list: list[np.ndarray] = []
        for m, spec in enumerate(specs):
            if spec is None:
                w_list.append(np.zeros(0))
                d_list.append(np.zeros(0))
                continue
            lm_m = np.where(spec.lam > max(1e-6 * max(1e-12, float(np.max(spec.lam))), 4.0 * max(0.0, -spec.lam_min_raw)), spec.lam, 0.0)
            d = spectral_variance(spec.lam, sigma2s[m], s_miss[m], tau2s[m])
            d = apply_isolated_ld_variance(spec, d, lm_m, uz_list[m], sigma2s[m], s_miss[m])
            inv_d = 1.0 / d
            a_sub = spec.U2 @ ((spec.lam * spec.lam) * inv_d)
            a_mat[m, mask_arrs[m]] = a_sub
            w_list.append(spec.lam * inv_d)
            d_list.append(d)
        return a_mat, w_list, d_list

    def build_c(ur_list: list[np.ndarray], w_list: list[np.ndarray]) -> np.ndarray:
        c_mat = np.zeros((M, p), dtype=np.float64)
        for m, spec in enumerate(specs):
            if spec is not None:
                c_mat[m, mask_arrs[m]] = spec.U @ (w_list[m] * ur_list[m])
        return c_mat

    a_mat, w_list, d_list = build_suff()
    ur_list = [u.copy() for u in uz_list]

    alphas: list[np.ndarray] = []
    mu_mats: list[np.ndarray] = []
    mu2_mats: list[np.ndarray] = []
    lbf_vars: list[np.ndarray] = []
    lbfs: list[float] = []
    vs: list[float] = []
    rhos: list[float] = []

    m_eff_max = max((sp.m_eff for sp in specs if sp is not None), default=1.0)
    log_prior_odds = math.log(1.0 + max(1.0, m_eff_max))
    lbf_enter = 0.5
    max_comp = max(1, min(p, int(math.ceil(m_eff_max * 2.0))))
    n_iter = 0
    converged = False

    def refresh_noise(allow_tau: bool = True, robust_sigma: bool = False) -> float:
        nd = 0.0
        for m, spec in enumerate(specs):
            if spec is None:
                continue
            mk = mask_arrs[m]
            al_s = [a[mk] for a in alphas]
            mu_s = [mm[m, mk] for mm in mu_mats]
            m2_s = [mm2[m, mk] for mm2 in mu2_mats]
            q_s, ur_s = _compute_expected_spectral_energy(spec.U, spec.U2, spec.lam, uz_list[m], al_s, mu_s, m2_s)
            ur_list[m] = ur_s
            s2_n, sm_n, t2_n = _estimate_noise_params(spec.lam, q_s, allow_tau=allow_tau, robust_sigma=robust_sigma, is_isolated=spec.is_isolated, lam_min_raw=spec.lam_min_raw, use_native=use_native, n_threads=n_threads)
            nd = max(
                nd,
                abs(s2_n - sigma2s[m]) / max(1.0, sigma2s[m])
                + abs(sm_n - s_miss[m])
                + abs(t2_n - tau2s[m]) / max(1.0, tau2s[m]),
            )
            sigma2s[m], s_miss[m], tau2s[m] = s2_n, sm_n, t2_n
        return nd

    # Sequential growth
    for _ in range(max_comp):
        c_mat = build_c(ur_list, w_list)
        al, mm, mm2, lv, lm, vl, rl = _mv_ser_step(a_mat, c_mat, scale_vec, lp)
        if vl <= 0.0 or lm <= lbf_enter:
            break
        alphas.append(al)
        mu_mats.append(mm)
        mu2_mats.append(mm2)
        lbf_vars.append(lv)
        lbfs.append(lm)
        vs.append(vl)
        rhos.append(rl)
        for m, spec in enumerate(specs):
            if spec is not None:
                mk = mask_arrs[m]
                ur_list[m] = ur_list[m] - spec.lam * (spec.U.T @ (al[mk] * mm[m, mk]))
        n_iter += 1
        refresh_noise(allow_tau=False, robust_sigma=True)
        a_mat, w_list, d_list = build_suff()

    # Joint IBSS refinement
    for _ in range(50):
        n_iter += 1
        max_diff = 0.0
        for l_idx in range(len(alphas)):
            for m, spec in enumerate(specs):
                if spec is not None:
                    mk = mask_arrs[m]
                    ur_list[m] = ur_list[m] + spec.lam * (spec.U.T @ (alphas[l_idx][mk] * mu_mats[l_idx][m, mk]))
            c_mat = build_c(ur_list, w_list)
            al_n, mm_n, mm2_n, lv_n, lm_n, vl_n, rl_n = _mv_ser_step(a_mat, c_mat, scale_vec, lp)
            max_diff = max(max_diff, float(np.max(np.abs(al_n - alphas[l_idx]))))
            alphas[l_idx] = al_n
            mu_mats[l_idx] = mm_n
            mu2_mats[l_idx] = mm2_n
            lbf_vars[l_idx] = lv_n
            lbfs[l_idx] = lm_n
            vs[l_idx] = vl_n
            rhos[l_idx] = rl_n
            for m, spec in enumerate(specs):
                if spec is not None:
                    mk = mask_arrs[m]
                    ur_list[m] = ur_list[m] - spec.lam * (spec.U.T @ (al_n[mk] * mm_n[m, mk]))

        keep = [i for i, vl in enumerate(vs) if vl > 0.0 and lbfs[i] > 1e-6]
        if len(keep) < len(alphas):
            alphas = [alphas[i] for i in keep]
            mu_mats = [mu_mats[i] for i in keep]
            mu2_mats = [mu2_mats[i] for i in keep]
            lbf_vars = [lbf_vars[i] for i in keep]
            lbfs = [lbfs[i] for i in keep]
            vs = [vs[i] for i in keep]
            rhos = [rhos[i] for i in keep]
            max_diff = max(max_diff, 1e-2)

        nd = refresh_noise()
        a_mat, w_list, d_list = build_suff()
        if max_diff < 1e-4 and nd < 1e-3:
            converged = True
            break

    q_active = [sigmoid(lm - log_prior_odds) for lm in lbfs]
    if alphas:
        alpha_arr = np.stack(alphas, axis=0)
        # Report inverse-scale-averaged (reference ancestry 0 scale) mu & mu2
        w_sc = scale_vec / np.sum(scale_vec)
        mu_arr = np.stack([np.sum(w_sc[:, None] * mm, axis=0) for mm in mu_mats], axis=0)
        mu2_arr = np.stack([np.sum(w_sc[:, None] * mm2, axis=0) for mm2 in mu2_mats], axis=0)
        lbf_var_arr = np.stack(lbf_vars, axis=0)
        lbf_arr = np.array(lbfs, dtype=np.float64)
        qa_arr = np.array(q_active, dtype=np.float64)[:, None]
        pip = np.clip(1.0 - np.prod(1.0 - np.clip(qa_arr * alpha_arr, 0.0, 1.0), axis=0), 0.0, 1.0)
        beta_mean = np.sum(qa_arr * alpha_arr * mu_arr, axis=0)
    else:
        alpha_arr = np.zeros((0, p))
        mu_arr = np.zeros((0, p))
        mu2_arr = np.zeros((0, p))
        lbf_var_arr = np.zeros((0, p))
        lbf_arr = np.zeros(0)
        pip = np.zeros(p)
        beta_mean = np.zeros(p)

    # Max corruption probabilities across ancestries
    flip_prob = np.zeros(p, dtype=np.float64)
    outlier_prob = np.zeros(p, dtype=np.float64)
    for m, spec in enumerate(specs):
        if spec is None:
            continue
        mk = mask_arrs[m]
        b_m = np.zeros(p, dtype=np.float64)
        for al, mm, qa in zip(alphas, mu_mats, q_active):
            b_m += qa * al * mm[m]
        ur_f = uz_raw_list[m] - spec.lam * (spec.U.T @ b_m[mk])
        _, fp, op, _ = _corruption_estep(spec, z_full_list[m][mk], ur_f, s2_gc_list[m], s_rob_list[m], tau2s[m], score_only=True)
        wr = w_rep_list[m]
        flip_prob[mk] = np.maximum(flip_prob[mk], wr * fp)
        outlier_prob[mk] = np.maximum(outlier_prob[mk], wr * op)

    css = _extract_mv_cs(R_full_list, mask_arrs, alphas, lbfs, vs, q_active, float(coverage), log_prior_odds)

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
        sigma2=float(np.mean(sigma2s)),
        s_mismatch=float(np.mean(s_miss)),
        tau2_inf=float(np.mean(tau2s)),
        outlier_prob=np.clip(outlier_prob, 0.0, 1.0),
        flip_prob=np.clip(flip_prob, 0.0, 1.0),
        elbo=float(np.sum([max(0.0, lm) for lm in lbfs])),
        converged=bool(converged),
        n_iter=int(n_iter),
        diagnostics={
            "n_ancestries": int(M),
            "sigma2_per_ancestry": [float(x) for x in sigma2s],
            "s_mismatch_per_ancestry": [float(x) for x in s_miss],
            "tau2_per_ancestry": [float(x) for x in tau2s],
            "rho_per_component": [float(x) for x in rhos],
            "n_cs": int(len(css)),
        },
    )


def finemap_multi_ancestry(
    z_list: list[np.ndarray],
    R_list: list[np.ndarray],
    n_list: list[float] | None = None,
    masks: list[np.ndarray] | None = None,
    annotations: np.ndarray | None = None,
    coverage: float = 0.95,
    device: str | None = None,
    backend: str | None = None,
    n_threads: int | None = None,
) -> FineMapResult:
    """Zero-tuning-knob multi-ancestry joint fine-mapping with per-ancestry mismatch modeling."""
    device, be, nt = validate_runtime_args(device, backend, n_threads)
    if not (np.isfinite(float(coverage)) and 0.0 < float(coverage) < 1.0):
        raise ValueError(f"coverage must be in (0, 1), got {coverage}")
    M = len(z_list)
    if M == 0 or len(R_list) != M:
        raise ValueError("z_list and R_list must be non-empty and have the same length")
    if n_list is not None:
        if len(n_list) != M:
            raise ValueError(f"n_list length {len(n_list)} != len(z_list) {M}")
        n_list = [validate_optional_n(x, f"n_list[{i}]") for i, x in enumerate(n_list)]  # type: ignore[misc]
    p = np.asarray(z_list[0]).shape[0] if np.asarray(z_list[0]).ndim >= 1 else 0
    A_arr: np.ndarray | None = None
    if annotations is not None:
        A_arr = np.asarray(annotations, dtype=np.float64)
        if A_arr.ndim == 1:
            A_arr = A_arr[:, None]
        if A_arr.ndim != 2 or A_arr.shape[0] != p:
            raise ValueError(f"annotations shape {A_arr.shape} incompatible with p={p}")
        if not np.all(np.isfinite(A_arr)):
            raise ValueError("annotations contain non-finite values")
    res = _solve_multi_core(z_list, R_list, n_list, masks, None, float(coverage), device, be, nt)
    if A_arr is not None and A_arr.shape[1] > 0:
        for _ in range(2):
            _, _, lps = _fit_ard_logistic_weights([A_arr], [res.pip])
            res = _solve_multi_core(z_list, R_list, n_list, masks, lps[0], float(coverage), device, be, nt)
    return res
