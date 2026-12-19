"""Regression tests preserving canonical isolated variants when a coupled block is indefinite."""
from __future__ import annotations

import math

import numpy as np

import apsidal
from apsidal import _finemap, _reference, _spectral


def _indefinite_mixed_ld(seed: int = 55) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(15, 25))
    R25 = np.corrcoef(A, rowvar=False)
    R25[0, 1] = R25[1, 0] = 0.99
    R25[1, 2] = R25[2, 1] = 0.99
    R25[0, 2] = R25[2, 0] = -0.8
    R = np.eye(30, dtype=np.float64)
    R[:25, :25] = R25
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    return R


def test_isolated_causal_survives_indefinite_coupled_block():
    """An isolated variant (e_j, lam=1) must not be zeroed out by a disconnected indefinite block."""
    R = _indefinite_mixed_ld(55)
    z = np.zeros(30, dtype=np.float64)
    z[27] = 12.0

    res = apsidal.finemap(z, R)
    assert res.diagnostics["lam_min_raw"] < -0.25
    assert float(res.pip[27]) > 0.99
    assert any(27 in cs["indices"] for cs in res.credible_sets)

    # Pure-Python fallback matches
    res_np = apsidal.finemap(z, R, backend="numpy")
    assert abs(float(res_np.pip[27]) - float(res.pip[27])) < 1e-12


def test_isolated_indefinite_ld_twin_reference_parity_and_null():
    """Fast solver and explicit twin reference agree to <1e-11 on mixed isolated + indefinite LD."""
    R = _indefinite_mixed_ld(55)
    rng = np.random.default_rng(91)
    z = rng.normal(scale=0.3, size=30)
    z[27] = 11.0

    ref = _reference.reference_finemap_fixed_noise(z, R, sigma2=1.0, s=0.05, tau2=0.1)
    spec = _spectral.prepare_spectral_ld(R)
    lp = np.full(30, -math.log(30))
    lo = math.log(1.0 + spec.m_eff)
    fast = _finemap._run_ibss_fit(
        spec, spec.U.T @ z, lp, lp, 1.0, 0.05, 0.1, np.ones(30, dtype=bool),
        lo, 0.5, 30, max_phase2=80, lock_noise_phase1=True, lock_noise_phase2=True,
    )
    qa = np.array([_spectral.sigmoid(lm - lo) for lm in fast["lbfs"]])[:, None]
    pip_f = 1.0 - np.prod(1.0 - qa * np.stack(fast["alphas"]), axis=0)
    assert float(ref["pip"][27]) > 0.99
    assert float(np.max(np.abs(ref["pip"] - pip_f))) < 1e-11

    # Pure null on mixed isolated + indefinite LD produces zero false credible sets
    z_null = rng.normal(size=30)
    r_null = apsidal.finemap(z_null, R)
    assert len(r_null.credible_sets) == 0


def test_pool_nullspace_and_active_mask_preserve_isolated_modes():
    """pool_nullspace_energy and active_spectral_mask keep isolated modes at lam=1 under tol>=1."""
    R = _indefinite_mixed_ld(55)
    spec = _spectral.prepare_spectral_ld(R)
    q = np.ones(30, dtype=np.float64)
    lam_p, _, _ = _spectral.pool_nullspace_energy(spec.lam, q, lam_min_raw=spec.lam_min_raw, is_isolated=spec.is_isolated)
    act = _spectral.active_spectral_mask(lam_p, q, lam_min_raw=spec.lam_min_raw, is_isolated=spec.is_isolated)
    assert np.all(lam_p[spec.is_isolated] == 1.0)
    assert np.all(act[spec.is_isolated])
