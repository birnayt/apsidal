"""Cached spectral decomposition and input validation utilities."""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

_EIGH_CACHE_MAX_BYTES = 512 * 1024 * 1024  # 512 MiB byte budget
_EIGH_CACHE_BYTES = 0
_EIGH_CACHE: OrderedDict[tuple[int, bool, bytes], tuple[int, "SpectralLD"]] = OrderedDict()


@dataclass(frozen=True)
class SpectralLD:
    """Symmetrized LD matrix and its exact eigendecomposition."""

    R: np.ndarray
    U: np.ndarray
    U2: np.ndarray
    lam: np.ndarray
    is_isolated: np.ndarray
    lam_min_raw: float
    m_eff: float
    rank_pos: int


def validate_z_R(z: np.ndarray, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate summary z-scores and LD correlation matrix, raising ValueError on bad input."""
    z_arr = np.asarray(z, dtype=np.float64)
    R_arr = np.asarray(R, dtype=np.float64)
    if z_arr.ndim != 1:
        raise ValueError(f"z must be 1D, got shape {z_arr.shape}")
    p = z_arr.shape[0]
    if p == 0:
        raise ValueError("z must be non-empty")
    if R_arr.ndim != 2 or R_arr.shape != (p, p):
        raise ValueError(f"R must have shape ({p}, {p}), got {R_arr.shape}")
    if not np.all(np.isfinite(z_arr)):
        raise ValueError("z contains non-finite values")
    if np.any(np.abs(z_arr) > 1e100):
        raise ValueError("z contains values exceeding float64 square-safe limit (1e100)")
    if not np.all(np.isfinite(R_arr)):
        raise ValueError("R contains non-finite values")
    if float(np.max(np.abs(R_arr - R_arr.T))) > 1e-3:
        raise ValueError("R must be symmetric (max |R - R^T| > 1e-3)")
    if float(np.max(np.abs(np.diag(R_arr) - 1.0))) > 1e-3:
        raise ValueError("R must have unit diagonal (max |diag(R) - 1| > 1e-3)")
    if float(np.max(np.abs(R_arr))) > 1.0 + 1e-3:
        raise ValueError("R entries must lie in [-1, 1] (within 1e-3 tolerance)")
    return z_arr.copy(), R_arr


def validate_runtime_args(
    device: str | None,
    backend: str | None,
    n_threads: int | None,
) -> tuple[str | None, str, int]:
    """Validate public runtime controls (device, backend, n_threads)."""
    if device is not None and device not in ("auto", "cpu", "cuda"):
        raise ValueError(f"device must be one of None, 'auto', 'cpu', 'cuda'; got {device!r}")
    if backend is not None and backend not in ("auto", "cpp", "numpy"):
        raise ValueError(f"backend must be one of None, 'auto', 'cpp', 'numpy'; got {backend!r}")
    be = "auto" if backend is None else str(backend)
    if be == "cpp":
        from . import _native
        if not _native.native_available():
            raise RuntimeError("backend='cpp' requested, but optional C++20 accelerator is not built")
    if n_threads is None:
        nt = 1
    else:
        if isinstance(n_threads, bool) or not isinstance(n_threads, (int, np.integer)) or int(n_threads) < 1:
            raise ValueError(f"n_threads must be a positive integer or None; got {n_threads!r}")
        nt = int(n_threads)
    return device, be, nt


def validate_optional_n(n: float | None, name: str = "n") -> float | None:
    if n is None:
        return None
    if isinstance(n, bool):
        raise ValueError(f"{name} must be a positive finite number")
    nv = float(n)
    if not np.isfinite(nv) or nv <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {n!r}")
    return nv


def _want_cuda(device: str | None, n_dim: int) -> bool:
    if device == "cpu":
        return False
    if device == "cuda" or (device in (None, "auto") and n_dim >= 1024):
        try:
            import torch
            return bool(torch.cuda.is_available())
        except Exception:
            return False
    return False


def clear_ld_cache() -> None:
    global _EIGH_CACHE_BYTES
    _EIGH_CACHE.clear()
    _EIGH_CACHE_BYTES = 0


def prepare_spectral_ld(R: np.ndarray, device: str | None = None) -> SpectralLD:
    """Return cached exact eigendecomposition of symmetrized unit-diagonal R."""
    global _EIGH_CACHE_BYTES
    R_c = np.ascontiguousarray(R, dtype=np.float64)
    p = R_c.shape[0]
    want_cuda_key = (device == "cuda") or (device in (None, "auto") and p >= 1024)
    digest = hashlib.blake2b(R_c.ravel().view(np.uint8), digest_size=16).digest()
    key = (p, want_cuda_key, digest)
    cached = _EIGH_CACHE.get(key)
    if cached is not None:
        _EIGH_CACHE.move_to_end(key)
        return cached[1]

    R_sym = 0.5 * (R_c + R_c.T)
    np.fill_diagonal(R_sym, 1.0)
    np.clip(R_sym, -1.0, 1.0, out=R_sym)

    if p == 1:
        spec = SpectralLD(
            R=R_sym,
            U=np.ones((1, 1), dtype=np.float64),
            U2=np.ones((1, 1), dtype=np.float64),
            lam=np.ones(1, dtype=np.float64),
            is_isolated=np.ones(1, dtype=bool),
            lam_min_raw=1.0,
            m_eff=1.0,
            rank_pos=1,
        )
    else:
        # Peel off isolated/uncorrelated variants (exact canonical basis vectors e_j, lam = 1)
        # so eigh never mixes them into an arbitrary rotation and pooling leaves them intact.
        off_abs = np.sum(np.abs(R_sym), axis=1) - 1.0
        iso_mask = off_abs <= 1e-12
        iso_idx = np.flatnonzero(iso_mask)
        cpl_idx = np.flatnonzero(~iso_mask)
        n_iso = int(iso_idx.size)
        n_cpl = int(cpl_idx.size)
        vals = np.empty(p, dtype=np.float64)
        vecs = np.zeros((p, p), dtype=np.float64)
        is_isolated = np.zeros(p, dtype=bool)
        if n_cpl > 0:
            R_sub = np.ascontiguousarray(R_sym[np.ix_(cpl_idx, cpl_idx)], dtype=np.float64)
            use_cuda = _want_cuda(device, n_cpl)
            if use_cuda:
                import torch
                tR = torch.from_numpy(R_sub).to(device="cuda", dtype=torch.float64)
                tv, tu = torch.linalg.eigh(tR)
                vs, us = tv.cpu().numpy(), tu.cpu().numpy()
            else:
                vs, us = eigh(R_sub, check_finite=False)
            max_idx = np.argmax(np.abs(us), axis=0)
            signs = np.sign(us[max_idx, np.arange(n_cpl)])
            signs[signs == 0.0] = 1.0
            us = us * signs[None, :]
            vals[:n_cpl] = vs
            vecs[np.ix_(cpl_idx, np.arange(n_cpl))] = us
        if n_iso > 0:
            vals[n_cpl:] = 1.0
            vecs[iso_idx, np.arange(n_cpl, p)] = 1.0
            is_isolated[n_cpl:] = True
        # Keep ascending eigenvalue order (stable so isolated variants keep canonical index order)
        ord_e = np.argsort(vals, kind="mergesort")
        vals = vals[ord_e]
        vecs = vecs[:, ord_e]
        is_isolated = is_isolated[ord_e]
        lam_min_raw = float(vals[0])
        lam = np.maximum(vals, 0.0)
        tol_pos = 1e-10 * max(1.0, float(lam[-1]))
        rank_pos = int(np.sum(lam > tol_pos))
        # Smooth Galwey effective number of independent tests: (sum sqrt(lam))^2 / sum(lam)
        lam_sum = float(np.sum(lam))
        if lam_sum > 0.0:
            m_eff = float((np.sum(np.sqrt(lam))) ** 2 / lam_sum)
        else:
            m_eff = float(p)
        m_eff = float(np.clip(m_eff, 1.0, float(p)))
        spec = SpectralLD(
            R=R_sym,
            U=vecs,
            U2=vecs * vecs,
            lam=lam,
            is_isolated=is_isolated,
            lam_min_raw=lam_min_raw,
            m_eff=m_eff,
            rank_pos=max(1, rank_pos),
        )

    nbytes = int(spec.R.nbytes + spec.U.nbytes + spec.U2.nbytes + spec.lam.nbytes + spec.is_isolated.nbytes)
    while len(_EIGH_CACHE) >= 2 and (_EIGH_CACHE_BYTES + nbytes) > _EIGH_CACHE_MAX_BYTES:
        _, (old_sz, _) = _EIGH_CACHE.popitem(last=False)
        _EIGH_CACHE_BYTES -= old_sz
    # Always retain at least the 2 most recent entries so same-LD and two-LD coloc(R1, R2)
    # on loci larger than 512 MiB (e.g. p = 5,000) do not self-evict and recompute eigh.
    _EIGH_CACHE[key] = (nbytes, spec)
    _EIGH_CACHE_BYTES += nbytes
    return spec


def spectral_variance(
    lam: np.ndarray,
    sigma2: float,
    s: float,
    tau2: float,
) -> np.ndarray:
    """Compute diagonal eigenvalues d_k of Sigma = sigma2*((1-s)*R + s*I) + tau2*R^2."""
    d = sigma2 * ((1.0 - s) * lam + s) + tau2 * (lam * lam)
    return np.maximum(d, 1e-12)


def apply_isolated_ld_variance(
    spec: SpectralLD,
    dv: np.ndarray,
    lam_clean: np.ndarray,
    uz: np.ndarray,
    sigma2: float,
    s: float,
) -> np.ndarray:
    """Add continuous exchangeable unobserved-LD variance to isolated (monomorphic) variants.

    When a locus contains both coupled (n_cpl > 0) and isolated (n_iso > 0) reference variants,
    an isolated variant has unobserved LD to the coupled block. Weighting the coupled block's
    excess signal energy sig_cpl = max(0, mean(uz_cpl^2) - 1) by the exact isotropic mismatch
    variance fraction w_mis = mean(clip((sigma2 * s) / d_cpl, 0, 1)) gives a smooth law with
    w_mis = 0 identically at s = 0 (even when sigma2 > 1 or tau2 > 0) and zero threshold gate.
    """
    iso_m = spec.is_isolated
    if not np.any(iso_m):
        return dv
    cpl_m = ~iso_m
    cpl_pos = cpl_m & (lam_clean > 0.0)
    if not np.any(cpl_pos):
        return dv
    sig_cpl = max(0.0, float(np.mean(uz[cpl_m] * uz[cpl_m])) - 1.0)
    if sig_cpl <= 0.0:
        return dv
    w_mis = float(np.mean(np.clip((sigma2 * s) / dv[cpl_pos], 0.0, 1.0)))
    if w_mis <= 0.0:
        return dv
    out = dv.copy()
    out[iso_m] = out[iso_m] + w_mis * sig_cpl
    return out


def logsumexp_1d(x: np.ndarray) -> float:
    """Numerically stable logsumexp for a 1D array."""
    if x.size == 0:
        return -np.inf
    m = float(np.max(x))
    if not np.isfinite(m):
        return m
    return m + float(np.log(np.sum(np.exp(x - m))))


def softmax_1d(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax for a 1D array."""
    m = float(np.max(x))
    if not np.isfinite(m):
        return np.full_like(x, 1.0 / max(1, x.size), dtype=np.float64)
    ex = np.exp(x - m)
    s = float(np.sum(ex))
    if s <= 0.0 or not np.isfinite(s):
        return np.full_like(x, 1.0 / max(1, x.size), dtype=np.float64)
    return ex / s


def sigmoid(x: float) -> float:
    """Numerically stable scalar sigmoid."""
    if x >= 0.0:
        ex = float(np.exp(-x))
        return 1.0 / (1.0 + ex)
    ex = float(np.exp(x))
    return ex / (1.0 + ex)


def active_spectral_mask(
    lam: np.ndarray,
    q: np.ndarray,
    lam_min_raw: float = 0.0,
    is_isolated: np.ndarray | None = None,
) -> np.ndarray:
    """Rotation-invariant active eigenmode mask (includes/excludes the full nullspace together)."""
    lam_max = max(1e-12, float(np.max(lam)))
    tol_lam = max(1e-5 * lam_max, 4.0 * max(0.0, -float(lam_min_raw)))
    pos = lam > tol_lam
    if is_isolated is not None:
        pos = pos | np.asarray(is_isolated, dtype=bool)
    null = ~pos
    d0 = int(np.sum(null))
    if d0 == 0:
        return pos
    q_pos = np.maximum(q, 0.0)
    q_mean = float(np.mean(q_pos)) if q_pos.size else 0.0
    tol_q = max(1e-4, 1e-5 * q_mean)
    q0_bar = float(np.sum(q_pos[null])) / float(d0)
    if q0_bar > tol_q:
        return np.ones_like(pos, dtype=bool)
    return pos


def pool_nullspace_energy(lam: np.ndarray, q: np.ndarray, lam_min_raw: float = 0.0, is_isolated: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, bool]:
    """Replace energies inside every degenerate eigenspace with their rotation-invariant mean.

    Because eigh is defined only up to an orthogonal rotation within each repeated eigenspace
    (such as ker(R) at lam = 0 or monomorphic variants at lam = 1), pooling q within each
    degenerate block preserves the exact Gaussian log-likelihood while guaranteeing strict
    invariance to orthogonal basis choice, BLAS thread count, and variant permutation.
    """
    lam_arr = np.asarray(lam, dtype=np.float64)
    q_out = np.maximum(np.asarray(q, dtype=np.float64), 0.0).copy()
    p = lam_arr.shape[0]
    if p == 0:
        return lam_arr.copy(), q_out, False
    lam_max = max(1e-12, float(np.max(lam_arr)))
    tol_null = max(1e-5 * lam_max, 4.0 * max(0.0, -float(lam_min_raw)))
    lam_out = np.where(lam_arr <= tol_null, 0.0, lam_arr)
    if is_isolated is not None:
        lam_out = np.where(np.asarray(is_isolated, dtype=bool), lam_arr, lam_out)

    # Pool only the coupled ker(R) nullspace (lam == 0); never pool repeated positive
    # eigenvalues (which would turn robust Student-t/median scoring into a mean).
    null = lam_out == 0.0
    if is_isolated is not None:
        null = null & (~np.asarray(is_isolated, dtype=bool))
    if int(np.sum(null)) > 1:
        q_out[null] = float(np.mean(q_out[null]))
    d0 = int(np.sum(null))
    has_null = False
    if d0 > 0:
        q0_bar = float(q_out[null][0])
        q_mean = float(np.mean(q_out))
        tol_q = max(1e-4, 1e-5 * q_mean)
        has_null = q0_bar > tol_q
    return lam_out, q_out, has_null
