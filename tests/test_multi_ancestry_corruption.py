"""Regression tests for cascade-free corruption probabilities in finemap_multi_ancestry."""
from __future__ import annotations

import numpy as np

import apsidal


def _ar1(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    return 0.5 * (R + R.T)


def test_multi_ancestry_allele_flip_no_neighbor_outlier_cascade():
    """An allele flip in one ancestry must not falsely flag clean LD neighbors as outliers."""
    rng = np.random.default_rng(42)
    p = 80
    R = _ar1(p, 0.90)
    L = np.linalg.cholesky(R)
    z1 = 14.0 * R[:, 30] + L @ rng.normal(size=p)
    z2 = 14.0 * R[:, 30] + L @ rng.normal(size=p)
    z1[31] = -z1[31]

    res_single_1 = apsidal.finemap(z1, R)
    res_single_2 = apsidal.finemap(z2, R)
    res_multi = apsidal.finemap_multi_ancestry([z1, z2], [R, R])

    clean = np.ones(p, dtype=bool)
    clean[31] = False

    assert res_multi.flip_prob[31] > 0.5
    assert float(np.max(res_multi.flip_prob[clean])) < 0.05
    assert float(np.max(res_multi.outlier_prob[clean])) < 0.05
    assert float(res_multi.outlier_prob[30]) < 0.05
    assert float(res_multi.outlier_prob[32]) < 0.05
    assert np.allclose(res_multi.flip_prob, np.maximum(res_single_1.flip_prob, res_single_2.flip_prob), atol=1e-12)
    assert np.allclose(res_multi.outlier_prob, np.maximum(res_single_1.outlier_prob, res_single_2.outlier_prob), atol=1e-12)
    assert any(30 in cs["indices"] for cs in res_multi.credible_sets)


def test_multi_ancestry_outlier_spike_no_neighbor_cascade():
    """A localized outlier spike in one ancestry must not cascade onto clean LD neighbors."""
    rng = np.random.default_rng(101)
    p = 80
    R = _ar1(p, 0.90)
    L = np.linalg.cholesky(R)
    z1 = 14.0 * R[:, 30] + L @ rng.normal(size=p)
    z2 = 14.0 * R[:, 30] + L @ rng.normal(size=p)
    z1[35] += 18.0

    res_multi = apsidal.finemap_multi_ancestry([z1, z2], [R, R])

    clean = np.ones(p, dtype=bool)
    clean[35] = False

    assert res_multi.outlier_prob[35] > 0.5
    assert float(np.max(res_multi.outlier_prob[clean])) < 0.05
    assert float(np.max(res_multi.flip_prob[clean])) < 0.05
    assert any(30 in cs["indices"] for cs in res_multi.credible_sets)


def test_multi_ancestry_corruption_respects_masks():
    """A corrupted variant masked out in its ancestry must report exact 0.0 corruption probability."""
    rng = np.random.default_rng(7)
    p = 50
    R = _ar1(p, 0.88)
    L = np.linalg.cholesky(R)
    z1 = 12.0 * R[:, 20] + L @ rng.normal(size=p)
    z2 = 12.0 * R[:, 20] + L @ rng.normal(size=p)
    z1[2] = -40.0   # extreme corruption at a masked-out index in ancestry 0
    z1[21] = -z1[21]  # unmasked flip in ancestry 0
    m1 = np.ones(p, dtype=bool)
    m1[2] = False
    m2 = np.ones(p, dtype=bool)
    m2[2] = False

    res = apsidal.finemap_multi_ancestry([z1, z2], [R, R], masks=[m1, m2])
    assert float(res.flip_prob[2]) == 0.0
    assert float(res.outlier_prob[2]) == 0.0
    assert res.flip_prob[21] > 0.5
    assert float(np.max(res.outlier_prob)) < 0.05
