"""Regression tests for order-invariant LBF-descending credible-set deduplication."""
from __future__ import annotations

import itertools

import numpy as np

import apsidal
from apsidal import _finemap, _multi


def _ar1(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    return 0.5 * (R + R.T)


def test_extract_credible_sets_dedup_is_order_invariant():
    """A stronger superset CS must deduplicate all overlapping weaker subsets regardless of input order."""
    R = _ar1(20, 0.85)
    aA = np.zeros(20); aA[0:2] = 0.5
    aB = np.zeros(20); aB[2:4] = 0.5
    aC = np.zeros(20); aC[0:4] = 0.25
    comps = [
        (aA, 10.0, 10.0, 0.99),
        (aB, 5.0, 10.0, 0.99),
        (aC, 20.0, 10.0, 0.99),
    ]
    for perm in itertools.permutations(comps):
        al = [c[0] for c in perm]
        lb = [c[1] for c in perm]
        vs = [c[2] for c in perm]
        qa = [c[3] for c in perm]
        cs_fm = _finemap._extract_credible_sets(R, al, lb, vs, qa, 0.95, 1.0)
        cs_mv = _multi._extract_mv_cs([R], [np.ones(20, dtype=bool)], al, lb, vs, qa, 0.95, 1.0)
        assert len(cs_fm) == 1 and cs_fm[0]["indices"] == [0, 1, 2, 3]
        assert len(cs_mv) == 1 and cs_mv[0]["indices"] == [0, 1, 2, 3]


def test_extract_credible_sets_equal_lbf_tie_breaks_by_larger_v():
    """When two overlapping sets have equal LBF, the one with larger prior variance V wins regardless of order."""
    R = _ar1(20, 0.85)
    a_small_v = np.zeros(20); a_small_v[0:2] = 0.5
    a_big_v = np.zeros(20); a_big_v[0:3] = 1.0 / 3.0
    comps = [(a_small_v, 15.0, 5.0, 0.99), (a_big_v, 15.0, 25.0, 0.99)]
    for perm in itertools.permutations(comps):
        al = [c[0] for c in perm]
        lb = [c[1] for c in perm]
        vs = [c[2] for c in perm]
        qa = [c[3] for c in perm]
        cs_fm = _finemap._extract_credible_sets(R, al, lb, vs, qa, 0.95, 1.0)
        cs_mv = _multi._extract_mv_cs([R], [np.ones(20, dtype=bool)], al, lb, vs, qa, 0.95, 1.0)
        assert len(cs_fm) == 1 and cs_fm[0]["indices"] == [0, 1, 2]
        assert len(cs_mv) == 1 and cs_mv[0]["indices"] == [0, 1, 2]


def test_multi_ancestry_components_sorted_descending_and_aligned():
    """finemap_multi_ancestry sorts components by descending LBF with alpha, mu, and lbf_variable aligned."""
    rng = np.random.default_rng(17)
    p = 60
    R = _ar1(p, 0.8)
    L = np.linalg.cholesky(R)
    z1 = 7.0 * R[:, 10] + 14.0 * R[:, 45] + L @ rng.normal(size=p)
    z2 = 6.5 * R[:, 10] + 13.0 * R[:, 45] + L @ rng.normal(size=p)
    res = apsidal.finemap_multi_ancestry([z1, z2], [R, R])
    assert res.lbf.size >= 2
    assert np.all(np.diff(res.lbf) <= 1e-12)
    # Stronger signal (SNP 45) must be component 0, weaker signal (SNP 10) component 1
    assert int(np.argmax(res.alpha[0])) == 45
    assert int(np.argmax(res.lbf_variable[0])) == 45
    assert int(np.argmax(res.alpha[1])) == 10
    assert int(np.argmax(res.lbf_variable[1])) == 10
    for cs in res.credible_sets:
        k = cs["component"]
        assert abs(cs["lbf"] - float(res.lbf[k])) < 1e-12
        assert int(np.argmax(res.alpha[k])) in cs["indices"]
        assert int(np.argmax(res.lbf_variable[k])) in cs["indices"]


def test_multi_ancestry_resorts_out_of_order_components():
    """Verify the LBF re-sort when the forward pass adds components out of order."""
    p = 40
    R0 = _ar1(p, 0.75)
    R1 = _ar1(p, 0.68)
    z0 = -15.5 * R0[:, 15] + 13.0 * R0[:, 17]
    z1 = 0.5 * (-15.5 * R1[:, 15] + 13.0 * R1[:, 17])

    res = apsidal.finemap_multi_ancestry([z0, z1], [R0, R1])
    rhos = res.diagnostics["rho_per_component"]
    assert res.lbf.size == 3
    assert len(rhos) == 3
    # Without the re-sort in _solve_multi_core, SNP 15 enters before SNP 17
    # with a much smaller LBF (~35.8 vs ~89.0) and a higher rho (0.95 vs 0.75).
    assert np.all(np.diff(res.lbf) <= 1e-12)
    assert res.lbf[0] > res.lbf[1] + 1.0
    assert [int(np.argmax(a)) for a in res.alpha] == [17, 15, 15]
    assert [int(np.argmax(lv)) for lv in res.lbf_variable] == [17, 15, 15]
    assert res.mu[0, 17] > 0.0
    assert res.mu[1, 15] < 0.0
    assert res.mu[2, 15] < 0.0
    assert np.all(res.mu2 >= res.mu ** 2 - 1e-12)
    assert rhos[0] < rhos[1]
    assert rhos[2] < rhos[0]
    assert len(res.credible_sets) >= 1
    seen_comps = set()
    for cs in res.credible_sets:
        k = cs["component"]
        assert 0 <= k < res.lbf.size and k not in seen_comps
        seen_comps.add(k)
        assert abs(cs["lbf"] - float(res.lbf[k])) < 1e-12
        assert int(np.argmax(res.alpha[k])) in cs["indices"]
        assert int(np.argmax(res.lbf_variable[k])) in cs["indices"]


def test_multi_ancestry_resorts_out_of_order_two_component_pair():
    """Verify the re-sort swaps a two-component pair entered out of order during the forward pass."""
    p = 40
    R0 = _ar1(p, 0.70)
    R1 = _ar1(p, 0.20)
    z0 = -14.0 * R0[:, 15] + 14.0 * R0[:, 17]
    z1 = -14.0 * R1[:, 15] + 14.0 * R1[:, 17]

    res = apsidal.finemap_multi_ancestry([z0, z1], [R0, R1])
    assert res.lbf.size == 2
    assert np.all(np.diff(res.lbf) <= 1e-12)
    # Without the re-sort, SNP 15 enters first (LBF ~185.04) ahead of SNP 17 (~186.08).
    assert [int(np.argmax(a)) for a in res.alpha] == [17, 15]
    assert [int(np.argmax(lv)) for lv in res.lbf_variable] == [17, 15]
    assert res.mu[0, 17] > 0.0
    assert res.mu[1, 15] < 0.0
    assert np.all(res.mu2 >= res.mu ** 2 - 1e-12)
    assert len(res.credible_sets) >= 1
    seen_comps = set()
    for cs in res.credible_sets:
        k = cs["component"]
        assert 0 <= k < res.lbf.size and k not in seen_comps
        seen_comps.add(k)
        assert abs(cs["lbf"] - float(res.lbf[k])) < 1e-12
        assert int(np.argmax(res.alpha[k])) in cs["indices"]
        assert int(np.argmax(res.lbf_variable[k])) in cs["indices"]
