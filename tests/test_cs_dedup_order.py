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
