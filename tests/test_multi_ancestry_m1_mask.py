"""Regression tests for M=1 masked-variant contract parity in finemap_multi_ancestry."""
from __future__ import annotations

import numpy as np
import pytest

import apsidal


def _ar1(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    return 0.5 * (R + R.T)


def test_multi_ancestry_m1_allows_masked_out_nans():
    """M=1 finemap_multi_ancestry must accept masked-out NaN entries just like M>=2."""
    p = 15
    R = _ar1(p, 0.75)
    z = 10.0 * R[:, 4]
    z_nan = z.copy()
    z_nan[12:] = np.nan
    R_nan = R.copy()
    R_nan[12:, :] = np.nan
    R_nan[:, 12:] = np.nan
    mk = np.ones(p, dtype=bool)
    mk[12:] = False

    res_m1 = apsidal.finemap_multi_ancestry([z_nan], [R_nan], masks=[mk])
    res_clean = apsidal.finemap(z[mk], R[np.ix_(mk, mk)])

    assert float(res_m1.pip[4]) > 0.99
    assert np.all(res_m1.pip[~mk] == 0.0)
    assert np.allclose(res_m1.pip[mk], res_clean.pip, atol=1e-12)
    assert any(4 in cs["indices"] for cs in res_m1.credible_sets)

    # All-false mask with NaN entries also returns clean zero result
    res_empty = apsidal.finemap_multi_ancestry([z_nan], [R_nan], masks=[np.zeros(p, dtype=bool)])
    assert np.all(res_empty.pip == 0.0) and res_empty.credible_sets == []


def test_multi_ancestry_m1_still_rejects_unmasked_nans_and_bad_mask_len():
    """Unmasked NaNs and wrong masks list length must still raise ValueError for M=1."""
    p = 10
    R = _ar1(p, 0.7)
    z = 9.0 * R[:, 2]
    z_bad = z.copy()
    z_bad[2] = np.nan
    mk = np.ones(p, dtype=bool)
    mk[9] = False

    with pytest.raises(ValueError):
        apsidal.finemap_multi_ancestry([z_bad], [R], masks=[mk])
    with pytest.raises(ValueError, match="masks length mismatch"):
        apsidal.finemap_multi_ancestry([z], [R], masks=[mk, mk])
