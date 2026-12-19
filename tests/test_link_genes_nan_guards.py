"""Regression tests guarding link_genes against non-finite evidence values."""
from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import apsidal


def _ar1(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    return 0.5 * (R + R.T)


def _fixture():
    p = 20
    R = _ar1(p, 0.75)
    z = 10.0 * R[:, 5]
    fm = apsidal.finemap(z, R)
    pos = np.arange(100_000, 100_000 + p * 1000, 1000, dtype=np.float64)
    genes = pd.DataFrame({
        "gene_id": ["ENSG1", "ENSG2"],
        "gene_name": ["G1", "G2"],
        "tss": [105_000.0, 115_000.0],
        "start": [104_000.0, 114_000.0],
        "end": [108_000.0, 118_000.0],
    })
    return fm, pos, genes


def _by_name(out: dict) -> dict[str, float]:
    return {g["gene_name"]: float(g["posterior"]) for g in out["gene_scores"]}


def test_link_genes_ignores_nan_and_na_in_eqtl_coloc_and_intaglio():
    """Non-finite or pd.NA pp_h4, snp_pp_h4, or p_link entries must not poison link_genes posteriors."""
    fm, pos, genes = _fixture()
    base = _by_name(apsidal.link_genes(fm, pos, genes))

    # 1. NaN and pd.NA pp_h4 in eqtl_coloc are skipped cleanly
    for bad_pp4 in (float("nan"), pd.NA):
        out_pp4 = apsidal.link_genes(
            fm, pos, genes,
            eqtl_coloc=[{"gene_id": "ENSG1", "pp_h4": bad_pp4, "snp_pp_h4": fm.pip}],
        )
        json.dumps(out_pp4, allow_nan=False)
        scores = _by_name(out_pp4)
        assert all(math.isfinite(v) for v in scores.values())
        assert abs(scores["G1"] - base["G1"]) < 1e-12

    # 2. NaN entry inside snp_pp_h4 is treated as 0.0 (exact match to explicit 0.0)
    sp_nan = fm.pip.copy()
    sp_nan[0] = np.nan
    sp_zero = fm.pip.copy()
    sp_zero[0] = 0.0
    out_sp = apsidal.link_genes(
        fm, pos, genes,
        eqtl_coloc=[{"gene_id": "ENSG1", "pp_h4": 0.9, "snp_pp_h4": sp_nan}],
    )
    out_sp0 = apsidal.link_genes(
        fm, pos, genes,
        eqtl_coloc=[{"gene_id": "ENSG1", "pp_h4": 0.9, "snp_pp_h4": sp_zero}],
    )
    json.dumps(out_sp, allow_nan=False)
    assert abs(_by_name(out_sp)["G1"] - _by_name(out_sp0)["G1"]) < 1e-12
    assert abs(_by_name(out_sp)["G2"] - _by_name(out_sp0)["G2"]) < 1e-12

    # 3. Positive control: finite INTAGLIO link on chrom="chr1" with chrom=1 raises G2 posterior
    idf_pos = pd.DataFrame({
        "chrom": ["chr1"],
        "start": [104_000.0],
        "end": [106_000.0],
        "gene_name": ["G2"],
        "p_link": [0.8],
    })
    pos_scores = _by_name(apsidal.link_genes(fm, pos, genes, chrom=1, intaglio_links=idf_pos))
    assert pos_scores["G2"] > base["G2"] + 0.01

    # 4. NaN and nullable Float64 pd.NA p_link on the exact same matched row are skipped cleanly
    for idf_bad in (
        pd.DataFrame({"chrom": ["chr1"], "start": [104_000.0], "end": [106_000.0], "gene_name": ["G2"], "p_link": [float("nan")]}),
        pd.DataFrame({"chrom": ["chr1"], "start": pd.array([104_000.0], dtype="Float64"), "end": pd.array([106_000.0], dtype="Float64"), "gene_name": ["G2"], "p_link": pd.array([pd.NA], dtype="Float64")}),
    ):
        out_int = apsidal.link_genes(fm, pos, genes, chrom=1, intaglio_links=idf_bad)
        json.dumps(out_int, allow_nan=False)
        scores = _by_name(out_int)
        assert all(math.isfinite(v) for v in scores.values())
        assert abs(scores["G2"] - base["G2"]) < 1e-12


def test_link_genes_rejects_nonfinite_pip():
    """Non-finite finemap_result.pip raises ValueError rather than propagating NaN."""
    fm, pos, genes = _fixture()
    bad_pip = fm.pip.copy()
    bad_pip[0] = np.nan
    with pytest.raises(ValueError, match="pip"):
        apsidal.link_genes(replace(fm, pip=bad_pip), pos, genes)
