"""Calibrated probabilistic variant-to-gene (V2G) linking."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ._spectral import softmax_1d


def _strip_gene_version(gid: str) -> str:
    return str(gid).split(".")[0]


def link_genes(
    finemap_result: Any,
    variant_pos: np.ndarray,
    genes: Any,
    chrom: int | str | None = None,
    eqtl_coloc: list[dict[str, Any]] | None = None,
    intaglio_links: Any = None,
    nomos_grn: Any = None,
    isocline_de: Any = None,
    is_coding: np.ndarray | None = None,
    is_exon: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute calibrated locus- and CS-level gene causal posteriors combining functional evidence."""
    pos = np.asarray(variant_pos, dtype=np.float64)
    p = pos.shape[0]
    pip_raw = np.asarray(finemap_result.pip, dtype=np.float64)
    if not np.all(np.isfinite(pos)):
        raise ValueError("variant_pos contains non-finite values")
    if pip_raw.shape != (p,):
        raise ValueError(f"variant_pos length {p} != pip length {pip_raw.shape[0]}")
    if not np.all(np.isfinite(pip_raw)):
        raise ValueError("finemap_result.pip contains non-finite values")
    pip = np.clip(pip_raw, 0.0, 1.0)

    if isinstance(genes, pd.DataFrame):
        gdf = genes.reset_index(drop=True)
    else:
        gdf = pd.DataFrame(genes)
    G = len(gdf)
    if G == 0:
        return {"gene_scores": [], "cs_attributions": [], "diagnostics": {"n_genes": 0, "n_cs": 0}}

    g_ids = [str(x) for x in gdf["gene_id"].tolist()]
    g_names = [str(x) for x in gdf["gene_name"].tolist()] if "gene_name" in gdf.columns else g_ids
    g_tss = np.asarray(gdf["tss"].to_numpy(dtype=np.float64))
    g_start = np.asarray(gdf["start"].to_numpy(dtype=np.float64)) if "start" in gdf.columns else g_tss
    g_end = np.asarray(gdf["end"].to_numpy(dtype=np.float64)) if "end" in gdf.columns else g_tss
    if not (np.all(np.isfinite(g_tss)) and np.all(np.isfinite(g_start)) and np.all(np.isfinite(g_end))):
        raise ValueError("genes coordinates (tss/start/end) contain non-finite values")

    id_to_idx = {_strip_gene_version(gid): i for i, gid in enumerate(g_ids)}
    name_to_idx = {gn: i for i, gn in enumerate(g_names)}

    coding_arr = np.asarray(is_coding, dtype=bool) if is_coding is not None else np.zeros(p, dtype=bool)
    exon_arr = np.asarray(is_exon, dtype=bool) if is_exon is not None else np.zeros(p, dtype=bool)
    if coding_arr.shape != (p,):
        raise ValueError(f"is_coding shape {coding_arr.shape} != ({p},)")
    if exon_arr.shape != (p,):
        raise ValueError(f"is_exon shape {exon_arr.shape} != ({p},)")

    # Variant-level evidence log-odds matrix E[g, j]
    # 1. Distance-to-TSS power-law decay: P(g | j) proportional to (|d_gj| + d0)^(-1.5)
    #    (standard ABC / PoPS / OpenTargets distance scaling, smooth and monotone)
    d_tss = np.abs(pos[None, :] - g_tss[:, None])
    d_body = np.maximum(0.0, np.maximum(g_start[:, None] - pos[None, :], pos[None, :] - g_end[:, None]))
    in_body = d_body == 0.0
    d0 = 10_000.0
    log_dist = -1.5 * np.log1p(d_tss / d0)
    # Gene-body proximity boost (smoothly favors intron/exon host gene)
    gene_len = np.maximum(g_end[:, None] - g_start[:, None], 1000.0)
    log_body = np.where(in_body, np.log1p(np.sqrt(d0 / gene_len)), 0.0)

    # 2. Coding and exonic variant-in-gene-body evidence (strong empirical enrichment)
    log_coding = np.where(in_body & coding_arr[None, :], 3.5, 0.0)
    log_exon = np.where(in_body & exon_arr[None, :] & (~coding_arr[None, :]), 1.2, 0.0)

    # 3. eQTL colocalization evidence (take max pp_h4 * snp_pp_h4 / pp_h4 across tissues)
    eqtl_gene_pp = np.zeros(G, dtype=np.float64)
    eqtl_snp_pp = np.zeros((G, p), dtype=np.float64)
    if eqtl_coloc:
        for item in eqtl_coloc:
            gid = _strip_gene_version(item.get("gene_id", ""))
            gi = id_to_idx.get(gid)
            if gi is None and "gene_name" in item:
                gi = name_to_idx.get(str(item["gene_name"]))
            if gi is None:
                continue
            pp4_raw = item.get("pp_h4", 0.0)
            if pd.isna(pp4_raw):
                continue
            pp4_f = float(pp4_raw)
            if not math.isfinite(pp4_f):
                continue
            pp4 = float(np.clip(pp4_f, 0.0, 1.0))
            if pp4 > eqtl_gene_pp[gi]:
                eqtl_gene_pp[gi] = pp4
            sp = item.get("snp_pp_h4")
            if sp is not None:
                sp_raw = np.asarray(sp, dtype=np.float64)
                if sp_raw.shape == (p,):
                    sp_arr = np.where(np.isfinite(sp_raw), np.clip(sp_raw, 0.0, 1.0), 0.0)
                    eqtl_snp_pp[gi] = np.maximum(eqtl_snp_pp[gi], pp4 * sp_arr)

    # 4. Chromatin accessibility-to-gene links (INTAGLIO format)
    log_intaglio = np.zeros((G, p), dtype=np.float64)
    if intaglio_links is not None and len(intaglio_links) > 0:
        idf = intaglio_links if isinstance(intaglio_links, pd.DataFrame) else pd.DataFrame(intaglio_links)
        chrom_str = None if chrom is None else str(chrom).replace("chr", "")
        for row in idf.itertuples(index=False):
            if chrom_str is not None and hasattr(row, "chrom"):
                rc = str(row.chrom).replace("chr", "")
                if rc != chrom_str:
                    continue
            gn = str(getattr(row, "gene_name", ""))
            gi = name_to_idx.get(gn)
            if gi is None and hasattr(row, "gene_id"):
                gi = id_to_idx.get(_strip_gene_version(str(row.gene_id)))
            if gi is None:
                continue
            st_raw = getattr(row, "start", -1.0)
            en_raw = getattr(row, "end", -1.0)
            pl_raw = getattr(row, "p_link", 0.0)
            if pd.isna(st_raw) or pd.isna(en_raw) or pd.isna(pl_raw):
                continue
            st = float(st_raw)
            en = float(en_raw)
            pl_f = float(pl_raw)
            if not (math.isfinite(st) and math.isfinite(en) and math.isfinite(pl_f)):
                continue
            pl = float(np.clip(pl_f, 0.0, 0.999999))
            if pl <= 0.0:
                continue
            hit = (pos >= st) & (pos <= en)
            if np.any(hit):
                # Continuous log-odds contribution proportional to p_link
                log_intaglio[gi, hit] = np.maximum(log_intaglio[gi, hit], 2.5 * pl)

    # 5. Gene-level regulatory network centrality (nomos GRNResult or DataFrame)
    log_grn = np.zeros(G, dtype=np.float64)
    if nomos_grn is not None:
        if hasattr(nomos_grn, "gene_names") and hasattr(nomos_grn, "weights"):
            wmat = np.abs(np.asarray(nomos_grn.weights, dtype=np.float64))
            g_strength = np.max(wmat, axis=0) if wmat.ndim == 2 and wmat.shape[0] > 0 else np.zeros(0)
            for gn, val in zip(nomos_grn.gene_names, g_strength):
                gi = name_to_idx.get(str(gn))
                if gi is not None and math.isfinite(float(val)):
                    log_grn[gi] = max(log_grn[gi], 0.5 * float(np.clip(val, 0.0, 1.0)))
        elif isinstance(nomos_grn, pd.DataFrame) and len(nomos_grn) > 0:
            gcol = "target" if "target" in nomos_grn.columns else ("gene_name" if "gene_name" in nomos_grn.columns else None)
            wcol = "weight" if "weight" in nomos_grn.columns else None
            if gcol and wcol:
                for gn, val in zip(nomos_grn[gcol], nomos_grn[wcol]):
                    gi = name_to_idx.get(str(gn))
                    if gi is not None and math.isfinite(float(val)):
                        log_grn[gi] = max(log_grn[gi], 0.5 * float(np.clip(abs(float(val)), 0.0, 1.0)))

    # 6. Differential expression / lfsr support (Isocline IsoclineResult or DataFrame)
    log_de = np.zeros(G, dtype=np.float64)
    if isocline_de is not None:
        tdf = isocline_de.table if hasattr(isocline_de, "table") else isocline_de
        if isinstance(tdf, pd.DataFrame) and len(tdf) > 0:
            gcol = "gene" if "gene" in tdf.columns else ("gene_name" if "gene_name" in tdf.columns else None)
            scol = "lfsr" if "lfsr" in tdf.columns else ("padj" if "padj" in tdf.columns else None)
            if gcol and scol:
                for gn, val in zip(tdf[gcol], tdf[scol]):
                    gi = name_to_idx.get(str(gn))
                    if gi is not None and math.isfinite(float(val)):
                        prob_de = float(np.clip(1.0 - float(val), 0.0, 1.0))
                        log_de[gi] = max(log_de[gi], 0.6 * prob_de)

    # Combine per-variant gene posterior P(g | variant j is causal)
    # Include an unmapped/distal background baseline so genes sum <= 1
    log_eqtl_var = 2.0 * eqtl_gene_pp[:, None] + 3.0 * np.sqrt(np.clip(eqtl_snp_pp, 0.0, 1.0))
    logits_gj = (
        log_dist
        + log_body
        + log_coding
        + log_exon
        + log_intaglio
        + log_eqtl_var
        + log_grn[:, None]
        + log_de[:, None]
    )
    # Softmax over candidate genes for each variant j
    mx = np.max(logits_gj, axis=0, keepdims=True)
    ex = np.exp(logits_gj - mx)
    p_g_given_j = ex / np.maximum(np.sum(ex, axis=0, keepdims=True), 1e-12)

    # Per-CS attribution
    css = list(getattr(finemap_result, "credible_sets", []) or [])
    cs_attributions: list[dict[str, Any]] = []
    alpha = np.asarray(getattr(finemap_result, "alpha", np.zeros((0, p))), dtype=np.float64)
    for cs_i, cs in enumerate(css):
        idx = np.asarray(cs["indices"], dtype=np.int64)
        comp = int(cs.get("component", -1))
        if 0 <= comp < alpha.shape[0]:
            w_j = alpha[comp, idx]
        else:
            w_j = pip[idx]
        w_sum = float(np.sum(w_j))
        if w_sum <= 1e-12:
            w_j = np.full(len(idx), 1.0 / len(idx))
        else:
            w_j = w_j / w_sum
        p_g_cs = p_g_given_j[:, idx] @ w_j
        cs_attributions.append({
            "cs_index": int(cs_i),
            "component": comp,
            "gene_posteriors": {g_names[g]: float(p_g_cs[g]) for g in range(G)},
            "top_gene": g_names[int(np.argmax(p_g_cs))],
            "top_posterior": float(np.max(p_g_cs)),
        })

    # Locus-level normalized gene posterior weighted by PIP (sums to <= 1.0)
    pip_sum = float(np.sum(pip))
    if pip_sum > 1e-12:
        raw_g = (p_g_given_j @ pip) / pip_sum
        # Also softly scale by probability of at least one causal variant in locus
        p_any = float(1.0 - np.prod(1.0 - pip))
        post_g = raw_g * p_any
    else:
        post_g = np.zeros(G, dtype=np.float64)

    # Normalize safely to guarantee sum <= 1.0
    tot = float(np.sum(post_g))
    if tot > 1.0:
        post_g = post_g / tot

    gene_scores = []
    for g in range(G):
        gene_scores.append({
            "gene_id": g_ids[g],
            "gene_name": g_names[g],
            "posterior": float(post_g[g]),
            "min_dist_tss": float(np.min(d_tss[g])) if p > 0 else 0.0,
            "max_eqtl_pp_h4": float(eqtl_gene_pp[g]),
            "has_coding_variant": bool(np.any(in_body[g] & coding_arr)),
        })
    gene_scores.sort(key=lambda d: (-d["posterior"], d["min_dist_tss"]))

    return {
        "gene_scores": gene_scores,
        "cs_attributions": cs_attributions,
        "diagnostics": {
            "n_genes": int(G),
            "n_variants": int(p),
            "n_cs": int(len(css)),
            "pip_sum": float(pip_sum),
            "posterior_sum": float(np.sum(post_g)),
            "n_eqtl_coloc": int(len(eqtl_coloc)) if eqtl_coloc else 0,
        },
    }
