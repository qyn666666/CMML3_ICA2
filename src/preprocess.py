"""Feature-selection helpers for the BMMC Multiome benchmark.

Design rule: we do NOT redo cell-level QC on the NeurIPS 2021 release. The
upstream pipeline (Luecken et al. 2021) already filters by TSS enrichment,
nucleosome signal, fragment count, blacklist ratio, and Scrublet doublet
score. Re-applying thresholds here would change cell counts and break
comparability with published benchmarks. We only do operations that affect
*features*, never cells.
"""
from __future__ import annotations

import logging
from typing import Literal

import anndata as ad
import numpy as np
import scanpy as sc
from scipy import sparse

log = logging.getLogger(__name__)

# Standard batch key written by the NeurIPS release (e.g. "s1d1", "s2d4").
BATCH_KEY = "batch"
CELL_TYPE_KEY = "cell_type"


def split_modalities(adata: ad.AnnData) -> tuple[ad.AnnData, ad.AnnData]:
    """Split a NeurIPS Multiome AnnData into RNA and ATAC views.

    The release stores features in a single matrix with `var['feature_types']`
    holding either `GEX` (RNA) or `ATAC`. We return two new AnnData objects
    that share `.obs` but slice `.var` accordingly.
    """
    if "feature_types" not in adata.var.columns:
        raise KeyError(
            "var['feature_types'] missing; this loader expects the NeurIPS 2021 release."
        )
    rna_mask = adata.var["feature_types"].isin(["GEX", "Gene Expression"])
    atac_mask = adata.var["feature_types"].isin(["ATAC", "Peaks"])
    if rna_mask.sum() == 0 or atac_mask.sum() == 0:
        raise ValueError("Expected both GEX and ATAC features in var['feature_types'].")

    rna = adata[:, rna_mask].copy()
    atac = adata[:, atac_mask].copy()
    log.info("split: RNA %d genes, ATAC %d peaks, %d cells", rna.n_vars, atac.n_vars, adata.n_obs)
    return rna, atac


def filter_lowexpr_features(
    rna: ad.AnnData, atac: ad.AnnData, min_cells_rna: int = 10, min_cells_atac: int = 10
) -> tuple[ad.AnnData, ad.AnnData]:
    """Drop genes/peaks present in fewer than `min_cells` cells.

    This is numerical-stability only; cell counts are untouched.
    """
    sc.pp.filter_genes(rna, min_cells=min_cells_rna)
    sc.pp.filter_genes(atac, min_cells=min_cells_atac)
    log.info("after low-expr filter: RNA %d, ATAC %d", rna.n_vars, atac.n_vars)
    return rna, atac


def select_hvg(
    rna: ad.AnnData,
    n_top_genes: int = 4000,
    batch_key: str = BATCH_KEY,
    flavor: Literal["seurat_v3", "seurat", "cell_ranger"] = "seurat_v3",
) -> ad.AnnData:
    """Highly variable gene selection on raw counts (Seurat v3 flavour).

    Writes `var['highly_variable']` and a sliced copy. Counts are preserved
    in `.layers['counts']` for downstream VAE training.
    """
    if "counts" not in rna.layers:
        rna.layers["counts"] = rna.X.copy()
    sc.pp.highly_variable_genes(
        rna,
        n_top_genes=n_top_genes,
        flavor=flavor,
        batch_key=batch_key,
        subset=False,
    )
    rna_hvg = rna[:, rna.var["highly_variable"]].copy()
    log.info("HVG: kept %d / %d genes", rna_hvg.n_vars, rna.n_vars)
    return rna_hvg


def lsi_residual_variance(atac: ad.AnnData, n_components: int = 50, random_state: int = 0) -> np.ndarray:
    """Compute Signac-style residual variance after regressing out per-cell depth.

    Returns one variance per peak, used to rank peaks (large = high-variable).
    """
    X = atac.X
    if not sparse.issparse(X):
        X = sparse.csr_matrix(X)
    counts_per_cell = np.asarray(X.sum(axis=1)).ravel()
    log_depth = np.log1p(counts_per_cell)
    log_depth -= log_depth.mean()
    denom = (log_depth ** 2).sum() + 1e-8
    log_X = X.copy()
    log_X.data = np.log1p(log_X.data)
    proj = np.asarray(log_X.T @ log_depth).ravel() / denom
    mean_log = np.asarray(log_X.mean(axis=0)).ravel()
    total = np.asarray(log_X.multiply(log_X).mean(axis=0)).ravel() - mean_log ** 2
    explained = (proj ** 2) * denom / atac.n_obs
    resid = np.clip(total - explained, 0.0, None)
    return resid


def select_top_peaks(
    atac: ad.AnnData, n_peaks: int, by: str = "residual_variance", random_state: int = 0
) -> ad.AnnData:
    """Pick `n_peaks` highest-variance peaks.

    `by='residual_variance'` removes the depth confound (Signac default).
    `by='dispersion'` falls back to the simple mean-variance trend.
    """
    if by == "residual_variance":
        score = lsi_residual_variance(atac, random_state=random_state)
        atac.var["peak_score"] = score
    elif by == "dispersion":
        sc.pp.normalize_total(atac, target_sum=1e4)
        sc.pp.log1p(atac)
        sc.pp.highly_variable_genes(atac, n_top_genes=n_peaks, flavor="cell_ranger")
        atac.var["peak_score"] = atac.var["dispersions_norm"]
    else:
        raise ValueError(by)

    top_idx = np.argsort(-atac.var["peak_score"].values)[:n_peaks]
    keep = np.zeros(atac.n_vars, dtype=bool)
    keep[top_idx] = True
    atac.var["selected"] = keep
    sub = atac[:, keep].copy()
    log.info("peaks: kept top %d / %d by %s", sub.n_vars, atac.n_vars, by)
    return sub


def normalise_rna(rna: ad.AnnData, target_sum: float = 1e4) -> ad.AnnData:
    """log1p-normalised counts in `.X`, raw counts retained in `.layers['counts']`."""
    if "counts" not in rna.layers:
        rna.layers["counts"] = rna.X.copy()
    sc.pp.normalize_total(rna, target_sum=target_sum)
    sc.pp.log1p(rna)
    return rna


def tfidf_atac(atac: ad.AnnData) -> ad.AnnData:
    """TF-IDF transform for ATAC counts (Stuart 2019 / Signac formulation)."""
    X = atac.X
    if not sparse.issparse(X):
        X = sparse.csr_matrix(X)
    if "counts" not in atac.layers:
        atac.layers["counts"] = X.copy()

    n_cells = X.shape[0]
    peak_total = np.asarray(X.sum(axis=0)).ravel()
    idf = np.log(1 + n_cells / (peak_total + 1))
    cell_total = np.asarray(X.sum(axis=1)).ravel()
    tf = X.multiply(1.0 / np.clip(cell_total, 1.0, None)[:, None])
    tfidf = tf.multiply(idf[None, :])
    tfidf = sparse.csr_matrix(tfidf)
    tfidf.data = np.log1p(tfidf.data * 1e4)
    atac.X = tfidf
    return atac


def subsample(adata: ad.AnnData, n: int, random_state: int = 0) -> ad.AnnData:
    """Stratified subsample preserving cell type and batch proportions."""
    if n >= adata.n_obs:
        return adata.copy()
    rng = np.random.default_rng(random_state)
    if CELL_TYPE_KEY in adata.obs and BATCH_KEY in adata.obs:
        groups = adata.obs.groupby([BATCH_KEY, CELL_TYPE_KEY], observed=True).indices
        frac = n / adata.n_obs
        idx = []
        for _, ix in groups.items():
            k = max(1, int(round(len(ix) * frac)))
            idx.extend(rng.choice(ix, size=min(k, len(ix)), replace=False))
        idx = np.array(idx)
    else:
        idx = rng.choice(adata.n_obs, size=n, replace=False)
    return adata[idx].copy()


def build_paired_anndata(
    rna_hvg: ad.AnnData, atac_top: ad.AnnData
) -> ad.AnnData:
    """Concatenate RNA HVG + ATAC top-peak matrices into a single AnnData.

    MultiVI consumes a single AnnData with a `modality` annotation per feature.
    Order: all RNA features first, then ATAC.
    """
    assert (rna_hvg.obs_names == atac_top.obs_names).all(), (
        "RNA and ATAC must share the same cells in the same order."
    )
    X_rna = rna_hvg.layers.get("counts", rna_hvg.X)
    X_atac = atac_top.layers.get("counts", atac_top.X)
    if not sparse.issparse(X_rna):
        X_rna = sparse.csr_matrix(X_rna)
    if not sparse.issparse(X_atac):
        X_atac = sparse.csr_matrix(X_atac)
    X = sparse.hstack([X_rna, X_atac], format="csr")

    var = rna_hvg.var.copy()
    var["modality"] = "Gene Expression"
    var_atac = atac_top.var.copy()
    var_atac["modality"] = "Peaks"
    var = ad.concat(
        [ad.AnnData(var=var), ad.AnnData(var=var_atac)],
        axis=1,
        join="outer",
    ).var

    joint = ad.AnnData(
        X=X,
        obs=rna_hvg.obs.copy(),
        var=var,
    )
    joint.var_names_make_unique()
    joint.layers["counts"] = X
    log.info(
        "joint AnnData: %d cells x %d features (RNA=%d, ATAC=%d)",
        joint.n_obs, joint.n_vars, rna_hvg.n_vars, atac_top.n_vars,
    )
    return joint
