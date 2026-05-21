"""scIB-inspired benchmark wrappers and composite scoring.

We deliberately do **not** call this "the scIB suite" because three of scib's
default metrics (iLISI / cLISI / kBET) depend on either R or build-time Cython
that is not always available; we instead provide two pure-NumPy entropy-based
metrics that cover the same axes (local batch mixing & local label purity).
All metrics in the pools are in [0, 1] with "higher = better".
"""
from __future__ import annotations

import logging
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

log = logging.getLogger(__name__)

BATCH_KEY = "batch"
CELL_TYPE_KEY = "cell_type"

# Composite is computed on the metrics that are reliably available across
# platforms. iLISI / cLISI / kBET are *optional* extras; we never count them
# in the composite, so the formula stays reproducible.
BATCH_METRICS = ["graph_connectivity", "ASW_label/batch", "batch_entropy_norm"]
BIO_METRICS = [
    "NMI_cluster/label",
    "ARI_cluster/label",
    "ASW_label",
    "isolated_label_F1",
    "celltype_purity_norm",
]
OPTIONAL_METRICS = ["iLISI", "cLISI", "kBET"]


def neighbour_entropy(
    adata: ad.AnnData, key: str, *, normalise: bool = True, eps: float = 1e-12
) -> float:
    """Mean Shannon entropy of `key` labels among each cell's kNN.

    Used as a Python-native replacement for iLISI (batch) and cLISI (label):

    * for batch:  `neighbour_entropy(..., 'batch')`            → higher = better
    * for label:  `1 - neighbour_entropy(..., 'cell_type')`    → higher = better

    Requires `sc.pp.neighbors(...)` to have been run so that
    `adata.obsp['connectivities']` exists.
    """
    if "connectivities" not in adata.obsp:
        raise KeyError("adata.obsp['connectivities'] missing; run sc.pp.neighbors first")
    nbrs = adata.obsp["connectivities"].tocsr()
    cats = adata.obs[key].astype("category")
    n_cats = max(int(cats.cat.categories.size), 1)
    labels = cats.cat.codes.to_numpy()

    H = np.zeros(adata.n_obs, dtype=np.float64)
    indptr, indices = nbrs.indptr, nbrs.indices
    for i in range(adata.n_obs):
        js = indices[indptr[i] : indptr[i + 1]]
        if js.size == 0:
            continue
        _, counts = np.unique(labels[js], return_counts=True)
        p = counts / counts.sum()
        H[i] = -(p * np.log(p + eps)).sum()
    mean_H = float(H.mean())
    if normalise and n_cats > 1:
        return mean_H / float(np.log(n_cats))
    return mean_H


def make_neighbors(adata: ad.AnnData, use_rep: str, n_neighbors: int = 15) -> None:
    """Re-build a kNN graph from `obsm[use_rep]` in-place."""
    sc.pp.neighbors(adata, use_rep=use_rep, n_neighbors=n_neighbors, random_state=0)


def umap(adata: ad.AnnData, use_rep: str, neighbors_key: str | None = None) -> None:
    if "neighbors" not in adata.uns:
        make_neighbors(adata, use_rep)
    sc.tl.umap(adata, random_state=0, min_dist=0.3)


def leiden(adata: ad.AnnData, resolution: float = 1.0, key_added: str = "leiden") -> None:
    sc.tl.leiden(adata, resolution=resolution, random_state=0, key_added=key_added)


def scib_metrics_all(
    adata: ad.AnnData,
    embed_key: str,
    batch_key: str = BATCH_KEY,
    label_key: str = CELL_TYPE_KEY,
    include_optional: bool = False,
) -> pd.Series:
    """Run the reproducible metric panel on a single embedding.

    Always-on metrics (all in [0,1], higher=better, used in Composite):
      Batch pool: graph_connectivity, ASW_label/batch, batch_entropy_norm
      Bio pool:   NMI_cluster/label, ARI_cluster/label, ASW_label,
                  isolated_label_F1, celltype_purity_norm

    Optional add-ons (only if `include_optional=True` *and* the dependency
    succeeds): iLISI, cLISI, kBET. These are *not* aggregated into Composite
    so the formula stays platform-independent.
    """
    import scib  # imported lazily to keep top-level import cheap

    adata_use = adata.copy()
    make_neighbors(adata_use, use_rep=embed_key)
    leiden(adata_use, key_added="cluster")

    out: dict[str, float] = {}

    core_calls = [
        ("graph_connectivity", lambda: scib.metrics.graph_connectivity(adata_use, label_key)),
        ("ASW_label/batch", lambda: scib.metrics.silhouette_batch(
            # scIB default scale=True: per-cell-type mean (1 - |batch silhouette|);
            # higher => better batch mixing (NOT raw sklearn silhouette_batch).
            adata_use, batch_key=batch_key, group_key=label_key, embed=embed_key
        )),
        ("NMI_cluster/label", lambda: scib.metrics.nmi(adata_use, "cluster", label_key)),
        ("ARI_cluster/label", lambda: scib.metrics.ari(adata_use, "cluster", label_key)),
        ("ASW_label", lambda: scib.metrics.silhouette(adata_use, label_key=label_key, embed=embed_key)),
        ("isolated_label_F1", lambda: scib.metrics.isolated_labels(
            adata_use, label_key=label_key, batch_key=batch_key, embed=embed_key, cluster=True
        )),
        # Python-native, R-free replacements for iLISI / cLISI.
        ("batch_entropy_norm", lambda: neighbour_entropy(adata_use, batch_key)),
        ("celltype_purity_norm", lambda: 1.0 - neighbour_entropy(adata_use, label_key)),
    ]
    for name, fn in core_calls:
        try:
            out[name] = float(fn())
            log.info("metric %s = %.4f", name, out[name])
        except Exception as exc:  # noqa: BLE001
            log.warning("metric %s failed: %s", name, exc)
            out[name] = np.nan

    if include_optional:
        optional_calls = [
            ("iLISI", lambda: scib.metrics.ilisi_graph(adata_use, batch_key, type_="knn")),
            ("cLISI", lambda: scib.metrics.clisi_graph(adata_use, label_key, type_="knn")),
            ("kBET", lambda: scib.metrics.kBET(
                adata_use, batch_key=batch_key, label_key=label_key, embed=embed_key, type_="knn"
            )),
        ]
        for name, fn in optional_calls:
            try:
                out[name] = float(fn())
                log.info("optional metric %s = %.4f", name, out[name])
            except Exception as exc:  # noqa: BLE001
                log.warning("optional metric %s unavailable: %s", name, exc)
                out[name] = np.nan

    s = pd.Series(out)
    s["Batch"] = np.nanmean([s.get(k, np.nan) for k in BATCH_METRICS])
    s["Bio"] = np.nanmean([s.get(k, np.nan) for k in BIO_METRICS])
    s["Composite"] = 0.4 * s["Batch"] + 0.6 * s["Bio"]
    return s


def benchmark_panel(
    adatas: dict[str, ad.AnnData],
    embed_keys: dict[str, str],
    batch_key: str = BATCH_KEY,
    label_key: str = CELL_TYPE_KEY,
    out_csv: Path | str | None = None,
) -> pd.DataFrame:
    """Run scib_metrics_all for each (method, AnnData) pair.

    `adatas[method]` provides the AnnData; `embed_keys[method]` names the obsm slot.
    """
    rows = []
    for method, adata in adatas.items():
        embed = embed_keys[method]
        log.info("Benchmarking %s on obsm['%s'] ...", method, embed)
        s = scib_metrics_all(adata, embed_key=embed, batch_key=batch_key, label_key=label_key)
        s.name = method
        rows.append(s)
    df = pd.concat(rows, axis=1).T
    df = df.sort_values("Composite", ascending=False)
    if out_csv:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_csv)
        log.info("Wrote %s", out_csv)
    return df
