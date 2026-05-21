"""Regenerate the four panels that make up the redesigned Figure 1:

  - figures/fig1a_celltype_row.pdf   cell-type lineage UMAP, 3 methods + shared legend
  - figures/fig1b_batch_row.pdf      batch UMAP, 3 methods + shared legend
  - figures/fig1c_heatmap.pdf        3 x 8-metric heatmap with Composite as last column
  - figures/fig1d_tradeoff.pdf       batch-vs-bio trade-off scatter (refined)

Loads MultiVI/MOFA+/Cobolt embeddings already cached in `results/` and
restricts to the common 69,120-cell intersection used in the benchmark.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
import pandas as pd
import scanpy as sc

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))
RESULTS = PROJ / "results"
FIGS = PROJ / "figures"
FIGS.mkdir(exist_ok=True)

from src import plotting as P  # noqa: E402

EMBED_FILES = {
    "MultiVI": ("multivi_main.h5ad", "X_multivi"),
    "MOFA+":   ("mofa.h5ad",         "X_mofa"),
    "Cobolt":  ("cobolt.h5ad",        "X_cobolt"),
}


def _load_embeddings() -> dict[str, sc.AnnData]:
    """Load each method's embedding, attach UMAP if missing, and restrict to
    the common cell intersection."""
    out: dict[str, sc.AnnData] = {}
    for name, (fn, rep) in EMBED_FILES.items():
        a = sc.read_h5ad(RESULTS / fn)
        if rep not in a.obsm:
            for cand in ("X_multivi", "X_mofa", "X_cobolt", "X_latent"):
                if cand in a.obsm:
                    rep = cand
                    break
        if "X_umap" not in a.obsm:
            print(f"[{name}] computing UMAP (no cache)")
            sc.pp.neighbors(a, use_rep=rep, n_neighbors=15, random_state=0)
            sc.tl.umap(a, random_state=0)
        out[name] = a

    common = None
    for a in out.values():
        common = set(a.obs_names) if common is None else common & set(a.obs_names)
    common = sorted(common)
    print(f"common cell intersection: {len(common)}")
    for n in list(out):
        a = out[n]
        out[n] = a[common].copy()
    return out


def make_celltype_and_batch_rows() -> None:
    embeds = _load_embeddings()

    for n, a in embeds.items():
        a.obs["lineage"] = P.map_celltype_to_lineage(a.obs["cell_type"])

    print("[a] cell-type lineage row ...")
    P.umap_methods_row(
        embeds, colour_key="lineage",
        colour_map=P.LINEAGE_COLOURS,
        category_order=P.LINEAGE_ORDER,
        row_title="Lineage",
        figsize_per=(2.42, 2.48),
        point_size=1.55,
        out_path=FIGS / "fig1a_celltype_row.pdf",
    )
    print("[b] batch row ...")
    cats_b = sorted(embeds["MultiVI"].obs["batch"].astype(str).unique())
    cmap_b = mpl.colormaps["tab20"]
    colour_map_b = {c: mpl.colors.to_hex(cmap_b(i % cmap_b.N))
                     for i, c in enumerate(cats_b)}
    P.umap_methods_row(
        embeds, colour_key="batch",
        colour_map=colour_map_b,
        category_order=cats_b,
        row_title="Batch (site x donor)",
        figsize_per=(2.42, 2.48),
        point_size=1.62,
        out_path=FIGS / "fig1b_batch_row.pdf",
    )


def make_heatmap() -> None:
    df = pd.read_csv(RESULTS / "scib_metrics.csv", index_col=0)
    print("[c] heatmap ...")
    print(df[[
        "graph_connectivity", "ASW_label/batch", "batch_entropy_norm",
        "NMI_cluster/label", "ARI_cluster/label", "ASW_label",
        "isolated_label_F1", "celltype_purity_norm", "Composite",
    ]])
    P.scib_heatmap(
        df,
        metric_cols=[
            "graph_connectivity",
            "ASW_label/batch",
            "batch_entropy_norm",
            "NMI_cluster/label",
            "ARI_cluster/label",
            "ASW_label",
            "isolated_label_F1",
            "celltype_purity_norm",
        ],
        composite_col="Composite",
        out_path=FIGS / "fig1c_heatmap.pdf",
        figsize=(7.8, 2.7),
    )


def make_tradeoff() -> None:
    df = pd.read_csv(RESULTS / "scib_metrics.csv", index_col=0)
    print("[d] trade-off ...")
    print(df[["Batch", "Bio", "Composite"]])
    P.batch_bio_tradeoff(
        df,
        xlim=(0.70, 0.85),
        ylim=(0.46, 0.60),
        out_path=FIGS / "fig1d_tradeoff.pdf",
        figsize=(3.4, 3.15),
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["ab", "c", "d", "all"], default="all")
    args = p.parse_args()

    if args.only in ("ab", "all"):
        make_celltype_and_batch_rows()
    if args.only in ("c", "all"):
        make_heatmap()
    if args.only in ("d", "all"):
        make_tradeoff()
