"""Regenerate Figure 2 panels:
  - figures/fig2a_umap_erythroid.pdf
  - figures/fig2b_de_bar.pdf   (fixed-order erythroid narrative markers)
  - figures/fig2_peak_gene_scatter.pdf  (hexbin single-cell + pseudo-bulk)
  - figures/fig2_tf_activity_bar.pdf   (CollecTRI ULM, needs decoupler)

Run after the main pipeline. Loads cached data from results/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.stats import mannwhitneyu, spearmanr

PROJ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJ))
RESULTS = PROJ / "results"
FIGS = PROJ / "figures"
FIGS.mkdir(exist_ok=True)

from src import plotting as P  # noqa: E402

TARGET_TF = "GATA1"
PEAK = "chrX-48696178-48697101"
CURATED_ERY = [
    "GATA1", "KLF1", "NFE2", "TAL1", "LMO2",
    "TFRC", "CD36", "GYPA",
    "ALAS2", "HBA1", "HBA2", "HBB",
    "ANK1", "SPTA1", "CA1",
]
CURATED_CATEGORY = {
    "GATA1": "TF / regulator",
    "KLF1":  "TF / regulator",
    "NFE2":  "TF / regulator",
    "TAL1":  "TF / regulator",
    "LMO2":  "TF / regulator",
    "TFRC":  "Differentiation",
    "CD36":  "Differentiation",
    "GYPA":  "Differentiation",
    "ALAS2": "Haem / haemoglobin",
    "HBA1":  "Haem / haemoglobin",
    "HBA2":  "Haem / haemoglobin",
    "HBB":   "Haem / haemoglobin",
    "ANK1":  "Membrane / maturation",
    "SPTA1": "Membrane / maturation",
    "CA1":   "Membrane / maturation",
}
CATEGORY_ORDER = [
    "TF / regulator",
    "Differentiation",
    "Haem / haemoglobin",
    "Membrane / maturation",
]
CATEGORY_COLOURS = {
    "TF / regulator":        "#7b3294",
    "Differentiation":       "#1f78b4",
    "Haem / haemoglobin":    "#e31a1c",
    "Membrane / maturation": "#33a02c",
}
TARGET_CLUSTER = "9"


def _fallback_lfc_padj(
    rna: sc.AnnData, gene: str, target_cluster: str,
) -> tuple[float, float]:
    """Wilcoxon table can omit genes if n_genes cap was too low; compute crude stats."""
    mask = rna.obs["leiden_mv"].astype(str) == target_cluster
    X = rna[:, gene].X
    if sp.issparse(X):
        x = np.asarray(X.todense()).ravel()
    else:
        x = np.asarray(X).ravel()
    x0, x1 = x[mask], x[~mask]
    if x0.size < 3 or x1.size < 3:
        return 0.0, 1.0
    m0, m1 = float(np.mean(x0)), float(np.mean(x1))
    lfc = float(np.log2((m0 + 1e-9) / (m1 + 1e-9)))
    _, p = mannwhitneyu(x0, x1, alternative="two-sided")
    return lfc, float(np.clip(p, 1e-300, 1.0))


def make_fig2a_erythroid() -> None:
    print("loading multivi_main.h5ad ...")
    adata = sc.read_h5ad(RESULTS / "multivi_main.h5ad")

    if "leiden_mv" not in adata.obs:
        sc.pp.neighbors(adata, use_rep="X_multivi", n_neighbors=15, random_state=0)
        sc.tl.leiden(adata, resolution=1.0, random_state=0, key_added="leiden_mv")
    if "X_umap" not in adata.obsm:
        sc.pp.neighbors(adata, use_rep="X_multivi", n_neighbors=15, random_state=0)
        sc.tl.umap(adata, random_state=0)

    if TARGET_TF in adata.var_names:
        gata1 = np.asarray(adata[:, TARGET_TF].X.todense()).ravel()
    else:
        gata1 = np.zeros(adata.n_obs)
        print("[warn] GATA1 not in var")

    gata1 = np.log1p(gata1)
    mask = (adata.obs["leiden_mv"].astype(str) == TARGET_CLUSTER).values
    print(f"cluster {TARGET_CLUSTER}: {mask.sum()} cells")

    umap = adata.obsm["X_umap"]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    sc_ax = axes[0]
    sc_ax.scatter(umap[:, 0], umap[:, 1], c="0.85", s=1.5, linewidths=0, rasterized=True)
    sc_ax.scatter(
        umap[mask, 0], umap[mask, 1], c="#d62728", s=2.2, linewidths=0,
        rasterized=True,
    )
    sc_ax.set_title(
        f"Erythroid leiden cluster {TARGET_CLUSTER}",
        fontsize=11.5, fontweight="bold",
    )

    vmax = float(np.percentile(gata1[gata1 > 0], 99)) if (gata1 > 0).any() else None
    if not vmax or not np.isfinite(vmax):
        vmax = float(gata1.max() + 1e-9)

    gax = axes[1]
    sc1 = gax.scatter(
        umap[:, 0], umap[:, 1], c=gata1, s=1.5, linewidths=0, cmap="turbo",
        rasterized=True, vmin=0.0, vmax=vmax,
    )
    gax.set_title(
        f"{TARGET_TF} log-expression",
        fontsize=11.5, fontweight="bold",
    )
    cb = fig.colorbar(sc1, ax=gax, fraction=0.06, pad=0.03)
    cb.ax.tick_params(labelsize=9.5)

    fig.tight_layout()
    fig.savefig(FIGS / "fig2a_umap_erythroid.pdf")
    plt.close(fig)
    print("wrote", FIGS / "fig2a_umap_erythroid.pdf")


def make_fig2b_curated_de() -> None:
    print("loading rna_norm + multivi_main ...")
    rna = sc.read_h5ad(RESULTS / "rna_norm.h5ad")
    joint = sc.read_h5ad(RESULTS / "multivi_main.h5ad")
    if "leiden_mv" not in joint.obs:
        sc.pp.neighbors(joint, use_rep="X_multivi", n_neighbors=15, random_state=0)
        sc.tl.leiden(joint, resolution=1.0, random_state=0, key_added="leiden_mv")
    rna = rna[joint.obs_names].copy()
    rna.obs["leiden_mv"] = joint.obs["leiden_mv"].astype(str).values

    n_genes = int(min(rna.n_vars, 12000))
    sc.tl.rank_genes_groups(
        rna, "leiden_mv", groups=[TARGET_CLUSTER], reference="rest",
        method="wilcoxon", n_genes=n_genes, use_raw=False,
    )
    full = sc.get.rank_genes_groups_df(rna, group=TARGET_CLUSTER)
    by_name = full.drop_duplicates(subset="names").set_index("names")

    genes_show = [g for g in CURATED_ERY if g in rna.var_names]
    if not genes_show:
        raise RuntimeError("no narrative marker genes found in rna_norm")

    lfcs: list[float] = []
    padjs: list[float] = []
    for g in genes_show:
        if g in by_name.index:
            row = by_name.loc[g]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            lfcs.append(float(row["logfoldchanges"]))
            padjs.append(float(row["pvals_adj"]))
        else:
            lfc, padj = _fallback_lfc_padj(rna, g, TARGET_CLUSTER)
            lfcs.append(lfc)
            padjs.append(padj)

    sig_mask = np.array([(p < 0.05) and (l > 0) for l, p in zip(lfcs, padjs)])
    sig_nlps = [
        -np.log10(max(p, 1e-300))
        for p, sm in zip(padjs, sig_mask)
        if sm
    ]
    cmap = plt.get_cmap("YlOrRd")
    if len(sig_nlps) >= 2:
        norm = plt.Normalize(
            vmin=float(np.percentile(sig_nlps, 5)),
            vmax=float(np.percentile(sig_nlps, 95)),
        )
    elif len(sig_nlps) == 1:
        v = sig_nlps[0]
        norm = plt.Normalize(vmin=max(v - 1, 0), vmax=v + 1)
    else:
        norm = plt.Normalize(vmin=0, vmax=1)

    bar_cols: list = []
    for lfc, p, sm in zip(lfcs, padjs, sig_mask):
        if sm:
            bar_cols.append(cmap(norm(-np.log10(max(p, 1e-300)))))
        else:
            bar_cols.append((0.74, 0.74, 0.74, 1.0))

    ng = len(genes_show)
    y_pos = np.arange(ng - 1, -1, -1)
    fig, ax = plt.subplots(figsize=(4.6, max(3.6, 0.32 * ng)))
    bars = ax.barh(
        y_pos, lfcs, color=bar_cols,
        edgecolor="0.25", linewidth=0.35,
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(genes_show, fontsize=10.5, fontstyle="italic")
    for tick, gene in zip(ax.get_yticklabels(), genes_show):
        tick.set_color(CATEGORY_COLOURS[CURATED_CATEGORY[gene]])
    ax.tick_params(axis="x", labelsize=9.5)

    cats_in_order = [CURATED_CATEGORY[g] for g in genes_show]
    boundaries: list[int] = []
    for i in range(1, ng):
        if cats_in_order[i] != cats_in_order[i - 1]:
            boundaries.append(i)
    for b in boundaries:
        y_line = (ng - 1 - b) + 0.5
        ax.axhline(y_line, color="0.7", lw=0.6, ls=":", zorder=0)

    ax.axvline(0, color="0.6", lw=0.5)
    ax.set_xlabel("log2 fold-change vs rest", fontsize=10.5)
    ax.set_title(
        "Erythroid marker program enriched in cluster 9",
        fontsize=12, fontweight="bold",
    )
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    if sig_mask.any():
        cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)
        cbar.set_label("$-\\log_{10}$ FDR", fontsize=10)
        cbar.ax.tick_params(labelsize=9)

    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGS / "fig2b_de_bar.pdf")
    plt.close(fig)
    print(
        "wrote", FIGS / "fig2b_de_bar.pdf",
        f"({len(genes_show)} genes; {int(sig_mask.sum())} significant)",
    )


def make_fig2c_peak_pseudobulk() -> None:
    print("pseudo-bulk peak-gene ...")
    adata = sc.read_h5ad(RESULTS / "multivi_main.h5ad")
    if TARGET_TF not in adata.var_names or PEAK not in adata.var_names:
        raise KeyError("GATA1 or peak missing from multivi_main")
    gi = adata.var_names.get_loc(TARGET_TF)
    pi = adata.var_names.get_loc(PEAK)
    gvec = adata.layers["counts"][:, gi]
    pvec = adata.layers["counts"][:, pi]
    if sp.issparse(gvec):
        gvec = np.asarray(gvec.todense()).ravel()
        pvec = np.asarray(pvec.todense()).ravel()
    else:
        gvec = np.asarray(gvec).ravel()
        pvec = np.asarray(pvec).ravel()

    df = pd.DataFrame({
        "g": gvec,
        "p": pvec,
        "cell_type": adata.obs["cell_type"].astype(str).values,
        "batch": adata.obs["batch"].astype(str).values,
    })
    agg = (
        df.groupby(["cell_type", "batch"], observed=True)
        .agg(mg=("g", "mean"), mp=("p", "mean"), n=("g", "size"))
        .reset_index()
    )
    agg = agg[agg["n"] >= 25]
    mg = np.log1p(agg["mg"].values)
    mp = np.log1p(agg["mp"].values)
    rho, pval = spearmanr(mg, mp)
    lineages = np.asarray(
        P.map_celltype_to_lineage(agg["cell_type"]).astype(str)
    )
    print(f"  pseudo-bulk n_groups={len(mg)} Spearman rho={rho:.4f} P={pval:.2e}")

    hl_set = ("HSC", "MEP", "Erythroid")
    hl_mask = np.isin(lineages, np.asarray(hl_set))
    if hl_mask.sum() >= 5:
        rho_hl, p_hl = spearmanr(mg[hl_mask], mp[hl_mask])
        print(
            f"  HSC+MEP+Erythroid only n={int(hl_mask.sum())}"
            f" Spearman rho={rho_hl:.4f} P={p_hl:.2e}"
        )
    else:
        rho_hl, p_hl = float("nan"), float("nan")

    P.peak_gene_pseudobulk_scatter(
        mg, mp, agg["n"].values, lineages,
        gene=TARGET_TF,
        peak=PEAK,
        rho=float(rho),
        pval=float(pval),
        rho_highlight=float(rho_hl) if not np.isnan(rho_hl) else None,
        p_highlight=float(p_hl) if not np.isnan(p_hl) else None,
        highlight_lineages=hl_set,
        highlight_label="HSC + MEP + Erythroid",
        title=f"{TARGET_TF} peak-gene co-variation",
        y_label="mean nearby peak accessibility (log1p)",
        out_path=FIGS / "fig2_peak_gene_scatter.pdf",
        figsize=(3.95, 3.25),
    )
    print("wrote", FIGS / "fig2_peak_gene_scatter.pdf")


def make_fig2d_tf() -> None:
    import decoupler as dc

    print("TF ULM (decoupler + CollecTRI) ...")
    adata = sc.read_h5ad(RESULTS / "multivi_main.h5ad")
    joint = adata
    rna = adata[:, adata.var["modality"] == "Gene Expression"].copy()
    sc.pp.normalize_total(rna, target_sum=1e4)
    sc.pp.log1p(rna)
    try:
        net = dc.get_collectri(organism="human", split_complexes=False)
    except Exception:
        net = dc.op.collectri(organism="human")
    try:
        dc.run_ulm(
            mat=rna, net=net, source="source", target="target", weight="weight",
            use_raw=False,
        )
        tf_mat = rna.obsm.get("ulm_estimate")
        if tf_mat is None:
            tf_mat = rna.obsm["score_ulm"]
    except Exception:
        dc.mt.ulm(rna, net, tmin=5)
        tf_mat = rna.obsm["score_ulm"]
    tf_acts = pd.DataFrame(tf_mat, index=rna.obs_names)
    if "leiden_mv" not in joint.obs:
        sc.pp.neighbors(joint, use_rep="X_multivi", n_neighbors=15, random_state=0)
        sc.tl.leiden(joint, resolution=1.0, random_state=0, key_added="leiden_mv")
    tf_acts["leiden"] = joint.obs["leiden_mv"].astype(str).values
    cluster_mean = tf_acts.groupby("leiden").mean(numeric_only=True)
    top = cluster_mean.loc[TARGET_CLUSTER].sort_values(ascending=False).head(15)
    print(top.head(5))
    tf_df = top.to_frame(name="score")
    P.tf_activity_bar(tf_df, top_n=10, out_path=FIGS / "fig2_tf_activity_bar.pdf")
    print("wrote", FIGS / "fig2_tf_activity_bar.pdf")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=["2a", "2b", "2c", "2d", "all"], default="all")
    args = p.parse_args()
    if args.only in ("2a", "all"):
        make_fig2a_erythroid()
    if args.only in ("2b", "all"):
        make_fig2b_curated_de()
    if args.only in ("2c", "all"):
        make_fig2c_peak_pseudobulk()
    if args.only in ("2d", "all"):
        make_fig2d_tf()
