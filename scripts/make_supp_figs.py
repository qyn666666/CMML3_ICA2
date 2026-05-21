"""Generate the three supplementary figures referenced by the report.

Outputs (figures/):
    figS1.pdf  Supp Fig 1 - donor-split UMAP zoom (1a) + sensitivity bars (1b)
    figS2.pdf  Supp Fig 2 - MOFA+ seed-0 vs seed-1 reproducibility (2a)

Run:
    D:\\python\\python.exe scripts/make_supp_figs.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

PROJ = Path(__file__).resolve().parents[1]
RESULTS = PROJ / "results"
FIGS = PROJ / "figures"
FIGS.mkdir(exist_ok=True)

sys.path.insert(0, str(PROJ))
from src import plotting as P  # noqa: E402


# --------------------------------------------------------------------------
# Supp Fig 1a + 1b   ->  figS1.pdf
# --------------------------------------------------------------------------

def _make_umap_donor_zoom(out_pdf: Path) -> tuple[Path, dict]:
    """Supp Fig 1a: erythroid-region UMAP for 3 methods, coloured by DonorID."""
    print("[S1a] loading method embeddings ...")
    multivi = ad.read_h5ad(RESULTS / "multivi_main.h5ad")
    mofa = ad.read_h5ad(RESULTS / "mofa.h5ad")
    cobolt = ad.read_h5ad(RESULTS / "cobolt.h5ad")

    common = (
        multivi.obs_names.intersection(mofa.obs_names).intersection(cobolt.obs_names)
    )
    print(f"[S1a] common cells: {len(common)}")

    def restrict(a, cells):
        idx = a.obs_names.get_indexer(cells)
        return a[idx].copy()

    multivi = restrict(multivi, common)
    mofa = restrict(mofa, common)
    cobolt = restrict(cobolt, common)

    methods = {
        "MultiVI": ("X_multivi", multivi),
        "MOFA+":   ("X_mofa", mofa),
        "Cobolt":  ("X_cobolt", cobolt),
    }

    # Erythroid sub-lineage cells we want to highlight (Proerythroblast,
    # Erythroblast, Normoblast and the MEP that feeds them).
    erythroid_set = {
        "Proerythroblast", "Erythroblast", "Normoblast",
        "MK/E prog", "HSC",
    }

    donors = sorted(multivi.obs["DonorID"].astype(str).unique())
    cmap = plt.get_cmap("tab20")
    donor_colour = {d: mpl.colors.to_hex(cmap(i % cmap.N))
                    for i, d in enumerate(donors)}

    fig = plt.figure(figsize=(7.6, 3.3))
    gs = fig.add_gridspec(
        2, 3,
        height_ratios=[1.0, 0.16],
        wspace=0.07, hspace=0.04,
    )

    for j, (mname, (key, ad_m)) in enumerate(methods.items()):
        if "X_umap" not in ad_m.obsm:
            print(f"[S1a] {mname}: computing UMAP from {key} ...")
            sc.pp.neighbors(ad_m, use_rep=key, random_state=0)
            sc.tl.umap(ad_m, random_state=0)

        ax = fig.add_subplot(gs[0, j])
        ct = ad_m.obs["cell_type"].astype(str).values
        in_ery = np.array([c in erythroid_set for c in ct])
        umap = ad_m.obsm["X_umap"]

        ax.scatter(umap[~in_ery, 0], umap[~in_ery, 1],
                   c="#e8e8e8", s=0.5, linewidths=0,
                   rasterized=True, alpha=0.45)

        ery_donor = ad_m.obs.loc[in_ery, "DonorID"].astype(str).values
        donor_colors = np.array([donor_colour[d] for d in ery_donor])
        ax.scatter(umap[in_ery, 0], umap[in_ery, 1],
                   c=donor_colors, s=2.4, linewidths=0,
                   rasterized=True, alpha=0.9)

        if in_ery.sum() > 50:
            x = umap[in_ery, 0]; y = umap[in_ery, 1]
            pad_x = (x.max() - x.min()) * 0.15
            pad_y = (y.max() - y.min()) * 0.15
            ax.set_xlim(x.min() - pad_x, x.max() + pad_x)
            ax.set_ylim(y.min() - pad_y, y.max() + pad_y)

        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(mname, fontsize=11, fontweight="bold")

    # Bottom-row legend spanning all three panels
    leg_ax = fig.add_subplot(gs[1, :])
    leg_ax.set_axis_off()
    handles = [plt.Line2D([0], [0], marker="o", color="w",
                          markerfacecolor=donor_colour[d],
                          markeredgewidth=0, markersize=6.5, label=d)
               for d in donors]
    leg = leg_ax.legend(
        handles=handles, loc="upper center",
        frameon=False, fontsize=8, ncol=min(len(donors), 7),
        title="DonorID  (erythroid-lineage cells only; background = other lineages)",
        title_fontsize=8.5, handletextpad=0.4, columnspacing=1.0,
        bbox_to_anchor=(0.5, 1.05),
    )
    leg._legend_box.align = "center"

    fig.text(0.012, 0.965, "a", fontsize=13, fontweight="bold")
    fig.subplots_adjust(left=0.025, right=0.98, top=0.93, bottom=0.02)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[S1a] wrote {out_pdf}")
    return out_pdf, {"n_donors": len(donors), "n_cells": int(len(common))}


def _make_sensitivity_bars(out_pdf: Path) -> tuple[Path, dict]:
    """Supp Fig 1b: paired bar chart of the 8 metrics + composite, main vs sens."""
    print("[S1b] loading scib_sensitivity.csv ...")
    df = pd.read_csv(RESULTS / "scib_sensitivity.csv", index_col=0)
    metric_order = [
        "graph_connectivity", "ASW_label/batch", "batch_entropy_norm",
        "NMI_cluster/label", "ARI_cluster/label", "ASW_label",
        "isolated_label_F1", "celltype_purity_norm", "Composite",
    ]
    df = df[metric_order]
    main_row = df.loc["MultiVI main"]
    sens_row = df.loc["MultiVI sens"]

    x = np.arange(len(metric_order))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    ax.bar(x - w / 2, main_row.values, w,
           label="batch_key='batch'  (main)",
           color="#888888", edgecolor="none")
    ax.bar(x + w / 2, sens_row.values, w,
           label="batch_key='Site' + DonorID  (sensitivity)",
           color="#1f77b4", edgecolor="none")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_order, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("score (higher is better)", fontsize=9)
    ax.tick_params(axis="y", labelsize=8.5)
    # Two short rows: tick labels live just under the axes (~0.7" tall after
    # 35-deg rotation), then a clear gap, then the legend in one row.
    ax.legend(
        frameon=False, fontsize=8.5,
        loc="upper center", bbox_to_anchor=(0.5, -0.60),
        ncol=2, handletextpad=0.5, columnspacing=1.6,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.text(0.012, 0.955, "b", fontsize=13, fontweight="bold")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.40)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[S1b] wrote {out_pdf}")
    return out_pdf, {
        "delta_composite": float(sens_row["Composite"] - main_row["Composite"]),
        "delta_iso_F1": float(sens_row["isolated_label_F1"] - main_row["isolated_label_F1"]),
    }


# --------------------------------------------------------------------------
# Supp Fig 2a   ->  figS2.pdf
# --------------------------------------------------------------------------

def _procrustes_R(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return rotation that maps b onto a (after mean-centring & norm)."""
    a = a - a.mean(0); b = b - b.mean(0)
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    U, _, Vt = np.linalg.svd(b.T @ a, full_matrices=False)
    return U @ Vt


def _make_mofa_seed_scatter(out_pdf: Path) -> tuple[Path, dict]:
    """Supp Fig 2a: two-panel reproducibility readout.

    (left)  Per-factor cell-level variance, seed-0 vs seed-1 paired bars.
            Shows that each factor explains the same fraction of variance
            in the two runs.
    (right) |Pearson r| heatmap between the 12 seed-0 factors and the
            12 seed-1 factors (after sign / permutation matching).
            A bright diagonal -> matched factors; dark off-diagonal ->
            distinct factor identities preserved across seeds.
    """
    print("[S2a] loading MOFA+ seed-0 and seed-1 ...")
    s0 = ad.read_h5ad(RESULTS / "mofa.h5ad")
    s1 = ad.read_h5ad(RESULTS / "mofa_seed1.h5ad")
    idx = s1.obs_names.get_indexer(s0.obs_names)
    Z0 = s0.obsm["X_mofa"].astype(float)
    Z1 = s1.obsm["X_mofa"][idx].astype(float)

    val = json.loads((RESULTS / "mofa_validation.json").read_text())
    proc = val.get("procrustes_seed0_vs_seed1", float("nan"))

    k = Z0.shape[1]

    # ---- Pearson |r| matrix between seed-0 cols and seed-1 cols ---------
    A = (Z0 - Z0.mean(0)) / (Z0.std(0, ddof=0) + 1e-12)
    B = (Z1 - Z1.mean(0)) / (Z1.std(0, ddof=0) + 1e-12)
    corr = np.abs(A.T @ B / Z0.shape[0])

    # Greedy matching: for each seed-0 factor, find the seed-1 factor with
    # highest |r|, then reorder seed-1 columns so paired factors are on the
    # diagonal. This is the standard reproducibility visualisation.
    perm = []
    used = set()
    pair_r = []
    for i in range(k):
        ranked = np.argsort(-corr[i])
        for j in ranked:
            if j not in used:
                perm.append(j)
                pair_r.append(corr[i, j])
                used.add(j)
                break
    perm = np.asarray(perm, dtype=int)
    corr_matched = corr[:, perm]

    # ---- Per-factor variance contribution, seed-0 vs reordered seed-1 ---
    var0 = Z0.var(0, ddof=0)
    var1 = Z1.var(0, ddof=0)[perm]
    contrib0 = 100 * var0 / var0.sum()
    contrib1 = 100 * var1 / var1.sum()

    # ---- Figure -------------------------------------------------------
    fig = plt.figure(figsize=(8.4, 3.4))
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.05, 1.0], wspace=0.32,
    )

    # ---- Panel (a): per-factor variance contribution
    axL = fig.add_subplot(gs[0, 0])
    x = np.arange(k)
    w = 0.40
    axL.bar(x - w / 2, contrib0, w, label="seed 0",
            color="#888888", edgecolor="none")
    axL.bar(x + w / 2, contrib1, w, label="seed 1 (matched)",
            color="#1f77b4", edgecolor="none")
    axL.set_xticks(x)
    axL.set_xticklabels([f"F{i + 1}" for i in range(k)],
                        fontsize=8.5, rotation=0)
    axL.set_ylabel("variance contribution (%)", fontsize=9)
    axL.tick_params(axis="y", labelsize=8.5)
    axL.legend(frameon=False, fontsize=8.5, loc="upper right")
    for spine in ("top", "right"):
        axL.spines[spine].set_visible(False)
    axL.set_title("per-factor variance, seed 0 vs seed 1",
                  fontsize=10, fontweight="bold")

    # ---- Panel (b): factor-to-factor |r| heatmap
    axR = fig.add_subplot(gs[0, 1])
    im = axR.imshow(corr_matched, cmap="magma", vmin=0, vmax=1,
                    aspect="equal", origin="lower")
    axR.set_xticks(np.arange(k))
    axR.set_yticks(np.arange(k))
    axR.set_xticklabels([f"F{i + 1}" for i in range(k)], fontsize=7.5)
    axR.set_yticklabels([f"F{i + 1}" for i in range(k)], fontsize=7.5)
    axR.set_xlabel("seed 1 factor (matched order)", fontsize=8.5)
    axR.set_ylabel("seed 0 factor", fontsize=8.5)
    # Annotate diagonal correlations
    for i in range(k):
        axR.text(i, i, f"{pair_r[i]:.2f}",
                 ha="center", va="center", fontsize=6.0,
                 color="white" if pair_r[i] < 0.6 else "#222222")
    axR.set_title("factor-to-factor |Pearson r|",
                  fontsize=10, fontweight="bold")
    cbar = fig.colorbar(im, ax=axR, fraction=0.04, pad=0.02)
    cbar.ax.tick_params(labelsize=7.5)
    cbar.set_label("|r|", fontsize=8)

    # Panel letters: (a) above the variance bar chart, (b) above the heatmap.
    # Both are anchored to the figure (not axes) so they sit cleanly outside
    # the plotting boxes.
    fig.text(0.020, 0.945, "a", fontsize=13, fontweight="bold")
    fig.text(0.520, 0.945, "b", fontsize=13, fontweight="bold")
    fig.suptitle(
        f"MOFA+ seed reproducibility on 70 k cells, k = {k} factors  "
        f"(Procrustes disparity = {proc:.1e}; "
        f"median diag |r| = {np.median(pair_r):.3f})",
        fontsize=9.5, y=1.02,
    )
    fig.subplots_adjust(left=0.07, right=0.97, top=0.86, bottom=0.13)
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"[S2a] wrote {out_pdf}")
    return out_pdf, {
        "procrustes": proc,
        "n_factors": int(k),
        "median_diag_r": float(np.median(pair_r)),
        "min_diag_r": float(np.min(pair_r)),
    }


# --------------------------------------------------------------------------
# Stitch into figS1.pdf (1a + 1b) and figS2.pdf (2a)
# --------------------------------------------------------------------------

def _stitch_vertical(pdfs: list[Path], out: Path) -> Path:
    """Lay PDFs in a single column at their native page sizes."""
    from pypdf import PdfWriter, PdfReader, PageObject

    readers = [PdfReader(str(p)) for p in pdfs]
    widths = [r.pages[0].mediabox.width for r in readers]
    heights = [r.pages[0].mediabox.height for r in readers]
    page_w = max(widths)
    page_h = sum(heights) + 18 * (len(readers) - 1)

    writer = PdfWriter()
    out_page = PageObject.create_blank_page(width=page_w, height=page_h)

    y = page_h
    for r, w, h in zip(readers, widths, heights):
        y -= float(h)
        offset_x = (float(page_w) - float(w)) / 2.0
        out_page.merge_translated_page(r.pages[0], offset_x, y)
        y -= 18
    writer.add_page(out_page)
    with out.open("wb") as f:
        writer.write(f)
    return out


def main():
    s1a = FIGS / "figS1a_donor_zoom.pdf"
    s1b = FIGS / "figS1b_sensitivity.pdf"
    s2a = FIGS / "figS2a_mofa_seed.pdf"

    info = {}
    _, info["s1a"] = _make_umap_donor_zoom(s1a)
    _, info["s1b"] = _make_sensitivity_bars(s1b)
    _, info["s2a"] = _make_mofa_seed_scatter(s2a)

    figS1 = FIGS / "figS1.pdf"
    figS2 = FIGS / "figS2.pdf"
    _stitch_vertical([s1a, s1b], figS1)
    _stitch_vertical([s2a], figS2)
    print(f"wrote {figS1}, {figS2}")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
