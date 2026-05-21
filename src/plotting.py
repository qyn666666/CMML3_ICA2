"""Publication-quality plotting helpers."""
from __future__ import annotations

from pathlib import Path

import anndata as ad
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

mpl.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8,
    "axes.titlesize": 10,
    "axes.labelsize": 8.5,
    "legend.fontsize": 8,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# Hand-curated 22 BMMC cell types -> 9 hematopoietic lineages + "Other".
# Kept lineages: HSC, MEP, Erythroid, Lymph prog, Mono, B, T, NK, Plasma.
# "Other" sweeps up rare myeloid progenitors and DC subsets so the cell-type
# legend stays at 10 entries instead of 22.
LINEAGE_MAP: dict[str, str] = {
    "HSC": "HSC",
    "MK/E prog": "MEP",
    "Proerythroblast": "Erythroid",
    "Erythroblast": "Erythroid",
    "Normoblast": "Erythroid",
    "Lymph prog": "Lymph prog",
    "CD14+ Mono": "Mono",
    "CD16+ Mono": "Mono",
    "B1 B": "B",
    "Naive CD20+ B": "B",
    "Transitional B": "B",
    "CD4+ T activated": "T",
    "CD4+ T naive": "T",
    "CD8+ T": "T",
    "CD8+ T naive": "T",
    "NK": "NK",
    "ILC": "NK",
    "Plasma cell": "Plasma",
    "G/M prog": "Other",
    "ID2-hi myeloid prog": "Other",
    "cDC2": "Other",
    "pDC": "Other",
}

LINEAGE_ORDER: list[str] = [
    "HSC", "MEP", "Erythroid", "Lymph prog", "Mono",
    "B", "T", "NK", "Plasma", "Other",
]

# Distinct, print-safe palette: 9 saturated colours + neutral grey for "Other".
LINEAGE_COLOURS: dict[str, str] = {
    "HSC":        "#000000",
    "MEP":        "#e41a1c",
    "Erythroid":  "#ff7f00",
    "Lymph prog": "#984ea3",
    "Mono":       "#377eb8",
    "B":          "#4daf4a",
    "T":          "#a65628",
    "NK":         "#f781bf",
    "Plasma":     "#999900",
    "Other":      "#cccccc",
}


def map_celltype_to_lineage(s: pd.Series) -> pd.Categorical:
    """Map raw `cell_type` (22 values) to a 10-category Lineage Series."""
    lin = s.astype(str).map(lambda x: LINEAGE_MAP.get(x, "Other"))
    return pd.Categorical(lin, categories=LINEAGE_ORDER, ordered=True)


def umap_grid(
    adatas: dict[str, ad.AnnData],
    embed_keys: dict[str, str],
    colour_by: list[str],
    out_path: Path | str | None = None,
    figsize_per: tuple[float, float] = (2.2, 2.2),
) -> plt.Figure:
    """Legacy: render an `len(colour_by)` x `len(adatas)` UMAP grid.

    Each panel has its own legend. Kept only for backward compatibility; new
    code should call `umap_methods_row` instead.
    """
    methods = list(adatas)
    n_rows = len(colour_by)
    n_cols = len(methods)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(figsize_per[0] * n_cols, figsize_per[1] * n_rows),
        squeeze=False,
    )
    for j, m in enumerate(methods):
        ad_m = adatas[m]
        if "X_umap" not in ad_m.obsm:
            sc.pp.neighbors(ad_m, use_rep=embed_keys[m], random_state=0)
            sc.tl.umap(ad_m, random_state=0)
        for i, key in enumerate(colour_by):
            ax = axes[i, j]
            sc.pl.umap(
                ad_m,
                color=key,
                ax=ax,
                show=False,
                frameon=False,
                legend_loc="on data" if i == 0 else "right margin",
                legend_fontsize=4,
                size=4,
                title=f"{m} | {key}" if i == 0 else key,
            )
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path)
    return fig


def umap_methods_row(
    adatas: dict[str, ad.AnnData],
    colour_key: str,
    *,
    colour_map: dict[str, str] | None = None,
    category_order: list[str] | None = None,
    row_title: str | None = None,
    point_size: float = 1.4,
    figsize_per: tuple[float, float] = (2.1, 2.1),
    legend_width: float = 1.1,
    out_path: Path | str | None = None,
) -> plt.Figure:
    """Render a single row of N UMAP panels with one shared legend on the right.

    Each AnnData must already carry `X_umap`. `colour_key` is an `obs` column;
    cells with a missing entry default to "Other".
    """
    methods = list(adatas)
    n = len(methods)

    fig = plt.figure(figsize=(figsize_per[0] * n + legend_width,
                              figsize_per[1]))
    gs = fig.add_gridspec(
        1, n + 1, width_ratios=[1] * n + [legend_width / figsize_per[0]],
        wspace=0.08,
    )

    sample_obs = next(iter(adatas.values())).obs[colour_key]
    if category_order is None:
        category_order = list(pd.Series(sample_obs).astype(str).unique())
    if colour_map is None:
        cmap = plt.get_cmap("tab20")
        colour_map = {c: mpl.colors.to_hex(cmap(i % cmap.N))
                       for i, c in enumerate(category_order)}

    for j, m in enumerate(methods):
        ad_m = adatas[m]
        if "X_umap" not in ad_m.obsm:
            raise KeyError(f"{m} adata has no obsm['X_umap']")
        ax = fig.add_subplot(gs[0, j])
        umap = ad_m.obsm["X_umap"]
        cats = pd.Series(ad_m.obs[colour_key]).astype(str).fillna("Other").values
        order_idx = np.argsort([category_order.index(c) if c in category_order else len(category_order)
                                 for c in cats])
        cats = cats[order_idx]
        coords = umap[order_idx]
        colors = np.array([colour_map.get(c, "#cccccc") for c in cats])
        ax.scatter(coords[:, 0], coords[:, 1], c=colors, s=point_size,
                   linewidths=0, rasterized=True, alpha=0.85)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(m, fontsize=11, fontweight="bold")

    leg_ax = fig.add_subplot(gs[0, n])
    leg_ax.set_axis_off()
    handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=colour_map.get(c, "#cccccc"),
                   markersize=6.5, label=c)
        for c in category_order
    ]
    leg = leg_ax.legend(handles=handles, frameon=False, loc="center left",
                         fontsize=8.5, handletextpad=0.45, borderpad=0.2,
                         title=row_title or colour_key,
                         title_fontsize=9.5)
    leg._legend_box.align = "left"

    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.04)
    if out_path:
        fig.savefig(out_path)
    return fig


def scib_heatmap(
    df: pd.DataFrame,
    metric_cols: list[str],
    composite_col: str = "Composite",
    *,
    cmap: str = "viridis",
    out_path: Path | str | None = None,
    figsize: tuple[float, float] = (7.8, 2.7),
) -> plt.Figure:
    """3-method x N-metric heatmap with Composite as a visually separated
    last column.

    All annotations and tick labels are sized for two-column print
    legibility (>= 8 pt). The "all metrics higher = better" caveat lives
    in the figure legend, not on the panel itself.
    """
    cols = [c for c in metric_cols if c in df.columns]
    if composite_col not in df.columns:
        raise KeyError(f"missing {composite_col!r} column")
    sub = df.loc[:, cols + [composite_col]]
    data = sub.values.astype(float)
    methods = list(sub.index)

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(data, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_xticks(range(data.shape[1]))
    label_pretty = {
        "graph_connectivity": "graph connectivity",
        "ASW_label/batch": "ASW batch",
        "batch_entropy_norm": "batch entropy",
        "NMI_cluster/label": "NMI",
        "ARI_cluster/label": "ARI",
        "ASW_label": "ASW label",
        "isolated_label_F1": "isolated label F1",
        "celltype_purity_norm": "cell-type purity",
        composite_col: composite_col,
    }
    ax.set_xticklabels(
        [label_pretty.get(c, c) for c in sub.columns],
        rotation=35, ha="right", fontsize=10.5,
    )
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods, fontsize=12)
    ax.tick_params(axis="both", which="both", length=0, pad=2.5)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(True)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            colour = "white" if val < 0.55 else "black"
            weight = "bold" if sub.columns[j] == composite_col else "regular"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    color=colour, fontsize=10.5, fontweight=weight)

    composite_idx = len(cols)
    ax.axvline(composite_idx - 0.5, color="black", lw=1.4)
    rect = plt.Rectangle(
        (composite_idx - 0.5, -0.5), 1, data.shape[0],
        fill=False, edgecolor="black", lw=1.4, zorder=3,
    )
    ax.add_patch(rect)

    cbar = fig.colorbar(im, ax=ax, fraction=0.030, pad=0.012, shrink=0.85)
    cbar.ax.tick_params(labelsize=9.5)
    cbar.set_label("score (higher = better)", fontsize=10)

    fig.tight_layout()
    if out_path:
        fig.savefig(out_path)
    return fig


def scib_bar(
    df: pd.DataFrame,
    metrics: list[str],
    out_path: Path | str | None = None,
    figsize: tuple[float, float] = (3.6, 2.4),
) -> plt.Figure:
    """Bar plot comparing methods on the requested scIB metrics + Composite."""
    cols = [m for m in metrics if m in df.columns]
    sub = df[cols].copy()
    fig, ax = plt.subplots(figsize=figsize)
    x = np.arange(len(cols))
    width = 0.8 / len(sub)
    for k, (method, row) in enumerate(sub.iterrows()):
        ax.bar(x + k * width - 0.4 + width / 2, row.values, width=width, label=method)
    ax.set_xticks(x)
    ax.set_xticklabels(cols, rotation=30, ha="right")
    ax.set_ylabel("scIB score")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncol=len(sub))
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path)
    return fig


def batch_bio_tradeoff(
    df: pd.DataFrame,
    *,
    xlim: tuple[float, float] = (0.70, 0.85),
    ylim: tuple[float, float] = (0.46, 0.60),
    iso_step: float = 0.01,
    iso_labels: tuple[float, ...] = (0.58, 0.60, 0.62, 0.64, 0.66, 0.68),
    out_path: Path | str | None = None,
    figsize: tuple[float, float] = (4.5, 3.55),
) -> plt.Figure:
    """Scatter of mean Batch vs mean Bio per method, with iso-composite contours.

    Tightened axes, larger markers, and iso-composite values labelled at
    the top-right corner of the panel rather than on the contour lines.
    `df` must have columns `Batch`, `Bio`, `Composite` and methods as the index.
    """
    fig, ax = plt.subplots(figsize=figsize)
    # Iso-composite contours: composite = 0.4 * Batch + 0.6 * Bio
    batch_grid = np.linspace(xlim[0] - 0.02, xlim[1] + 0.02, 80)
    cmin = float(df["Composite"].min()) - 4 * iso_step
    cmax = float(df["Composite"].max()) + 4 * iso_step
    for c in np.arange(np.floor(cmin / iso_step) * iso_step,
                       np.ceil(cmax / iso_step) * iso_step + iso_step / 2,
                       iso_step):
        bio_grid = (c - 0.4 * batch_grid) / 0.6
        ok = (bio_grid >= ylim[0] - 0.01) & (bio_grid <= ylim[1] + 0.01)
        if ok.sum() < 2:
            continue
        ax.plot(batch_grid[ok], bio_grid[ok],
                color="0.88", lw=0.7, zorder=0)

    markers = ["o", "s", "D", "^", "v"]
    palette = ["#2c7bb6", "#d7191c", "#fdae61", "#1a9850", "#5e3c99"]
    pts = []
    for k, (method, row) in enumerate(df.iterrows()):
        x, y = float(row["Batch"]), float(row["Bio"])
        col = palette[k % len(palette)]
        sc = ax.scatter(
            x, y, s=120, marker=markers[k % len(markers)],
            facecolor=col, edgecolor="black", linewidth=0.9,
            label=f"{method}  ({float(row['Composite']):.3f})", zorder=4,
        )
        pts.append((method, x, y, col))

    # Manual label offsets so MultiVI/Cobolt don't overlap.
    offsets = {"MultiVI": (8, 6), "Cobolt": (10, 2), "MOFA+": (8, -8)}
    for method, x, y, col in pts:
        dx, dy = offsets.get(method, (8, 6))
        ha = "left" if dx > 0 else "right"
        va = "bottom" if dy > 0 else "top"
        ax.annotate(
            method, (x, y), xytext=(dx, dy), textcoords="offset points",
            fontsize=11, color=col, fontweight="bold", ha=ha, va=va,
        )

    iso_lines = "\n".join([f"iso-composite = {c:.2f}" for c in iso_labels[:3]])
    ax.text(0.97, 0.97, "grey: iso-composite contours\n(spacing = "
            f"{iso_step:.2f})", transform=ax.transAxes,
            ha="right", va="top", fontsize=8.5, color="0.4",
            bbox=dict(facecolor="white", edgecolor="0.85", lw=0.4,
                      pad=2.5, alpha=0.85))

    ax.set_xlabel("mean Batch-pool score", fontsize=11)
    ax.set_ylabel("mean Bio-pool score", fontsize=11)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.tick_params(labelsize=8.5)
    ax.grid(False)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path)
    return fig


def dotplot_markers(
    adata: ad.AnnData,
    genes: list[str],
    groupby: str,
    out_path: Path | str | None = None,
) -> plt.Figure:
    fig = sc.pl.dotplot(
        adata, var_names=genes, groupby=groupby, return_fig=True, standard_scale="var"
    )
    fig.fig.set_size_inches(0.18 * len(genes) + 1.5, 0.22 * adata.obs[groupby].nunique() + 1)
    if out_path:
        fig.savefig(out_path)
    return fig.fig


def peak_gene_scatter(
    expr: np.ndarray,
    acc: np.ndarray,
    gene: str,
    peak: str,
    rho: float,
    pval: float,
    out_path: Path | str | None = None,
    figsize: tuple[float, float] = (2.4, 2.4),
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(expr, acc, s=2, alpha=0.4)
    ax.set_xlabel(f"{gene} expression (log1p)")
    ax.set_ylabel(f"{peak} accessibility (log1p TF-IDF)")
    ax.set_title(f"rho = {rho:.2f}  P = {pval:.1e}")
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path)
    return fig


def peak_gene_pseudobulk_scatter(
    mean_expr: np.ndarray,
    mean_acc: np.ndarray,
    n_cells: np.ndarray,
    lineages: list[str] | np.ndarray,
    *,
    gene: str,
    peak: str,
    rho: float,
    pval: float,
    rho_highlight: float | None = None,
    p_highlight: float | None = None,
    highlight_lineages: tuple[str, ...] = ("HSC", "MEP", "Erythroid"),
    highlight_label: str = "HSC + MEP + Erythroid",
    title: str | None = None,
    y_label: str = "mean nearby peak accessibility (log1p)",
    ax: plt.Axes | None = None,
    out_path: Path | str | None = None,
    figsize: tuple[float, float] = (3.6, 3.05),
) -> plt.Figure:
    """Pseudo-bulk peak-gene scatter.

    Highlighted lineages keep their LINEAGE_COLOURS palette; everything else is
    plotted in low-alpha grey. Point size encodes pseudo-bulk group size."""
    lineages_arr = np.asarray([str(l) for l in lineages])
    n_arr = np.asarray(n_cells, dtype=float)
    highlight_set = set(highlight_lineages)
    is_hl = np.array([l in highlight_set for l in lineages_arr])

    s = np.sqrt(np.clip(n_arr, 1, None))
    s_min, s_max = float(s.min()), float(s.max())
    s_norm = (s - s_min) / (s_max - s_min + 1e-9)
    sizes = 14 + 70 * s_norm

    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    if (~is_hl).any():
        ax.scatter(
            mean_expr[~is_hl], mean_acc[~is_hl],
            c="#bdbdbd", s=sizes[~is_hl], alpha=0.45,
            edgecolors="none", zorder=2, label=None,
        )
    if is_hl.any():
        hl_cols = np.array([LINEAGE_COLOURS.get(l, "#888888")
                             for l in lineages_arr[is_hl]])
        ax.scatter(
            mean_expr[is_hl], mean_acc[is_hl],
            c=hl_cols, s=sizes[is_hl], alpha=0.92,
            edgecolors="0.25", linewidths=0.4, zorder=3,
        )
    if len(mean_expr) >= 3:
        coef = np.polyfit(mean_expr, mean_acc, 1)
        xx = np.linspace(mean_expr.min(), mean_expr.max(), 50)
        ax.plot(xx, np.poly1d(coef)(xx),
                color="0.4", lw=1.0, ls="--", zorder=4,
                label="linear fit (all groups)")

    ax.set_xlabel(f"mean {gene} RNA (log1p)")
    ax.set_ylabel(y_label)
    main_title = title if title is not None else f"{gene} peak-gene co-variation"
    stat = f"all groups: rho = {rho:.3f}, P = {pval:.1e}"
    ax.set_title(f"{main_title}\n{stat}", fontsize=10)

    present = [l for l in LINEAGE_ORDER
               if l in highlight_set and l in set(lineages_arr)]
    handles = [
        plt.Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=LINEAGE_COLOURS[l],
                   markeredgecolor="0.3", markersize=7, label=l)
        for l in present
    ]
    handles.append(plt.Line2D([0], [0], marker="o", color="w",
                                markerfacecolor="#bdbdbd",
                                markeredgecolor="none", markersize=7,
                                label="other lineages"))
    ax.legend(
        handles=handles, frameon=False, fontsize=7.5,
        loc="upper left", bbox_to_anchor=(1.02, 1.0),
        title="Lineage", title_fontsize=8,
        handletextpad=0.4, borderpad=0.2,
    )

    if own_fig:
        fig.tight_layout()
        if out_path:
            fig.savefig(out_path)
    return fig


def peak_gene_hexbin_and_pseudobulk(
    expr_sc: np.ndarray,
    acc_sc: np.ndarray,
    rho_sc: float,
    p_sc: float,
    mean_expr: np.ndarray,
    mean_acc: np.ndarray,
    n_cells: np.ndarray,
    lineages: list[str] | np.ndarray,
    *,
    gene: str,
    peak: str,
    rho_pb: float,
    p_pb: float,
    out_path: Path | str | None = None,
    figsize: tuple[float, float] = (6.45, 3.05),
) -> plt.Figure:
    """Left: single-cell hexbin density; right: pseudo-bulk lineage-coloured scatter."""
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    hb = axes[0].hexbin(
        expr_sc, acc_sc, gridsize=70, cmap="afmhot_r", mincnt=1,
        linewidths=0, edgecolors="face",
    )
    axes[0].set_xlabel(f"{gene} RNA (log1p)", fontsize=8.5)
    axes[0].set_ylabel(f"peak access. (log1p)", fontsize=8.5)
    axes[0].set_title(
        f"single-cell density (weak)\nSpearman rho = {rho_sc:.3f}  P = {p_sc:.1e}",
        fontsize=8,
    )
    cb0 = fig.colorbar(hb, ax=axes[0], fraction=0.046, pad=0.04)
    cb0.set_label("cells / bin", fontsize=7)

    peak_gene_pseudobulk_scatter(
        mean_expr, mean_acc, n_cells, lineages,
        gene=gene, peak=peak, rho=rho_pb, pval=p_pb,
        ax=axes[1],
    )

    fig.tight_layout()
    if out_path:
        fig.savefig(out_path)
    return fig


def tf_activity_bar(
    df: pd.DataFrame,
    top_n: int = 10,
    out_path: Path | str | None = None,
    figsize: tuple[float, float] = (3.0, 2.6),
) -> plt.Figure:
    sub = df.nlargest(top_n, "score")
    fig, ax = plt.subplots(figsize=figsize)
    ax.barh(sub.index[::-1], sub["score"].values[::-1],
            color="#5c6bc0", edgecolor="0.25", linewidth=0.35)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("ULM TF activity score (CollecTRI)", fontsize=8.5)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path)
    return fig
