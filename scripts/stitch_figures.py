"""Combine the four sub-panels of Figure 1 and Figure 2 into single composite
PDFs (`figures/fig1.pdf` and `figures/fig2.pdf`) using pypdf merge_transformed_page.

Layout:

Figure 1 (216 mm wide, ~200 mm tall, two-column journal style)
+---------------------------------------+
| A : workflow schematic       (full)   |
+---------------------------------------+
| B : UMAP grid (3 methods x 2 colours) |
+-------------------+-------------------+
| C : composite bar | D : trade-off     |
+-------------------+-------------------+

Figure 2 (216 mm wide, ~150 mm tall)
+-----------------------+-----------------+
| A : erythroid UMAP    | B : DE bar      |
+-----------------------+-----------------+
| C : peak-gene scatter | D : TF activity |
+-----------------------+-----------------+

Coordinates are PDF points (1 pt = 1/72 inch).
"""
from __future__ import annotations

import io
from pathlib import Path

import matplotlib.pyplot as plt
from pypdf import PdfReader, PdfWriter, PageObject, Transformation

PROJ = Path(__file__).resolve().parents[1]
FIGS = PROJ / "figures"


def _load_page(name: str) -> PageObject:
    rdr = PdfReader(str(FIGS / name))
    return rdr.pages[0]


def _size(page: PageObject) -> tuple[float, float]:
    box = page.mediabox
    return float(box.width), float(box.height)


def _letter_stamp(letter: str, page_w: float, page_h: float, x_pt: float, y_pt: float) -> PageObject:
    """Build a matplotlib-generated transparent PDF page sized (page_w, page_h)
    that has the given letter drawn at (x_pt, y_pt) (PDF points, lower-left)."""
    fig_w = page_w / 72.0
    fig_h = page_h / 72.0
    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.text(x_pt / page_w, y_pt / page_h, letter, fontsize=12, fontweight="bold",
             ha="left", va="bottom")
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf", bbox_inches=None, transparent=True)
    plt.close(fig)
    buf.seek(0)
    return PdfReader(buf).pages[0]


def _place(
    blank: PageObject,
    src: PageObject,
    target_x: float,
    target_y: float,
    target_w: float,
    target_h: float,
    label: str | None = None,
    *,
    label_header: float = 14.0,
    label_font: int = 13,
) -> None:
    """Place `src` inside (target_x, target_y, target_w, target_h).

    When `label` is given a `label_header`-pt strip at the top is
    reserved so the bold panel letter does not overlap the source PDF
    (matplotlib title) underneath."""
    inner_y = target_y
    inner_h = target_h - (label_header if label else 0.0)
    sw, sh = _size(src)
    scale = min(target_w / sw, inner_h / sh)
    rendered_w, rendered_h = sw * scale, sh * scale
    dx = target_x + (target_w - rendered_w) / 2
    dy = inner_y + (inner_h - rendered_h) / 2
    blank.merge_transformed_page(
        src, Transformation().scale(scale).translate(dx, dy)
    )
    if label:
        page_w, page_h = float(blank.mediabox.width), float(blank.mediabox.height)
        fig_w = page_w / 72.0
        fig_h = page_h / 72.0
        fig = plt.figure(figsize=(fig_w, fig_h))
        fig.text(
            (target_x + 2) / page_w,
            (target_y + target_h - label_header * 0.65) / page_h,
            label, fontsize=label_font, fontweight="bold",
            ha="left", va="bottom",
        )
        buf = io.BytesIO()
        fig.savefig(buf, format="pdf", bbox_inches=None, transparent=True)
        plt.close(fig)
        buf.seek(0)
        stamp = PdfReader(buf).pages[0]
        blank.merge_page(stamp)


def stitch_fig1() -> Path:
    """Compose Figure 1 (a cell-type row | b batch row | c heatmap | d trade-off)."""
    PAGE_W = 612.0
    PAGE_H = 628.0

    blank = PageObject.create_blank_page(width=PAGE_W, height=PAGE_H)

    panel_A = _load_page("fig1a_celltype_row.pdf")
    panel_B = _load_page("fig1b_batch_row.pdf")
    panel_C = _load_page("fig1c_heatmap.pdf")
    panel_D = _load_page("fig1d_tradeoff.pdf")

    pad_outer = 7.0
    gap_mid = 4.0
    row_a_h = 182.0
    row_b_h = 182.0
    row_cd_h = 222.0
    inner_w = PAGE_W - 2 * pad_outer

    y_cd = pad_outer
    y_b = y_cd + row_cd_h + gap_mid
    y_a = y_b + row_b_h + gap_mid

    _place(blank, panel_A, pad_outer, y_a, inner_w, row_a_h, label="a")
    _place(blank, panel_B, pad_outer, y_b, inner_w, row_b_h, label="b")

    w_c = inner_w * 0.71
    w_d = inner_w - w_c - gap_mid
    _place(blank, panel_C, pad_outer, y_cd, w_c, row_cd_h, label="c")
    _place(blank, panel_D, pad_outer + w_c + gap_mid, y_cd, w_d, row_cd_h, label="d")

    writer = PdfWriter()
    writer.add_page(blank)
    out = FIGS / "fig1.pdf"
    with open(out, "wb") as fh:
        writer.write(fh)
    return out


def stitch_fig2() -> Path:
    """Compose Figure 2 (A erythroid UMAP + B DE bar + C peak-gene + D TF)."""
    PAGE_W = 612.0
    PAGE_H = 520.0

    blank = PageObject.create_blank_page(width=PAGE_W, height=PAGE_H)

    panel_A = _load_page("fig2a_umap_erythroid.pdf")
    panel_B = _load_page("fig2b_de_bar.pdf")
    panel_C = _load_page("fig2_peak_gene_scatter.pdf")
    panel_D = _load_page("fig2_tf_activity_bar.pdf")

    pad = 12.0
    row_h = (PAGE_H - 3 * pad) / 2
    inner_w = PAGE_W - 2 * pad
    half = (inner_w - pad) / 2

    y_top = pad + row_h + pad
    y_bot = pad

    a_w = inner_w * 0.6
    b_w = inner_w - a_w - pad
    _place(blank, panel_A, pad, y_top, a_w, row_h, label="a")
    _place(blank, panel_B, pad + a_w + pad, y_top, b_w, row_h, label="b")

    _place(blank, panel_C, pad, y_bot, half, row_h, label="c")
    _place(blank, panel_D, pad + half + pad, y_bot, half, row_h, label="d")

    writer = PdfWriter()
    writer.add_page(blank)
    out = FIGS / "fig2.pdf"
    with open(out, "wb") as fh:
        writer.write(fh)
    return out


if __name__ == "__main__":
    p1 = stitch_fig1()
    p2 = stitch_fig2()
    print("wrote", p1)
    print("wrote", p2)
