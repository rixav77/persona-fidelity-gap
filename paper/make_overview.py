"""Generate fig_overview.{pdf,png}: a left-to-right pipeline diagram for the
workshop paper. Pure matplotlib, no TikZ, no extra libraries."""

import os
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["text.usetex"] = False
matplotlib.rcParams["mathtext.fontset"] = "dejavuserif"

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
os.makedirs(OUT_DIR, exist_ok=True)


def add_box(ax, x, y, w, h, text, facecolor, fontsize=7.0):
    """Add a rounded rectangle with centered text."""
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.01,rounding_size=0.04",
        linewidth=1.0,
        edgecolor="black",
        facecolor=facecolor,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2.0, y + h / 2.0, text,
        ha="center", va="center",
        fontsize=fontsize,
    )


def add_arrow(ax, x0, y0, x1, y1, label=None, label_offset=(0.0, 0.06),
              label_fontsize=6.0, rad=0.0):
    """Add an arrow from (x0,y0) to (x1,y1) with optional curvature and label."""
    style = "Simple,head_length=5,head_width=4,tail_width=0.5"
    arrow = FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle=style,
        connectionstyle=f"arc3,rad={rad}",
        color="black",
        linewidth=0.9,
    )
    ax.add_patch(arrow)
    if label is not None:
        mx = (x0 + x1) / 2.0 + label_offset[0]
        my = (y0 + y1) / 2.0 + label_offset[1]
        ax.text(mx, my, label, ha="center", va="center",
                fontsize=label_fontsize, style="italic")


def main():
    fig, ax = plt.subplots(figsize=(6.9, 2.0))
    # Coordinate system: x in [0, 12], y in [0, 3]
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3)
    ax.set_aspect("auto")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(False)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # Box geometry: 4 boxes along the top row.
    # Wider gaps between boxes so arrow labels fit without overlapping boxes.
    box_w = 2.20
    box_h = 0.90
    top_y = 1.95   # y-bottom of the top row of boxes
    gap = 0.80     # horizontal gap between boxes for arrows + labels

    # X positions for the 4 top boxes (evenly spaced)
    x0 = 0.10
    xs = [x0 + i * (box_w + gap) for i in range(4)]
    # xs = [0.10, 3.10, 6.10, 9.10]

    # Box 1: Real Amazon Reviews
    add_box(ax, xs[0], top_y, box_w, box_h,
            "Real Amazon Reviews\n~268K users x 4 splits",
            facecolor="#DCE6F0")

    # Box 2: Preference Encoder
    add_box(ax, xs[1], top_y, box_w, box_h,
            "Preference Encoder\n$u_i \\in \\mathbb{R}^{128}$, K=4 prototypes",
            facecolor="#DCEDC8")

    # Box 3: LLM persona
    add_box(ax, xs[2], top_y, box_w, box_h,
            "LLM persona\n(grounded / free-form)\n+ SSR rating @ T=0.1",
            facecolor="#FFF9C4", fontsize=6.6)

    # Box 4: Persona embedding
    add_box(ax, xs[3], top_y, box_w, box_h,
            "Persona embedding\n$u_w \\in \\mathbb{R}^{128}$",
            facecolor="#FFE0B2")

    # Box 5: Metrics (below Box 4)
    bot_y = 0.20
    box5_x = xs[3]
    add_box(ax, box5_x, bot_y, box_w, box_h,
            "FPD, MMD, SWD, Coverage,\nintra-cosine $\\to$ FGI",
            facecolor="#E1BEE7", fontsize=6.6)

    # ---- Arrows between top-row boxes ----
    y_mid = top_y + box_h / 2.0
    edge_pad = 0.02

    # Box 1 -> Box 2  (label: MiniLM + pairwise BPR)
    add_arrow(ax,
              xs[0] + box_w + edge_pad, y_mid,
              xs[1] - edge_pad, y_mid,
              label="MiniLM + pairwise BPR",
              label_offset=(0.0, 0.20),
              label_fontsize=6.0)

    # Box 2 -> Box 3 (label: freeze projectors)
    add_arrow(ax,
              xs[1] + box_w + edge_pad, y_mid,
              xs[2] - edge_pad, y_mid,
              label="freeze projectors",
              label_offset=(0.0, 0.20),
              label_fontsize=6.0)

    # Box 3 -> Box 4 (label: BPR-fit mixture w)
    add_arrow(ax,
              xs[2] + box_w + edge_pad, y_mid,
              xs[3] - edge_pad, y_mid,
              label="BPR-fit mixture w",
              label_offset=(0.0, 0.20),
              label_fontsize=6.0)

    # ---- Vertical arrow: Box 4 -> Box 5 (label: compare) ----
    box4_cx = xs[3] + box_w / 2.0
    add_arrow(ax,
              box4_cx, top_y - edge_pad,
              box4_cx, bot_y + box_h + edge_pad,
              label="compare",
              label_offset=(0.30, 0.0),
              label_fontsize=6.0)

    # ---- Curved arrow: Box 1 -> Box 5 (label: real bootstrap) ----
    # Route BELOW the top row of boxes so it doesn't pass over them.
    box1_cx = xs[0] + box_w / 2.0
    box5_left_x = box5_x + 0.05
    box5_mid_y = bot_y + box_h / 2.0
    # Start at bottom-center of Box 1, curve down/right and end at left side of Box 5.
    # Negative rad with bottom->right path makes the curve dip downward.
    add_arrow(ax,
              box1_cx, top_y - edge_pad,
              box5_left_x, box5_mid_y,
              label="real bootstrap",
              label_offset=(-1.5, -0.30),
              label_fontsize=6.0,
              rad=0.30)

    plt.tight_layout(pad=0.05)

    pdf_path = os.path.join(OUT_DIR, "fig_overview.pdf")
    png_path = os.path.join(OUT_DIR, "fig_overview.png")
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.02, dpi=300)
    plt.close(fig)
    print(f"Wrote {pdf_path}")
    print(f"Wrote {png_path}")


if __name__ == "__main__":
    main()
