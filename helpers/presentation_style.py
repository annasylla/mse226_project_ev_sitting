"""
MS&E 226 -- shared look for the oral-presentation figures.

Slide figures are built separately from the report figures in figures/: they need far less on
them and far larger type, and the report's figures are already fixed by the submitted Part 1.
Nothing here touches the notebooks.

    from presentation_style import apply_style, BG, INK, BLUE, ORANGE, GREEN, GREY, title
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

BG = "#f9f9f7"        # page background
INK = "#313639"       # all text and axis lines
BLUE = "#2a78d6"      # main series
ORANGE = "#eb6834"    # second series / contrast
GREEN = "#008300"     # tract has a DC fast charger
GREY = "#d9d8d4"      # inactive, reference, "no charger"
FAINT = "#eceae5"     # grid lines

TITLE_FONT = "Georgia"   # headings
BODY_FONT = "Avenir"     # axis labels, numbers

DPI = 200


def apply_style():
    """Set the rcParams every slide figure shares. Call once before building."""
    mpl.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "savefig.edgecolor": BG, "savefig.dpi": DPI, "figure.dpi": 110,
        "font.family": BODY_FONT, "font.size": 15,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "xtick.color": INK, "ytick.color": INK,
        "axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14,
        "axes.titlesize": 18,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": FAINT, "grid.linewidth": 1.0, "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 14,
        "figure.constrained_layout.use": False,
    })


def title(ax_or_fig, text, size=19, pad=14, **kw):
    """Georgia heading -- matplotlib titles otherwise inherit the sans body font."""
    kw.setdefault("color", INK)
    if hasattr(ax_or_fig, "set_title"):
        ax_or_fig.set_title(text, fontfamily=TITLE_FONT, fontsize=size, pad=pad,
                            loc=kw.pop("loc", "left"), **kw)
    else:
        ax_or_fig.suptitle(text, fontfamily=TITLE_FONT, fontsize=size, **kw)


def save(fig, path):
    """Write the PNG and report it, keeping the background colour."""
    fig.savefig(path, facecolor=BG, bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)
    print(f"  wrote {path}")
