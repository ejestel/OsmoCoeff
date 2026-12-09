"""
Shared figure style for the comparison plots (slides): Arial, large text, thick lines, no top/right frame.

    import plot_style; plot_style.apply()

Arial is requested first; where it is not installed Liberation Sans (metric-compatible with Arial, nearly identical glyphs) is
used, then DejaVu Sans. Install Arial (or point matplotlib at its .ttf) and the same code uses it with no change.
Sizes in points at the usual 10-13 inch figure widths: ticks 16, axis labels 18, titles 19, legends 13-14.
"""
import matplotlib as mpl
from matplotlib import font_manager as fm

FAMILY = ["Arial", "Liberation Sans", "DejaVu Sans"]


def font_in_use():
    return fm.findfont(fm.FontProperties(family=FAMILY), fallback_to_default=True)


def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FAMILY,
        "font.size": 16, "axes.labelsize": 18, "axes.titlesize": 19, "figure.titlesize": 20,
        "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 13, "legend.title_fontsize": 14,
        "axes.linewidth": 1.5, "xtick.major.width": 1.5, "ytick.major.width": 1.5, "xtick.major.size": 6, "ytick.major.size": 6,
        "lines.linewidth": 3.0, "lines.markersize": 8, "errorbar.capsize": 5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.9,
        "legend.frameon": False, "legend.handlelength": 2.2,
        "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.dpi": 200,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    return font_in_use()
