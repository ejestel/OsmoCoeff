#!/usr/bin/env python3
"""
Run the old repository's compare_to_reference.py (every physical property of the thermo analysis: osmotic coefficient and
pressure, ln gamma, mu_w, density, partial molar volume, delta mu_ex, profiles) on runs of this repository, with the legend
of every single-panel figure placed OUTSIDE the axes, to the right, so that it never covers the curves, and without the measured
data points (density scatter, 'measured (no fit)' delta mu_ex points): only the weighted and maximum-likelihood fits and the experiment stay.

    python Analysis/HP_analysis/vs_reference.py "LABEL=<analysis folder>,traj=<result_files folder>,salt=<salt data>" ... \
        --fits weighted,maximum_likelihood --exp-all --no-reference [--no-molar] -o <output folder>

The arguments are those of compare_to_reference.py (see its docstring). A run spec is LABEL=FOLDER[,traj=DIR][,salt=FILE]
(no commas or '=' in the label). The old script is imported from OLD_SCRIPT_DIR and not modified; only its _finish
function is replaced here. Multi-panel figures (profiles, residuals) keep their own legends.
"""
import os
import sys

OLD_SCRIPT_DIR = os.environ.get(
    "OSMO_COMPARE_DIR", "/media/bamo6610/DATA/osmcoeff-salts-analysis/thermo_analysis/refpaper_mods/analysis")
sys.path.insert(0, OLD_SCRIPT_DIR)
sys.dont_write_bytecode = True

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
import plot_style  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.figure  # noqa: E402

LEGEND_INSIDE = "--legend-inside" in sys.argv
if LEGEND_INSIDE:
    sys.argv.remove("--legend-inside")
TITLE_PREFIX = ""
if "--title-prefix" in sys.argv:
    i = sys.argv.index("--title-prefix")
    TITLE_PREFIX = sys.argv[i + 1]
    del sys.argv[i:i + 2]

import compare_to_reference as ctr  # noqa: E402

plot_style.apply()

_original_finish = ctr._finish


def _drop_measured(ax):
    """Remove the measured data points (scatter and 'no fit' markers) so that only the fitted curves and the experiment stay."""
    for artist in list(ax.lines) + list(ax.collections):
        label = str(artist.get_label())
        if "measured" in label or "no fit" in label:
            artist.remove()
    ax.relim()
    ax.autoscale_view()


def _finish_outside(ax, xlabel, ylabel, title=None, legend=True):
    """Same as the original, but the measured points are left out; a single-panel legend goes outside the axes (default) or inside
    them (--legend-inside), in the shared slide style."""
    fig = ax.figure
    single = len(fig.axes) == 1
    if single:
        _drop_measured(ax)
    _original_finish(ax, xlabel, ylabel, title, legend=False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        # first line: salt, method and what is compared; second line: the quantity
        ax.set_title((TITLE_PREFIX + "\n" if TITLE_PREFIX else "") + title, fontsize=16)
    for t in list(ax.texts):                       # the old script's 6 pt notes: drop the reservoir-density stamp, enlarge the other
        if t.get_text().startswith("reservoir"):
            t.remove()
        else:
            t.set_fontsize(11.5)
    if legend and single:
        if LEGEND_INSIDE:
            fig.set_size_inches(10.5, 7.0)
            ax.legend(loc="best", fontsize=12.5, frameon=True, framealpha=0.9)
        else:
            fig.set_size_inches(13.5, 7.0)
            ax.legend(fontsize=12.5, loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    elif legend:
        _original_finish(ax, xlabel, ylabel, title, legend=True)




def _fix_small_texts(fig):
    """The old script adds its notes after _finish, at 6-8 pt. Right before a figure is written: drop the reservoir-density stamp
    (the values are in the k setup table) and enlarge the other notes to a readable size."""
    for ax in fig.axes:
        for t in list(ax.texts):
            if t.get_text().startswith("reservoir"):
                t.remove()
            elif t.get_fontsize() < 11.5:
                t.set_fontsize(11.5)


_orig_savefig = matplotlib.figure.Figure.savefig


def _savefig(self, *args, **kwargs):
    _fix_small_texts(self)
    return _orig_savefig(self, *args, **kwargs)


matplotlib.figure.Figure.savefig = _savefig

ctr._finish = _finish_outside
ctr.RUN_COLORS = ["#1b5e9b", "#c4391d", "#2a9d5c", "#8a5ac2", "#b8860b"]      # the run colours of compare_hp_runs.py

if __name__ == "__main__":
    ctr.main()
