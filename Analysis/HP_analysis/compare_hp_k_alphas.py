#!/usr/bin/env python3
"""
Osmotic coefficient of a force-constant scan for every number of fitting terms (1, 2, 3 alpha terms = 2, 3, 4 terms in all).

    python Analysis/HP_analysis/compare_hp_k_alphas.py --runs <runs folder> --name k_scan_180 --box "18 nm box" \
        HP_NaCl_TIP3P_180_clone_k0p398 HP_NaCl_TIP3P_180_clone_k0p509 HP_NaCl_TIP3P_180 HP_NaCl_TIP3P_180_clone HP_NaCl_TIP3P_180_clone_k1p59

Needs <runs>/analysis/HP/<folder>/alpha<N>/ for each folder and N (run_hp.py --alphas N). Plots the MOLAL osmotic coefficient
(molal_<salt>_*m_<N>alphas.npz), directly comparable with experiment; "n=" in a legend = replicates behind the SEM when
fewer than the run has (a replicate fit gave no usable curve).
Writes to <runs>/analysis/HP/comparison_<name>/ :
  alphas_oc_by_terms.png   columns = number of terms, rows = fit type, one curve per k (colours of compare_hp_runs.py)
  alphas_oc_by_terms_merged.png   the same with both fits in one panel per number of terms; dashed = weighted, solid = maximum likelihood
  alphas_oc_by_k.png       one panel per k, one colour per number of terms; dashed = weighted, solid = maximum likelihood
  alphas_summary.csv       coefficient and SEM at 1, 2, 3, 3.5 mol/kg for every run, fit and number of terms
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import compare_hp_alphas as ca          # sets the Agg backend and the shared style
from compare_hp_runs import MERGED_COLORS, MERGED_STYLES, design_of
import matplotlib.pyplot as plt

FITS = [("weighted", "weighted"), ("maximum_likelihood", "maximum likelihood")]
TERM_COLORS = {1: "#440154", 2: "#26828e", 3: "#e07b00"}
PHYSICAL = (0.8, 1.5)                   # a fit that leaves this range has failed: not drawn, and said so in the legend
XMAX, YLIM = 5.2, (0.9, 1.4)
AT = (1.0, 2.0, 3.0, 3.5)


def failed(y):
    return y.min() < PHYSICAL[0] or y.max() > PHYSICAL[1]


def curve(r, n, fit):
    """Molal osmotic coefficient of run r with n alpha terms: molality, value, replicate SEM, replicates in the SEM."""
    d = r["molal"][n]
    x, y, s = (np.asarray(d[f"{fit}_{key}"], float) for key in ("m", "phi", "sem"))
    ok = np.isfinite(y)
    return x[ok], y[ok], s[ok], int(d[f"{fit}_n_rep"])


def sem_label(y, s, n_used, nrep):
    if failed(y):
        return "fit failed, not drawn"
    return f"mean SEM {np.nanmean(s):.4f}" + (f", n={n_used}" if n_used < nrep else "")


def draw(ax, x, y, s, color, ls, label):
    if failed(y):
        ax.plot([], [], color=color, ls=ls, lw=3.2, label=label)
        return
    ax.plot(x, y, color=color, ls=ls, lw=3.2, label=label)
    ax.fill_between(x, y - s, y + s, color=color, alpha=0.2, lw=0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--salt", default="NaCl")
    p.add_argument("--name", default="k_scan")
    p.add_argument("--box", default="", help="text for the titles, e.g. '18 nm box'")
    p.add_argument("--alphas", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("folders", nargs="+")
    a = p.parse_args(argv)

    runs = []
    for folder in a.folders:
        data = ca.load(a.runs, folder, a.salt)
        missing = [n for n in a.alphas if n not in data]
        if missing:
            raise SystemExit(f"{folder}: no analysis with {missing} alpha terms")
        inputs = data[a.alphas[0]]["inputs"]
        base = Path(a.runs) / "analysis" / "HP" / folder
        molal = {}
        for n in a.alphas:
            files = list((base / f"alpha{n}").glob(f"molal_{a.salt}_*m_{n}alphas.npz"))
            if not files:
                raise SystemExit(f"{folder}: no molal results with {n} alpha terms (rerun run_hp.py --alphas {n})")
            molal[n] = dict(np.load(files[0]))
        runs.append(dict(folder=folder, data=data, molal=molal, k=inputs["k_override"], nrep=inputs["N_replicates"],
                         target=inputs["molality"], pairs=design_of(a.runs, folder, inputs)["pairs"]))
    runs.sort(key=lambda r: (r["k"], r["folder"]))          # same order, so same colours, as compare_hp_runs.py
    exp_m, exp_oc = ca.experiment(runs[0]["data"][a.alphas[0]]["final"])
    nrep = ", ".join(str(n) for n in sorted({r["nrep"] for r in runs}))
    drawn = [curve(r, n, fit) for r in runs for n in a.alphas for fit, _ in FITS]
    fewer = " (fewer where n is given)" if any(c[3] < runs[0]["nrep"] and not failed(c[1]) for c in drawn) else ""
    out = Path(a.runs) / "analysis" / "HP" / f"comparison_{a.name}"
    out.mkdir(parents=True, exist_ok=True)
    where = f"{runs[0]['target']:g} mol/kg target" + (f", {a.box}" if a.box else "")

    def finish(ax, title):
        ax.plot(exp_m, exp_oc, "k-o", ms=6, lw=2.2, label="Hamer & Wu")
        ax.set(title=title, xlim=(0, XMAX), ylim=YLIM)
        ax.legend(fontsize=13, loc="upper left", labelspacing=0.35)

    # columns = number of terms, rows = fit
    fig, axes = plt.subplots(2, len(a.alphas), figsize=(7.2 * len(a.alphas), 13.2), sharex=True, sharey=True, squeeze=False)
    for row, (fit, name) in zip(axes, FITS):
        for ax, n in zip(row, a.alphas):
            for r, color in zip(runs, MERGED_COLORS):
                x, y, s, used = curve(r, n, fit)
                draw(ax, x, y, s, color, MERGED_STYLES[fit], f"k = {r['k']:.3f}, {r['pairs']} ion pairs ({sem_label(y, s, used, r['nrep'])})")
            finish(ax, f"{ca.terms_label(n)}, {name}")
        row[0].set_ylabel("molal osmotic coefficient")
    for ax in axes[-1]:
        ax.set_xlabel("molality (mol/kg)")
    fig.suptitle(f"{a.salt}, HP ({where}): force constants k for each number of fitting terms\nbands: SEM over {nrep} replicates{fewer}",
                 fontsize=22)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(out / "alphas_oc_by_terms.png", dpi=170)
    plt.close(fig)

    # columns = number of terms, both fits in the same panel
    fig, axes = plt.subplots(1, len(a.alphas), figsize=(7.6 * len(a.alphas), 9.4), sharey=True, squeeze=False)
    for ax, n in zip(axes[0], a.alphas):
        for r, color in zip(runs, MERGED_COLORS):
            for fit, name in FITS:
                x, y, s, used = curve(r, n, fit)
                short = "weighted" if fit == "weighted" else "max. likelihood"
                draw(ax, x, y, s, color, MERGED_STYLES[fit],
                     f"k = {r['k']:.3f}, {r['pairs']} ion pairs, {short} ({sem_label(y, s, used, r['nrep'])})")
        finish(ax, ca.terms_label(n))
        ax.set_xlabel("molality (mol/kg)")
    axes[0, 0].set_ylabel("molal osmotic coefficient")
    fig.suptitle(f"{a.salt}, HP ({where}): force constants k for each number of fitting terms\n"
                 f"weighted (dashed) and maximum likelihood (solid); bands: SEM over {nrep} replicates{fewer}", fontsize=22)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(out / "alphas_oc_by_terms_merged.png", dpi=170)
    plt.close(fig)

    # one panel per k
    ncol = 3
    nrow = int(np.ceil(len(runs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2 * ncol, 6.6 * nrow), sharex=True, sharey=True, squeeze=False)
    axes = axes.ravel()
    for ax, r in zip(axes, runs):
        for n in a.alphas:
            for fit, name in FITS:
                x, y, s, used = curve(r, n, fit)
                short = "weighted" if fit == "weighted" else "max. likelihood"
                draw(ax, x, y, s, TERM_COLORS[n], MERGED_STYLES[fit], f"{ca.terms_label(n)}, {short} ({sem_label(y, s, used, r['nrep'])})")
        finish(ax, f"k = {r['k']:.3f}, {r['pairs']} ion pairs")
    for i, ax in enumerate(axes):
        if i >= len(runs):
            ax.axis("off")
            continue
        if i % ncol == 0:
            ax.set_ylabel("molal osmotic coefficient")
        if i + ncol >= len(runs):
            ax.set_xlabel("molality (mol/kg)")
            ax.tick_params(labelbottom=True)
    fig.suptitle(f"{a.salt}, HP ({where}): number of fitting terms for each force constant k\n"
                 f"weighted (dashed) and maximum likelihood (solid); bands: SEM over {nrep} replicates{fewer}", fontsize=22)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(out / "alphas_oc_by_k.png", dpi=170)
    plt.close(fig)

    rows = []
    for r in runs:
        for n in a.alphas:
            for fit, name in FITS:
                x, y, s, used = curve(r, n, fit)
                row = dict(folder=r["folder"], k=r["k"], pairs=r["pairs"], alpha_terms=n, fit=name, failed=failed(y),
                           max_molality=x.max(), mean_sem=np.nanmean(s),
                           replicates_in_sem=used)
                for m in AT:                                  # blank beyond the concentration reached (0.02: the 3.5 mol/kg runs end at 3.49)
                    inside = m <= x.max() + 0.02
                    row[f"oc_molal_{m:g}m"] = np.interp(m, x, y) if inside else np.nan
                    row[f"sem_{m:g}m"] = np.interp(m, x, s) if inside else np.nan
                rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "alphas_summary.csv", index=False)
    print(table.drop(columns="folder").round(4).to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
