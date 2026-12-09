#!/usr/bin/env python3
"""
Compare the number of fitting terms (1, 2, 3 alpha terms = 2, 3, 4 terms in all) of the HP analysis of one run, like
osmcoeff-salts-analysis/thermo_analysis/results/_comparisons/alpha_comparison_HP_NaCl_TIP3P_180[_fit].png, for the runs of THIS repository.

    python Analysis/HP_analysis/compare_hp_alphas.py --runs <runs folder> --folder HP_NaCl_TIP3P_144

Needs <runs>/analysis/HP/<folder>/alpha<N>/ for each N (python Analysis/HP_analysis/run_hp.py --runs . --folder <folder> --alphas N).
Reads the MOLAR osmotic coefficient Pi/(nu c R T) and its SEM over the replicates (curves_<salt>_*m_<N>alphas.npz); the molal
conversion of the analysis fails for 1 and 3 alpha terms and is flagged unreliable beyond 2, so only the molar value can be
compared across term counts (the experimental curve drawn is the molal one). The unweighted fit is left
out. Bands are +/- the SEM over the replicates; the legends give the mean SEM over the plotted range and the SEM at the highest
concentration reached.

Writes to <runs>/analysis/HP/comparison_alphas_<folder>/ :
  alpha_comparison.png       one panel per fit (weighted, maximum likelihood), one curve per number of terms
  alpha_comparison_fit.png   one panel per number of terms, the two fits overlaid
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plot_style  # noqa: E402

plot_style.apply()

FITS = [("weighted", "darkorange", "weighted"), ("maximum_likelihood", "indigo", "maximum likelihood")]
EXP_MAX = 4.0


def load(runs, folder, salt):
    base = Path(runs) / "analysis" / "HP" / folder
    out = {}
    for d in sorted(base.glob("alpha[0-9]*")):
        m_ = re.fullmatch(r"alpha(\d+)", d.name)
        if not m_:
            continue                                          # e.g. a renamed partial run
        n = int(m_.group(1))
        npz = list(d.glob(f"curves_{salt}_*m_{n}alphas.npz"))
        if not npz:
            print(f"  skip alpha{n}: no curves npz yet")
            continue
        molal = dict(np.load(npz[0], allow_pickle=True))
        inputs = json.loads((d / "run_inputs.json").read_text())["run_analysis"]
        final = pd.read_csv(next(d.glob(f"{salt}_final_results_*m.csv")))
        out[n] = dict(molal=molal, inputs=inputs, final=final)
    return out


def terms_label(n):
    return f"{n + 1} terms (B + {n} α)"


def sem_text(x, sem):
    ok = np.isfinite(sem)
    return f"SEM: mean {np.nanmean(sem[ok]):.4f}, at max c {sem[ok][np.argmax(x[ok])]:.4f}"


def experiment(final):
    d = final.dropna(subset=["Experimental OC (molal)"])
    d = d[(d.Molality > 0) & (d.Molality <= EXP_MAX)]
    return d["Molality"].values, d["Experimental OC (molal)"].values


def curve(data, fit):
    """Molar osmotic coefficient (Pi / (nu c R T)) and its replicate SEM against the concentration axis of the curves file
    (sorted); the molal conversion fails or is flagged unreliable for 1 and 3 alpha terms, the molar value exists for all."""
    c = data["molal"]
    x, y, e = (np.asarray(c[f"{key}_{fit}"], float) for key in ("c", "oc", "sem_oc"))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(e)
    o = np.argsort(x[ok])
    return x[ok][o], y[ok][o], e[ok][o]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--folder", required=True)
    p.add_argument("--salt", default="NaCl")
    p.add_argument("--box", default=None, help="text for the title, e.g. '4.8 x 4.8 x 14.4 nm'")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)

    data = load(a.runs, a.folder, a.salt)
    if len(data) < 2:
        raise SystemExit(f"need at least two alpha folders, found {sorted(data)}")
    alphas = sorted(data)
    first = data[alphas[0]]
    k = first["inputs"]["k_override"]
    nrep = first["inputs"]["N_replicates"]
    target = first["inputs"].get("molality", 3.5)
    box = a.box or ""
    exp_m, exp_oc = experiment(first["final"])
    out = a.out or Path(a.runs) / "analysis" / "HP" / f"comparison_alphas_{a.folder}"
    out.mkdir(parents=True, exist_ok=True)
    cmap = plt.get_cmap("viridis")
    acol = {n: cmap(i / max(len(alphas) - 1, 1) * 0.85) for i, n in enumerate(alphas)}
    head = f"{a.salt}, HP: comparison of the number of fitting terms\n({target:g} mol/kg target, k = {k:.4f}" + (f", box {box}" if box else "") + ")"

    # one panel per fit, one curve per number of terms
    fig, axes = plt.subplots(1, len(FITS), figsize=(16, 7.0), sharey=True)
    for ax, (fit, _, name) in zip(np.atleast_1d(axes), FITS):
        for n in alphas:
            x, y, s = curve(data[n], fit)
            ok = np.isfinite(y)
            ax.plot(x[ok], y[ok], color=acol[n], lw=3.2, label=f"{terms_label(n)}\n  {sem_text(x, s)}")
            g = ok & np.isfinite(s)
            ax.fill_between(x[g], (y - s)[g], (y + s)[g], color=acol[n], alpha=0.3, lw=0)
        ax.plot(exp_m, exp_oc, "k-o", ms=7, lw=2.4, label="Hamer & Wu (molal)")
        ax.set_title(name)
        ax.set_xlabel("Concentration (mol/kg)")
        ax.set_xlim(0, 3.7)
        ax.set_ylim(0.9, 1.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=12.5, loc="upper left", handlelength=2.4, labelspacing=0.6)
    np.atleast_1d(axes)[0].set_ylabel("Osmotic coefficient (molar)")
    fig.suptitle(f"{head}; one curve per number of terms, band: ± SEM over {nrep} replicates", fontsize=19)
    fig.tight_layout()
    fig.savefig(out / "alpha_comparison.png", dpi=200)
    plt.close(fig)

    # one panel per number of terms, the fits overlaid
    fig, axes = plt.subplots(1, len(alphas), figsize=(7.4 * len(alphas), 7.0), sharey=True)
    for ax, n in zip(np.atleast_1d(axes), alphas):
        for fit, color, name in FITS:
            x, y, s = curve(data[n], fit)
            ok = np.isfinite(y)
            ax.plot(x[ok], y[ok], color=color, lw=3.2, label=f"{name}\n  {sem_text(x, s)}")
            g = ok & np.isfinite(s)
            ax.fill_between(x[g], (y - s)[g], (y + s)[g], color=color, alpha=0.3, lw=0)
        ax.plot(exp_m, exp_oc, "k-o", ms=7, lw=2.4, label="Hamer & Wu (molal)")
        ax.set_title(terms_label(n))
        ax.set_xlabel("Concentration (mol/kg)")
        ax.set_xlim(0, 3.7)
        ax.set_ylim(0.9, 1.5)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=12.5, loc="upper left", handlelength=2.4, labelspacing=0.6)
    np.atleast_1d(axes)[0].set_ylabel("Osmotic coefficient (molar)")
    fig.suptitle(f"{head}; fit types overlaid per number of terms, band: ± SEM over {nrep} replicates", fontsize=19)
    fig.tight_layout()
    fig.savefig(out / "alpha_comparison_fit.png", dpi=200)
    plt.close(fig)
    print(f"wrote {out}  (alpha terms {alphas})")


if __name__ == "__main__":
    main()
