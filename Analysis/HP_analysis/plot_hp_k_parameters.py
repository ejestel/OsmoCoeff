#!/usr/bin/env python3
"""
Fitted parameters (B, alpha1..alpha3; eq 12, molar) of the maximum-likelihood fits of a force-constant scan.

    python Analysis/HP_analysis/plot_hp_k_parameters.py --runs <runs folder> --name k_scan_180 --box "18 nm box" <folders>

Marker = fit to all replicates together, bar = SEM over the fits to each replicate, small dots = those replicate fits.
B has no bar where a replicate ended above B_MAX: that replicate does not determine B, so an SEM has no meaning.
Only reads <runs>/analysis/HP/<folder>/alpha<N>/ (thermo_params_*.json, cache/mlfit_replicates_*.npz).
Writes ml_fit_parameters.png and ml_fit_parameters.csv to <runs>/analysis/HP/comparison_<name>/.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_hp_k_alphas import TERM_COLORS          # also sets the Agg backend and the shared style
from compare_hp_alphas import terms_label
from compare_hp_runs import design_of
import matplotlib.pyplot as plt

B_MAX = 30                                           # top of the B axis; fits above it are written as text with an arrow
PANELS = [("B", "B (M$^{-1/2}$)"), ("alpha1", "α$_1$ (M$^{-1}$)"), ("alpha2", "α$_2$ (M$^{-2}$)"), ("alpha3", "α$_3$ (M$^{-3}$)")]


def one(files, what):
    files = list(files)
    if len(files) != 1:
        raise SystemExit(f"{what}: expected one file, found {len(files)}")
    return files[0]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--salt", default="NaCl")
    p.add_argument("--name", default="k_scan")
    p.add_argument("--box", default="")
    p.add_argument("folders", nargs="+")
    a = p.parse_args(argv)

    rows, reps = [], {}
    for folder in a.folders:
        for n in (1, 2, 3):
            d = a.runs / "analysis" / "HP" / folder / f"alpha{n}"
            inputs = json.loads((d / "run_inputs.json").read_text())["run_analysis"]
            fit = json.loads(one(d.glob("thermo_params_*.json"), d).read_text())["methods"]["maximum_likelihood"]["molar_params"]
            c = np.load(one((d / "cache").glob("mlfit_replicates_*.npz"), d))
            each = np.array([c[f"params{j}"] for j in range(int(c["n"]))])
            for i, name in enumerate(["B"] + [f"alpha{j}" for j in range(1, n + 1)]):
                reps[folder, n, name] = each[:, i]
                rows.append(dict(folder=folder, k=inputs["k_override"], pairs=design_of(a.runs, folder, inputs)["pairs"],
                                 alpha_terms=n, parameter=name, value=fit[name], sem=each[:, i].std(ddof=1) / len(each) ** 0.5,
                                 replicate_min=each[:, i].min(), replicate_max=each[:, i].max(), replicates=len(each)))
    t = pd.DataFrame(rows).sort_values(["k", "folder", "alpha_terms"], kind="stable")
    order = t.drop_duplicates("folder")

    fig, axes = plt.subplots(2, 2, figsize=(16, 12.5))
    for ax, (name, label) in zip(axes.ravel(), PANELS):
        for n in (1, 2, 3):
            s = t[(t.parameter == name) & (t.alpha_terms == n)].set_index("folder")
            if s.empty:
                continue
            x = np.arange(len(order)) + 0.24 * (n - 2)
            s = s.loc[order.folder]
            for xi, f in zip(x, order.folder):
                r = reps[f, n, name]
                ax.plot(np.full(len(r), xi + 0.07), r, "o", ms=5, color=TERM_COLORS[n], alpha=0.35, mew=0)
            bars = s["sem"].where(s.replicate_max <= B_MAX) if name == "B" else s["sem"]
            ax.errorbar(x, s.value, yerr=bars, fmt="o", ms=10, lw=2.6, color=TERM_COLORS[n], label=terms_label(n))
        if name == "B":
            ax.set_ylim(0, 1.3 * B_MAX)                  # room for the legend; a bar that reaches the bottom of the axis includes zero
            high = t[(t.parameter == "B") & (t.value > B_MAX)]
            for j, h in enumerate(high.itertuples()):
                x = list(order.folder).index(h.folder) + 0.24 * (h.alpha_terms - 2)
                y = 0.80 * B_MAX - 0.12 * B_MAX * j
                ax.annotate("", (x, y + 0.09 * B_MAX), (x, y), arrowprops=dict(arrowstyle="-|>", lw=2.6, color=TERM_COLORS[h.alpha_terms]))
                ax.text(x + 0.06, y, f"{h.value:.0f}", fontsize=14, va="bottom")
            hidden = sum(int((v > B_MAX).sum()) for (f, n, q), v in reps.items()
                         if q == "B" and not ((high.folder == f) & (high.alpha_terms == n)).any())
            print(f"B panel: {len(high)} fits above {B_MAX} written as text; {hidden} single-replicate dots of other fits above the axis")
            if hidden:
                ax.text(0.99, 0.80, f"no bar: at least one replicate above {B_MAX} (not shown)", transform=ax.transAxes, ha="right", fontsize=13)
            ax.legend(loc="upper right", fontsize=14, ncol=3, columnspacing=1.2, handletextpad=0.4)
        else:
            ax.axhline(0, color="k", lw=1.2)
        ax.set_xticks(range(len(order)), [f"{r.k:.3f}\n{r.pairs} pairs" for r in order.itertuples()])
        ax.set_xlim(-0.5, len(order) - 0.5)
        ax.set_xlabel("k (kJ/mol/nm²)")
        ax.set_ylabel(label)
    fig.suptitle(f"{a.salt}, HP (3.5 mol/kg target{', ' + a.box if a.box else ''}): fitted B and α for each force constant k, maximum likelihood\n"
                 "marker: fit to all replicates; bar: SEM over 6 replicates; small dots: single replicates", fontsize=19)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    out = a.runs / "analysis" / "HP" / f"comparison_{a.name}"
    fig.savefig(out / "ml_fit_parameters.png", dpi=170)
    t.to_csv(out / "ml_fit_parameters.csv", index=False)
    print(t.drop(columns="folder").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
