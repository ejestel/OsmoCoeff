#!/usr/bin/env python3
"""
Compare FBP results of different box lengths (same salt, k and molalities; only Lz changes), like
osmcoeff-salts-analysis/FBP_analysis/run_scripts/plot_box_comparison_FBP.py, for the runs of THIS repository.

    python Analysis/FBP_analysis/compare_fbp_boxes.py --runs <runs folder> \
        "14.4 nm=FBP_NaCl_TIP3P_144" "18 nm (clone of 14.4 nm)=FBP_NaCl_TIP3P_180_clone"

Needs, per box, the outputs of Analysis/FBP_analysis/run_fbp.py and plot_combined.py in <runs>/analysis/FBP/<folder>/:
  k<K>_<mi>m/final_results_<mi>m.json   coefficient and pressure with their SEM over the replicates
  concprofs_k<K>.npz                    per-replicate ion profiles (plot_combined.py; --recompute after new replicates)
The experiment (0-4 mol/kg only) is the Hamer & Wu table of the HP analysis (--exp-from, default the HP_NaCl_TIP3P_144 results): coefficient and
pressure phi*nu*m*rho_w*R*T.

Writes, to <runs>/analysis/comparisons/FBP_box_length_<salt>/ (--out to change):
  FBP_box_comparison_ocs.png    osmotic coefficient (molal by default; --oc molar for Pi/(nu c R T)) vs molality, mean +/- SEM,
                                each point's SEM written beside it
  FBP_box_comparison_ops.png    osmotic pressure (bar) vs molality, the same
  FBP_box_comparison_concprof.png          replicate-mean concentration profile, one panel per molality, shading = SEM
  FBP_box_comparison_concprof_stacked.png  all molalities in one axes, line style = box
The last box is drawn on top. Legends are outside the axes.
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

COLORS = ["#E69F00", "#0072B2", "#009E73", "#CC79A7"]      # Okabe-Ito, one per box
X_LIM_NM = 3.6                                              # profiles shown for |z| below this (walls at about +-2.4 nm)
FONT = 19
K_TAG = "k4184"
EXP_MAX_MOLALITY = 4.0


def mi_of(molality):
    return f"{molality:.1f}".replace(".0", "").replace(".", "")


def load_box(runs, label, folder, molalities, oc):
    base = Path(runs) / "analysis" / "FBP" / folder
    res = {"OC": [], "OC_sem": [], "OP": [], "OP_sem": []}
    for m in molalities:
        j = json.load(open(base / f"{K_TAG}_{mi_of(m)}m" / f"final_results_{mi_of(m)}m.json"))
        key = "molal_pure_water_Vw" if oc == "molal" else None
        res["OC"].append(j["mean_osmotic_coefficient_molal_pure_water_Vw"] if key else j["mean_osmotic_coefficient"])
        res["OC_sem"].append(j["uncertainty_osmotic_coefficient_molal_pure_water_Vw"] if key else j["uncertainty_osmotic_coefficient"])
        res["OP"].append(j["mean_osmotic_pressure"])
        res["OP_sem"].append(j["uncertainty_osmotic_pressure"])
    res = {k: np.array(v, float) for k, v in res.items()}
    npz = np.load(base / f"concprofs_{K_TAG}.npz", allow_pickle=True)
    mols_in_file = [float(x) for x in npz["molalities"]]
    prof = {"z": npz["z"]}
    n = None
    for m in molalities:
        i = int(np.argmin(np.abs(np.array(mols_in_file) - m)))
        mi = mi_of(m)
        salt = 0.5 * (npz[f"M1_{mi}"] + npz[f"M2_{mi}"])          # (replicates, z)
        n = salt.shape[0]
        prof[mi] = (salt.mean(axis=0), salt.std(axis=0, ddof=1) / np.sqrt(n))
        prof[f"molarity_{mi}"] = float(npz["molarity"][i])
    print(f"  {label}: {folder}, {n} replicates, molalities {molalities}")
    return dict(label=label, mols=list(molalities), res=res, prof=prof, n=n)


def load_experiment(runs, exp_from):
    folder = Path(runs) / "analysis" / "HP" / exp_from / "alpha2"
    d = pd.read_csv(next(folder.glob("*_final_results_*m.csv")))
    d = d.dropna(subset=["Experimental OC (molal)"])
    d = d[(d["Molality"] > 0) & (d["Molality"] <= EXP_MAX_MOLALITY)]          # the experiment is drawn from 0 to 4 mol/kg only
    return d["Molality"].values, d["Experimental OC (molal)"].values, d["Experimental pressure, approximate (bar)"].values


def sem_range(e, nd):
    return f"{e.min():.{nd}f}-{e.max():.{nd}f}"


def save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def plot_oc_op(boxes, exp, key, ylabel, title, nd, unit, path):
    fig, ax = plt.subplots(figsize=(13.5, 7.8))
    em, eoc, eop = exp
    ax.plot(em, eoc if key == "OC" else eop, "o-", color="k", lw=3.2, ms=7, label="Hamer & Wu")
    for box, c in zip(boxes, COLORS):
        y, e = box["res"][key], box["res"][key + "_sem"]
        ax.errorbar(box["mols"], y, yerr=e, fmt="o-", color=c, capsize=6, lw=3.4, ms=9, elinewidth=2.4,
                    label=f"{box['label']} (SEM over {box['n']} reps: {sem_range(e, nd)}{unit})")
        for xi, yi, ei in zip(box["mols"], y, e):          # at each concentration the upper box is labelled above, the lower below
            others = [o["res"][key][o["mols"].index(xi)] for o in boxes if o is not box and xi in o["mols"]]
            above = bool(others) and yi >= max(others)
            ax.annotate(f"±{ei:.{nd}f}", (xi, yi), textcoords="offset points", xytext=(0, 18 if above else -26),
                        ha="center", fontsize=15, color=c)
    ax.set_xlabel("Concentration (mol/kg)", fontsize=FONT)
    ax.set_ylabel(ylabel, fontsize=FONT)
    ax.set_title(title, fontsize=FONT + 1)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, max(max(b["mols"]) for b in boxes) + 0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0.0, fontsize=FONT - 2)
    save(fig, path)


def plot_profiles(boxes, path, salt):
    """One panel per molality (4 x 2 grid); the legend goes into the unused last cell, so the figure stays slide-sized."""
    mols = boxes[0]["mols"]
    ncol = 4
    nrow = int(np.ceil((len(mols) + 1) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(21, 5.4 * nrow), sharex=True, squeeze=False)
    for ax, m in zip(axes.flat, mols):
        mi = mi_of(m)
        for box, c in zip(boxes, COLORS):
            z = box["prof"]["z"]
            mean, sem = box["prof"][mi]
            ax.fill_between(z, mean - sem, mean + sem, color=c, alpha=0.35, lw=0)
            ax.plot(z, mean, color=c, lw=2.8)
        ax.axhline(boxes[0]["prof"][f"molarity_{mi}"], color="k", lw=1.8, ls="--")
        ax.set_title(f"{m:g} m", fontsize=22)
        ax.set_xlim(-X_LIM_NM, X_LIM_NM)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=17)
    spare = list(axes.flat)[len(mols):]
    for ax in axes[-1]:
        ax.set_xlabel("z (nm)", fontsize=20)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"{salt} concentration (mol/L)", fontsize=20)
    handles = []
    for box, c in zip(boxes, COLORS):
        z = box["prof"]["z"]
        w = np.abs(z) < X_LIM_NM
        sems = [box["prof"][mi_of(m)][1][w].mean() for m in mols]
        handles.append(plt.Line2D([], [], color=c, lw=3.5, label=f"{box['label']}\nSEM over {box['n']} reps: mean over z\n{min(sems):.4f}-{max(sems):.4f} mol/L"))
    handles.append(plt.Line2D([], [], color="k", ls="--", lw=2, label="target molarity"))
    spare[0].legend(handles=handles, loc="center", fontsize=17, frameon=False, labelspacing=1.0)
    for ax in spare:
        ax.axis("off")
    fig.suptitle(f"{salt}, FBP: concentration profiles (replicate mean ± SEM), effect of box length", fontsize=23)
    fig.tight_layout()
    save(fig, path)


def plot_stacked(boxes, path, salt):
    mols = boxes[0]["mols"]
    cmap = plt.get_cmap("viridis")
    cols = [cmap(v) for v in np.linspace(0.0, 0.9, len(mols))]
    styles = [("-", 3.2), ("--", 1.8), (":", 1.6), ("-.", 1.4)]
    fig, ax = plt.subplots(figsize=(11.5, 9.0))
    for m, c in zip(mols, cols):
        mi = mi_of(m)
        for box, (ls, lw) in zip(boxes, styles):
            ax.plot(box["prof"]["z"], box["prof"][mi][0], color=c, ls=ls, lw=lw, solid_capstyle="round")
        ax.axhline(boxes[0]["prof"][f"molarity_{mi}"], color=c, lw=1.4, ls=(0, (1, 2.5)), alpha=0.9)
    ax.set_xlim(-X_LIM_NM, X_LIM_NM)
    ax.grid(alpha=0.3)
    ax.set_xlabel("z (nm)", fontsize=FONT + 3)
    ax.set_ylabel("Concentration (mol/L)", fontsize=FONT + 3)
    ax.tick_params(labelsize=FONT + 1)
    ax.set_title(f"{salt}, FBP: mean concentration profile at every concentration,\ncomparison of box lengths", fontsize=FONT + 2)
    conc = [plt.Line2D([], [], color=c, lw=3.5, label=f"{m:g} m  (target {boxes[0]['prof'][f'molarity_{mi_of(m)}']:.2f} mol/L)")
            for m, c in zip(mols, cols)]
    boxh = [plt.Line2D([], [], color="k", ls=ls, lw=lw, label=f"{b['label']} (n = {b['n']} reps)") for b, (ls, lw) in zip(boxes, styles)]
    ymax = max(b["prof"][mi_of(m)][0].max() for b in boxes for m in mols)
    ax.set_ylim(-0.2, ymax * 1.22)
    ax.legend(handles=boxh, loc="upper center", ncol=1, fontsize=FONT, title="box length", title_fontsize=FONT, framealpha=0.95)
    fig.legend(handles=conc, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=FONT, title="concentration", title_fontsize=FONT)
    save(fig, path)


def parse_pair(s):
    if "=" not in s:
        raise argparse.ArgumentTypeError(f"expected LABEL=FOLDER, got {s!r}")
    label, folder = s.split("=", 1)
    return label.strip(), folder.strip()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("boxes", nargs="+", type=parse_pair, help="LABEL=FOLDER per box; the last is drawn on top")
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--salt", default="NaCl")
    p.add_argument("--oc", choices=("molal", "molar"), default="molal")
    p.add_argument("--molalities", type=float, nargs="+", default=[0.5, 1.0, 1.4, 2.0, 2.5, 3.0, 3.5])
    p.add_argument("--exp-from", default="HP_NaCl_TIP3P_144", help="HP run folder whose analysis holds the experimental table")
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    if len(a.boxes) < 2:
        raise SystemExit("give at least two boxes")
    boxes = [load_box(a.runs, label, folder, a.molalities, a.oc) for label, folder in a.boxes]
    exp = load_experiment(a.runs, a.exp_from)
    out = a.out or Path(a.runs) / "analysis" / "comparisons" / f"FBP_box_length_{a.salt}"
    kind = "molal" if a.oc == "molal" else "molar"
    plot_oc_op(boxes, exp, "OC", f"Osmotic coefficient ({kind})", f"{a.salt}, FBP: osmotic coefficient, comparison of box lengths", 3, "",
               out / "FBP_box_comparison_ocs.png")
    plot_oc_op(boxes, exp, "OP", "Osmotic pressure (bar)", f"{a.salt}, FBP: osmotic pressure, comparison of box lengths", 2, " bar",
               out / "FBP_box_comparison_ops.png")
    plot_profiles(boxes, out / "FBP_box_comparison_concprof.png", a.salt)
    plot_stacked(boxes, out / "FBP_box_comparison_concprof_stacked.png", a.salt)
    rows = []
    for b in boxes:
        for i, m in enumerate(b["mols"]):
            rows.append(dict(box=b["label"], molality=m, replicates=b["n"], OC=b["res"]["OC"][i], OC_sem=b["res"]["OC_sem"][i],
                             OP=b["res"]["OP"][i], OP_sem=b["res"]["OP_sem"][i]))
    pd.DataFrame(rows).to_csv(out / "summary_FBP_box_comparison.csv", index=False)


if __name__ == "__main__":
    main()
