#!/usr/bin/env python3
"""
HP vs FBP osmotic coefficient and pressure of one salt in one box (the runs of THIS repository), drawn like the figures of
osmcoeff-salts-analysis/HP_vs_FBP_results (hp_vs_fbp_{OC,OP}_<salt>_noold.png and hp_allmethods_vs_fbp_{OC,OP}_<salt>.png).

    python Analysis/HP_analysis/compare_hp_vs_fbp.py --runs <runs folder> --salt NaCl \
        --hp HP_NaCl_TIP3P_144 --fbp FBP_NaCl_TIP3P_144 --box "14.4 nm"

Inputs (everything is read, nothing is recomputed):
  HP   <runs>/analysis/HP/<hp>/alpha2/   molal_<salt>_*m_2alphas.npz   molal osmotic coefficient and its replicate SEM, per fit
                                         thermo_results_<salt>_*m.csv   weighted-fit pressure
                                         curves_<salt>_*m_2alphas.npz   replicate SEM of the pressure
                                         <salt>_final_results_*m.csv    maximum-likelihood pressure and SEM, experiment
       Error bars are the STANDARD ERROR OVER THE HP REPLICATES (no bootstrap interval). The unweighted fit is not drawn.
  FBP  <runs>/analysis/FBP/<fbp>/k<K>_<mi>m/final_results_<mi>m.json   SEM over the replicates
  Experiment: Hamer & Wu (1972) Table 16 as in the HP analysis (coefficient) and phi*nu*m*rho_w*R*T (pressure).

Outputs in <runs>/analysis/comparisons/HP_vs_FBP_<salt>_<box>/ :
  hp_vs_fbp_OC_<salt>.png, hp_vs_fbp_OP_<salt>.png                    maximum-likelihood HP vs FBP
  hp_allmethods_vs_fbp_OC_<salt>.png, hp_allmethods_vs_fbp_OP_<salt>.png    maximum likelihood + weighted LS HP vs FBP
  summary_HP_vs_FBP_<salt>.csv
--oc molar draws the molar coefficient (Pi / (nu c R T)) instead of the molal one (the default, which can be compared with
the experimental molal coefficient).
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plot_style  # noqa: E402
from compare_hp_runs import sem_on  # noqa: E402

plot_style.apply()

MOLALITIES = [0.5, 1.0, 1.4, 2.0, 2.5, 3.0, 3.5]
FONT, LEGEND_FONT = 17, 15
C_ML, C_WLS, C_FBP = "#0072B2", "#56B4E9", "#CC79A7"          # Okabe-Ito; experiment black
LS_ML, LS_WLS, LS_FBP = "-", (0, (6, 3)), "-"


def mi_of(molality):
    text = f"{molality:.1f}"
    return text.replace(".0", "").replace(".", "")                # 3.5 -> 35, 0.5 -> 05, 1.0 -> 1


def pick(df, molalities):
    keep = np.isclose(df["Molality"].values[:, None], molalities).any(axis=1)
    return df[keep].reset_index(drop=True)


def load_hp(runs, folder, salt, oc):
    out = Path(runs) / "analysis" / "HP" / folder / "alpha2"
    final = pd.read_csv(next(out.glob(f"{salt}_final_results_*m.csv")))
    inputs = json.loads((out / "run_inputs.json").read_text())["run_analysis"]
    curves = dict(np.load(next(out.glob(f"curves_{salt}_*m_2alphas.npz")), allow_pickle=True))
    molal = dict(np.load(next(out.glob(f"molal_{salt}_*m_2alphas.npz")), allow_pickle=True))
    thermo = pd.read_csv(next(out.glob(f"thermo_results_{salt}_*m.csv")))
    exp = pick(final.dropna(subset=["Experimental OC (molal)"]).rename(
        columns={"Experimental OC (molal)": "OC", "Experimental pressure, approximate (bar)": "OP"})[["Molality", "OC", "OP"]], MOLALITIES)
    series = {}
    for method in ("maximum_likelihood", "weighted"):
        rows = []
        for m in MOLALITIES:
            if oc == "molal":
                x, y, s = (molal[f"{method}_{k}"] for k in ("m", "phi", "sem"))
                phi, phi_sem = np.interp(m, x, y, left=np.nan, right=np.nan), np.interp(m, x, s, left=np.nan, right=np.nan)
            else:
                c = curves[f"c_{method}"]
                phi = float(sem_on(np.array([m]), c, curves[f"oc_{method}"])[0])
                phi_sem = float(sem_on(np.array([m]), c, curves[f"sem_oc_{method}"])[0])
            op_sem = float(sem_on(np.array([m]), curves[f"c_{method}"], curves[f"sem_op_{method}"])[0])
            if method == "maximum_likelihood":
                r = final[np.isclose(final.Molality, m)].iloc[0]
                op = r["Osmotic Pressure"]
            else:
                r = thermo[(thermo.Method == "weighted") & np.isclose(thermo.Molality, m)]
                op = r["Pi_molar_fit_bar"].iloc[0] if len(r) else np.nan
            rows.append(dict(Molality=m, OC=phi, OC_err=phi_sem, OP=op, OP_err=op_sem))
        series[method] = pd.DataFrame(rows).dropna().reset_index(drop=True)
    return series, exp, inputs["k_override"], int(inputs["N_replicates"])


def load_fbp(runs, folder, oc):
    base = Path(runs) / "analysis" / "FBP" / folder
    recs = []
    for path in sorted(glob.glob(str(base / "k*_*m" / "final_results_*m.json"))):
        mi = re.search(r"final_results_(\w+)m\.json", path).group(1)
        j = json.load(open(path))
        molality = float(mi) if len(mi) == 1 else float(mi) / 10
        key = "molal_pure_water_Vw" if oc == "molal" else None
        phi = j["mean_osmotic_coefficient_molal_pure_water_Vw"] if key else j["mean_osmotic_coefficient"]
        err = j["uncertainty_osmotic_coefficient_molal_pure_water_Vw"] if key else j["uncertainty_osmotic_coefficient"]
        recs.append(dict(Molality=molality, OC=phi, OC_err=err, OP=j["mean_osmotic_pressure"], OP_err=j["uncertainty_osmotic_pressure"]))
    k = float(re.search(r"/k([0-9.]+)_", glob.glob(str(base / "k*_*m"))[0] + "/").group(1))
    nrep = len(list((Path(runs) / folder / "run_records").glob("01m_*_r*"))) or len(list((Path(runs) / folder / "run_records").glob("1m_*_r*")))
    return pick(pd.DataFrame(recs).sort_values("Molality"), MOLALITIES), k, nrep


def rng(d, q, nd):
    e = d[q + "_err"]
    return f"±{e.min():.{nd}f}–{e.max():.{nd}f}"


def style(ax, ylabel, title, q):
    if q == "OC":
        ax.set_xlim(left=0)
    ax.set_xlabel("Concentration (mol/kg)", fontsize=FONT + 2)
    ax.set_ylabel(ylabel, fontsize=FONT + 2)
    ax.set_title(title, fontsize=FONT + 1)
    ax.tick_params(labelsize=FONT)
    ax.grid(alpha=0.4)
    ax.legend(fontsize=LEGEND_FONT, loc="upper center", bbox_to_anchor=(0.5, -0.14))


def draw(path, exp, items, fbp_item, q, ylabel, title, salt, annotate_fbp=True, shift=False, annotate_hp=False):
    """items: [(label, df, colour, marker, linestyle)]; the FBP item is drawn last, with its SEM written beside every point."""
    nd = 3 if q == "OC" else 2
    fig, ax = plt.subplots(figsize=(12.5, 9.2))
    ax.plot(exp["Molality"], exp[q], "o-", color="k", lw=4, ms=7, label=f"{salt} experimental (Hamer & Wu)")
    every = items + [fbp_item]
    for i, (label, d, color, marker, linestyle) in enumerate(every):
        dx = 0.03 * (i - (len(every) - 1) / 2) if shift else 0.0
        thin = linestyle == LS_WLS
        ax.errorbar(d["Molality"] + dx, d[q], yerr=d[q + "_err"], fmt=marker, linestyle=linestyle, color=color, capsize=6,
                    elinewidth=2.5, capthick=2.5, lw=2.5 if thin else 4, ms=7, label=label, zorder=2.5 if thin else 3)
    # SEM written beside every point of the series that carry one; where two series are annotated, the upper one at that
    # concentration is labelled above-left and the lower one below-right, away from the other curve
    labelled = ([fbp_item] if annotate_fbp else []) + (items if annotate_hp else [])
    for label, d, color, _, _ in labelled:
        for x, y, e in zip(d["Molality"], d[q], d[q + "_err"]):
            others = [o[1][q][np.isclose(o[1]["Molality"], x)] for o in labelled if o[1] is not d]
            others = [v.iloc[0] for v in others if len(v)]
            upper = bool(others) and y > max(others)
            ax.annotate(f"±{e:.{nd}f}", (x, y), textcoords="offset points", xytext=(-54, 10) if upper else (10, -16),
                        fontsize=FONT - 4, color=color)
    style(ax, ylabel, title, q)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    global MOLALITIES
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--salt", default="NaCl")
    p.add_argument("--hp", required=True, help="HP run folder name")
    p.add_argument("--fbp", required=True, help="FBP run folder name")
    p.add_argument("--box", default="14.4 nm")
    p.add_argument("--oc", choices=("molal", "molar"), default="molal")
    p.add_argument("--molalities", type=float, nargs="+", default=MOLALITIES)
    p.add_argument("--out", type=Path)
    a = p.parse_args(argv)
    MOLALITIES = a.molalities

    hp, exp, k_hp, n_hp = load_hp(a.runs, a.hp, a.salt, a.oc)
    fbp, k_fbp, n_fbp = load_fbp(a.runs, a.fbp, a.oc)
    out = a.out or Path(a.runs) / "analysis" / "comparisons" / f"HP_vs_FBP_{a.salt}_{a.box.replace(' ', '')}"
    out.mkdir(parents=True, exist_ok=True)
    kind = "molal" if a.oc == "molal" else "molar"
    top = hp["maximum_likelihood"]["Molality"].max()
    fbp = fbp[fbp["Molality"] <= top + 1e-9].reset_index(drop=True)
    print(f"HP molalities {list(hp['maximum_likelihood']['Molality'])}; FBP {list(fbp['Molality'])}; HP {n_hp} replicates, FBP {n_fbp}")

    for q, ylabel, what in (("OC", f"Osmotic coefficient ({kind})", "Osmotic coefficient"), ("OP", "Osmotic pressure (bar)", "Osmotic pressure")):
        nd = 3 if q == "OC" else 2
        ml, wls = hp["maximum_likelihood"], hp["weighted"]
        fbp_item = (f"Flat-bottom, k={k_fbp:g}  (SEM over {n_fbp} replicates {rng(fbp, q, nd)})", fbp, C_FBP, "o", LS_FBP)
        ml_item = (f"Harmonic maximum likelihood, k={k_hp:.3f}  (SEM over {n_hp} replicates {rng(ml, q, nd)})", ml, C_ML, "s", LS_ML)
        wls_item = (f"Harmonic weighted LS, k={k_hp:.3f}  (SEM over {n_hp} replicates {rng(wls, q, nd)})", wls, C_WLS, "^", LS_WLS)
        title = f"{a.salt}: HP vs FBP, {what.lower()}\n(Sage 2.3 + TIP3P, {a.box} box)"
        draw(out / f"hp_vs_fbp_{q}_{a.salt}.png", exp, [ml_item], fbp_item, q, ylabel, title, a.salt, annotate_hp=True)
        draw(out / f"hp_allmethods_vs_fbp_{q}_{a.salt}.png", exp, [ml_item, wls_item], fbp_item, q, ylabel, title.replace("HP vs FBP", "HP fits (max. likelihood, weighted) vs FBP"), a.salt,
             annotate_fbp=False, shift=True)

    table = exp.rename(columns={"OC": "OC_exp", "OP": "OP_exp"})
    for name, d in (("HP_ML", hp["maximum_likelihood"]), ("HP_WLS", hp["weighted"]), ("FBP", fbp)):
        table = table.merge(d.rename(columns={c: f"{c}_{name}" for c in ("OC", "OC_err", "OP", "OP_err")}), on="Molality", how="left")
    table.to_csv(out / f"summary_HP_vs_FBP_{a.salt}.csv", index=False)
    print(table.round(3).to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
