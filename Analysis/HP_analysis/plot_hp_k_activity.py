#!/usr/bin/env python3
"""
Mean ionic activity coefficient ln(gamma+-) (molal) of a force-constant scan for 1, 2 and 3 alpha terms, maximum likelihood.

    python Analysis/HP_analysis/plot_hp_k_activity.py --runs <runs folder> --name k_scan_180 --box "18 nm box" <folders>

Curve: ln gamma of the fit to all replicates (thermo_curves_*.npz). Band: SEM over the replicates, each with its own saved fit
(cache/mlfit_replicates_*.npz) and its own measured water profile, as the analysis does for the molal osmotic coefficient; the
same calculation is repeated for phi and compared with the stored SEM as a check. The water profiles are read from the
trajectories once and kept in <comparison folder>/profiles_cache/.
Experiment: Archer (1992), as in the earlier ln gamma figures (nacl_reference.py of the old repository; NACL_REFERENCE_DIR).
Writes alphas_lngamma_by_terms.png, alphas_lngamma_by_k.png and alphas_lngamma_summary.csv to comparison_<name>/.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from compare_hp_k_alphas import TERM_COLORS, XMAX    # also sets the Agg backend and the shared style
from compare_hp_alphas import terms_label
from compare_hp_runs import MERGED_COLORS, design_of
import matplotlib.pyplot as plt
import HP_analysis_replicates_thermo as hp

import plot_style
plot_style.apply()
FIT = "maximum_likelihood"
ALPHAS = (1, 2, 3)
AT = (0.5, 1.0, 2.0, 3.0, 3.5)


def profiles(inputs, results, salt_data, cache):
    """measured_profiles() of every replicate of one run."""
    if cache.is_file():
        d = np.load(cache)
        return {k: (list(d[k]) if k.endswith("_reps") else d[k]) for k in d.files}
    import MDAnalysis as mda
    sd = hp.load_salt_data(salt_data)
    i1, i2 = inputs["ion1"], inputs["ion2"]
    mi = hp._format_molality(inputs["molality"])[0]
    us = [mda.Universe(str(results / f"md{mi}m_r{i}.pdb"), str(results / f"md{mi}m_r{i}.xtc")) for i in range(inputs["N_replicates"])]
    ions = [(hp.select_ion(u, i1.upper(), i1), hp.select_ion(u, i2.upper(), i2)) for u in us]
    prof = hp.measured_profiles(us, ions, 0.05, sd.MOLAR_MASS[f"{i1}{i2}"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **prof)
    return prof


def one_run(args):
    runs, folder, salt, cache = args
    base = runs / "analysis" / "HP" / folder
    out = {}
    for n in ALPHAS:
        d = base / f"alpha{n}"
        inputs = json.loads((d / "run_inputs.json").read_text())["run_analysis"]
        salt_data = runs / "structures" / Path(inputs["salt_data_path"]).name
        results = runs / folder / "result_files" / Path(inputs["results_dir"]).name
        prof = profiles(inputs, results, salt_data, cache / f"{folder}.npz")
        sd = hp.load_salt_data(salt_data)
        mass, T, nu = sd.MOLAR_MASS[salt], sd.BOX["temperature"], sd.VANT_HOFF[salt]
        main = np.load(next(d.glob(f"thermo_curves_{salt}_*m.npz")))
        molal = np.load(next(d.glob(f"molal_{salt}_*m_{n}alphas.npz")))
        c = np.load(next((d / "cache").glob("mlfit_replicates_*.npz")))
        grid, lng, phi = main["m_grid"], [], []
        for j in range(int(c["n"])):
            rep = hp.replicate_profile(prof, int(c[f"index{j}"]), mass)
            to_molal = hp.make_local_molal(rep, hp.M_WATER_G_PER_MOL)
            fit = dict(params=c[f"params{j}"], c_molar=c[f"c{j}"], op_bar=c[f"op{j}"], oc=c[f"oc{j}"])
            r = hp.thermo_from_profiles(rep, None, "", "", mass, nu, T, inputs["A_molar"], {FIT: fit}, to_molal=to_molal,
                                        kappa=inputs["kappa_eff_per_bar"], make_plots=False, verbose=False)
            top = min(r["m_grid"][-1], float(np.nanmax(to_molal(fit["c_molar"]))))
            for store, key in ((lng, "lng"), (phi, "phi_molal")):
                y = np.interp(grid, r["m_grid"], r["res"][FIT][key], right=np.nan)
                store.append(np.where(grid > top, np.nan, y))
        count = np.isfinite(lng).sum(axis=0)
        sems = []
        for stack in (np.array(lng), np.array(phi)):
            s = np.full(grid.size, np.nan)
            ok = count >= 2
            s[ok] = np.nanstd(stack[:, ok], axis=0, ddof=1) / np.sqrt(count[ok])
            sems.append(s)
        keep = grid <= molal[f"{FIT}_m"][-1] + 1e-9
        check = np.nanmax(np.abs(sems[1][keep] - molal[f"{FIT}_sem"]))
        out[n] = dict(m=grid[keep], lng=main[f"{FIT}_lng"][keep], sem=sems[0][keep], check=check)
    return dict(folder=folder, k=inputs["k_override"], nrep=inputs["N_replicates"], target=inputs["molality"],
                pairs=design_of(runs, folder, inputs)["pairs"], curves=out)


def archer(m):
    """ln gamma of NaCl(aq) at 25 C, Archer (1992), from the old repository's nacl_reference.py."""
    import os
    import sys
    sys.dont_write_bytecode = True
    sys.path.insert(0, os.environ.get("NACL_REFERENCE_DIR",
                                      "/media/bamo6610/DATA/osmcoeff-salts-analysis/thermo_analysis/run_scripts"))
    import nacl_reference
    plot_style.apply()                                    # that import may change the style
    return nacl_reference.archer_lng(m)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--salt", default="NaCl")
    p.add_argument("--name", default="k_scan")
    p.add_argument("--box", default="")
    p.add_argument("folders", nargs="+")
    a = p.parse_args(argv)
    if a.salt != "NaCl":
        raise SystemExit("the experimental curve (Archer 1992) is for NaCl only")
    out = a.runs / "analysis" / "HP" / f"comparison_{a.name}"
    with ProcessPoolExecutor(len(a.folders)) as pool:
        runs = list(pool.map(one_run, [(a.runs, f, a.salt, out / "profiles_cache") for f in a.folders]))
    runs.sort(key=lambda r: (r["k"], r["folder"]))
    print("largest |phi SEM - stored phi SEM|:", {(r["folder"], n): float(f"{r['curves'][n]['check']:.2g}") for r in runs for n in ALPHAS})
    mx = np.linspace(0.02, XMAX - 0.2, 300)
    lx = archer(mx)

    def add(ax, curve, color, label):
        m, y, s = curve["m"], curve["lng"], curve["sem"]
        ax.plot(m, y, color=color, lw=3.2, label=f"{label} (mean SEM {np.nanmean(s):.3f})")
        ax.fill_between(m, y - s, y + s, color=color, alpha=0.2, lw=0)

    def finish(ax, title):
        ax.plot(mx, lx, "k-", lw=2.8, label="Archer (1992)")
        ax.set(title=title, xlim=(0, XMAX), ylim=(-0.5, 0.45), xlabel="molality (mol/kg)")
        ax.legend(fontsize=13, loc="upper left", labelspacing=0.35)

    nrep = ", ".join(str(n) for n in sorted({r["nrep"] for r in runs}))
    where = f"{runs[0]['target']:g} mol/kg target" + (f", {a.box}" if a.box else "")
    head = f"{a.salt}, HP ({where}): mean ionic activity coefficient, "
    tail = f"\nmaximum likelihood; bands: SEM over {nrep} replicates"

    fig, axes = plt.subplots(1, 3, figsize=(21.6, 8), sharey=True)
    for ax, n in zip(axes, ALPHAS):
        for r, color in zip(runs, MERGED_COLORS):
            add(ax, r["curves"][n], color, f"k = {r['k']:.3f}, {r['pairs']} ion pairs")
        finish(ax, terms_label(n))
    axes[0].set_ylabel("ln γ$_±$ (molal)")
    fig.suptitle(head + "force constants k for each number of fitting terms" + tail, fontsize=21)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(out / "alphas_lngamma_by_terms.png", dpi=170)
    plt.close(fig)

    nrow = int(np.ceil(len(runs) / 3))
    fig, axes = plt.subplots(nrow, 3, figsize=(21.6, 6.6 * nrow), sharey=True, squeeze=False)
    for i, ax in enumerate(axes.ravel()):
        if i >= len(runs):
            ax.axis("off")
            continue
        r = runs[i]
        for n in ALPHAS:
            add(ax, r["curves"][n], TERM_COLORS[n], terms_label(n))
        finish(ax, f"k = {r['k']:.3f}, {r['pairs']} ion pairs")
        if i % 3 == 0:
            ax.set_ylabel("ln γ$_±$ (molal)")
    fig.suptitle(head + "number of fitting terms for each k" + tail, fontsize=21)
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    fig.savefig(out / "alphas_lngamma_by_k.png", dpi=170)
    plt.close(fig)

    rows = []
    for r in runs:
        for n in ALPHAS:
            c = r["curves"][n]
            row = dict(folder=r["folder"], k=r["k"], pairs=r["pairs"], alpha_terms=n, mean_sem=np.nanmean(c["sem"]))
            for m in AT:
                inside = m <= c["m"][-1] + 0.02
                row[f"lngamma_{m:g}m"] = np.interp(m, c["m"], c["lng"]) if inside else np.nan
                row[f"sem_{m:g}m"] = np.interp(m, c["m"], c["sem"]) if inside else np.nan
            rows.append(row)
    rows.append(dict(folder="Archer (1992)", **{f"lngamma_{m:g}m": float(np.interp(m, mx, lx)) for m in AT}))
    t = pd.DataFrame(rows)
    t.to_csv(out / "alphas_lngamma_summary.csv", index=False)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
