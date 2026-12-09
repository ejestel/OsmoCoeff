#!/usr/bin/env python3
"""
Figures that combine all the molalities of one FBP run folder (after run_fbp.py has analysed each one).

    python Analysis/FBP_analysis/plot_combined.py --runs <runs folder> --folder FBP_NaCl_TIP3P_144

Written to <runs>/analysis/FBP/<folder>/ :

  ocs_<ktag>_<mi>m_..._<mi>m.png   molal osmotic coefficient vs concentration, all molalities, with the experiment
  ops_<ktag>_<mi>m_..._<mi>m.png   osmotic pressure vs concentration, all molalities, with the experiment
                                   (the same figures run_fbp.py draws for one molality, with every molality on them;
                                   points are at the MEASURED central molality; error bars = SEM over replicates)
  concprof_allconc_ALL_<salt>.png        one panel per molality: every replicate (faint) and the mean (thick) of the
                                         cation, the anion and the salt; black line = target molarity
  concprof_allconc_<salt>_means.png      one axis: the replicate-mean salt profile of every molality
                                         (dotted lines = the target molarities)

The two profile figures need the trajectories: the per-replicate profiles are not stored by the analysis, so they
are computed here (in parallel; every frame is read) and cached in concprofs_<ktag>.npz next to the figures. Later
runs only re-plot.

    --only ocs_ops | profiles      draw only one kind
    --recompute                    ignore the cached profiles
    --jobs N                       worker processes for the profiles (default: SLURM_CPUS_PER_TASK or the CPU count, max 8)
    --molalities 0.5 1.0 ...       only these (default: every molality with an analysis in the folder)

Run it after run_fbp.py in the polymerist-osmocoeff environment (it needs pymbar and MDAnalysis only through the
analysis library). It reads the per-molality final_results_*.json, not the trajectories, for the first two figures.
"""
import argparse
import dataclasses
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "Simulate"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import FBP_analysis_replicates as fbp  # noqa: E402
import run_fbp  # noqa: E402

sys.path.insert(0, str(HERE.parent))
import plot_style  # noqa: E402

plot_style.apply()                      # Arial (Liberation Sans fallback), large slide-size text

DZ_NM = 0.05
X_LIM_NM = 3.6            # profiles are drawn for |z| < this; beyond the walls the ions' concentration is zero
FONT = 16
C_ION1, C_ION2, C_SALT = "#E69F00", "#009E73", "#0072B2"      # Okabe-Ito: cation, anion, salt


def _config(runs, folder, molality, data):
    """FBPConfig and context for one molality, from the records (as run_fbp.py builds them)."""
    inputs = run_fbp.collect_inputs(runs, folder, molality, data)
    s = inputs["settings"]
    cfg = fbp.FBPConfig(
        salt_data_path=str(inputs["salt_data"]), results_dir=inputs["results_dir"],
        ion1=s["salt"][0], ion2=s["salt"][1], center_atom1=s["centerion"][0], center_atom2=s["centerion"][1],
        k=s["k"], molalities=[molality], N_replicates=inputs["n"], water=s["water"],
        ff_used=" + ".join(inputs["provenance"]["force_fields"]), profiles=False, dz_nm=DZ_NM,
        out_dir=str(runs / "analysis" / "FBP" / folder))
    return cfg, fbp.prepare_context(cfg), inputs


# ---------------------------------------------------------------------------------------------------------------------
# osmotic coefficient and pressure, all molalities
# ---------------------------------------------------------------------------------------------------------------------
def plot_ocs_ops(cases, out_dir):
    """cases: [(molality, cfg, ctx)] sorted by molality. Uses the library's own figure, so the style is the same as
    the per-molality ocs.png / ops.png; only the data points differ."""
    mols = [m for m, _, _ in cases]
    cfg0, ctx0 = cases[-1][1], cases[-1][2]
    out_dirs = {}
    for _, _, ctx in cases:
        out_dirs.update(ctx.out_dirs)
    ctx = dataclasses.replace(ctx0, out_dirs=out_dirs)
    cfg = dataclasses.replace(cfg0, molalities=list(mols), N_replicates=min(c.N_replicates for _, c, _ in cases))
    segments = fbp.load_experimental(cfg, ctx)
    tag = "_".join([ctx.ktag] + [f"{fbp.mol_keys(m)[0]}m" for m in mols])
    ocs, ops = out_dir / f"ocs_{tag}.png", out_dir / f"ops_{tag}.png"
    fbp._plot_ocs_ops(cfg, ctx, mols, segments, ocs, ops)
    print(f"wrote {ocs.name}, {ops.name}")


# ---------------------------------------------------------------------------------------------------------------------
# concentration profiles, all molalities
# ---------------------------------------------------------------------------------------------------------------------
def _profiles_one(args):
    """Worker: molarity profile (mol/L) of both ions for one replicate; opens the trajectory itself."""
    pdb, xtc, sel1, sel2, dz = args
    import MDAnalysis as mda
    u = mda.Universe(pdb, xtc)
    e1, _, m1 = fbp.molarity_profile_variable_Lz(u, u.select_atoms(sel1), dz)
    _, _, m2 = fbp.molarity_profile_variable_Lz(u, u.select_atoms(sel2), dz)
    return e1, m1, m2


def compute_profiles(cases, n_jobs):
    cfg0 = cases[0][1]
    if cfg0.center_atom1 != cfg0.center_atom2:
        sel1, sel2 = f"element {cfg0.center_atom1}", f"element {cfg0.center_atom2}"
    else:                                   # NH4NO3: both centres are N, so separate the ions by residue name
        sel1 = f"resname {cfg0.ion1} and element {cfg0.center_atom1}"
        sel2 = f"resname {cfg0.ion2} and element {cfg0.center_atom2}"
    out = {"molalities": np.array([m for m, _, _ in cases]),
           "molarity": np.array([float(ctx.rows[fbp.mol_keys(m)[0]]["Molarity"]) for m, _, ctx in cases]),
           "n_replicates": np.array([cfg.N_replicates for _, cfg, _ in cases])}
    jobs, keys = [], []
    for m, cfg, ctx in cases:
        mi = fbp.mol_keys(m)[0]
        for i in range(cfg.N_replicates):
            d = ctx.rdirs[mi]
            jobs.append((str(d / f"md{mi}m_r{i}.pdb"), str(d / f"md{mi}m_r{i}.xtc"), sel1, sel2, DZ_NM))
            keys.append((mi, i))
    print(f"{len(jobs)} trajectories on {n_jobs} processes (slow: every frame is read)", flush=True)
    res = {}
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        for n, (key, r) in enumerate(zip(keys, ex.map(_profiles_one, jobs)), 1):
            res[key] = r
            if n % 10 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} done", flush=True)
    zmax = max((r[0][-1] - r[0][0]) for r in res.values()) / 2.0
    edges = np.arange(-zmax, zmax + DZ_NM, DZ_NM)
    out["z"] = 0.5 * (edges[:-1] + edges[1:])
    for m, cfg, _ in cases:
        mi = fbp.mol_keys(m)[0]
        out[f"M1_{mi}"] = np.vstack([fbp.rebin_piecewise_constant(res[(mi, i)][0], res[(mi, i)][1], edges)
                                     for i in range(cfg.N_replicates)])
        out[f"M2_{mi}"] = np.vstack([fbp.rebin_piecewise_constant(res[(mi, i)][0], res[(mi, i)][2], edges)
                                     for i in range(cfg.N_replicates)])
    return out


def _fmt_m(m):
    return f"{m:g} m"


def plot_all(salt, ion1, ion2, d, path):
    mols = list(d["molalities"])
    n_rep = sorted({int(n) for n in d["n_replicates"]})
    n_text = "/".join(map(str, n_rep))
    ncol = 4
    nrow = int(np.ceil(len(mols) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.6 * ncol, 4.6 * nrow), sharex=True, squeeze=False)
    z = d["z"]
    for ax, mol, molarity in zip(axes.flat, mols, d["molarity"]):
        mi = fbp.mol_keys(float(mol))[0]
        m1, m2 = d[f"M1_{mi}"], d[f"M2_{mi}"]
        ms = 0.5 * (m1 + m2)
        for stack, c in ((m1, C_ION1), (m2, C_ION2), (ms, C_SALT)):
            for y in stack:
                ax.plot(z, y, color=c, alpha=0.10, lw=1)
        for stack, c, lab in ((m1, C_ION1, ion1), (m2, C_ION2, ion2), (ms, C_SALT, salt)):
            ax.plot(z, stack.mean(axis=0), color=c, lw=3, label=f"{lab} (mean)")
        ax.axhline(molarity, color="k", lw=2)
        ax.set_title(_fmt_m(float(mol)), fontsize=FONT + 2)
        ax.set_xlim(-X_LIM_NM, X_LIM_NM)
        ax.set_ylim(bottom=-0.03 * molarity * 1.5)
        ax.tick_params(labelsize=FONT - 2)
        ax.grid(alpha=0.4)
    for ax in axes.flat[len(mols):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("z (nm)", fontsize=FONT)
    for ax in axes[:, 0]:
        ax.set_ylabel("Concentration (mol/L)", fontsize=FONT)
    h, lab = axes.flat[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="k", lw=2))
    lab.append("target molarity")
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=FONT, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"FBP {salt}: concentration profiles of the ions at every concentration "
                 f"(faint = {n_text} replicates)", fontsize=FONT + 4, y=1.0)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_means(salt, d, path):
    mols = list(d["molalities"])
    cols = plt.cm.viridis(np.linspace(0.0, 0.92, len(mols)))      # sequential, colourblind-safe
    z = d["z"]
    fig, ax = plt.subplots(figsize=(11, 7.5))
    for mol, molarity, c in zip(mols, d["molarity"], cols):
        mi = fbp.mol_keys(float(mol))[0]
        ms = 0.5 * (d[f"M1_{mi}"] + d[f"M2_{mi}"])
        ax.plot(z, ms.mean(axis=0), color=c, lw=3.5, label=f"{_fmt_m(float(mol))}  (target {molarity:.2f} mol/L)")
        ax.axhline(molarity, color=c, lw=1.5, ls=":")
    ax.set_xlim(-X_LIM_NM, X_LIM_NM)
    ax.set_xlabel("z (nm)", fontsize=FONT + 2)
    ax.set_ylabel("Concentration (mol/L)", fontsize=FONT + 2)
    ax.set_title(f"FBP {salt}: mean concentration profile at every concentration", fontsize=FONT + 4)
    ax.tick_params(labelsize=FONT)
    ax.grid(alpha=0.4)
    ax.legend(fontsize=FONT - 2, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_profiles(cases, out_dir, recompute, n_jobs):
    cfg0, ctx0 = cases[0][1], cases[0][2]
    salt = ctx0.salt
    cache = out_dir / f"concprofs_{ctx0.ktag}.npz"
    wanted = [m for m, _, _ in cases]
    d = None
    if cache.exists() and not recompute:
        d = dict(np.load(cache))
        if sorted(d["molalities"].tolist()) != sorted(wanted):
            print(f"cache {cache.name} is for molalities {d['molalities'].tolist()}, not {wanted}: recomputing")
            d = None
        else:
            print(f"using cached profiles {cache}")
    if d is None:
        d = compute_profiles(cases, n_jobs)
        np.savez(cache, **d)
        print(f"wrote {cache}")
    plot_all(salt, cfg0.ion1, cfg0.ion2, d, out_dir / f"concprof_allconc_ALL_{salt}.png")
    plot_means(salt, d, out_dir / f"concprof_allconc_{salt}_means.png")
    print(f"wrote the concentration-profile figures in {out_dir}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--folder", required=True)
    parser.add_argument("--molalities", type=float, nargs="+")
    parser.add_argument("--only", choices=["ocs_ops", "profiles"])
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--jobs", type=int,
                        default=min(8, int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))))
    args = parser.parse_args(argv)
    runs = args.runs.resolve()
    out_dir = runs / "analysis" / "FBP" / args.folder
    data = run_fbp.read_records(runs / args.folder)
    found = run_fbp.molalities_in(data)
    wanted = sorted(args.molalities or found)
    unknown = [m for m in wanted if not any(abs(m - f) < 1e-9 for f in found)]
    if unknown:
        raise SystemExit(f"no records for {unknown} mol/kg in {args.folder}; found {found}")
    cases = []
    for m in wanted:
        cfg, ctx, _ = _config(runs, args.folder, m, data)
        if args.only != "profiles":
            result = Path(ctx.out_dirs[fbp.mol_keys(m)[0]]) / f"final_results_{fbp.mol_keys(m)[0]}m.json"
            if not result.is_file():
                raise SystemExit(f"{result} not found: run run_fbp.py for {m} mol/kg first")
        cases.append((m, cfg, ctx))
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.only != "profiles":
        plot_ocs_ops(cases, out_dir)
    if args.only != "ocs_ops":
        plot_profiles(cases, out_dir, args.recompute, args.jobs)


if __name__ == "__main__":
    main()
