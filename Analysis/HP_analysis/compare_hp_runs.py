#!/usr/bin/env python3
"""
Compare HP analyses of one salt at one target molality across run folders (for example a force-constant scan).

    python Analysis/HP_analysis/compare_hp_runs.py --runs <runs folder> --salt NaCl --label-by k \
        HP_NaCl_TIP3P_180_clone_k0p398 HP_NaCl_TIP3P_180_clone_k0p509 HP_NaCl_TIP3P_180_clone HP_NaCl_TIP3P_180_clone_k1p59

Reads <runs>/analysis/HP/<folder>/alpha<N>/ (NaCl_final_results_*.csv, run_inputs.json, concprof_<salt>.npz) and
writes <runs>/analysis/HP/comparison_<name>/ :

  oc_vs_molality.png       molal osmotic coefficient against molality: one panel per run with the weighted and maximum-likelihood fits
                           (weighted and maximum likelihood; the unweighted fit is left out) and their replicate SEM bands, plus a panel with
                           the maximum-likelihood curve of every run
  op_vs_molality.png       the same for osmotic pressure, drawn as (simulated - experimental) pressure in bar because the
                           methods differ by far less than the pressure itself
  merged_oc.png, merged_op.png   every run on one axis (colour = run; dashed = weighted, solid = maximum likelihood; SEM bands)
  concentration_log.png    Na, Cl and NaCl concentration profiles of every run on a log axis, shading = SEM
  profiles.png             the replicate-mean salt concentration along z for every run
  profiles_log.png         profiles.png on a log concentration axis
  profiles_stacked.png     the same profiles, one row per run on a shared z axis
  summary_<target>m.csv    k, ion pairs' barostat pressure, highest molality reached, and the target-molality values
Nothing is recomputed: this only reads the analysis outputs.
"""
import argparse
import json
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


def load(runs, folder, alpha, salt):
    out = Path(runs) / "analysis" / "HP" / folder / f"alpha{alpha}"
    csv = sorted(out.glob(f"{salt}_final_results_*m.csv"))
    if not csv:
        raise SystemExit(f"{out}: no {salt}_final_results_*m.csv (run the HP analysis first)")
    table = pd.read_csv(csv[0])
    inputs = json.loads((out / "run_inputs.json").read_text())["run_analysis"]
    prof = out / f"concprof_{salt}.npz"
    profile = dict(np.load(prof, allow_pickle=True)) if prof.is_file() else None
    return table, inputs, profile


def design_of(runs, folder, inputs):
    """Ion pairs, waters and box edges of one run: the replicate records and the salt data file it used."""
    import importlib.util
    first = sorted((Path(runs) / folder / "run_records").glob("*/record.json"))[0]
    record = json.loads(first.read_text())
    salt_data = Path(runs) / "structures" / Path(inputs["salt_data_path"]).name
    spec = importlib.util.spec_from_file_location("_salt_data", salt_data)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    box = module.BOX
    return dict(pairs=record["composition"]["n_ion_pairs"], waters=record["composition"]["n_water"],
                box=f"{box['lx']:g} x {box['ly']:g} x {box['lz']:g} nm")


MERGED_COLORS = ["#1b5e9b", "#c4391d", "#2a9d5c", "#8a5ac2", "#b8860b"]          # one colour per run in every figure
METHODS = (("weighted", "C1", "weighted LS"), ("maximum_likelihood", "C2", "max. likelihood"))


def curves_of(runs_dir, folder, alpha, salt):
    out = Path(runs_dir) / "analysis" / "HP" / folder / f"alpha{alpha}"
    molal = dict(np.load(next(out.glob(f"molal_{salt}_*m_{alpha}alphas.npz")), allow_pickle=True))
    curves = dict(np.load(next(out.glob(f"curves_{salt}_*m_{alpha}alphas.npz")), allow_pickle=True))
    thermo = dict(np.load(next(out.glob(f"thermo_curves_{salt}_*m.npz")), allow_pickle=True))
    return molal, curves, thermo


def sem_on(x, c, sem):
    """Interpolate the pressure SEM (stored against the concentration axis, which follows the profile and is not
    sorted) onto x. NaN outside the range the curve covers."""
    ok = np.isfinite(c) & np.isfinite(sem)
    order = np.argsort(c[ok])
    cs, ss = c[ok][order], sem[ok][order]
    cs, first = np.unique(cs, return_index=True)
    return np.interp(x, cs, ss[first], left=np.nan, right=np.nan)


def sem_text_for(sem_values, kind, nrep):
    unit = " bar" if kind == "op" else ""
    return f"mean SEM {np.mean(sem_values):.{2 if kind == 'op' else 4}f}{unit}, n={nrep}"


def panel_title(inputs, design):
    return (f"box {design['box']}\nk = {inputs['k_override']:.3f}, {design['pairs']} pairs, {design['waters']} waters, "
            f"barostat {inputs['run_pressure_bar']:.1f} bar")


def draw_methods(runs, designs, a, out):
    """Two figures: molal coefficient and pressure, one panel per run with the weighted and maximum-likelihood fits and their SEMs."""
    exp = runs[0][1].dropna(subset=["Experimental OC (molal)"])
    n = len(runs) + 1
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    boxes = ", ".join(sorted({d["box"] for d in designs}))
    for kind in ("oc", "op"):
        fig, axes = plt.subplots(nrow, ncol, figsize=(7.4 * ncol, 6.0 * nrow), sharex=True, sharey=True, squeeze=False)
        axes = axes.ravel()
        for ax, (folder, table, inputs, _), design in zip(axes, runs, designs):
            molal, curves, thermo = curves_of(a.runs, folder, a.alpha, a.salt)
            nrep = inputs["N_replicates"]
            for method, color, name in METHODS:
                if kind == "oc":
                    x, y, sem = (molal[f"{method}_{key}"] for key in ("m", "phi", "sem"))
                else:
                    x = thermo["m_grid"]
                    x = x[x >= 0.1]
                    y = thermo[f"{method}_Pi"][-len(x):]
                    expp = np.interp(x, table.Molality, table["Experimental pressure, approximate (bar)"])
                    y = y - expp
                    # the SEM of the pressure is stored on the concentration axis of the curves file
                    sem = sem_on(x, curves[f"c_{method}"], curves[f"sem_op_{method}"])
                good = np.isfinite(y) & np.isfinite(sem)
                if kind == "oc":
                    ok = np.isfinite(y)
                    ax.plot(x[ok], y[ok], color=color, lw=2.8,
                            label=name if a.legend_by == "k" else f"{name} ({sem_text_for(sem[good], kind, nrep)})")
                    ax.fill_between(x[good], (y - sem)[good], (y + sem)[good], color=color, alpha=0.28, lw=0)
                else:
                    ok = np.isfinite(y) & (np.abs(y) < 60)       # a fit far outside the plotted range is not drawn
                    g2 = good & ok
                    ax.plot(x[ok], y[ok], color=color, lw=2.8,
                            label=name if a.legend_by == "k" else f"{name} ({sem_text_for(sem[g2], kind, nrep)})")
                    ax.fill_between(x[g2], (y - sem)[g2], (y + sem)[g2], color=color, alpha=0.28, lw=0)
            if kind == "oc":
                ax.plot(exp.Molality, exp["Experimental OC (molal)"], "k--", lw=2.4, label="Hamer & Wu")
            else:
                ax.axhline(0, color="k", ls="--", lw=2.4, label="Hamer & Wu")
            ax.set_title(panel_title(inputs, design), fontsize=16)
            ax.grid(alpha=0.25)
            ax.legend(frameon=False, fontsize=14, title_fontsize=14,
                      title=(f"bands: SEM over {nrep} replicates" if a.legend_by == "k"
                             else f"{design['box']}; bands: SEM over {nrep} replicates"))
        # last panel: maximum likelihood of every run
        ax = axes[len(runs)]
        for (folder, table, inputs, _), color in zip(runs, MERGED_COLORS):
            molal, curves, thermo = curves_of(a.runs, folder, a.alpha, a.salt)
            if kind == "oc":
                x, y, sem = molal["maximum_likelihood_m"], molal["maximum_likelihood_phi"], molal["maximum_likelihood_sem"]
            else:
                x = thermo["m_grid"]
                x = x[x >= 0.1]
                y = thermo["maximum_likelihood_Pi"][-len(x):] - np.interp(x, table.Molality, table["Experimental pressure, approximate (bar)"])
                sem = sem_on(x, curves["c_maximum_likelihood"], curves["sem_op_maximum_likelihood"])
            ok = np.isfinite(y)
            dsg = designs[runs.index((folder, table, inputs, _))]
            g = ok & np.isfinite(sem)
            if a.legend_by == "box":
                lab = f"{dsg['box']}, max. likelihood ({sem_text_for(sem[g], kind, inputs['N_replicates'])})"
            else:
                lab = f"{dsg['box']}, k = {inputs['k_override']:.3f}, {dsg['pairs']} pairs"
            ax.plot(x[ok], y[ok], color=color, lw=2.8, label=lab)
            g = ok & np.isfinite(sem)
            ax.fill_between(x[g], (y - sem)[g], (y + sem)[g], color=color, alpha=0.25, lw=0)
        if kind == "oc":
            ax.plot(exp.Molality, exp["Experimental OC (molal)"], "k--", lw=2.4, label="Hamer & Wu")
        else:
            ax.axhline(0, color="k", ls="--", lw=2.4)
        ax.set_title("maximum likelihood, every run", fontsize=16)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=14)
        for ax in axes[n:]:
            ax.axis("off")
        for ax in axes[:n]:
            ax.set_xlim(0, 5.2)
        if kind == "oc":
            axes[0].set_ylim(0.9, 1.3)
        else:
            axes[0].set_ylim(-12, 14)
        for ax in axes[:n]:
            ax.set_xlabel("molality (mol/kg)")
        for r in range(nrow):
            axes[r * ncol].set_ylabel("molal osmotic coefficient" if kind == "oc" else "pressure - experiment (bar)")
        what = "molal osmotic coefficient" if kind == "oc" else "osmotic pressure minus experiment"
        fig.suptitle(f"{a.salt}, HP ({a.target:g} mol/kg target, {a.alpha} alpha terms): {a.what}\n{what}", fontsize=22)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(out / f"{kind}_vs_molality.png", dpi=170)
        plt.close(fig)


MERGED_STYLES = {"weighted": "--", "maximum_likelihood": "-"}


def draw_merged(runs, designs, a, out):
    """One axis per quantity with every run: colour = run, dashed = weighted, solid = maximum likelihood, bands = SEM."""
    exp = runs[0][1].dropna(subset=["Experimental OC (molal)"])
    boxes = ", ".join(sorted({d["box"] for d in designs}))
    for kind in ("oc", "op"):
        fig, ax = plt.subplots(figsize=(12.5, 8.4))
        for (folder, table, inputs, _), design, color in zip(runs, designs, MERGED_COLORS):
            molal, curves, thermo = curves_of(a.runs, folder, a.alpha, a.salt)
            for method, _c, name in METHODS:
                if kind == "oc":
                    x, y, sem = (molal[f"{method}_{key}"] for key in ("m", "phi", "sem"))
                else:
                    x = thermo["m_grid"]
                    x = x[x >= 0.1]
                    y = thermo[f"{method}_Pi"][-len(x):]
                    sem = sem_on(x, curves[f"c_{method}"], curves[f"sem_op_{method}"])
                    y = np.where(np.abs(y) < 1e4, y, np.nan)
                ok = np.isfinite(y)
                if kind == "op" and np.nanmax(np.abs(y - np.interp(x, table.Molality, table["Experimental pressure, approximate (bar)"]))) > 60:
                    continue                                    # a fit that has left the physical range is not drawn
                g = ok & np.isfinite(sem)
                unit = " bar" if kind == "op" else ""
                nd = 2 if kind == "op" else 4
                if a.legend_by == "box":
                    label = f"{design['box']}, {name} ({sem_text_for(sem[g], kind, inputs['N_replicates'])})"
                else:
                    label = (("" if len({d["box"] for d in designs}) == 1 else f"{design['box']}, ")
                             + f"k = {inputs['k_override']:.3f}, {design['pairs']} ion pairs, {name} "
                               f"(mean SEM {np.mean(sem[g]):.{nd}f}{unit}, n={inputs['N_replicates']})")
                ax.plot(x[ok], y[ok], ls=MERGED_STYLES[method], color=color, lw=3.4, label=label)
                ax.fill_between(x[g], (y - sem)[g], (y + sem)[g], color=color, alpha=0.22, lw=0)
        if kind == "oc":
            ax.plot(exp.Molality, exp["Experimental OC (molal)"], "k-o", ms=7, lw=2.4, label="Hamer & Wu")
            ax.set_ylim(0.9, 1.3)
            ax.set_ylabel("molal osmotic coefficient")
        else:
            ax.plot(exp.Molality, exp["Experimental pressure, approximate (bar)"], "k-o", ms=7, lw=2.4, label="Hamer & Wu")
            ax.set_ylabel("osmotic pressure (bar)")
        ax.set_xlim(0, 4.0)
        if kind == "op":
            ax.set_ylim(0, 230)
        ax.set_xlabel("molality (mol/kg)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=12.5 if kind == "oc" else 11.5, frameon=True, framealpha=0.92, loc="upper left" if kind == "oc" else "lower right")
        n = sorted({r[2]["N_replicates"] for r in runs})
        ax.set_title(f"{a.salt}, HP ({a.target:g} mol/kg target, {a.alpha} alpha terms): {a.what}\n"
                     f"weighted (dashed) and maximum likelihood (solid); bands: SEM over {', '.join(map(str, n))} replicates",
                     fontsize=17)
        fig.tight_layout()
        fig.savefig(out / f"merged_{kind}.png", dpi=170)
        plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--salt", default="NaCl")
    p.add_argument("--alpha", type=int, default=2)
    p.add_argument("--target", type=float, default=3.5)
    p.add_argument("--name", default="k_scan")
    p.add_argument("--legend-by", choices=("k", "box"), default="k",
                   help="legend entries: k = k, ion pairs, fit, SEM; box = box size, fit, SEM only")
    p.add_argument("--what", default="comparison of runs", help="what varies, for the titles of the merged figures, e.g. 'force-constant comparison'")
    p.add_argument("folders", nargs="+")
    a = p.parse_args(argv)

    runs = [(f, *load(a.runs, f, a.alpha, a.salt)) for f in a.folders]
    runs.sort(key=lambda r: (r[2]["k_override"], r[0]))
    designs = [design_of(a.runs, f, i) for f, _, i, _ in runs]
    colors = MERGED_COLORS[:len(runs)]          # one colour per run, the same in every figure
    out = Path(a.runs) / "analysis" / "HP" / f"comparison_{a.name}"
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for (folder, table, inputs, _), design in zip(runs, designs):
        ok = table.dropna(subset=["Osmotic Pressure"])
        at = table[np.isclose(table.Molality, a.target)].iloc[0]
        rows.append(dict(folder=folder, k=inputs["k_override"], barostat_bar=inputs["run_pressure_bar"],
                         box=design["box"], pairs=design["pairs"], waters=design["waters"], replicates=inputs["N_replicates"],
                         highest_molality_reached=ok.Molality.max(),
                         oc_molal=at["Osmotic Coefficient (molal)"], oc_molal_sem=at["Osmotic Coefficient SEM (molal)"],
                         oc_molar=at["Osmotic Coefficient (molar)"], oc_molar_sem=at["Osmotic Coefficient SEM (molar)"],
                         pressure_bar=at["Osmotic Pressure"], pressure_sem=at["Osmotic Pressure SEM"],
                         exp_oc_molal=at["Experimental OC (molal)"], exp_pressure_bar=at["Experimental pressure, approximate (bar)"]))
    boxes = ", ".join(sorted({d["box"] for d in designs}))
    draw_methods(runs, designs, a, out)
    draw_merged(runs, designs, a, out)

    # ---- concentration profiles
    fig, ax = plt.subplots(figsize=(12, 6.8))
    for (folder, _, inputs, prof), color, d in zip(runs, colors, designs):
        if prof is None:
            continue
        sem_z = np.asarray(prof["sem_salt"], float)
        lo = np.where(prof["mean_salt"] - sem_z > 0, prof["mean_salt"] - sem_z, 1e-6)      # stays drawable on the log axis
        ax.fill_between(prof["z_salt"], lo, prof["mean_salt"] + sem_z, color=color, alpha=0.3, lw=0)
        if a.legend_by == "box":
            lab = f"{d['box']} (mean SEM {np.nanmean(sem_z):.3f} mol/kg, n={inputs['N_replicates']})"
        else:
            lab = f"{d['box']}, k = {inputs['k_override']:.3f}, {d['pairs']} pairs"
        ax.plot(prof["z_salt"], prof["mean_salt"], color=color, lw=2.8, label=lab)
    ax.set_title(f"{a.salt}, HP ({a.target:g} mol/kg target): {a.what}\nreplicate-mean salt concentration profile, shading = SEM", fontsize=16)
    ax.set_xlabel("z (nm)")
    ax.set_ylabel("salt concentration (mol/kg)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "profiles.png", dpi=170)
    ax.set_yscale("log")
    ax.set_ylim(3e-5, 8)
    ax.legend(frameon=True, framealpha=0.92, loc="lower left")
    fig.savefig(out / "profiles_log.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # ---- the same mean profiles stacked, one row per run, shared axes
    stacked = [(r, c, d) for r, c, d in zip(runs, colors, designs) if r[3] is not None]
    fig, axes = plt.subplots(len(stacked), 1, figsize=(12, 2.5 * len(stacked) + 1.4), sharex=True, sharey=True, squeeze=False)
    for ax, ((folder, _, inputs, prof), color, d) in zip(axes[:, 0], stacked):
        z, mean, sem_z = (np.asarray(prof[f"{part}_salt"], float) for part in ("z", "mean", "sem"))
        ax.fill_between(z, mean - sem_z, mean + sem_z, color=color, alpha=0.3, lw=0)
        who = d["box"] if a.legend_by == "box" else f"k = {inputs['k_override']:.3f}, {d['pairs']} ion pairs"
        ax.plot(z, mean, color=color, lw=2.8, label=f"{who} (mean SEM {np.nanmean(sem_z):.3f} mol/kg, n={inputs['N_replicates']})")
        ax.axhline(a.target, color="0.3", ls="--", lw=1.2)
        ax.legend(frameon=False, fontsize=15, loc="upper right")
        ax.grid(alpha=0.25)
    axes[0, 0].set_ylim(0, 1.18 * max(np.nanmax(r[3]["mean_salt"]) for r, _, _ in stacked))
    axes[-1, 0].set_xlabel("z (nm)")
    fig.supylabel("salt concentration (mol/kg)", fontsize=18)
    fig.suptitle(f"{a.salt}, HP ({a.target:g} mol/kg target): {a.what}\nreplicate-mean salt concentration, shading = SEM, "
                 f"dashed = {a.target:g} mol/kg", fontsize=17)
    fig.tight_layout()
    fig.savefig(out / "profiles_stacked.png", dpi=170)
    plt.close(fig)

    # ---- concentration profiles of Na, Cl and NaCl on a log axis (like the old box_comparison_*_concentration_log.png)
    fig, ax = plt.subplots(figsize=(12.5, 7.6))
    styles = {"ion1": (":", 1.6), "ion2": ("--", 1.6), "salt": ("-", 2.6)}
    for idx, ((folder, _, inputs, prof), color, d) in enumerate(zip(runs, colors, designs)):
        top = 10 + 2 * (len(runs) - idx)           # the first run (14.4 nm) is drawn in front of the later ones
        if prof is None:
            continue
        nrep = inputs["N_replicates"]
        who = f"{d['box']}" if a.legend_by == "box" else f"{d['box']}, k = {inputs['k_override']:.3f}, {d['pairs']} ion pairs"
        for key, name in (("ion1", str(prof["ion1"])), ("ion2", str(prof["ion2"])), ("salt", f"{prof['ion1']}{prof['ion2']}")):
            z, mean, sem = (np.asarray(prof[f"{part}_{key}"], float) for part in ("z", "mean", "sem"))
            ok = mean > 0
            ls, lw = styles[key]
            ax.plot(z[ok], mean[ok], color=color, ls=ls, lw=lw, zorder=top,
                    label=f"{who}, {name}{' (per-salt mean)' if key == 'salt' else ''} (mean SEM {np.nanmean(sem):.4f} mol/kg, n={nrep})")
            lo = np.where(mean - sem > 0, mean - sem, np.nan)
            ax.fill_between(z, lo, mean + sem, color=color, alpha=0.25, lw=0, zorder=top - 1)
    ax.axhline(a.target, color="0.3", ls="--", lw=1.2, label=f"target bulk = {a.target:g} mol/kg")
    ax.set_yscale("log")
    ax.set_ylim(3e-5, 8)
    ax.set_xlabel("Distance from box center, z (nm)")
    ax.set_ylabel("Concentration (mol/kg)")
    ax.set_title(f"{a.salt}, HP ({a.target:g} mol/kg target): {a.what}\nconcentration profiles of Na, Cl and NaCl, log scale, shading = SEM", fontsize=16)
    ax.grid(alpha=0.3, which="both")
    if a.legend_by == "box":
        ax.legend(loc="lower left", bbox_to_anchor=(0.01, 0.02), fontsize=12.5, frameon=True, framealpha=0.92)
    else:
        ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.93), fontsize=12.5, frameon=True, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(out / "concentration_log.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    summary = pd.DataFrame(rows)
    summary.to_csv(out / f"summary_{a.target:g}m.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
