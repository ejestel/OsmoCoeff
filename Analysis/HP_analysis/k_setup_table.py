#!/usr/bin/env python3
"""
Table of setup and results for a series of HP runs that differ in k (counterpart of osmcoeff-salts-analysis/thermo_analysis/run_scripts/k_run_table.py,
for the runs of THIS repository).

    python Analysis/HP_analysis/k_setup_table.py --runs <runs folder> --name k_scan_180 \
        "HP_NaCl_TIP3P_180_clone_k0p398|0.5 x the k of the 14.4 nm box" ... (folder|origin of k)

Setup rows come from the replicate records (composition, protocol, box) and the analysis inputs; the box area is MEASURED from the
production stage of each replicate's state_data.csv, the peak concentration from the replicate-mean profile, the reservoir density from
the analysis, the coefficients from the molal curves (weighted and maximum likelihood, +/- SEM over the replicates, no extrapolation).
Writes <runs>/analysis/HP/comparison_<name>/k_setup_table.{md,csv}. A coefficient outside 0.8-1.4 is flagged as a failed fit.
"""
import argparse
import csv
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

M_REF = (1.0, 2.0, 3.0, 3.5)


def interp_with_sem(x, y, s, m):
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(s)
    if not ok.any() or not (x[ok].min() <= m <= x[ok].max()):
        return None
    o = np.argsort(x[ok])
    return float(np.interp(m, x[ok][o], y[ok][o])), float(np.interp(m, x[ok][o], s[ok][o]))


def measured_lxy(runs, folder, ktag, lz, dt_fs):
    out = []
    for d in sorted(glob.glob(str(Path(runs) / folder / f"prod_sim_35m_{ktag}_r*"))):
        f = glob.glob(f"{d}/*_state_data.csv")
        if not f:
            continue
        df = pd.read_csv(f[0])
        df.columns = [c.strip('#"') for c in df.columns]
        out.append(np.sqrt((df["Box Volume (nm^3)"] / lz).mean()))
    return np.array(out)


def collect(runs, folder, origin):
    base = Path(runs) / "analysis" / "HP" / folder / "alpha2"
    inputs = json.loads((base / "run_inputs.json").read_text())["run_analysis"]
    params = json.loads(next(base.glob("thermo_params_*m.json")).read_text())
    molal = dict(np.load(next(base.glob("molal_*m_2alphas.npz")), allow_pickle=True))
    prof = dict(np.load(base / next(base.glob("concprof_*.npz")).name, allow_pickle=True))
    final = pd.read_csv(next(base.glob("*_final_results_*m.csv")))
    rec = sorted((Path(runs) / folder / "run_records").glob("35m_*_r*/record.json"))
    r0 = json.loads(rec[0].read_text())
    s, comp = r0["settings"], r0["composition"]
    ktag = rec[0].parent.name.split("_")[1]
    lxy = measured_lxy(runs, folder, ktag, s["lz_nm"], s.get("time_step_fs", 2.0))
    d = dict(folder=folder, origin=origin, k=s["k"], pairs=comp["n_ion_pairs"], waters=comp["n_water"], atoms=comp["n_atoms"],
             na=comp["n_ion1"], cl=comp["n_ion2"], lz=s["lz_nm"], slab=s["delta_z_nm"], barostat=s["pressure_bar"],
             suffix=s.get("pdb_suffix", ""), reps=inputs["N_replicates"], kappa=inputs["kappa_eff_per_bar"], A=inputs["A_molar"],
             prot=(s["equil_nvt_ps"], s["equil_npt_ns"], s["prod_ns"], s["prod_samples"], s["time_step_fs"]),
             lxy=(lxy.mean(), lxy.std(ddof=1)) if len(lxy) > 1 else (np.nan, np.nan),
             peak=(float(prof["mean_salt"][0]), float(prof["sem_salt"][0])),
             rho=(float(np.mean(params["reservoir_density_g_cm3"])), float(np.std(params["reservoir_density_g_cm3"], ddof=1))),
             nboot=inputs.get("n_bootstraps", 500))
    for fit in ("weighted", "maximum_likelihood"):
        x, y, e = (np.asarray(molal[f"{fit}_{k}"], float) for k in ("m", "phi", "sem"))
        ok = np.isfinite(y)
        d[f"{fit}_top"] = float(x[ok].max())
        d[f"{fit}_msem"] = float(np.nanmean(e[ok]))
        for m in M_REF:
            d[f"{fit}_{m:g}"] = interp_with_sem(x, y, e, m)
    exp = final.dropna(subset=["Experimental OC (molal)"])
    d["exp"] = {m: float(np.interp(m, exp.Molality, exp["Experimental OC (molal)"])) for m in M_REF}
    d["ok_pressure_top"] = float(final.dropna(subset=["Osmotic Pressure"]).Molality.max())
    return d


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--name", default="k_scan_180")
    p.add_argument("--baseline", type=float, help="k used for the k / baseline row (default: the second-lowest k = the clone's own)")
    p.add_argument("runs_spec", nargs="+", help="FOLDER|origin of k")
    a = p.parse_args(argv)
    cols = [collect(a.runs, *spec.split("|", 1)) for spec in a.runs_spec]
    cols.sort(key=lambda c: (c["k"], c["pairs"]))
    base = a.baseline or sorted({round(c["k"], 4) for c in cols})[len(cols) // 2 if len(cols) > 2 else 0]
    pm = lambda v: ("n/a (beyond data)" if v is None else
                    f"{v[0]:.3f} ± {v[1]:.3f}" + ("  (unphysical: fit failed)" if not 0.8 < v[0] < 1.4 else ""))

    rows = []
    sec = lambda t: rows.append((f"**{t}**", [""] * len(cols)))
    one = lambda k, v: rows.append((k, [v] + [""] * (len(cols) - 1)))
    each = lambda k, f: rows.append((k, [f(c) for c in cols]))
    c0 = cols[0]
    sec("Setup (identical in all runs)")
    one("System", "NaCl in TIP3P, Sage 2.3.0 ions (openff-2.3.0), 298.15 K, 1.01325 bar reservoir, zero surface tension")
    one("Box", f"4.8 x 4.8 x {c0['lz']:g} nm (Lz fixed, XY barostat); restraint centre z0 = 9 nm; Lz and the ion slab width differ only where listed below")
    n, e, pr, fr, dt = c0["prot"]
    one("Protocol", f"NVT {n:g} ps, NPT {e:g} ns, production {pr:g} ns, {fr} saved frames, {dt:g} fs step")
    one("Replicates", f"{c0['reps']} (r0-r{c0['reps'] - 1})")
    one("Analysis", f"2 alpha terms, dz 0.05 nm, A = {c0['A']:.4f} M^-1/2, {c0['nboot']} bootstraps; weighted and maximum-likelihood fits; "
                    f"kappa_eff = {c0['kappa']:.3g} bar^-1 (TIP3P pure water)")
    sec("Composition and structure (from the replicate records)")
    each("Water molecules", lambda c: str(c["waters"]))
    each("Na+ ions", lambda c: str(c["na"]))
    each("Cl- ions", lambda c: str(c["cl"]))
    each("Total atoms", lambda c: str(c["atoms"]))
    each("Ion slab width delta_z (nm)", lambda c: f"{c['slab']:g}")
    each("Barostat pressure (bar)", lambda c: f"{c['barostat']:.2f}")
    each("Starting structure (suffix)", lambda c: f"structures/nacl_35m_{c['suffix']}r<rep>.pdb")
    sec("What differs: k")
    each("k (kJ/mol/nm²)", lambda c: f"{c['k']:.4g}")
    each("Origin of k", lambda c: c["origin"])
    each("k / baseline", lambda c: f"{c['k'] / base:.3g}×")
    each("Run folder", lambda c: c["folder"])
    sec("Measured outcome (per run)")
    each("Mean Lx = Ly (nm), ± sd over replicates", lambda c: f"{c['lxy'][0]:.3f} ± {c['lxy'][1]:.4f}")
    each("Peak molality at z = 0 (mol/kg) ± SEM", lambda c: f"{c['peak'][0]:.2f} ± {c['peak'][1]:.2f}")
    each("Reservoir water density (g/cm³)", lambda c: f"{c['rho'][0]:.4f} ± {c['rho'][1]:.4f}")
    sec("Osmotic coefficient, molal description (± replicate SEM of the fit curve)")
    for fit, nm in (("weighted", "weighted"), ("maximum_likelihood", "ML")):
        each(f"Highest molality reached, {nm} (mol/kg)", lambda c, f=fit: f"{c[f + '_top']:.2f}")
        for m in M_REF:
            each(f"φ at {m:g} mol/kg, {nm}", lambda c, f=fit, m=m: pm(c[f"{f}_{m:g}"]))
        each(f"Mean SEM of φ over the curve, {nm}", lambda c, f=fit: f"{c[f + '_msem']:.4f}")
    each("Hamer & Wu φ at " + " / ".join(f"{m:g}" for m in M_REF) + " mol/kg",
         lambda c: " / ".join(f"{c['exp'][m]:.3f}" for m in M_REF))

    out = Path(a.runs) / "analysis" / "HP" / f"comparison_{a.name}"
    out.mkdir(parents=True, exist_ok=True)
    hdr = ["Item"] + [f"k = {c['k']:.4g}" + (" (own design)" if c["pairs"] != cols[0]["pairs"] and c["folder"].endswith("180") else "") for c in cols]
    with open(out / "k_setup_table.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        for k_, v in rows:
            w.writerow([k_.replace("*", "")] + v)
    singles = {r[0] for r in rows if all(x == "" for x in r[1][1:]) and r[1][0] != ""}
    with open(out / "k_setup_table.md", "w") as fh:
        fh.write("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n")
        for k_, v in rows:
            fh.write(f"| {k_} | " + " | ".join(v) + " |\n")
    print((out / "k_setup_table.md").read_text())


if __name__ == "__main__":
    main()
