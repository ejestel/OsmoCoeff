#!/usr/bin/env python3
"""
Checks the setup against finished runs: the limits of Setup/SETUP_DECISIONS.md, section 7.

    python Setup/check_boxes.py --runs <runs folder> --hp HP_NaCl_TIP3P_144 --fbp FBP_NaCl_TIP3P_144 --jobs 8

Reads the replicate records and the exported trajectories of one HP and one FBP run folder (same box, salt and
molality), measures every replicate the same way, and prints a pass/fail table (also saved in
<runs>/analysis/setup_checks/). The exit status is 1 if any check fails.

Measurements (all production frames; water counted at its oxygen; distances from the centre z0, wrapped):
  HP centre      molality in |z| < 0.2 nm
  FBP flat       molality in |z| < wall half-width - 0.5 nm
  salt, ends     mean salt molarity in the outer 1 nm at each end (|z| >= Lz/2 - 1 nm)
  water density  mean mass density of the outer 1 nm at each end, from the replicate record
  drift          molality of the second half of production minus the first half (same region as above)
  area           mean box area against the setup's prediction (the design record)
The expected water-end density is pure water at 1.01325 bar plus the density the salt found there adds
((M_salt - rho_water V_salt) c / 1000).
"""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import box_setup  # noqa: E402

LIMITS = dict(molality_abs=0.05, density_abs=0.0005, salt_mM_max=10.0, drift_sem=2.0, area_rel=0.01)
M_WATER_KG = 0.01801528
NA = 6.02214076e23
CENTRE_HALF_WIDTH_NM = 0.2
CORE_MARGIN_NM = 0.5
SLAB_NM = 1.0


# ---------------------------------------------------------------------------
# measurement
# ---------------------------------------------------------------------------
def measure(job):
    import mdtraj
    kind, folder, record_path = job
    record = json.loads(record_path.read_text())
    settings, composition = record["settings"], record["composition"]
    if not (record["complete"] and record["exported"]):
        raise SystemExit(f"{record_path.parent.name}: not complete and exported")
    index = int(record_path.parent.name.rsplit("_r", 1)[1])
    xtc = next((folder / "result_files").glob(f"*/md*_r{index}.xtc"))
    pdb = xtc.with_suffix(".pdb")
    top = mdtraj.load_topology(str(pdb))
    ions = [a.index for a in top.atoms if a.residue.name in ("NA", "CL", "CS", "BR", "NH4", "NO3")
            and (a.element.symbol not in ("H", "O"))]
    water = [a.index for a in top.atoms if a.element.symbol == "O" and a.residue.name in ("HOH", "SOL", "WAT")]
    if len(water) != composition["n_water"] or len(ions) != composition["n_ion1"] + composition["n_ion2"]:
        raise SystemExit(f"{xtc.name}: atom selection does not match the record")
    half = CENTRE_HALF_WIDTH_NM if kind == "HP" else settings["delta_z_nm"] - CORE_MARGIN_NM
    z0 = settings["z_center_nm"]
    counts = []                        # per frame: ions and water in the region, salt in the ends, area
    for chunk in mdtraj.iterload(str(xtc), top=str(pdb), chunk=100):
        box = chunk.unitcell_lengths
        lz = box[:, 2:3]
        row = []
        for atoms in (ions, water):
            d = chunk.xyz[:, atoms, 2] - z0
            d -= lz * np.round(d / lz)
            d = np.abs(d)
            row.append((d < half).sum(1))
            if atoms is ions:
                row.append((d >= lz / 2 - SLAB_NM).sum(1))
        row.append(box[:, 0] * box[:, 1])
        counts.append(np.column_stack(row))
    c = np.concatenate(counts)         # columns: ions in region, ions in ends, water in region, area
    n_ions_per_salt = 2
    salt_in = c[:, 0] / n_ions_per_salt

    def molality(frames):
        return float(salt_in[frames].sum() / (c[frames, 2].sum() * M_WATER_KG))

    n = len(c)
    first, second = slice(0, n // 2), slice(n // 2, n)
    ends_mM = float(np.mean(c[:, 1] / n_ions_per_salt / (2 * SLAB_NM * c[:, 3] * 1e-24 * NA)) * 1000)
    return dict(kind=kind, replicate=index, target=settings["molality"], molality=molality(slice(None)),
                drift=molality(second) - molality(first), area=float(c[:, 3].mean()), salt_ends_mM=ends_mM,
                density=record["measurements"]["reservoir_density_g_cm3"],
                barostat_bar=settings["pressure_bar"])


# ---------------------------------------------------------------------------
# evaluation (no files: easy to test)
# ---------------------------------------------------------------------------
def mean_sem(values):
    values = np.asarray(values, float)
    return float(values.mean()), (float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else float("nan"))


def check(name, applies, value, sem, expected, limit_text, passed):
    return dict(check=name, applies_to=applies, value=value, sem=sem, expected=expected, limit=limit_text,
                result="PASS" if passed else "FAIL")


def evaluate(measured, pure_density, salt_volume_cm3, molar_mass, predicted_area, limits=LIMITS):
    """measured: {'HP': [per-replicate dicts], 'FBP': [...]}; predicted_area: {'HP': x, 'FBP': y}."""
    out = []
    for kind, rows in measured.items():
        if not rows:
            continue
        target = rows[0]["target"]
        v, e = mean_sem([r["molality"] for r in rows])
        name = "Concentration at the centre (first 0.2 nm)" if kind == "HP" else "Concentration in the flat region"
        out.append(check(name, kind, v, e, target, f"within {limits['molality_abs']} mol/kg of the target",
                         abs(v - target) <= limits["molality_abs"]))
        v, e = mean_sem([r["drift"] for r in rows])
        out.append(check("Drift (second half - first half)", kind, v, e, 0.0,
                         f"within {limits['drift_sem']:g} standard errors of zero",
                         bool(np.isfinite(e)) and abs(v) <= limits["drift_sem"] * e))
        ends, _ = mean_sem([r["salt_ends_mM"] for r in rows])
        allowance = (molar_mass - pure_density * salt_volume_cm3) * ends / 1000 / 1000   # g/cm3 from c in mM
        v, e = mean_sem([r["density"] for r in rows])
        out.append(check("Water-region density (g/cm^3)", kind, v, e, pure_density + allowance,
                         f"within {limits['density_abs']} of pure water plus the salt there",
                         abs(v - (pure_density + allowance)) <= limits["density_abs"]))
        if kind == "HP":
            v, e = mean_sem([r["salt_ends_mM"] for r in rows])
            out.append(check("Salt in the water regions (mM)", kind, v, e, 0.0,
                             f"below {limits['salt_mM_max']:g} mM", v < limits["salt_mM_max"]))
        v, e = mean_sem([r["area"] for r in rows])
        out.append(check("Box area (nm^2)", kind, v, e, predicted_area[kind],
                         f"within {100 * limits['area_rel']:g}% of the prediction",
                         abs(v / predicted_area[kind] - 1) <= limits["area_rel"]))
    return out


def table(results):
    lines = ["| Check | Applies to | Measured (± SEM) | Expected | Limit | Result |", "|---|---|---|---|---|---|"]
    for r in results:
        digits = 4 if "density" in r["check"].lower() else 3
        lines.append(f"| {r['check']} | {r['applies_to']} | {r['value']:.{digits}f} ± {r['sem']:.{digits}f} | "
                     f"{r['expected']:.{digits}f} | {r['limit']} | **{r['result']}** |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--hp", required=True, help="HP run folder name")
    parser.add_argument("--fbp", required=True, help="FBP run folder name")
    parser.add_argument("--design", type=Path, help="design_*.json of the box (default: found in <runs>/structures)")
    parser.add_argument("--water-summary", type=Path, help="default: <runs>/PURE_WATER_TIP3P/pure_water_summary.json")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)

    jobs, first = [], None
    for kind, name in (("HP", args.hp), ("FBP", args.fbp)):
        folder = args.runs / name
        records = sorted((folder / "run_records").glob("*/record.json"))
        if not records:
            raise SystemExit(f"no replicate records in {folder}")
        first = first or json.loads(records[0].read_text())
        jobs += [(kind, folder, r) for r in records]
    settings, provenance = first["settings"], first["provenance"]
    salt = "".join(settings["salt"])
    box = provenance["nominal_box_nm"]
    tag = "x".join(str(round(10 * v)) for v in box)
    design_path = args.design or args.runs / "structures" / f"design_{tag}_{salt}_{box_setup.molality_key(settings['molality'])}m.json"
    design = json.loads(design_path.read_text())
    summary = args.water_summary or args.runs / "PURE_WATER_TIP3P" / "pure_water_summary.json"
    pure = json.loads(summary.read_text())["properties"]["density_g_cm3"]["mean"]
    molar_mass = box_setup.load_reference().MOLAR_MASS[salt]

    if args.jobs > 1:
        with mp.Pool(args.jobs) as pool:
            rows = pool.map(measure, jobs, chunksize=1)
    else:
        rows = [measure(j) for j in jobs]
    measured = {k: [r for r in rows if r["kind"] == k] for k in ("HP", "FBP")}
    results = evaluate(measured, pure, design["v_salt_cm3_mol"], molar_mass,
                       {k: design["predictions"][k]["area_nm2"] for k in ("HP", "FBP")})
    pressures = {k: sorted({round(r["barostat_bar"], 3) for r in measured[k]}) for k in measured}
    text = (f"# Setup checks: {args.hp} and {args.fbp}\n\n{salt} at {settings['molality']} mol/kg, box {box} nm, "
            f"{len(measured['HP'])} HP and {len(measured['FBP'])} FBP replicates. Design: {design_path.name} "
            f"({design['protocol']}). Barostat used: {pressures}.\n\n{table(results)}\n")
    out = args.out or args.runs / "analysis" / "setup_checks"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.hp}__{args.fbp}.md").write_text(text)
    print(text)
    print(f"saved in {out}")
    return 1 if any(r["result"] == "FAIL" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
