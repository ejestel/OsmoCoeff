#!/usr/bin/env python3
"""
Measure every protocol-comparison run in the same way (the list in README.md, items 1-4).

    python Setup/protocol_comparison/compare_runs.py --runs <runs folder>

Reads result_files/*/md*_r*.xtc, the run records and, for FBP, the production wall-force files.
Writes <runs>/analysis/protocol_comparison/: replicates.csv, summary.csv, summary.md,
profiles.npz and profiles.png. All production frames are used. Errors are SEM over replicates.

Definitions (d = |z - z0|):
  centre          HP: d < 0.5 nm.  FBP: d < wall half-width - 0.5 nm.
  molality        mean of Na and Cl counts / kg of water, both counted in the same region
                  (water at its oxygen), summed over all frames
  FBP flatness    molality of the middle half of the centre region minus that of its outer part
  reservoir       d >= Lz/2 - 1 nm (the outer 1 nm at each end)
  edge salt (mM)  salt molarity within 0.1 nm of d = Lz/2 - 1 nm
  <Pi>            box-average restraint pressure. HP: 2<U>/V. FBP: (2 half-width / Lz) * wall pressure
  reservoir P     barostat pressure - <Pi>
"""
import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

FOLDERS = ["HP_NaCl_TIP3P_144", "HP_NaCl_TIP3P_144_thirds",
           "FBP_NaCl_TIP3P_144", "FBP_NaCl_TIP3P_144_thirds"]
M_WATER_KG = 0.01801528
NA = 6.02214076e23
KJMOL_NM3_TO_BAR = 16.6053907
CORE_MARGIN_NM = 0.5
SLAB_NM = 1.0
EDGE_HALF_WIDTH_NM = 0.1
PROFILE_BIN_NM = 0.2

# (key, label, format)
QUANTITIES = [
    ("centre_molality", "Centre molality (mol/kg)", ".3f"),
    ("centre_second_minus_first", "Centre molality, 2nd half - 1st half", "+.3f"),
    ("fbp_middle_minus_outer", "FBP flatness: middle - outer (mol/kg)", "+.3f"),
    ("area_nm2", "Box area (nm^2)", ".3f"),
    ("reservoir_density", "Reservoir density (g/cm^3)", ".4f"),
    ("reservoir_salt_mM", "Salt in outer 1 nm (mM)", ".1f"),
    ("edge_salt_mM", "Salt where outer 1 nm starts (mM)", ".1f"),
    ("ions_central_third_pct", "Ions within central third (%)", ".1f"),
    ("mean_pi_bar", "<Pi> from the restraint (bar)", ".1f"),
    ("reservoir_pressure_bar", "Reservoir pressure (bar)", ".1f"),
    ("wall_pressure_bar", "FBP wall pressure (bar)", ".1f"),
]
# Written before the runs (README.md), same order as FOLDERS. HP centre molality: the README gives the value
# at z0 (3.34, 3.50) and says the |z| < 0.5 nm average, measured here, is about 0.03 lower.
PREDICTED = {
    "centre_molality": [3.31, 3.47, 3.65, 3.50],
    "area_nm2": [23.92, 23.04, 23.92, 23.04],
    "reservoir_pressure_bar": [-59, -56, -64, -60],
    "reservoir_density": [0.9823, 0.9825, 0.9820, 0.9822],
    "ions_central_third_pct": [76, 81, None, None],
    "edge_salt_mM": [18, 6, None, None],
}


def wall_pressure(path):
    """Mean pressure on the two walls (bar) over a wall-force file."""
    d = np.genfromtxt(path, delimiter=",", names=True)
    force = 0.5 * (d["F_lower_kJ_mol_nm"] + d["F_upper_kJ_mol_nm"])
    return float(np.mean(force / (d["Lx_nm"] * d["Ly_nm"])) * KJMOL_NM3_TO_BAR)


def molality(salt, water):
    return salt / (water * M_WATER_KG)


def measure(job):
    import mdtraj
    folder, record_path = job
    record = json.loads(record_path.read_text())
    settings = record["settings"]
    if not (record["complete"] and record["exported"]):
        raise RuntimeError(f"{record_path}: replicate is not complete and exported")
    name = record_path.parent.name
    index = int(name.rsplit("_r", 1)[1])
    results = folder / "result_files"
    xtcs = list(results.glob(f"*/md*_r{index}.xtc"))
    if len(xtcs) != 1:
        raise RuntimeError(f"{results}: expected one trajectory for replicate {index}, found {len(xtcs)}")
    xtc = xtcs[0]
    topology = mdtraj.load_topology(str(xtc.with_suffix(".pdb")))
    sodium = [a.index for a in topology.atoms if a.residue.name == "NA"]
    chloride = [a.index for a in topology.atoms if a.residue.name == "CL"]
    oxygen = [a.index for a in topology.atoms if a.element.symbol == "O" and a.residue.name not in ("NA", "CL")]
    composition = record["composition"]
    if (len(sodium), len(chloride), len(oxygen)) != (composition["n_ion1"], composition["n_ion2"],
                                                     composition["n_water"]):
        raise RuntimeError(f"{xtc}: atom selection does not match the run record")
    atoms = np.array(sodium + chloride + oxygen)
    n_ions = len(sodium) + len(chloride)

    ds, boxes = [], []
    for chunk in mdtraj.iterload(str(xtc), top=str(xtc.with_suffix(".pdb")), chunk=100):
        lengths = chunk.unitcell_lengths
        dz = chunk.xyz[:, atoms, 2] - settings["z_center_nm"]        # ions first, then water oxygens
        dz -= lengths[:, 2:3] * np.round(dz / lengths[:, 2:3])
        ds.append(np.abs(dz))
        boxes.append(lengths)
    d, box = np.concatenate(ds).astype(float), np.concatenate(boxes).astype(float)
    d_ion, d_water = d[:, :n_ions], d[:, n_ions:]
    area, lz = box[:, 0] * box[:, 1], float(box[:, 2].mean())

    kind, delta, k = settings["restraint_type"], settings["delta_z_nm"], settings["k"]
    half = 0.5 if kind == "HP" else delta - CORE_MARGIN_NM

    def region(low, high, frames=slice(None)):
        salt = 0.5 * np.sum((d_ion[frames] >= low) & (d_ion[frames] < high))
        water = np.sum((d_water[frames] >= low) & (d_water[frames] < high))
        return molality(salt, water)

    def salt_mM(low, high):
        """Mean salt molarity (mM) in both slabs low <= d < high."""
        pairs = 0.5 * np.sum((d_ion >= low) & (d_ion < high), axis=1)
        litres = 2 * (high - low) * area * 1e-24
        return float(np.mean(pairs / NA / litres) * 1000)

    n_frames = len(d)
    out = dict(folder=folder.name, replicate=index, method=kind, frames=n_frames,
               centre_molality=region(0, half),
               centre_second_minus_first=(region(0, half, slice(n_frames // 2, None))
                                          - region(0, half, slice(0, n_frames // 2))),
               area_nm2=float(area.mean()),
               reservoir_density=record["measurements"]["reservoir_density_g_cm3"],
               reservoir_salt_mM=salt_mM(lz / 2 - SLAB_NM, lz / 2 + 1e-3),
               edge_salt_mM=salt_mM(lz / 2 - SLAB_NM - EDGE_HALF_WIDTH_NM,
                                    lz / 2 - SLAB_NM + EDGE_HALF_WIDTH_NM),
               ions_central_third_pct=float(100 * np.mean(d_ion < lz / 6)))
    if kind == "HP":
        energy = 0.5 * k * np.sum(d_ion ** 2, axis=1)                    # kJ/mol
        out["mean_pi_bar"] = float(np.mean(2 * energy / (area * box[:, 2])) * KJMOL_NM3_TO_BAR)
        out["fbp_middle_minus_outer"] = out["wall_pressure_bar"] = np.nan
    else:
        walls = list(results.glob(f"*/md*_r{index}_wallforce.csv"))
        if len(walls) != 1:
            raise RuntimeError(f"{results}: no wall-force file for replicate {index}")
        out["wall_pressure_bar"] = wall_pressure(walls[0])
        out["mean_pi_bar"] = 2 * delta / lz * out["wall_pressure_bar"]
        out["fbp_middle_minus_outer"] = region(0, half / 2) - region(half / 2, half)
    out["reservoir_pressure_bar"] = settings["pressure_bar"] - out["mean_pi_bar"]

    edges = np.linspace(0, lz / 2, int(round(lz / 2 / PROFILE_BIN_NM)) + 1)
    salt = 0.5 * np.histogram(d_ion, edges)[0]
    water = np.histogram(d_water, edges)[0]
    z = 0.5 * (edges[1:] + edges[:-1])
    return out, (folder.name, z, np.divide(salt, water * M_WATER_KG, out=np.full(len(z), np.nan),
                                           where=water > 0))


def mean_sem(values):
    values = np.asarray(values, float)
    sem = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else np.nan
    return float(values.mean()), float(sem)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="default: <runs>/analysis/protocol_comparison")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args(argv)
    out_dir = args.out or args.runs / "analysis" / "protocol_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs = []
    for name in FOLDERS:
        records = sorted((args.runs / name / "run_records").glob("*/record.json"))
        if len(records) != 6:
            raise SystemExit(f"{name}: expected 6 replicate records, found {len(records)}")
        jobs += [(args.runs / name, path) for path in records]
    if args.jobs > 1:
        with mp.Pool(args.jobs) as pool:
            measured = pool.map(measure, jobs, chunksize=1)
    else:
        measured = [measure(job) for job in jobs]
    rows = [m[0] for m in measured]

    with open(out_dir / "replicates.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["folder", "replicate", "method", "frames"]
                                + [q[0] for q in QUANTITIES])
        writer.writeheader()
        writer.writerows(rows)

    summary, lines = [], ["# Protocol comparison: measured", "",
                          "Mean ± SEM over 6 replicates; in brackets the prediction written before the runs.",
             "HP centre predictions are the README z0 values minus the stated 0.03 for the |z| < 0.5 nm average.",
                          "", "| Quantity | " + " | ".join(FOLDERS) + " |",
                          "|---|" + "---|" * len(FOLDERS)]
    for key, label, fmt in QUANTITIES:
        cells = []
        for i, name in enumerate(FOLDERS):
            values = [r[key] for r in rows if r["folder"] == name]
            if np.all(np.isnan(values)):
                cells.append("-")
                continue
            mean, sem = mean_sem(values)
            predicted = PREDICTED.get(key, [None] * 4)[i]
            summary.append(dict(folder=name, quantity=key, mean=mean, sem=sem,
                                predicted="" if predicted is None else predicted))
            digits = fmt.lstrip("+")
            cell = f"{mean:{fmt}} ± {sem:{digits}}"
            cells.append(cell if predicted is None else f"{cell} [{predicted}]")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    with open(out_dir / "summary.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["folder", "quantity", "mean", "sem", "predicted"])
        writer.writeheader()
        writer.writerows(summary)
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    arrays = {}
    for name in FOLDERS:
        z = measured[[r["folder"] for r in rows].index(name)][1][1]
        stack = np.array([m[1][2] for m in measured if m[1][0] == name])
        mean, sem = stack.mean(axis=0), stack.std(axis=0, ddof=1) / np.sqrt(len(stack))
        arrays.update({f"{name}_z": z, f"{name}_mean": mean, f"{name}_sem": sem})
        ax = axes[0 if name.startswith("HP") else 1]
        line, = ax.plot(z, mean, label="thirds" if name.endswith("thirds") else "original")
        ax.fill_between(z, mean - sem, mean + sem, color=line.get_color(), alpha=0.3, lw=0)
    for ax, title in zip(axes, ("HP", "FBP")):
        ax.axhline(3.5, color="0.5", ls=":", lw=1)
        ax.axvline(2.4, color="0.5", ls="--", lw=1)
        ax.set_title(title)
        ax.set_xlabel("distance from centre (nm)")
        ax.legend()
    axes[0].set_ylabel("salt molality (mol/kg)")
    fig.tight_layout()
    fig.savefig(out_dir / "profiles.png", dpi=200)
    np.savez(out_dir / "profiles.npz", **arrays)

    print("\n".join(lines))
    print(f"\nwritten to {out_dir}")


if __name__ == "__main__":
    main()
