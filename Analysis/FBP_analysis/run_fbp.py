#!/usr/bin/env python3
"""
Run the FBP analysis on a run folder, every molality and every replicate in it, taking the inputs from the
saved replicate records (the counterpart of Analysis/HP_analysis/run_hp.py).

    python Analysis/FBP_analysis/run_fbp.py --runs <runs folder> --folder FBP_NaCl_TIP3P_144

  from the replicate records   salt, centre ions, molality, k, replicate list, salt data file (checksum verified)
  from the run folder          result_files/<ktag>_<mi>m/  (trajectories and wall forces)

Output: <runs>/analysis/FBP/<folder>/<ktag>_<mi>m/   (one folder per molality: results_<mi>m.json, final_results_<mi>m.json,
ocs.png, ops.png, concprof_*.png, run log). The salt data file holds ONE molality, so molalities are analysed one
after the other (or one per job-array task, see below); an error in one does not stop the others.

    --molalities 0.5 3.5     only these (default: every molality that has records in the folder)
    --no_profiles            skip the concentration profiles (much faster)
    --vw_hp_dir <dir>        use V_w from <dir>/thermo_curves_<salt>_<mi>m.npz when that file exists (an HP analysis
                             of the same molality); otherwise pure simulated water is used, with a warning

In a job array (Analysis/slurm/run_fbp_analysis.sbatch) the task id selects one molality of the sorted list
(0 = lowest) when --molalities is not given.

Replicates that are not complete and exported are an error for that molality (nothing is analysed from a part-run).
Needs pymbar and MDAnalysis (the polymerist-osmocoeff environment has both).
"""
import argparse
import datetime
import json
import os
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "Simulate"))

import records  # noqa: E402

SHARED = ["restraint_type", "salt", "centerion", "water", "molality", "n_pairs", "k", "z_center_nm", "lz_nm",
          "delta_z_nm", "temperature_K", "pressure_bar"]


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def read_records(wdir):
    paths = sorted((wdir / "run_records").glob("*/record.json"))
    if not paths:
        raise SystemExit(f"no replicate records in {wdir}")
    return {p.parent.name: json.loads(p.read_text()) for p in paths}


def molalities_in(data):
    return sorted({r["settings"]["molality"] for r in data.values()})


def collect_inputs(runs, folder, molality, data):
    """Everything fbp.FBPConfig needs for one molality, checked against the records. Raises SystemExit if not."""
    wdir = runs / folder
    mine = {n: r for n, r in data.items() if abs(r["settings"]["molality"] - molality) < 1e-9}
    unfinished = sorted(n for n, r in mine.items() if not (r["complete"] and r["exported"]))
    if unfinished:
        raise SystemExit(f"{molality} mol/kg: not complete and exported: {unfinished}")
    first = next(iter(mine.values()))
    settings, provenance = first["settings"], first["provenance"]
    if settings["restraint_type"] != "FBP":
        raise SystemExit(f"{folder} is a {settings['restraint_type']} run; this analysis is for FBP")
    for name, r in mine.items():
        differs = [k for k in SHARED if r["settings"].get(k) != settings.get(k)]
        differs += [k for k in ("salt_data_sha256", "force_field_sha256") if r["provenance"][k] != provenance[k]]
        if differs:
            raise SystemExit(f"{molality} mol/kg: {name} differs from the other replicates in {differs}")
    # the replicate name ends in _r<N>; the analysis reads replicates 0..N-1
    indices = sorted(int(n.rsplit("_r", 1)[1]) for n in mine)
    if indices != list(range(len(indices))):
        raise SystemExit(f"{molality} mol/kg: replicate indices must be 0..N-1, found {indices}")

    salt_data = runs / "structures" / provenance["salt_data"]
    if not salt_data.is_file():
        raise SystemExit(f"{salt_data} not found")
    if records.sha256(salt_data) != provenance["salt_data_sha256"]:
        raise SystemExit(f"{salt_data} is not the file the simulations used (checksum differs)")

    import FBP_analysis_replicates as fbp
    mi = fbp.mol_keys(molality)[0]
    results_dir = wdir / "result_files" / f"{fbp.k_tag(settings['k'])}_{mi}m"
    if not results_dir.is_dir():
        raise SystemExit(f"{results_dir} not found")
    missing = [f"md{mi}m_r{i}.{ext}" for i in indices for ext in ("pdb", "xtc")
               if not (results_dir / f"md{mi}m_r{i}.{ext}").is_file()]
    if missing:
        raise SystemExit(f"{molality} mol/kg: missing in {results_dir.name}: {missing}")
    return dict(settings=settings, provenance=provenance, salt_data=salt_data, mi=mi, n=len(indices),
                results_dir=str(wdir / "result_files" / "{ktag}_{mi}m"))


def analyse(runs, folder, molality, data, out_dir, profiles, vw_dir):
    import FBP_analysis_replicates as fbp
    inputs = collect_inputs(runs, folder, molality, data)
    s = inputs["settings"]
    ion1, ion2 = s["salt"]
    center1, center2 = s["centerion"]
    vw = None
    if vw_dir is not None:
        candidate = Path(vw_dir) / f"thermo_curves_{ion1}{ion2}_{inputs['mi']}m.npz"
        vw = str(candidate) if candidate.is_file() else None
        if vw is None:
            print(f"  no {candidate.name} in {vw_dir}: using pure simulated water for V_w")
    cfg = fbp.FBPConfig(
        salt_data_path=str(inputs["salt_data"]), results_dir=inputs["results_dir"],
        ion1=ion1, ion2=ion2, center_atom1=center1, center_atom2=center2,
        k=s["k"], molalities=[molality], N_replicates=inputs["n"], water=s["water"],
        ff_used=" + ".join(inputs["provenance"]["force_fields"]),
        profiles=profiles, out_dir=str(out_dir), vw_hp_curves=vw)
    log_dir = Path(out_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"run_log_{fbp.k_tag(s['k'])}_{inputs['mi']}m_{stamp}.txt"
    stdout, stderr = sys.stdout, sys.stderr
    with open(log_path, "w") as log:
        sys.stdout, sys.stderr = _Tee(stdout, log), _Tee(stderr, log)
        try:
            print(f"folder {folder}, {molality} mol/kg, {inputs['n']} replicates, k = {s['k']}")
            fbp.run(cfg)
        finally:
            sys.stdout, sys.stderr = stdout, stderr
    return log_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--folder", required=True)
    parser.add_argument("--molalities", type=float, nargs="+")
    parser.add_argument("--no_profiles", action="store_true")
    parser.add_argument("--vw_hp_dir", type=Path)
    parser.add_argument("--out", type=Path, help="default: <runs>/analysis/FBP/<folder>")
    args = parser.parse_args(argv)
    runs = args.runs.resolve()
    out = (args.out or runs / "analysis" / "FBP" / args.folder).resolve()
    data = read_records(runs / args.folder)
    found = molalities_in(data)
    if args.molalities:
        wanted = args.molalities
    elif os.environ.get("SLURM_ARRAY_TASK_ID") not in (None, ""):
        task = int(os.environ["SLURM_ARRAY_TASK_ID"])
        if task >= len(found):
            raise SystemExit(f"array task {task} but only {len(found)} molalities: {found}")
        wanted = [found[task]]
        print(f"array task {task}: {wanted[0]} mol/kg")
    else:
        wanted = found
    unknown = [m for m in wanted if not any(abs(m - f) < 1e-9 for f in found)]
    if unknown:
        raise SystemExit(f"no records for {unknown} mol/kg in {args.folder}; found {found}")

    failed = []
    for molality in wanted:
        print(f"\n===== {args.folder}: {molality} mol/kg =====", flush=True)
        try:
            log = analyse(runs, args.folder, molality, data, out, not args.no_profiles, args.vw_hp_dir)
            print(f"log: {log}")
        except SystemExit as error:
            print(f"!! {molality} mol/kg skipped: {error}")
            failed.append(molality)
        except Exception:                                   # keep going; the others are independent
            traceback.print_exc()
            failed.append(molality)
    print(f"\nanalysed: {[m for m in wanted if m not in failed]}   failed or skipped: {failed}")
    print(f"results in {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
