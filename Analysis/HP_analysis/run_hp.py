#!/usr/bin/env python3
"""
Run the HP analysis on one run folder, taking its inputs from the saved records.

    python Analysis/HP_analysis/run_hp.py --runs <runs folder> --folder HP_NaCl_TIP3P_144 --alphas 2

  from the replicate records    salt, molality, k, replicate list, salt data file (checksum verified)
  from the pure water summary   Debye-Hueckel A (molar) and compressibility of the simulated water

Output: <runs>/analysis/HP/<folder>/alpha<N>/  (figures, tables, bootstrap cache, run_inputs.json).
If the job is stopped, running the same command again resumes from the cache.
--record also saves the 2-alpha result at the target molality for the experiment tracker (ignored for other
alpha counts, so one job array can cover all of them).
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "Tracking"))
sys.path.insert(0, str(HERE.parents[1] / "Simulate"))

import records  # noqa: E402

SHARED = ["restraint_type", "salt", "water", "molality", "n_pairs", "k", "z_center_nm", "lz_nm",
          "temperature_K", "pressure_bar"]


def _box_of(salt_data_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("_salt_data_of_run", salt_data_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BOX


def collect_inputs(runs, folder, water_summary):
    """Everything run_analysis needs, checked against the records. Raises if anything is inconsistent."""
    wdir = runs / folder
    paths = sorted((wdir / "run_records").glob("*/record.json"))
    if not paths:
        raise SystemExit(f"no replicate records in {wdir}")
    data = {p.parent.name: json.loads(p.read_text()) for p in paths}
    unfinished = [n for n, r in data.items() if not (r["complete"] and r["exported"])]
    if unfinished:
        raise SystemExit(f"not complete and exported: {unfinished}")
    first = next(iter(data.values()))
    settings, provenance = first["settings"], first["provenance"]
    for name, r in data.items():
        differs = [k for k in SHARED if r["settings"][k] != settings[k]]
        differs += [k for k in ("salt_data_sha256", "force_field_sha256")
                    if r["provenance"][k] != provenance[k]]
        if differs:
            raise SystemExit(f"{name} differs from the other replicates in {differs}")
    if settings["restraint_type"] != "HP":
        raise SystemExit(f"{folder} is a {settings['restraint_type']} run; this analysis is for HP")
    indices = sorted(int(n.rsplit("_r", 1)[1]) for n in data)
    if indices != list(range(len(indices))):
        raise SystemExit(f"replicate indices must be 0..N-1, found {indices}")

    salt_data = runs / "structures" / provenance["salt_data"]
    if records.sha256(salt_data) != provenance["salt_data_sha256"]:
        raise SystemExit(f"{salt_data} is not the file the simulations used (checksum differs)")
    exports = [p for p in (wdir / "result_files").glob("*") if p.is_dir()]
    if len(exports) != 1:
        raise SystemExit(f"expected one results folder in {wdir / 'result_files'}, found {len(exports)}")

    water = json.loads(water_summary.read_text())
    if water["settings"]["water"] != settings["water"]:
        raise SystemExit(f"{water_summary} is for {water['settings']['water']}, run used {settings['water']}")
    if abs(water["settings"]["temperature_K"] - settings["temperature_K"]) > 1e-6:
        raise SystemExit("pure water and run temperatures differ")

    ion1, ion2 = settings["salt"]
    box = _box_of(salt_data)
    check = {}
    designed = box.get("barostat_bar_HP")
    held = (box.get("reservoir_bar") is not None and designed is not None
            and abs(settings["pressure_bar"] - designed) <= 0.05)
    if held:                                          # the run held the water regions at atmospheric pressure
        check = dict(checks="warn", reservoir_density_tol=0.0005,
                     reservoir_density_target=water["properties"]["density_g_cm3"]["mean"])
    return dict(
        wdir=wdir, record_names=sorted(data), target_molality=settings["molality"],
        kwargs=dict(
            salt_data_path=str(salt_data), results_dir=str(exports[0]), ion1=ion1, ion2=ion2,
            molality=settings["molality"], N_replicates=len(indices), water=settings["water"],
            ff_used=" + ".join(provenance["force_fields"]),
            A_molar=water["properties"]["A_molar"]["mean"],
            kappa_eff_per_bar=water["properties"]["compressibility_per_bar"]["mean"],
            k_override=settings["k"], run_pressure_bar=settings["pressure_bar"], **check,
        ),
    )


def target_row(csv_path, molality):
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            if abs(float(row["Molality"]) - molality) < 1e-9:
                return row
    raise RuntimeError(f"no {molality} mol/kg row in {csv_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--folder", required=True)
    parser.add_argument("--alphas", type=int, default=2, choices=[1, 2, 3])
    parser.add_argument("--n_bootstraps", type=int, default=500)
    parser.add_argument("--n_jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
    parser.add_argument("--water_summary", type=Path,
                        help="default: <runs>/PURE_WATER_<water>/pure_water_summary.json")
    parser.add_argument("--out", type=Path, help="default: <runs>/analysis/HP/<folder>/alpha<N>")
    parser.add_argument("--record", action="store_true", help="report to the tracker (applies to 2 alphas only)")
    args = parser.parse_args(argv)
    runs = args.runs.resolve()
    summary = args.water_summary or runs / "PURE_WATER_TIP3P" / "pure_water_summary.json"
    inputs = collect_inputs(runs, args.folder, summary)
    out = (args.out or runs / "analysis" / "HP" / args.folder / f"alpha{args.alphas}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    kwargs = dict(inputs["kwargs"], out_dir=str(out), n_expansion_terms=args.alphas,
                  n_bootstraps=args.n_bootstraps, n_jobs=args.n_jobs)
    records.write_json(out / "run_inputs.json", dict(
        run_analysis=kwargs, replicates=inputs["record_names"], water_summary=str(summary),
        analysis_sha256=records.sha256(HERE / "HP_analysis_replicates_thermo.py"), written=records.now()))
    for key, value in kwargs.items():
        print(f"  {key} = {value}")

    import HP_analysis_replicates_thermo as analysis
    analysis.run_analysis(**kwargs)

    ion1, ion2, molality = kwargs["ion1"], kwargs["ion2"], inputs["target_molality"]
    mi = analysis._format_molality(molality)[0]
    row = target_row(out / f"{ion1}{ion2}_final_results_{mi}m.csv", molality)
    print(f"\nat {molality} mol/kg: {dict(row)}")
    if args.record and args.alphas != 2:
        print(f"not recorded: the tracker takes the 2-alpha result, this run used {args.alphas}")
    elif args.record:
        import record_results

        def number(text):
            return float(text) if text else ""

        record_results.record_analysis(
            inputs["wdir"], inputs["record_names"], script=analysis.__file__, output_dir=out,
            results=dict(
                oc_molal_ml=number(row["Osmotic Coefficient (molal)"]),
                oc_molal_ml_sem=number(row["Osmotic Coefficient SEM (molal)"]),
                replicates_in_molal_sem=number(row["Replicates in molal SEM"]),
                oc_molar_ml=number(row["Osmotic Coefficient (molar)"]),
                oc_molar_ml_sem=number(row["Osmotic Coefficient SEM (molar)"]),
                alphas=args.alphas, n_bootstraps=args.n_bootstraps))
        print("recorded for the tracker")


if __name__ == "__main__":
    main()
