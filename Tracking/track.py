#!/usr/bin/env python3
"""
Experiment tracker: compares the plan (Config/experiments.csv) with what the replicate records say.

    python Tracking/track.py --runs <folder that holds the run folders>
    python Tracking/track.py --commands <experiment>        # print the sbatch commands for one experiment

Writes <runs>/tracking/experiments.csv (one row per experiment and concentration), replicates.csv
(one row per replicate) and summary.md. These files are REGENERATED every time: do not edit them.
Edit the plan instead (its notes and checked_by_user columns are copied into the tables).

Nothing here is typed in by hand except the plan: run facts come from each replicate's record,
analysis and archive status from record_results.py.
"""
import argparse
import csv
import io
import json
import math
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "Simulate"))

import osmotic_dispatch as dispatch   # noqa: E402  (file naming and salt data loading)
import records                        # noqa: E402
import replicate_status               # noqa: E402

DEFAULT_PLAN = REPO / "Config" / "experiments.csv"
STATUSES = ["Pending", "Queued", "Running", "Needs attention", "To analyze", "Analyzed", "Done"]
M_WATER_KG_PER_MOL = 0.01801528
# {tracker column: name in a pure-water replicate's measurements}
WATER_COLUMNS = {"water_density_g_cm3": "density_g_cm3", "water_compressibility_per_bar": "compressibility_per_bar",
                 "water_dielectric": "dielectric", "water_A_molar": "A_molar", "water_A_molal": "A_molal"}


# =========================
# Plan
# =========================
def read_plan(path) -> list:
    with open(path, newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("experiment", "").strip()]
    names = [r["experiment"] for r in rows]
    if len(set(names)) != len(names):
        raise SystemExit(f"{path}: experiment names must be unique")
    return rows


def salt_data_file(row, molality) -> str:
    """The plan's salt data path for one molality: {mi} is replaced by the file-name key (3.5 -> 35, 0.1 -> 01).

    The setup designs one molality per salt data file, so a series of molalities has one file each."""
    return row["salt_data"].replace("{mi}", dispatch.format_molality(molality))


def k_from_plan(row, entry=None):
    """The restraint k to use. The plan's k cell is empty (take it from the salt data), a number, or xFACTOR
    (FACTOR times the salt data's own k, for k scans). None if it cannot be known yet."""
    cell = row["k"].strip()
    if cell[:1] in ("x", "X"):
        factor = float(cell[1:])
        if entry is None:
            return None
        return factor * (entry.k_HP if row["restraint"] == "HP" else entry.k_FBP_wall)
    return float(cell) if cell else None


def barostat_from_salt_data(box, restraint):
    """The barostat pressure (bar) the setup designed for this restraint, or None (the dispatcher's default)."""
    value = box.get(f"barostat_bar_{restraint}")
    return None if value is None else round(float(value), 4)


def barostat_for(row, box):
    """The barostat pressure (bar) for a plan row: its barostat_bar cell if filled in, otherwise the one the setup
    designed (None: the dispatcher's default)."""
    cell = (row.get("barostat_bar") or "").strip()
    return float(cell) if cell else barostat_from_salt_data(box, row["restraint"])        # a typed value is kept exactly


def planned_replicates(row, runs_root):
    """Yield one dict per planned replicate, with the values expected from the salt data file."""
    salt = row["salt"].split()
    for molality in map(float, row["molalities"].split()):
        expected, problem = {}, ""
        plan_file = salt_data_file(row, molality)
        salt_data_path = Path(runs_root) / plan_file
        data = dispatch.load_salt_data(salt_data_path) if plan_file and salt_data_path.is_file() else None
        k = k_from_plan(row)
        if data is None:
            problem = f"salt data file {plan_file or '(not set)'} not found: build the box first (Setup/box_setup.py)"
        else:
            box = data.BOX
            expected = dict(box_nominal_nm=f"{box['lx']}x{box['ly']}x{box['lz']}",
                            area_nominal_nm2=box["area"], water_planned=box["n_water"],
                            pressure_bar=barostat_for(row, box))
            try:
                entry = data.lookup("".join(salt), molality)
            except KeyError:
                problem = f"no {''.join(salt)} {molality} mol/kg row in {plan_file}"
            else:
                k = k_from_plan(row, entry)
                if k is None:
                    k = entry.k_HP if row["restraint"] == "HP" else entry.k_FBP_wall
                expected.update(ion_pairs=entry.num_particles,
                                delta_z_nm=entry.delta_z_FBP if row["restraint"] == "FBP" else "")
        mi = dispatch.format_molality(molality)
        for index in range(int(row["replicates"])):
            name = f"{mi}m_{dispatch.k_to_tag(k)}_r{index}" if k is not None else f"{mi}m_k?_r{index}"
            yield dict(plan=row, molality=molality, mi=mi, index=index, name=name, k=k,
                       expected=expected, problem=problem, salt_data=plan_file)


# =========================
# Queue
# =========================
def read_queue(run=subprocess.run):
    """Jobs of this user as (name, array task id or None, state); None if squeue is not available."""
    try:
        result = run(["squeue", "-h", "-r", "-u", os.environ.get("USER", ""), "-o", "%j|%K|%T"],
                     capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    jobs = []
    for line in result.stdout.splitlines():
        name, task, state = line.split("|")
        jobs.append((name, int(task) if task.isdigit() else None, state))
    return jobs


def job_name(run_folder, mi) -> str:
    return f"{run_folder}.{mi}m"


# =========================
# Analysis and archive
# =========================
def production_hash(record):
    for name, stage in record.data["stages"].items():
        if name.startswith("prod_sim"):
            return stage["final_state_sha256"]
    return None


def analyses_for(wdir) -> list:
    folder = Path(wdir) / "analysis_records"
    found = [records.read_json(p) for p in sorted(folder.glob("*.json"))] if folder.is_dir() else []
    return sorted(found, key=lambda a: a["recorded"])


def analysis_status(record, analyses):
    """(latest analysis of THIS production run or None, whether only outdated analyses exist)."""
    current, outdated = None, False
    for entry in analyses:
        if record.name in entry["replicates"]:
            if entry["replicates"][record.name]["production_sha256"] == production_hash(record):
                current = entry
            else:
                outdated = True
    return current, outdated and current is None


def archive_of(record):
    path = record.dir / "archive.json"
    if path.exists():
        entry = records.read_json(path)
        if entry["production_sha256"] == production_hash(record):
            return entry
    return None


# =========================
# One replicate
# =========================
def mismatch_with_plan(record, item) -> str:
    settings, plan = record.data["settings"] or {}, item["plan"]
    provenance = record.data.get("provenance") or {}
    checks = [("restraint", settings.get("restraint_type"), plan["restraint"]),
              ("salt", " ".join(settings.get("salt", [])), plan["salt"]),
              ("pdb_suffix", settings.get("pdb_suffix"), plan["pdb_suffix"])]
    if provenance:
        checks.append(("salt_data", provenance.get("salt_data"), Path(item["salt_data"]).name))
    found = [f"{key}: run {got!r}, plan {want!r}" for key, got, want in checks if settings and got != want]
    if settings and item["k"] is not None and not math.isclose(settings["k"], item["k"], rel_tol=1e-6):
        found.append(f"k: run {settings['k']}, plan {item['k']}")
    wanted = item["expected"].get("pressure_bar")
    if settings and wanted is not None and not math.isclose(settings["pressure_bar"], wanted, abs_tol=1e-3):
        found.append(f"barostat pressure: run {settings['pressure_bar']} bar, setup {wanted} bar")
    return "; ".join(found)


def replicate_row(record, wdir, analyses) -> dict:
    """Everything known about a replicate that has a record."""
    data = record.data
    settings = data["settings"] or {}
    provenance = data.get("provenance") or {}
    composition = data.get("composition") or {}
    measured = data.get("measurements") or {}
    stage = list(data["stages"].values())[-1] if data["stages"] else {}
    status, detail = replicate_status.describe(record)
    analysis, outdated = analysis_status(record, analyses)
    archive = archive_of(record)

    if status == "RUNNING":
        state, note = "Running", detail
    elif status.startswith("LOCKED"):
        state, note = "Running", f"lock state cannot be checked from here ({detail})"
    elif status == "COMPLETE" and data["exported"]:
        if analysis is None:
            state, note = "To analyze", "analysis is outdated: this run was redone" if outdated else ""
        else:
            state, note = ("Done" if archive else "Analyzed"), ""
        if not measured:
            note = (note + " area/reservoir density not measured: rerun the same command").strip()
    else:
        state, note = "Needs attention", f"{status}. {detail}".strip()

    n_water, pairs = composition.get("n_water"), composition.get("n_ion_pairs")
    row = dict(
        status=state, detail=note,
        method=settings.get("restraint_type", ""), salt=" ".join(settings.get("salt", [])),
        molality_target=settings.get("molality", ""),
        ion_pairs=pairs if pairs is not None else "", waters=n_water if n_water is not None else "",
        molality_whole_box=pairs / (n_water * M_WATER_KG_PER_MOL) if pairs and n_water else "",
        k=settings.get("k", ""),
        delta_z_nm=settings.get("delta_z_nm", "") if settings.get("restraint_type") == "FBP" else "",
        box_nominal_nm="x".join(str(v) for v in provenance.get("nominal_box_nm", [])),
        prod_area_mean_nm2=measured.get("area_mean_nm2", ""),
        prod_area_std_nm2=measured.get("area_std_nm2", ""),
        reservoir_density_g_cm3=measured.get("reservoir_density_g_cm3", ""),
        reservoir_ions_mean=measured.get("reservoir_ions_mean", ""),
        force_fields=" + ".join(provenance.get("force_fields", [])), water_model=settings.get("water", ""),
        salt_data=provenance.get("salt_data", ""), pdb=provenance.get("pdb", ""),
        temperature_K=settings.get("temperature_K", ""), pressure_bar=settings.get("pressure_bar", ""),
        nvt_ps=settings.get("equil_nvt_ps", ""), npt_ns=settings.get("equil_npt_ns", ""),
        prod_ns=settings.get("prod_ns", ""),
        openmm=provenance.get("versions", {}).get("openmm", ""),
        polymerist=provenance.get("versions", {}).get("polymerist", ""),
        code=(stage.get("code") or {}).get("code_sha256", ""),
        git_commit=(stage.get("code") or {}).get("git_commit") or "",
        gpu=stage.get("device") or "", job=stage.get("job", ""),
        completed=(data["complete"] or {}).get("time", ""),
        run_dir=str(wdir),
        analysis_date=analysis["recorded"] if analysis else "",
        analysis_script=analysis["script"] if analysis else "",
        analysis_dir=(analysis.get("output_dir") or "") if analysis else "",
        archived=archive["recorded"] if archive else "",
        archive_location=archive["location"] if archive else "",
    )
    if settings.get("restraint_type") == "pure_water":
        row.update(method="pure water")
        row.update({column: measured.get(key, "") for column, key in WATER_COLUMNS.items()})
        if not measured and state in ("To analyze", "Analyzed", "Done"):
            row["detail"] = "water properties not computed: rerun the same command"
    if analysis:
        values = dict(analysis.get("results", {}))
        values.update(analysis.get("per_replicate", {}).get(record.name, {}))
        row.update({f"analysis_{key}": value for key, value in values.items()})
    return row


# =========================
# Whole table
# =========================
def collect(plan_rows, runs_root, queue) -> list:
    runs_root = Path(runs_root)
    rows, claimed, cache = [], set(), {}
    for plan_row in plan_rows:
        wdir = runs_root / plan_row["run_folder"]
        analyses = cache.setdefault(wdir, analyses_for(wdir))
        for item in planned_replicates(plan_row, runs_root):
            base = dict(experiment=plan_row["experiment"], priority=plan_row["priority"],
                        run_folder=plan_row["run_folder"], replicate=item["name"], replicate_index=item["index"],
                        confirmed=plan_row["confirmed"], checked_by_user=plan_row.get("checked_by_user", ""),
                        notes=plan_row.get("notes", ""))
            queued = [state for name, task, state in (queue or [])
                      if name == job_name(plan_row["run_folder"], item["mi"]) and task == item["index"]]
            if (wdir / records.RECORDS_DIR / item["name"]).is_dir():
                claimed.add((wdir, item["name"]))
                record = records.ReplicateRecord(wdir, item["name"])
                row = replicate_row(record, wdir, analyses)
                mismatch = mismatch_with_plan(record, item)
                if mismatch:
                    row.update(status="Needs attention", detail=f"does not match the plan: {mismatch}")
                elif queued and row["status"] == "Needs attention":
                    row.update(status="Queued", detail=f"job {queued[0].lower()}; before that: {row['detail']}")
            else:
                expected = item["expected"]
                row = dict(status="Queued" if queued else "Pending",
                           detail=f"job {queued[0].lower()}" if queued else item["problem"],
                           method=plan_row["restraint"], salt=plan_row["salt"], molality_target=item["molality"],
                           ion_pairs=expected.get("ion_pairs", ""), waters=expected.get("water_planned", ""),
                           k=item["k"] if item["k"] is not None else "",
                           delta_z_nm=expected.get("delta_z_nm", ""),
                           box_nominal_nm=expected.get("box_nominal_nm", ""),
                           force_fields=plan_row["force_fields"].replace(" ", " + "),
                           water_model=plan_row["water"], salt_data=Path(item["salt_data"]).name,
                           run_dir=str(wdir))
            rows.append({**base, **row})

    for records_dir in sorted(runs_root.glob(f"*/{records.RECORDS_DIR}")):
        wdir = records_dir.parent
        analyses = cache.setdefault(wdir, analyses_for(wdir))
        for folder in sorted(p for p in records_dir.iterdir() if p.is_dir()):
            if (wdir, folder.name) not in claimed:
                record = records.ReplicateRecord(wdir, folder.name)
                row = replicate_row(record, wdir, analyses)
                experiment = "pure water" if row["method"] == "pure water" else "(not in plan)"
                rows.append(dict(experiment=experiment, priority="", run_folder=wdir.name,
                                 replicate=folder.name, replicate_index=folder.name.rsplit("_r", 1)[-1],
                                 confirmed="", checked_by_user="", notes="", **row))
    return rows


def _mean_sem(values):
    values = [float(v) for v in values if v != ""]
    if not values:
        return "", ""
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, ""
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, math.sqrt(variance / len(values))


def summarize(rows) -> list:
    """One row per experiment, run folder and concentration. Averages use finished replicates only."""
    groups = {}
    for row in rows:
        k = row.get("k", "")
        key = (row["experiment"], row["run_folder"], row.get("molality_target", ""),
               round(float(k), 4) if k != "" else "")
        groups.setdefault(key, []).append(row)

    def combined(members, column):
        found = sorted({str(m.get(column, "")) for m in members} - {""})
        return " | ".join(found)

    table = []
    for (experiment, folder, molality, _), members in groups.items():
        finished = [m for m in members if m["status"] in ("To analyze", "Analyzed", "Done")]
        area, area_sem = _mean_sem([m.get("prod_area_mean_nm2", "") for m in finished])
        density, density_sem = _mean_sem([m.get("reservoir_density_g_cm3", "") for m in finished])
        ions, _ = _mean_sem([m.get("reservoir_ions_mean", "") for m in finished])
        out = dict(experiment=experiment, run_folder=folder, priority=members[0]["priority"],
                   confirmed=members[0]["confirmed"], molality_target=molality,
                   replicates=len(members), finished=len(finished))
        out.update({s: sum(m["status"] == s for m in members) for s in STATUSES})
        for column in ("method", "salt", "ion_pairs", "waters", "molality_whole_box", "k", "delta_z_nm",
                       "box_nominal_nm"):
            out[column] = combined(members, column)
        out.update(prod_area_mean_nm2=area, prod_area_sem_nm2=area_sem,
                   reservoir_density_g_cm3=density, reservoir_density_sem=density_sem,
                   reservoir_ions_mean=ions)
        for column in ("force_fields", "water_model", "salt_data", "temperature_K", "pressure_bar", "nvt_ps",
                       "npt_ns", "prod_ns", "openmm", "polymerist", "code", "git_commit", "run_dir",
                       "analysis_date", "analysis_script", "analysis_dir"):
            out[column] = combined(members, column)
        for column in WATER_COLUMNS:
            if any(column in m for m in members):
                out[column], out[f"{column}_sem"] = _mean_sem([m.get(column, "") for m in finished])
        for column in sorted({c for m in members for c in m if c.startswith("analysis_")} - set(out)):
            out[column] = combined(members, column)
        out["checked_by_user"] = members[0]["checked_by_user"]
        out["notes"] = members[0]["notes"]
        table.append(out)
    return table


def to_csv(rows) -> str:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, columns, restval="", lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})
    return buffer.getvalue()


def to_markdown(table, rows, queue) -> str:
    lines = [f"# Experiment status ({records.now()})", ""]
    if queue is None:
        lines += ["**The Slurm queue could not be read here:** queued jobs show as Pending.", ""]
    lines += ["| Experiment | m | " + " | ".join(STATUSES) + " |", "|---|---|" + "---|" * len(STATUSES)]
    for row in table:
        lines.append(f"| {row['experiment']}{'' if row['confirmed'] != 'no' else ' (unconfirmed)'} | "
                     f"{row['molality_target']} | " + " | ".join(str(row[s] or "") for s in STATUSES) + " |")
    attention = [r for r in rows if r["status"] == "Needs attention"]
    if attention:
        lines += ["", "## Needs attention", ""]
        lines += [f"- {r['experiment']} `{r['replicate']}`: {r['detail']}" for r in attention]
    return "\n".join(lines) + "\n"


def _write_atomic(path, text):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def refresh(runs_root, plan=DEFAULT_PLAN, queue="read"):
    """Regenerate the tables. Safe to call from several jobs: each rebuilds everything from the records."""
    queue = read_queue() if queue == "read" else queue
    rows = collect(read_plan(plan), runs_root, queue)
    table = summarize(rows)
    out = Path(runs_root) / "tracking"
    out.mkdir(exist_ok=True)
    _write_atomic(out / "replicates.csv", to_csv(rows))
    _write_atomic(out / "experiments.csv", to_csv(table))
    _write_atomic(out / "summary.md", to_markdown(table, rows, queue))
    return rows, table


# =========================
# Submit commands
# =========================
# every sbatch command we print carries these (CU Boulder preemptable nodes)
SLURM_FLAGS = "--partition=blanca-shirts,blanca --qos=preemptable"


def submit_commands(row, repo="$REPO", runs_root=None) -> list:
    """The sbatch commands for one experiment. With runs_root, the salt data files must exist (box built)."""
    if row["confirmed"] != "yes":
        raise SystemExit(f"{row['experiment']} is not confirmed in the plan (confirmed={row['confirmed']!r}). "
                         f"Notes: {row.get('notes', '')}")
    commands = []
    for molality in map(float, row["molalities"].split()):
        mi = dispatch.format_molality(molality)
        plan_file = salt_data_file(row, molality)
        k = row["k"].strip()
        if runs_root is not None:
            path = Path(runs_root) / plan_file
            if not path.is_file():
                raise SystemExit(f"{plan_file} not found in {runs_root}: build the box first (Setup/box_setup.py)")
            if k[:1] in ("x", "X"):
                value = k_from_plan(row, dispatch.load_salt_data(path).lookup("".join(row["salt"].split()), molality))
                k = f"{value:.10g}"
        elif k[:1] in ("x", "X"):
            raise SystemExit(f"{row['experiment']}: k is {k!r} times the salt data's k; give --runs so it can be read")
        pressure = None
        if runs_root is not None:
            pressure = barostat_for(row, dispatch.load_salt_data(Path(runs_root) / plan_file).BOX)
        parts = [f"sbatch {SLURM_FLAGS} --job-name={job_name(row['run_folder'], mi)} --array=0-{int(row['replicates']) - 1}",
                 f"{repo}/Simulate/slurm/run_dispatch.sbatch -n {row['run_folder']}",
                 f"-s {row['salt']} -ci {row['centers']} -w {row['water']} -m {molality:g} -r {row['restraint']}",
                 f"-ff {row['force_fields']} --salt_data {plan_file}"]
        if row["pdb_suffix"]:
            parts.append(f"--pdb_suffix {row['pdb_suffix']}")
        if k:
            parts.append(f"-k {k}")
        if pressure is not None:
            parts.append(f"--pressure_bar {pressure}")
        commands.append(" ".join(parts))
    return commands


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, help="folder that holds the run folders and structures/ (default for --commands: the current folder)")
    parser.add_argument("--plan", type=Path, default=DEFAULT_PLAN)
    parser.add_argument("--commands", metavar="EXPERIMENT", help="print sbatch commands; submits nothing")
    args = parser.parse_args(argv)
    if args.commands:
        rows = {r["experiment"]: r for r in read_plan(args.plan)}
        if args.commands not in rows:
            raise SystemExit(f"unknown experiment; the plan has: {', '.join(rows)}")
        print("\n".join(submit_commands(rows[args.commands], runs_root=args.runs or Path.cwd())))
        return
    if args.runs is None:
        parser.error("--runs is required")
    rows, table = refresh(args.runs.resolve(), args.plan)
    print((args.runs.resolve() / "tracking" / "summary.md").read_text())
    print(f"Full tables: {args.runs.resolve() / 'tracking'}")


if __name__ == "__main__":
    main()
