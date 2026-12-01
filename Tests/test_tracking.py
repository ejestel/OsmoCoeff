"""The experiment tracker, from a planned replicate to an analyzed and archived one."""
import csv
import shutil
import subprocess
import sys

import pytest

import osmotic_dispatch as dispatch
import records
from conftest import N_PAIRS, N_WATER, ROOT, dispatch_args

sys.path.insert(0, str(ROOT / "Tracking"))
import record_results   # noqa: E402
import track            # noqa: E402

PLAN_HEADER = ("experiment,run_folder,priority,confirmed,restraint,salt,centers,water,force_fields,molalities,"
               "replicates,k,salt_data,pdb_suffix,checked_by_user,notes\n")


def plan_line(name="small_HP", folder="case", k="", confirmed="yes", suffix=""):
    return (f"{name},{folder},1,{confirmed},HP,Na Cl,Na Cl,TIP3P,tip3p.offxml openff-2.3.0.offxml,1.0,2,{k},"
            f"salt_data_test.py,{suffix},,a note\n")


@pytest.fixture(scope="module")
def campaign(inputs, tmp_path_factory):
    """A runs folder with a plan for two replicates, of which one has been run (with auto-refresh on)."""
    runs = tmp_path_factory.mktemp("runs")
    shutil.copy(inputs / "salt_data_test.py", runs)
    plan = runs / "plan.csv"
    plan.write_text(PLAN_HEADER + plan_line())
    args = [a for a in dispatch_args(inputs, runs / "case") if a != "--no_tracking"]
    args[args.index("--salt_data") + 1] = str(runs / "salt_data_test.py")
    original = track.DEFAULT_PLAN
    track.DEFAULT_PLAN = plan
    try:
        assert dispatch.main(args) == {"1m_k2_r0": "complete"}
    finally:
        track.DEFAULT_PLAN = original
    return runs, plan


def statuses(runs, plan, queue=()):
    rows, _ = track.refresh(runs, plan, queue=list(queue))
    return {(r["experiment"], r["replicate"]): r for r in rows}


def test_tables_are_written_automatically_after_a_run(campaign):
    runs, _ = campaign
    with open(runs / "tracking" / "replicates.csv", newline="") as fh:
        rows = {r["replicate"]: r for r in csv.DictReader(fh)}
    assert rows["1m_k2_r0"]["status"] == "To analyze" and rows["1m_k2_r1"]["status"] == "Pending"


def test_run_facts_are_recorded_without_typing(campaign):
    runs, plan = campaign
    row = statuses(runs, plan)[("small_HP", "1m_k2_r0")]
    assert row["ion_pairs"] == N_PAIRS and row["waters"] == N_WATER and row["k"] == 2.0
    assert row["molality_whole_box"] == pytest.approx(N_PAIRS / (N_WATER * 0.01801528))
    assert row["box_nominal_nm"] == "3.0x3.0x4.0"
    assert row["force_fields"] == "tip3p.offxml + openff-2.3.0.offxml"
    assert 4 < row["prod_area_mean_nm2"] < 16
    assert 0.5 < row["reservoir_density_g_cm3"] < 1.5
    assert row["code"] and row["gpu"] is not None and row["openmm"]


def test_pending_rows_show_planned_values_and_summary_counts(campaign):
    runs, plan = campaign
    rows, table = track.refresh(runs, plan, queue=[])
    pending = next(r for r in rows if r["status"] == "Pending")
    assert pending["ion_pairs"] == N_PAIRS and pending["k"] == 2.0
    assert table[0]["finished"] == 1 and table[0]["To analyze"] == 1 and table[0]["Pending"] == 1
    assert table[0]["prod_area_mean_nm2"] != "" and table[0]["notes"] == "a note"


def test_queued_jobs_are_matched_by_job_name_and_array_task(campaign):
    runs, plan = campaign
    rows = statuses(runs, plan, queue=[("case.1m", 1, "PENDING")])
    assert rows[("small_HP", "1m_k2_r1")]["status"] == "Queued"


def test_queue_parsing_and_missing_squeue():
    def fake(*args, **kw):
        return subprocess.CompletedProcess([], 0, "case.1m|3|PENDING\nother|N/A|RUNNING\n", "")

    def missing(*args, **kw):
        raise FileNotFoundError("squeue")

    assert track.read_queue(fake) == [("case.1m", 3, "PENDING"), ("other", None, "RUNNING")]
    assert track.read_queue(missing) is None


def test_runs_outside_or_different_from_the_plan_are_flagged(campaign, tmp_path):
    runs, _ = campaign
    other = tmp_path / "plan.csv"
    other.write_text(PLAN_HEADER + plan_line(suffix="zz"))
    row = statuses(runs, other)[("small_HP", "1m_k2_r0")]
    assert row["status"] == "Needs attention" and "pdb_suffix" in row["detail"]
    other.write_text(PLAN_HEADER + plan_line(folder="elsewhere"))
    assert ("(not in plan)", "1m_k2_r0") in statuses(runs, other)


def test_analysis_archive_and_outdated_results(campaign, tmp_path):
    runs, plan = campaign
    wdir = runs / "case"
    with pytest.raises(ValueError):
        record_results.record_analysis(wdir, ["1m_k2_r1"], {}, "analysis.py")      # never run
    record_results.record_analysis(wdir, ["1m_k2_r0"], {"osmotic_coefficient": 1.05}, "analysis.py")
    row = statuses(runs, plan)[("small_HP", "1m_k2_r0")]
    assert row["status"] == "Analyzed" and row["analysis_osmotic_coefficient"] == 1.05

    source = wdir / "result_files" / "k2_1m" / "md1m_r0.xtc"
    copy = tmp_path / "md1m_r0.xtc"
    copy.write_bytes(source.read_bytes()[:-1])
    with pytest.raises(ValueError, match="differs"):
        record_results.record_archive(wdir, "1m_k2_r0", [(source, copy)])
    shutil.copy(source, copy)
    record_results.record_archive(wdir, "1m_k2_r0", [(source, copy)])
    assert statuses(runs, plan)[("small_HP", "1m_k2_r0")]["status"] == "Done"

    # as if production had been run again: old analysis and archive no longer apply
    record = records.ReplicateRecord(wdir, "1m_k2_r0")
    original = record.path.read_text()
    try:
        next(v for k, v in record.data["stages"].items() if k.startswith("prod"))["final_state_sha256"] = "new"
        record.save()
        row = statuses(runs, plan)[("small_HP", "1m_k2_r0")]
        assert row["status"] == "To analyze" and "outdated" in row["detail"]
    finally:
        record.path.write_text(original)


def test_submit_commands_are_valid_dispatcher_arguments(campaign, monkeypatch):
    runs, plan = campaign
    row = track.read_plan(plan)[0]
    command = track.submit_commands(row)[0]
    assert command.startswith("sbatch --partition=blanca-shirts,blanca --qos=preemptable --job-name=case.1m --array=0-1 ")
    monkeypatch.chdir(runs)
    parsed = dispatch.parse_args(command.split("run_dispatch.sbatch ")[1].split() + ["--rep_index", "1"])
    assert parsed.name == "case" and parsed.replicates == [1]


def test_unconfirmed_experiments_give_no_commands():
    for row in track.read_plan(ROOT / "Config" / "experiments.csv"):
        if row["confirmed"] != "yes":
            with pytest.raises(SystemExit, match="not confirmed"):
                track.submit_commands(row)
        else:
            assert track.submit_commands(row)


def test_one_salt_data_file_per_molality_and_k_as_a_multiple(inputs, tmp_path):
    """The setup designs one molality per salt data file ({mi}); a k scan is written as xFACTOR."""
    shutil.copy(inputs / "salt_data_test.py", tmp_path / "salt_data_1m_test.py")
    plan = tmp_path / "plan.csv"
    plan.write_text(PLAN_HEADER + plan_line(k="x2").replace("salt_data_test.py", "salt_data_{mi}m_test.py"))
    row = track.read_plan(plan)[0]
    base = dispatch.load_salt_data(tmp_path / "salt_data_1m_test.py").lookup("NaCl", 1.0).k_HP
    first = next(track.planned_replicates(row, tmp_path))
    assert first["salt_data"] == "salt_data_1m_test.py" and first["k"] == pytest.approx(2 * base)
    assert first["problem"] == ""
    command = track.submit_commands(row, runs_root=tmp_path)[0]
    assert "--salt_data salt_data_1m_test.py" in command and f"-k {2 * base:.10g}" in command
    # box not built yet: no file, so no commands and a pending row that says why
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit, match="build the box first"):
        track.submit_commands(row, runs_root=empty)
    pending = next(track.planned_replicates(row, empty))
    assert "build the box first" in pending["problem"] and pending["k"] is None
    with pytest.raises(SystemExit, match="give --runs"):
        track.submit_commands(row)


def test_the_barostat_pressure_designed_by_the_setup_is_passed_to_the_dispatcher(inputs, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = (inputs / "salt_data_test.py").read_text()
    assert "BOX = dict(" in text
    (tmp_path / "salt_data_test.py").write_text(text.replace("BOX = dict(", "BOX = dict(barostat_bar_HP=58.6124, ", 1))
    plan = tmp_path / "plan.csv"
    plan.write_text(PLAN_HEADER + plan_line())
    row = track.read_plan(plan)[0]
    assert next(track.planned_replicates(row, tmp_path))["expected"]["pressure_bar"] == 58.6124
    command = track.submit_commands(row, runs_root=tmp_path)[0]
    assert command.endswith("--pressure_bar 58.6124")
    assert dispatch.parse_args(command.split("run_dispatch.sbatch ")[1].split() + ["--rep_index", "0"]).pressure_bar == 58.6124
    # salt data without the key (runs made before it existed) keep the dispatcher's default
    shutil.copy(inputs / "salt_data_test.py", tmp_path / "old.py")
    old_row = dict(row, salt_data="old.py")
    assert "--pressure_bar" not in track.submit_commands(old_row, runs_root=tmp_path)[0]


def test_a_plan_row_can_state_the_barostat_pressure_itself(inputs, tmp_path, monkeypatch):
    """barostat_bar in the plan overrides what the setup designed (used to compare pressure treatments)."""
    monkeypatch.chdir(tmp_path)
    text = (inputs / "salt_data_test.py").read_text()
    (tmp_path / "salt_data_test.py").write_text(text.replace("BOX = dict(", "BOX = dict(barostat_bar_HP=58.6124, ", 1))
    plan = tmp_path / "plan.csv"
    plan.write_text(PLAN_HEADER.replace("replicates,k,", "replicates,k,barostat_bar,") + plan_line().replace(",2,,", ",2,,1.01325,", 1))
    row = track.read_plan(plan)[0]
    assert row["barostat_bar"] == "1.01325"
    assert next(track.planned_replicates(row, tmp_path))["expected"]["pressure_bar"] == 1.01325
    assert track.submit_commands(row, runs_root=tmp_path)[0].endswith("--pressure_bar 1.01325")  # a typed value is not rounded
    # an empty cell keeps the setup's value
    plan.write_text(PLAN_HEADER.replace("replicates,k,", "replicates,k,barostat_bar,") + plan_line().replace(",2,,", ",2,,,", 1))
    assert track.submit_commands(track.read_plan(plan)[0], runs_root=tmp_path)[0].endswith("--pressure_bar 58.6124")
