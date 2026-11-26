"""
End-to-end tests of the dispatcher on small boxes: completion, hand-offs, resuming, failures and locks.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import openmm
import pytest
from openmm.app import Simulation
from openmm.unit import nanometer, picosecond

import checks
import osmotic_dispatch as dispatch
import records
import replicate_status
import stages
from conftest import ROOT, dispatch_args

NVT, NPT, PROD = (stages.stage_name(s, "1m_k2_r0") for s in stages.STAGES)
NAN = "Particle coordinate is NaN.  For more information, see the FAQ"


def run(inputs, wdir, **kw):
    return dispatch.main(dispatch_args(inputs, wdir, **kw))["1m_k2_r0"]


def record_of(wdir, name="1m_k2_r0"):
    return records.ReplicateRecord(wdir, name)


def mtimes(folder):
    return {p.name: p.stat().st_mtime_ns for p in Path(folder).iterdir()}


def failing_stage(monkeypatch, stage, error):
    """Let the stage run and write its files, then fail as if the job had hit `error`."""
    original = stages.run_continuation

    def wrapper(wdir, name, *args, **kw):
        result = original(wdir, name, *args, **kw)
        if name == stage:
            raise error
        return result

    monkeypatch.setattr(stages, "run_continuation", wrapper)


@pytest.fixture(scope="module")
def finished(inputs, tmp_path_factory):
    """One complete HP run, instrumented to record hand-offs and minimizations."""
    wdir = tmp_path_factory.mktemp("finished") / "case"
    handoffs, minimized = {}, []
    original_prepare, original_minimize = stages.prepare_continuation, Simulation.minimizeEnergy

    def prepare(wd, name, *args, **kw):
        simulation, paths, box = original_prepare(wd, name, *args, **kw)
        state = simulation.context.getState(getPositions=True, getVelocities=True)
        handoffs[name] = dict(
            previous=str(args[3]), step=simulation.currentStep,
            positions=state.getPositions(asNumpy=True).value_in_unit(nanometer),
            velocities=state.getVelocities(asNumpy=True).value_in_unit(nanometer / picosecond),
            box=checks.box_lengths_nm(state.getPeriodicBoxVectors()))
        return simulation, paths, box

    def minimize(self, *args, **kw):
        minimized.append(self.integrator.getStepSize().value_in_unit(picosecond))
        return original_minimize(self, *args, **kw)

    stages.prepare_continuation, Simulation.minimizeEnergy = prepare, minimize
    try:
        result = run(inputs, wdir)
    finally:
        stages.prepare_continuation, Simulation.minimizeEnergy = original_prepare, original_minimize
    return dict(wdir=wdir, result=result, handoffs=handoffs, minimized=minimized)


# ---------- a normal run ----------
def test_replicate_completes_with_checked_outputs(finished):
    wdir = finished["wdir"]
    assert finished["result"] == "complete", (wdir / "failed_replicates.log").read_text()
    record = record_of(wdir)
    assert record.data["complete"] and record.data["exported"]
    assert list(record.data["stages"]) == [NVT, NPT, PROD]
    results = wdir / "result_files" / "k2_1m"
    assert (results / "md1m_r0.xtc").is_file() and (results / "md1m_r0.pdb").is_file()
    assert (results / "restraint_metadata_1m_r0.json").is_file()
    assert not (wdir / "failed_replicates.log").exists()


def test_continuations_carry_positions_velocities_and_box_exactly(finished):
    handoffs = finished["handoffs"]
    assert list(handoffs) == [NPT, PROD]
    for name, previous in ((NPT, NVT), (PROD, NPT)):
        got = handoffs[name]
        assert got["previous"].endswith(f"{previous}_final_state.xml")
        saved = checks.load_state(got["previous"])
        np.testing.assert_allclose(
            got["positions"], saved.getPositions(asNumpy=True).value_in_unit(nanometer), atol=1e-5)
        velocities = saved.getVelocities(asNumpy=True).value_in_unit(nanometer / picosecond)
        np.testing.assert_allclose(got["velocities"], velocities, atol=1e-4)
        assert np.abs(velocities).mean() > 0.05, "velocities must not have been reset to zero"
        np.testing.assert_allclose(got["box"], checks.box_lengths_nm(saved.getPeriodicBoxVectors()), atol=1e-6)
        assert got["step"] == 0


def test_only_nvt_is_minimized(finished):
    assert finished["minimized"] == [pytest.approx(0.001)]      # the single 1 fs stage is NVT


def test_box_record_and_barostat(finished):
    wdir = finished["wdir"]
    done = record_of(wdir).data["stages"]
    assert done[NVT]["start_box_nm"] == pytest.approx([3.0, 3.0, 4.0])
    assert done[NVT]["end_box_nm"] == pytest.approx([3.0, 3.0, 4.0])
    for previous, name in ((NVT, NPT), (NPT, PROD)):
        assert done[name]["start_box_nm"] == pytest.approx(done[previous]["end_box_nm"], abs=1e-6)
        assert done[name]["end_box_nm"][2] == pytest.approx(4.0)
        assert done[name]["end_box_nm"][0] == pytest.approx(done[name]["end_box_nm"][1])
        assert "MonteCarloMembraneBarostat" in (wdir / name / f"{name}_system.xml").read_text()
    assert "MonteCarloMembraneBarostat" not in (wdir / NVT / f"{NVT}_system.xml").read_text()
    cryst1 = (wdir / PROD / f"{PROD}_topology.pdb").read_text()
    line = next(l for l in cryst1.splitlines() if l.startswith("CRYST1"))
    assert float(line[6:15]) / 10 == pytest.approx(done[PROD]["start_box_nm"][0], abs=1e-3)


def test_rerun_skips_a_complete_replicate(inputs, finished):
    before = mtimes(finished["wdir"] / PROD)
    assert run(inputs, finished["wdir"]) == "already complete"
    assert mtimes(finished["wdir"] / PROD) == before


def test_status_command(finished, capsys):
    replicate_status.main([str(finished["wdir"])])
    assert "COMPLETE" in capsys.readouterr().out


def test_fbp_writes_wall_force_files(inputs, tmp_path):
    results = dispatch.main(dispatch_args(inputs, tmp_path / "fbp", restraint="FBP"))
    assert results == {"1m_k4184_r0": "complete"}
    folder = tmp_path / "fbp" / "result_files" / "k4184_1m"
    assert (folder / "md1m_r0_wallforce.csv").is_file() and (folder / "eq1m_r0_wallforce.csv").is_file()
    forces = json.loads((folder / "restraint_metadata_1m_r0.json").read_text())
    assert forces["replicates"]["r0"]["forces_in_system"][0]["global_parameters"]["rbf"] == pytest.approx(0.8)


# ---------- interruptions and errors that keep files ----------
def test_unknown_error_keeps_files_and_rerun_redoes_only_that_stage(inputs, tmp_path, monkeypatch):
    wdir = tmp_path / "case"
    with monkeypatch.context() as patched:
        failing_stage(patched, PROD, openmm.OpenMMException("Error downloading array: CUDA_ERROR_UNKNOWN"))
        assert run(inputs, wdir) == "unfinished (error, files kept)"
    assert (wdir / PROD).is_dir() and (wdir / "builds" / "build_1m_k2_r0.pkl").is_file()
    assert "files kept" in (wdir / "failed_replicates.log").read_text()
    kept = {name: mtimes(wdir / name) for name in (NVT, NPT)}
    build_time = (wdir / "builds" / "build_1m_k2_r0.pkl").stat().st_mtime_ns

    assert run(inputs, wdir) == "complete"
    assert {name: mtimes(wdir / name) for name in (NVT, NPT)} == kept
    assert (wdir / "builds" / "build_1m_k2_r0.pkl").stat().st_mtime_ns == build_time


def test_killed_job_is_taken_over_and_resumed(inputs, tmp_path):
    """A real process killed with SIGKILL during production: no cleanup code runs."""
    wdir = tmp_path / "case"
    command = [sys.executable, str(ROOT / "Simulate" / "osmotic_dispatch.py"),
               *dispatch_args(inputs, wdir, extra=["--prod_ns", "2.0"])]
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        csv = wdir / PROD / f"{PROD}_state_data.csv"
        deadline = time.time() + 600
        while not (csv.exists() and csv.stat().st_size > 0 and NPT in record_of(wdir).data["stages"]):
            assert process.poll() is None and time.time() < deadline, "production never started"
            time.sleep(0.5)
        assert run(inputs, wdir, extra=["--prod_ns", "2.0"]) == "held by another job"
    finally:
        process.send_signal(signal.SIGKILL)
        process.wait()
    kept = mtimes(wdir / NPT)
    # the next job takes over, keeps NVT and NPT, and redoes production from the end of NPT
    assert record_of(wdir).lock().holder()[1] == "dead"
    assert run(inputs, wdir, extra=["--prod_ns", "2.0"]) == "complete"
    assert mtimes(wdir / NPT) == kept


def test_damaged_trajectory_is_not_accepted(inputs, tmp_path, monkeypatch):
    wdir = tmp_path / "case"
    original = stages.run_continuation

    def corrupt(wd, name, *args, **kw):
        simulation, paths, box = original(wd, name, *args, **kw)
        if name == PROD:
            with open(paths.trajectory_path, "ab") as fh:    # what a second writer leaves behind
                fh.write(b"\0" * 4000)
        return simulation, paths, box

    monkeypatch.setattr(stages, "run_continuation", corrupt)
    assert run(inputs, wdir) == "unfinished (error, files kept)"
    assert not record_of(wdir).data["complete"]
    assert "OutputCheckError" in (wdir / "failed_replicates.log").read_text()


def test_wrong_water_charge_is_refused_before_running(inputs, tmp_path, monkeypatch):
    wdir = tmp_path / "case"
    original = dispatch.Replicate._restrained_system

    def old_bug(self, build):
        system = original(self, build)
        nonbonded = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
        for atom in build["topology"].atoms():
            if atom.element.symbol == "O":
                _, sigma, epsilon = nonbonded.getParticleParameters(atom.index)
                nonbonded.setParticleParameters(atom.index, -0.843, sigma, epsilon)
        return system

    monkeypatch.setattr(dispatch.Replicate, "_restrained_system", old_bug)
    assert run(inputs, wdir) == "unfinished (error, files kept)"
    assert not (wdir / NVT).exists()
    assert "ChargeCheckError" in (wdir / "failed_replicates.log").read_text()


# ---------- clear simulation failures ----------
def test_nan_deletes_that_replicate_only(inputs, tmp_path, monkeypatch):
    wdir = tmp_path / "case"
    other = dispatch_args(inputs, wdir)
    other[other.index("--rep_index") + 1] = "1"
    assert dispatch.main(other) == {"1m_k2_r1": "complete"}

    with monkeypatch.context() as patched:
        failing_stage(patched, NPT, openmm.OpenMMException(NAN))
        assert run(inputs, wdir) == "failed (simulation)"
    for name in (NVT, NPT):
        assert not (wdir / name).exists()
    assert not (wdir / "builds" / "build_1m_k2_r0.pkl").exists()
    assert (wdir / "builds" / "build_1m_k2_r1.pkl").is_file()
    assert (wdir / "result_files" / "k2_1m" / "md1m_r1.xtc").is_file()
    assert "including its build" in (wdir / "failed_replicates.log").read_text()
    assert replicate_status.describe(record_of(wdir))[0] == "FAILED, cleaned up"
    assert run(inputs, wdir) == "complete"


def test_files_that_cannot_be_deleted_are_listed_and_block_reruns(inputs, tmp_path, monkeypatch):
    wdir = tmp_path / "case"
    build = wdir / "builds" / "build_1m_k2_r0.pkl"
    original_unlink = Path.unlink

    def stubborn(self, *args, **kw):
        if self.name == build.name:
            raise PermissionError("simulated: cannot delete")
        return original_unlink(self, *args, **kw)

    with monkeypatch.context() as patched:
        failing_stage(patched, NPT, openmm.OpenMMException(NAN))
        patched.setattr(Path, "unlink", stubborn)
        assert run(inputs, wdir) == "failed (simulation)"
    log = (wdir / "failed_replicates.log").read_text()
    assert "DELETE THESE MANUALLY" in log and str(build) in log
    assert replicate_status.describe(record_of(wdir))[0] == "NEEDS MANUAL CLEANUP"
    assert run(inputs, wdir) == "not run (see failed_replicates.log)"
    build.unlink()
    assert run(inputs, wdir) == "complete"


# ---------- safety rules ----------
def test_locked_replicate_is_not_touched(inputs, tmp_path, monkeypatch):
    wdir = tmp_path / "case"
    record = record_of(wdir)
    lock = record.lock()
    assert lock.acquire()
    assert run(inputs, wdir) == "held by another job"
    assert not (wdir / NVT).exists() and not (wdir / "builds").exists()


def test_unrecorded_files_are_never_deleted(inputs, tmp_path):
    wdir = tmp_path / "case"
    (wdir / PROD).mkdir(parents=True)
    precious = wdir / PROD / "old_data.dcd"
    precious.write_text("keep me")
    assert run(inputs, wdir) == "not run (see failed_replicates.log)"
    assert precious.read_text() == "keep me"


def test_changed_settings_do_not_continue_or_delete(inputs, tmp_path, monkeypatch):
    wdir = tmp_path / "case"
    with monkeypatch.context() as patched:
        failing_stage(patched, PROD, RuntimeError("disk quota"))
        run(inputs, wdir)
    before = mtimes(wdir / NPT)
    assert run(inputs, wdir, extra=["--pressure_bar", "5"]) == "not run (see failed_replicates.log)"
    assert mtimes(wdir / NPT) == before
    assert "pressure_bar" in (wdir / "failed_replicates.log").read_text()


def test_changed_input_rebuilds_and_logs_why(inputs, tmp_path, monkeypatch):
    own = tmp_path / "inputs"
    shutil.copytree(inputs, own)
    wdir = tmp_path / "case"
    with monkeypatch.context() as patched:
        failing_stage(patched, PROD, RuntimeError("disk quota"))
        run(own, wdir)
    first_nvt = record_of(wdir).data["stages"][NVT]["final_state_sha256"]
    with open(own / "structures" / "nacl_1m_r0.pdb", "a") as fh:
        fh.write("REMARK edited\n")
    assert run(own, wdir) == "complete"
    log = (wdir / "failed_replicates.log").read_text()
    assert "rebuilding" in log and "pdb_sha256" in log and "discarded" in log
    assert record_of(wdir).data["stages"][NVT]["final_state_sha256"] != first_nvt


def test_missing_cryst1_stops_before_running(inputs, tmp_path):
    own = tmp_path / "inputs"
    shutil.copytree(inputs, own)
    pdb = own / "structures" / "nacl_1m_r0.pdb"
    pdb.write_text("".join(l for l in pdb.read_text().splitlines(True) if not l.startswith("CRYST1")))
    with pytest.raises(SystemExit, match="CRYST1"):
        run(own, tmp_path / "case")
    assert not (tmp_path / "case").exists()


def test_polyatomic_salt_builds_runs_and_passes_charge_checks(inputs, tmp_path):
    args = dispatch_args(inputs, tmp_path / "nitrate")
    i = args.index("-s")
    args[i + 1:i + 3] = ["NH4", "NO3"]
    i = args.index("-ci")
    args[i + 1:i + 3] = ["N", "N"]
    assert dispatch.main(args) == {"1m_k2_r0": "complete"}
