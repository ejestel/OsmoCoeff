"""Fast tests of locking and output checks (no salt boxes needed)."""
import subprocess

import openmm
import pytest

import checks
import records

JOB = dict(slurm_job_id="100", slurm_cluster="blanca", slurm_array_job_id=None, slurm_array_task_id=None,
           slurm_restart_count=None, host="nodeA", pid=1, since="")


def squeue_returns(code, out="", err=""):
    return lambda job_id: subprocess.CompletedProcess([], code, out, err)


@pytest.mark.parametrize("squeue, expected", [
    (squeue_returns(0, "RUNNING\n"), "alive"),
    (squeue_returns(0, "PENDING\n"), "alive"),                       # requeued after preemption
    (squeue_returns(0, ""), "dead"),
    (squeue_returns(1, err="slurm_load_jobs error: Invalid job id specified"), "dead"),
    (squeue_returns(1, err="Unable to contact slurm controller"), "unknown"),
])
def test_owner_state_from_squeue(squeue, expected):
    me = dict(JOB, slurm_job_id="200", host="nodeB")
    assert records.owner_state(JOB, me, squeue) == expected


def test_owner_state_special_cases():
    def no_squeue(job_id):
        raise FileNotFoundError("squeue")

    other = dict(JOB, slurm_job_id="200", host="nodeB")
    assert records.owner_state(JOB, other, no_squeue) == "unknown"
    assert records.owner_state(JOB, dict(other, slurm_cluster="alpine"), no_squeue) == "unknown"
    assert records.owner_state(JOB, dict(JOB, host="nodeB", pid=2), no_squeue) == "dead"   # same job, requeued


def test_requeued_job_takes_over_even_if_its_old_process_id_is_in_use():
    import os
    old = dict(JOB, pid=os.getppid(), slurm_restart_count=None)       # a live process id
    me = dict(JOB, pid=os.getpid(), slurm_restart_count="1")
    assert records.owner_state(old, me) == "dead"
    assert records.owner_state(old, dict(me, slurm_restart_count=None)) == "alive"


@pytest.mark.parametrize("state, can_take_over", [("alive", False), ("unknown", False), ("dead", True)])
def test_only_a_dead_owner_can_be_replaced(tmp_path, state, can_take_over):
    first = records.ReplicateLock(tmp_path, owner_state_fn=lambda owner: state)
    assert first.acquire()
    second = records.ReplicateLock(tmp_path, owner_state_fn=lambda owner: state)
    assert second.acquire() is can_take_over
    if can_take_over:
        with pytest.raises(records.LockLost):
            first.verify()
    else:
        first.verify()


def test_two_takeovers_cannot_both_succeed(tmp_path, monkeypatch):
    stale = records.ReplicateLock(tmp_path)
    assert stale.acquire()
    a = records.ReplicateLock(tmp_path, owner_state_fn=lambda owner: "dead")
    b = records.ReplicateLock(tmp_path, owner_state_fn=lambda owner: "dead")
    seen_by_b = b.latest()                      # b looks before a takes over
    assert a.acquire()
    monkeypatch.setattr(b, "latest", lambda: seen_by_b)
    monkeypatch.setattr(b, "holder", lambda: ({}, "dead"))
    assert not b.acquire()


def test_released_lock_is_free(tmp_path):
    lock = records.ReplicateLock(tmp_path, owner_state_fn=lambda owner: "alive")
    assert lock.acquire()
    lock.release()
    assert records.ReplicateLock(tmp_path, owner_state_fn=lambda owner: "alive").acquire()


@pytest.mark.parametrize("message, clear", [
    ("Particle coordinate is NaN.  For more information", True),
    ("Energy is NaN.  For more information", True),
    ("Particle position is infinite.  For more information", True),
    ("No compatible CUDA device is available", False),
    ("Error downloading array posq: CUDA_ERROR_LAUNCH_FAILED (702)", False),
    ("[Errno 122] Disk quota exceeded", False),
])
def test_failure_classification(message, clear):
    assert checks.is_clear_simulation_failure(openmm.OpenMMException(message)) is clear


@pytest.fixture
def dcd(tmp_path):
    from openmm.app import DCDFile, Element, Topology
    topology = Topology()
    residue = topology.addResidue("X", topology.addChain())
    for i in range(5):
        topology.addAtom(f"A{i}", Element.getBySymbol("C"), residue)
    topology.setPeriodicBoxVectors([openmm.Vec3(3, 0, 0), openmm.Vec3(0, 3, 0), openmm.Vec3(0, 0, 4)])
    path = tmp_path / "t.dcd"
    with open(path, "wb") as fh:
        writer = DCDFile(fh, topology, 0.002)
        for frame in range(4):
            writer.writeModel([openmm.Vec3(0.1 * i, 0, 0) for i in range(5)])
    return path


def test_good_dcd_passes(dcd):
    boxes = checks.read_dcd_boxes(dcd, 5, 4)
    assert boxes.shape == (4, 3) and boxes[-1] == pytest.approx([3, 3, 4])


@pytest.mark.parametrize("damage", [
    lambda data: data[:-10],                                  # truncated
    lambda data: data + b"\0" * 100,                          # extra bytes, header still says 4 frames
    lambda data: data[:-300] + b"\0" * 252 + data[-300:],     # misaligned frame in the middle
])
def test_damaged_dcd_is_rejected(dcd, damage):
    dcd.write_bytes(damage(dcd.read_bytes()))
    with pytest.raises(checks.OutputCheckError):
        checks.read_dcd_boxes(dcd, 5, 4)


def test_wrong_frame_or_atom_count_is_rejected(dcd):
    for atoms, frames in ((5, 5), (6, 4)):
        with pytest.raises(checks.OutputCheckError):
            checks.read_dcd_boxes(dcd, atoms, frames)
