"""
Bookkeeping for replicates: who is running one, what has finished, and what to clean up.

Everything is stored in <working dir>/run_records/<replicate>/ :

    record.json               settings, created paths, finished stages, completion, failure history
    locks/gen_000000.json     owner of the replicate (one new "generation" per takeover)
    locks/gen_000000.released written when that owner has finished with it

Lock files are never deleted or renamed. A new owner creates the next generation with O_EXCL, so when
two jobs try to take over the same replicate only one of them can succeed.
"""
import datetime
import hashlib
import json
import os
import shutil
import socket
import subprocess
from pathlib import Path

RECORDS_DIR = "run_records"
FAILURE_LOG = "failed_replicates.log"


def now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    """Atomic: readers see the old file or the new one, never half a file."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{socket.gethostname()}.{os.getpid()}.tmp")
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


# =========================
# Job identity and locking
# =========================
def current_owner() -> dict:
    env = os.environ
    return dict(
        slurm_job_id=env.get("SLURM_JOB_ID"),
        slurm_cluster=env.get("SLURM_CLUSTER_NAME"),
        slurm_array_job_id=env.get("SLURM_ARRAY_JOB_ID"),
        slurm_array_task_id=env.get("SLURM_ARRAY_TASK_ID"),
        slurm_restart_count=env.get("SLURM_RESTART_COUNT"),
        host=socket.gethostname(),
        pid=os.getpid(),
        since=now(),
    )


def job_label(owner=None) -> str:
    owner = owner or current_owner()
    if owner["slurm_job_id"]:
        task = owner["slurm_array_task_id"]
        array = f" (array {owner['slurm_array_job_id']}_{task})" if task is not None else ""
        return f"job {owner['slurm_job_id']}{array} on {owner['host']}"
    return f"process {owner['pid']} on {owner['host']}"


def _pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _squeue(job_id):
    return subprocess.run(["squeue", "-h", "-j", str(job_id), "-o", "%T"],
                          capture_output=True, text=True, timeout=60)


def owner_state(owner: dict, me: dict = None, squeue=_squeue) -> str:
    """'alive', 'dead' or 'unknown'. Only 'dead' allows another job to take over."""
    me = me or current_owner()
    same_host = owner["host"] == me["host"]
    if owner["slurm_job_id"]:
        if owner["slurm_cluster"] != me["slurm_cluster"]:
            return "unknown"            # squeue only knows about the cluster we are on
        if owner["slurm_job_id"] == me["slurm_job_id"]:
            same_run = owner.get("slurm_restart_count") == me.get("slurm_restart_count")
            if same_host and same_run and owner["pid"] != me["pid"] and _pid_alive(owner["pid"]):
                return "alive"          # a second process inside the same job
            return "dead"               # this same job, restarted after preemption/requeue
        try:
            result = squeue(owner["slurm_job_id"])
        except (OSError, subprocess.SubprocessError):
            return "unknown"
        if result.returncode == 0:
            # any listed state (including PENDING after a requeue) means the job will carry on
            return "alive" if result.stdout.strip() else "dead"
        return "dead" if "Invalid job id" in result.stderr else "unknown"
    if not same_host:
        return "unknown"
    if owner["pid"] == me["pid"]:
        return "alive"
    return "alive" if _pid_alive(owner["pid"]) else "dead"


class LockLost(RuntimeError):
    """Another job has taken over this replicate."""


class ReplicateLock:
    def __init__(self, directory, owner_state_fn=owner_state):
        self.dir = Path(directory)
        self._owner_state = owner_state_fn
        self.generation = None

    def _path(self, generation, suffix="json"):
        return self.dir / f"gen_{generation:06d}.{suffix}"

    def latest(self):
        generations = [int(p.stem.split("_")[1]) for p in self.dir.glob("gen_*.json")]
        return max(generations) if generations else None

    def holder(self):
        """(owner, state) of the current unreleased lock, or None if the replicate is free."""
        top = self.latest()
        if top is None or self._path(top, "released").exists():
            return None
        try:
            owner = read_json(self._path(top))
        except (OSError, ValueError):
            return {}, "unknown"        # being written right now, or damaged
        return owner, self._owner_state(owner)

    def acquire(self) -> bool:
        self.dir.mkdir(parents=True, exist_ok=True)
        holder = self.holder()
        if holder is not None and holder[1] != "dead":
            return False
        top = self.latest()
        generation = 0 if top is None else top + 1
        try:
            fd = os.open(self._path(generation), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            return False                # somebody else got there first
        with os.fdopen(fd, "w") as fh:
            json.dump(current_owner(), fh)
        self.generation = generation
        return True

    def verify(self):
        """Call before deleting or writing anything."""
        if self.generation is None or self.latest() != self.generation \
                or self._path(self.generation, "released").exists():
            raise LockLost(f"lock {self.dir} is no longer held by this process")

    def release(self):
        if self.generation is not None:
            self._path(self.generation, "released").touch()
            self.generation = None

    def force_release(self):
        """Manual override, for when a person has confirmed that the owning job has stopped."""
        top = self.latest()
        if top is not None:
            self._path(top, "released").touch()


# =========================
# Per-replicate record
# =========================
EMPTY_RECORD = dict(settings=None, provenance=None, composition=None, measurements=None,
                    created=[], stages={}, complete=None,
                    exported=None, manual_cleanup=[], failures=[], events=[])


class ReplicateRecord:
    def __init__(self, wdir, name):
        self.wdir = Path(wdir)
        self.name = name
        self.dir = self.wdir / RECORDS_DIR / name
        self.path = self.dir / "record.json"
        self.data = json.loads(json.dumps(EMPTY_RECORD))
        self.reload()

    def reload(self):
        if self.path.exists():
            self.data.update(read_json(self.path))

    def save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        write_json(self.path, self.data)

    def lock(self) -> ReplicateLock:
        return ReplicateLock(self.dir / "locks")

    def event(self, message):
        self.data["events"].append(dict(time=now(), job=job_label(), message=message))
        self.save()

    # ---- paths created by this code (the only ones it is ever allowed to delete) ----
    def _relative(self, path) -> str:
        return os.path.relpath(Path(path).resolve(), self.wdir.resolve())

    def mark_created(self, path):
        """Record a path BEFORE writing to it, so an interrupted write is still known to be ours."""
        rel = self._relative(path)
        if rel.startswith(".."):
            raise ValueError(f"{path} is outside the working directory {self.wdir}")
        if rel not in self.data["created"]:
            self.data["created"].append(rel)
            self.save()

    def is_ours(self, path) -> bool:
        return self._relative(path) in self.data["created"]

    def remove(self, paths):
        """Delete paths that this record created. Returns [(path, reason)] for what could not be removed."""
        left = []
        for path in map(Path, paths):
            if not os.path.lexists(path):
                self._forget(path)
                continue
            if not self.is_ours(path):
                left.append((str(path), "not recorded as created by this code"))
                continue
            try:
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink()
            except OSError as error:
                left.append((str(path), str(error)))
            else:
                self._forget(path)
        self.save()
        return left

    def _forget(self, path):
        rel = self._relative(path)
        if rel in self.data["created"]:
            self.data["created"].remove(rel)

    def created_paths(self):
        return [self.wdir / rel for rel in self.data["created"]]


def append_failure_log(wdir, text):
    """One write call per entry, so entries from concurrent jobs do not interleave."""
    entry = f"{now()} | {job_label()} | {text}\n"
    fd = os.open(Path(wdir) / FAILURE_LOG, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, entry.encode())
    finally:
        os.close(fd)
