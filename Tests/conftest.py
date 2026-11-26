"""
Shared test fixtures: small salt boxes packed with packmol from the templates in Tests/data.

Run from the repository root:  python -m pytest Tests
The simulations are far too short to mean anything physically; they exercise the machinery.
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Tests" / "data"
sys.path.insert(0, str(ROOT / "Simulate"))

# The tests must behave the same inside and outside a Slurm job. Lock tests would otherwise take the
# identity of the surrounding job. (Slurm behaviour is tested with explicit, simulated job identities.)
for _name in ("SLURM_JOB_ID", "SLURM_CLUSTER_NAME", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID",
              "SLURM_RESTART_COUNT"):
    os.environ.pop(_name, None)

BOX_A = (30.0, 30.0, 40.0)      # Angstrom
N_WATER = 1000
N_PAIRS = 12

SALT_DATA = '''
from dataclasses import dataclass

BOX = dict(lx=3.0, ly=3.0, lz=4.0, area=9.0, n_water={n_water}, temperature=298.15, z_center=2.0)


@dataclass(frozen=True)
class SaltData:
    salt: str
    molality: float
    osmotic_coefficient: float = 1.0
    molarity: float = 1.0
    num_particles: int = {n_pairs}
    k_HP: float = 2.0
    delta_z_FBP: float = 0.8
    k_FBP_wall: float = 4184.0


def lookup(salt, molality):
    return SaltData(salt, molality)
'''


def pack_box(workdir, ions, output, seed):
    """Pack water + one ion pair type, then add the CRYST1 line (packmol does not write it)."""
    inner = [v - 2.0 for v in BOX_A]
    inside = f"inside box 1. 1. 1. {inner[0]} {inner[1]} {inner[2]}"
    blocks = [("water.pdb", N_WATER), (f"{ions[0]}.pdb", N_PAIRS), (f"{ions[1]}.pdb", N_PAIRS)]
    text = f"tolerance 2.0\nfiletype pdb\nadd_box_sides 1.0\nseed {seed}\noutput {output.name}\n"
    for template, number in blocks:
        shutil.copy(DATA / template, workdir / template)
        text += f"structure {template}\n  number {number}\n  {inside}\nend structure\n"
    (workdir / "pack.inp").write_text(text)
    with open(workdir / "pack.inp") as stdin:       # packmol needs a real file on stdin, not a pipe
        run = subprocess.run(["packmol"], stdin=stdin, cwd=workdir, capture_output=True, text=True, timeout=600)
    assert run.returncode == 0 and (workdir / output.name).exists(), run.stdout[-3000:]
    packed = (workdir / output.name).read_text().splitlines(keepends=True)
    cryst1 = "CRYST1{:9.3f}{:9.3f}{:9.3f}  90.00  90.00  90.00 P 1           1\n".format(*BOX_A)
    output.write_text(cryst1 + "".join(l for l in packed if not l.startswith("CRYST1")))


@pytest.fixture(scope="session")
def inputs(tmp_path_factory):
    """A folder with structures/ and a salt_data file for two NaCl replicates and one NH4NO3 replicate."""
    root = tmp_path_factory.mktemp("inputs")
    structures = root / "structures"
    structures.mkdir()
    for sdf in DATA.glob("*.sdf"):
        shutil.copy(sdf, structures / sdf.name)
    for prefix, ions, replicates in (("nacl", ("na", "cl"), 2), ("nh4no3", ("nh4", "no3"), 1)):
        for r in range(replicates):
            scratch = tmp_path_factory.mktemp(f"pack_{prefix}_{r}")
            pack_box(scratch, ions, scratch / f"{prefix}_1m_r{r}.pdb", seed=100 + r)
            shutil.copy(scratch / f"{prefix}_1m_r{r}.pdb", structures)
    (root / "salt_data_test.py").write_text(SALT_DATA.format(n_water=N_WATER, n_pairs=N_PAIRS))
    return root


def dispatch_args(inputs, wdir, restraint="HP", extra=()):
    gpu_free = ["--allow_cpu", "--no_tracking"]
    return ["-n", wdir.name, "-c", str(wdir.parent), "--structures_dir", str(inputs / "structures"),
            "-s", "Na", "Cl", "-ci", "Na", "Cl", "-w", "TIP3P", "-m", "1.0", "-r", restraint,
            "--rep_index", "0", "-ff", "tip3p.offxml", "openff-2.3.0.offxml",
            "--salt_data", str(inputs / "salt_data_test.py"),
            "--equil_nvt_ps", "0.2", "--equil_npt_ns", "0.001", "--prod_ns", "0.002",
            "--nvt_samples", "5", "--prod_samples", "10", "--barostat_freq", "25",
            "--wallforce_interval_ps", "0.1", *gpu_free, *extra]
