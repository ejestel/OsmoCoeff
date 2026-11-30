#!/usr/bin/env python3
"""
Pure TIP3P water at constant pressure: density, isothermal compressibility, dielectric constant and the
Debye-Hueckel slope A, with the same force-field build and simulation engine as the salt runs.

    python Simulate/pure_water.py -n PURE_WATER_TIP3P --rep_index 0      # one independent replicate
    python Simulate/pure_water.py --summary PURE_WATER_TIP3P             # combine finished replicates

What differs from a salt run: water only, no restraint, and an ISOTROPIC barostat (the cubic box changes
equally in all directions). Locks, resuming, output checks and failure handling are the dispatcher's
(see README.md).

Estimators (all production frames of a replicate; V = box volume, M = total dipole moment of the box):
    density          mean of mass / V
    compressibility  kappa_T = var(V) / (kB T <V>)
    dielectric       eps = 1 + (<M.M> - <M>.<M>) / (3 eps0 <V> kB T)        (PME, conducting boundary)
    A_molar          limiting slope of ln(gamma+-) for a 1:1 salt, per sqrt(mol/L); the same definition
                     as debye_huckel_A_molar() in the HP analysis
    A_molal          A_molar * sqrt(density in kg/L), per sqrt(mol/kg)
    A_phi            A_molal / 3 (the osmotic-coefficient form)

Uncertainties: within a replicate, the standard error over 10 consecutive blocks; across replicates, the
standard error of the replicate values. Use the second once there are at least 3 replicates.
"""
import argparse
import hashlib
import logging
import math
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import openmm
from openmm import MonteCarloBarostat
from openmm.unit import bar, elementary_charge, kelvin, nanometer
from openff.toolkit import ForceField, Topology
from polymerist.mdtools.openfftools.unitsys import openff_to_openmm

import checks
import measure
import osmotic_dispatch as dispatch
import records
import system_build

LOGGER = logging.getLogger(__name__)
VERSION = "purewater-1"
KIND = "pure_water"
N_BLOCKS = 10

KB = 1.380649e-23                    # J/K
EPS0 = 8.8541878128e-12              # F/m
E_CHARGE = 1.602176634e-19           # C
NA = 6.02214076e23                   # 1/mol
WATER_G_PER_MOL = 18.01528
DEBYE = 3.33564095e-30               # C m

# one water molecule (Angstrom), same atom order (H, H, O) as structures/water.pdb
WATER_PDB = """\
HETATM    1  H2  HOH     1       9.626   6.787  12.673
HETATM    2  H1  HOH     1       9.626   8.420  12.673
HETATM    3  O   HOH     1      10.203   7.604  12.673
CONECT    1    3
CONECT    2    3
CONECT    3    1    2
END
"""


# =========================
# Properties
# =========================
def density_g_cm3(volumes_nm3, n_water):
    volumes = np.asarray(volumes_nm3, dtype=float)
    return float(np.mean(n_water * WATER_G_PER_MOL / NA / (volumes * 1e-21)))


def compressibility_per_bar(volumes_nm3, temperature_K):
    # double precision: mdtraj gives float32, in which these numbers (~1e-54) become zero
    v = np.asarray(volumes_nm3, dtype=float) * 1e-27           # m^3
    return float(np.var(v) / (KB * temperature_K * v.mean()) * 1e5)


def dielectric_constant(dipoles_e_nm, volumes_nm3, temperature_K):
    m = np.asarray(dipoles_e_nm, dtype=float) * E_CHARGE * 1e-9            # C m
    fluctuation = np.mean(np.sum(m * m, axis=1)) - np.sum(m.mean(axis=0) ** 2)
    volume = np.mean(np.asarray(volumes_nm3, dtype=float)) * 1e-27
    return float(1 + fluctuation / (3 * EPS0 * volume * KB * temperature_K))


def debye_huckel_A_molar(dielectric, temperature_K):
    bjerrum = E_CHARGE ** 2 / (4 * np.pi * EPS0 * dielectric * KB * temperature_K)
    return float(0.5 * bjerrum ** 1.5 * np.sqrt(8 * np.pi * NA * 1000.0))


def properties(volumes_nm3, dipoles_e_nm, n_water, temperature_K) -> dict:
    rho = density_g_cm3(volumes_nm3, n_water)
    eps = dielectric_constant(dipoles_e_nm, volumes_nm3, temperature_K)
    a_molar = debye_huckel_A_molar(eps, temperature_K)
    a_molal = a_molar * math.sqrt(rho)                          # g/cm3 equals kg/L
    return dict(density_g_cm3=rho, compressibility_per_bar=compressibility_per_bar(volumes_nm3, temperature_K),
                dielectric=eps, A_molar=a_molar, A_molal=a_molal, A_phi=a_molal / 3)


def water_dipoles(xyz_nm, box_nm, sites, charges):
    """Total box dipole per frame (e nm) and the mean molecular dipole length (e nm).

    sites: (n_water, 3) atom indices (O, H, H); charges: (n_water, 3). Each molecule is neutral, so its
    dipole is taken from the H positions relative to its O (nearest periodic image): the result does not
    depend on how molecules are wrapped into the box.
    """
    oxygen = xyz_nm[:, sites[:, 0], :]
    total = np.zeros((len(xyz_nm), 3))
    molecule = 0.0
    for h in (1, 2):
        bond = xyz_nm[:, sites[:, h], :] - oxygen
        bond -= box_nm[:, None, :] * np.round(bond / box_nm[:, None, :])
        part = charges[None, :, h, None] * bond
        total += part.sum(axis=1)
        molecule = molecule + part
    return total, float(np.linalg.norm(molecule, axis=2).mean())


def water_sites(topology):
    sites = []
    for residue in topology.residues():
        atoms = sorted(residue.atoms(), key=lambda a: a.element.symbol != "O")
        if [a.element.symbol for a in atoms] != ["O", "H", "H"]:
            raise ValueError(f"residue {residue.name} is not a water molecule")
        sites.append([a.index for a in atoms])
    return np.array(sites)


def read_production(dcd, topology, system, chunk=200):
    """Volumes (nm^3), box dipoles (e nm) and mean molecular dipole (e nm) of every frame."""
    from mdtraj.formats import DCDTrajectoryFile
    sites = water_sites(topology)
    nonbonded = next(f for f in system.getForces() if isinstance(f, openmm.NonbondedForce))
    q = np.array([nonbonded.getParticleParameters(i)[0].value_in_unit(elementary_charge)
                  for i in range(nonbonded.getNumParticles())])
    charges = q[sites]
    volumes, dipoles, molecular, weights = [], [], [], []
    with DCDTrajectoryFile(str(dcd)) as handle:
        while True:
            xyz, lengths, angles = handle.read(chunk)
            if len(xyz) == 0:
                break
            if np.max(np.abs(angles - 90)) > 1e-3:
                raise ValueError("expected a rectangular box")
            box = lengths.astype(float) / 10.0
            total, mean_molecular = water_dipoles(xyz.astype(float) / 10.0, box, sites, charges)
            volumes.extend(np.prod(box, axis=1))
            dipoles.extend(total)
            molecular.append(mean_molecular)
            weights.append(len(xyz))
    return np.array(volumes), np.array(dipoles), float(np.average(molecular, weights=weights))


def measure_production(volumes, dipoles, molecular_e_nm, n_water, temperature_K) -> dict:
    found = properties(volumes, dipoles, n_water, temperature_K)
    blocks = [properties(volumes[i], dipoles[i], n_water, temperature_K)
              for i in np.array_split(np.arange(len(volumes)), N_BLOCKS)]
    block_sem = {key: float(np.std([b[key] for b in blocks], ddof=1) / math.sqrt(N_BLOCKS)) for key in found}
    halves = [properties(volumes[i], dipoles[i], n_water, temperature_K)
              for i in np.array_split(np.arange(len(volumes)), 2)]
    mean_m = dipoles.mean(axis=0)
    return dict(
        n_frames=len(volumes), volume_mean_nm3=float(np.mean(volumes)), **found,
        block_sem=block_sem, n_blocks=N_BLOCKS,
        half_values={key: [h[key] for h in halves] for key in found},
        # should be small: <M> is zero in a converged run
        mean_dipole_fraction=float(np.sum(mean_m ** 2) / np.mean(np.sum(dipoles ** 2, axis=1))),
        molecular_dipole_debye=molecular_e_nm * E_CHARGE * 1e-9 / DEBYE)


# =========================
# Build
# =========================
def initial_box_length_nm(n_water, density):
    return (n_water * WATER_G_PER_MOL / NA / density * 1e21) ** (1 / 3)


def pack_water(output, n_water, box_nm, seed):
    """Pack a cubic water box with packmol and add the CRYST1 record."""
    packmol = shutil.which("packmol")
    if packmol is None:
        raise RuntimeError("packmol not found: activate the polymerist-osmocoeff environment")
    low, high = 0.5, box_nm * 10 - 0.5         # keeps molecules at least 1 A apart across the boundary
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / "water.pdb").write_text(WATER_PDB)
        (folder / "pack.inp").write_text(
            f"tolerance 2.0\nfiletype pdb\nadd_box_sides 1.0\nseed {seed}\noutput packed.pdb\n"
            f"structure water.pdb\n  number {n_water}\n  inside box {low} {low} {low} "
            f"{high:.3f} {high:.3f} {high:.3f}\nend structure\n")
        with open(folder / "pack.inp") as stdin:      # packmol needs a real file on stdin
            run = subprocess.run([packmol], stdin=stdin, cwd=folder, capture_output=True, text=True,
                                 timeout=1800)
        if run.returncode != 0 or not (folder / "packed.pdb").exists():
            raise RuntimeError(f"packmol failed:\n{run.stdout[-3000:]}")
        lines = (folder / "packed.pdb").read_text().splitlines(keepends=True)
    side = box_nm * 10
    cryst1 = f"CRYST1{side:9.3f}{side:9.3f}{side:9.3f}  90.00  90.00  90.00 P 1           1\n"
    Path(output).write_text(cryst1 + "".join(l for l in lines if not l.startswith("CRYST1")))


def build_water(pdb_path, ff):
    """Same OpenFF/Interchange calls as system_build.build_replicate uses for the salt boxes."""
    off_top = Topology.from_pdb(str(pdb_path))
    interchange = system_build.create_interchange_for(ff, off_top, "TIP3P", [])
    interchange.box = system_build.box_from_cryst1(pdb_path)
    return dict(
        topology=interchange.to_openmm_topology(),
        positions=openff_to_openmm(interchange.get_positions(include_virtual_sites=True)),
        system=interchange.to_openmm_system(combine_nonbonded_forces=False, add_constrained_forces=True))


# =========================
# One replicate: the dispatcher's, with the water-specific parts replaced
# =========================
class WaterReplicate(dispatch.Replicate):
    def __init__(self, args, ff, index):
        self.args, self.ff, self.index = args, ff, index
        self.postfix = f"water_r{index}"
        self.wdir = args.wdir
        self.record = records.ReplicateRecord(self.wdir, self.postfix)
        self.build_path = self.wdir / "builds" / f"build_{self.postfix}.pkl"
        self.build_info_path = self.build_path.with_suffix(".json")
        self.start_pdb = self.wdir / "builds" / f"start_{self.postfix}.pdb"
        self.schedule = dispatch.make_schedule(args, self.postfix)
        self.lock = self.record.lock()
        self.step = "setup"

    def _seed(self) -> int:
        return self.args.packmol_seed + self.index

    def _settings(self) -> dict:
        a = self.args
        return dict(
            restraint_type=KIND, water="TIP3P", n_water=a.n_water, start_density_g_cm3=a.start_density,
            packmol_seed=self._seed(), temperature_K=a.temperature_K, pressure_bar=a.pressure_bar,
            barostat="isotropic", barostat_freq=a.barostat_freq, time_step_fs=a.time_step_fs,
            equil_nvt_ps=a.equil_nvt_ps, equil_npt_ns=a.equil_npt_ns, prod_ns=a.prod_ns,
            nvt_samples=a.nvt_samples, prod_samples=a.prod_samples,
            handoff="NPT and production continue positions, velocities and box; no minimization")

    def _fingerprint(self) -> dict:
        a = self.args
        return dict(
            recipe=system_build.BUILD_RECIPE_VERSION, kind=KIND, n_water=a.n_water,
            start_density_g_cm3=a.start_density, packmol_seed=self._seed(),
            force_field_sha256=hashlib.sha256(self.ff.to_string().encode()).hexdigest(),
            versions=system_build.software_versions())

    def _build_system(self):
        side = initial_box_length_nm(self.args.n_water, self.args.start_density)
        LOGGER.info(f"{self.postfix}: packing {self.args.n_water} waters in a {side:.4f} nm cube")
        self.lock.verify()
        self.start_pdb.parent.mkdir(parents=True, exist_ok=True)
        self.record.mark_created(self.start_pdb)
        pack_water(self.start_pdb, self.args.n_water, side, self._seed())
        return build_water(self.start_pdb, self.ff)

    def _restrained_system(self, build):
        return dispatch.stages.copy_system(build["system"])        # nothing is restrained

    def _provenance(self) -> dict:
        fingerprint = records.read_json(self.build_info_path)["fingerprint"]
        return dict(force_fields=[Path(f).name for f in self.args.ff_files],
                    force_field_sha256=fingerprint["force_field_sha256"], versions=fingerprint["versions"],
                    dispatch_version=VERSION)

    def _composition(self, topology) -> dict:
        n = topology.getNumResidues()
        return dict(n_ion1=0, n_ion2=0, n_ion_pairs=0, n_water=n, n_atoms=topology.getNumAtoms())

    def _lz_nm(self):
        return None                                                # all three box lengths are free

    def _barostat(self):
        return MonteCarloBarostat(self.args.pressure_bar * bar, self.args.temperature_K * kelvin,
                                  self.args.barostat_freq)

    def _check_charges(self, system, topology):
        found = checks.check_system_charges(system, topology, "TIP3P", {}, 0)
        if found["n_water"] != self.args.n_water:
            raise checks.ChargeCheckError(f"{found['n_water']} waters, expected {self.args.n_water}")
        return found

    def _write_metadata(self, system):
        return None

    def _after_stages(self, metadata):
        pass

    def _measure(self):
        """Density, compressibility, dielectric constant and A. A failure here never undoes completion."""
        prod = list(self.schedule)[-1]
        try:
            with open(self.build_path, "rb") as fh:
                build = pickle.load(fh)
            volumes, dipoles, molecular = read_production(
                self.wdir / prod / f"{prod}_trajectory.dcd", build["topology"], build["system"])
            found = measure_production(volumes, dipoles, molecular, self.args.n_water, self.args.temperature_K)
            self.record.data["measurements"] = found
            self.record.save()
            sem = found["block_sem"]
            LOGGER.info(f"{self.postfix}: density {found['density_g_cm3']:.5f} +/- {sem['density_g_cm3']:.5f} "
                        f"g/cm^3 | compressibility {found['compressibility_per_bar']:.3g} +/- "
                        f"{sem['compressibility_per_bar']:.2g} /bar | dielectric {found['dielectric']:.1f} +/- "
                        f"{sem['dielectric']:.1f} | A_molar {found['A_molar']:.4f} +/- {sem['A_molar']:.4f}")
        except Exception:
            LOGGER.exception(f"{self.postfix}: could not compute the water properties (rerun to retry)")

    def _export(self):
        """Nothing to convert or copy: the results are in the record (see --summary)."""
        self.lock.verify()
        self.record.data["exported"] = records.now()
        self.record.save()


# =========================
# Combine replicates
# =========================
PROPERTIES = ("density_g_cm3", "compressibility_per_bar", "dielectric", "A_molar", "A_molal", "A_phi")
MAY_DIFFER = ("packmol_seed",)


def summarize(wdir) -> dict:
    """Combine all finished replicates; writes <wdir>/pure_water_summary.json."""
    wdir = Path(wdir)
    used, skipped, settings = {}, {}, None
    for folder in sorted((wdir / records.RECORDS_DIR).glob("water_r*")):
        data = records.ReplicateRecord(wdir, folder.name).data
        if not (data["complete"] and data.get("measurements")):
            skipped[folder.name] = "not finished or not measured"
            continue
        comparable = {k: v for k, v in data["settings"].items() if k not in MAY_DIFFER}
        if settings is None:
            settings = comparable
        elif comparable != settings:
            raise SystemExit(f"{folder.name} was run with different settings than the other replicates: "
                             f"{dispatch.describe_differences(settings, comparable)}")
        used[folder.name] = data["measurements"]
    if not used:
        raise SystemExit(f"no finished pure-water replicates in {wdir}")
    combined = {}
    for key in PROPERTIES:
        values = np.array([m[key] for m in used.values()])
        entry = dict(mean=float(values.mean()), values=values.tolist())
        if len(values) > 1:
            entry["sem_between_replicates"] = float(values.std(ddof=1) / math.sqrt(len(values)))
        entry["sem_from_blocks"] = float(
            math.sqrt(sum(m["block_sem"][key] ** 2 for m in used.values())) / len(used))
        combined[key] = entry
    result = dict(written=records.now(), n_replicates=len(used), replicates=sorted(used), skipped=skipped,
                  settings=settings, properties=combined)
    records.write_json(wdir / "pure_water_summary.json", result)
    return result


def format_summary(result) -> str:
    s = result["settings"]
    lines = [f"Pure TIP3P water: {result['n_replicates']} replicate(s), {s['n_water']} waters, "
             f"{s['prod_ns']:g} ns production each, {s['temperature_K']} K, {s['pressure_bar']} bar",
             f"{'property':26s}{'mean':>12s}{'SEM (reps)':>14s}{'SEM (blocks)':>14s}"]
    for key, entry in result["properties"].items():
        between = entry.get("sem_between_replicates")
        lines.append(f"{key:26s}{entry['mean']:12.5g}{'-' if between is None else f'{between:.2g}':>14s}"
                     f"{entry['sem_from_blocks']:14.2g}")
    if result["skipped"]:
        lines.append(f"not included: {result['skipped']}")
    return "\n".join(lines)


# =========================
# Command line
# =========================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--summary", type=Path, metavar="WDIR", help="combine the finished replicates and exit")
    parser.add_argument("-n", "--name", help="working directory name, inside --cwd")
    parser.add_argument("-c", "--cwd", type=Path, default=Path.cwd())
    parser.add_argument("-rn", "--repnumber", type=int, help="run replicates 0 .. N-1 in this process")
    parser.add_argument("--rep_index", type=int, help="run only this replicate (e.g. a Slurm array task)")
    parser.add_argument("-ff", "--ff_files", nargs="+", default=["tip3p.offxml", "openff-2.3.0.offxml"],
                        help="same files and order as the salt runs")
    parser.add_argument("--n_water", type=int, default=2100)
    parser.add_argument("--start_density", type=float, default=0.98, help="g/cm^3, sets the starting box only")
    parser.add_argument("--packmol_seed", type=int, default=1000, help="replicate i uses seed + i")
    parser.add_argument("--temperature_K", type=float, default=298.15)
    parser.add_argument("--pressure_bar", type=float, default=1.01325)
    parser.add_argument("--barostat_freq", type=int, default=100)
    parser.add_argument("--time_step_fs", type=float, default=2.0, help="NPT and production (NVT uses 1 fs)")
    parser.add_argument("--equil_nvt_ps", type=float, default=50.0)
    parser.add_argument("--equil_npt_ns", type=float, default=1.0)
    parser.add_argument("--prod_ns", type=float, default=20.0)
    parser.add_argument("--nvt_samples", type=int, default=100, help="saved frames in NVT and in NPT")
    parser.add_argument("--prod_samples", type=int, default=10000, help="default: one frame every 2 ps")
    parser.add_argument("--no_tracking", action="store_true")
    parser.add_argument("--allow_cpu", action="store_true", help="run without a GPU (tests only)")
    args = parser.parse_args(argv)
    if args.summary is not None:
        return args
    if not args.name:
        parser.error("-n is required")
    if (args.repnumber is None) == (args.rep_index is None):
        parser.error("give exactly one of -rn or --rep_index")
    args.replicates = [args.rep_index] if args.rep_index is not None else list(range(args.repnumber))
    args.wdir = (args.cwd / args.name).resolve()
    for stage, schedule in dispatch.make_schedule(args, "check").items():
        if schedule.integ_params.num_steps % schedule.integ_params.num_samples:
            parser.error(f"{stage}: {schedule.integ_params.num_steps} steps cannot be divided into "
                         f"{schedule.integ_params.num_samples} equally spaced samples")
    if args.prod_samples < 2 * N_BLOCKS:
        parser.error(f"--prod_samples must be at least {2 * N_BLOCKS}")
    return args


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args(argv)
    if args.summary is not None:
        result = summarize(args.summary)
        print(format_summary(result))
        return result
    side = initial_box_length_nm(args.n_water, args.start_density)
    LOGGER.info(f"{VERSION} | {records.job_label()}")
    LOGGER.info(f"pure TIP3P water: {args.n_water} waters, {side:.3f} nm starting cube, "
                f"{args.temperature_K} K, {args.pressure_bar} bar, isotropic barostat")
    dispatch.check_gpu_available(args.allow_cpu)
    ff = ForceField(*args.ff_files)
    args.wdir.mkdir(parents=True, exist_ok=True)
    results = {}
    for index in args.replicates:
        replicate = WaterReplicate(args, ff, index)
        results[replicate.postfix] = replicate.run()
        dispatch.refresh_tracking(args)
    LOGGER.info("Summary:\n  " + "\n  ".join(f"{name}: {result}" for name, result in results.items()))
    return results


if __name__ == "__main__":
    main()
