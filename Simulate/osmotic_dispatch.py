#!/usr/bin/env python3
"""
Run HP or FBP osmotic-pressure simulations: ions restrained in z, MonteCarloMembraneBarostat with
XY-isotropic scaling, fixed Z and (by default) zero surface tension.

Schedule per replicate: NVT -> NPT -> production (see stages.py for how one hands over to the next).

How reruns behave (run the same command again):
  * finished replicates are skipped;
  * an unfinished replicate keeps its build and finished stages; only the interrupted stage is redone,
    from the previous stage's final state;
  * after a clear simulation failure (NaN) the replicate's generated files, including its build, are
    deleted, so that it starts afresh. Anything that cannot be deleted is listed for manual removal and
    the replicate is not run until it is gone;
  * any other error (GPU, disk, software, charge or output check) keeps the files;
  * one job at a time may work on a replicate.
Errors in one replicate do not stop the others and do not change the exit status. Check the result with
    python Simulate/replicate_status.py <working dir>
"""
import argparse
import hashlib
import logging
import math
import pickle
import sys
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

import openmm
from openmm import CustomExternalForce
from openmm.unit import femtoseconds, kelvin, kilojoule_per_mole, nanometer, nanosecond, picosecond
import openmm.unit
from openff.toolkit import ForceField
from polymerist.mdtools.openmmtools.parameters import (
    IntegratorParameters, ReporterParameters, SimulationParameters, ThermoParameters, ThermostatParameters)

import importlib.util

import checks
import measure
import outputs
import records
import stages
import system_build
import wall_force

LOGGER = logging.getLogger("osmotic_dispatch")
DISPATCH_VERSION = "osmocoeff-1"
RESTRAINT_NAMES = {'FBP': 'flat-bottomed potential', 'HP': 'harmonic potential'}


# =========================
# Inputs
# =========================
def load_salt_data(path):
    spec = importlib.util.spec_from_file_location("salt_data_mod", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def format_molality(molality: float) -> str:
    """2.0 -> '2', 2.5 -> '25', 0.1 -> '01' (used in file names)."""
    if molality % 1 == 0:
        return str(int(molality))
    return f"{molality:.1f}".replace('.', '')


def k_to_tag(k) -> str:
    """4184.0 -> 'k4184', 0.6606 -> 'k0p661'."""
    if float(k).is_integer():
        return f"k{int(k)}"
    return "k" + f"{k:.3g}".replace('.', 'p').replace('-', 'm')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('-n', '--name', required=True, help='Name of the working directory')
    parser.add_argument('-c', '--cwd', type=Path, default=Path.cwd(), help='Where the working directory goes')
    parser.add_argument('--structures_dir', type=Path, default=Path('structures'),
                        help='Folder with the packed PDBs and the ion .sdf files')
    parser.add_argument('-s', '--salt', nargs=2, required=True, help='Two ion names, e.g. Na Cl')
    parser.add_argument('-ci', '--centerion', nargs=2, required=True,
                        help='Element symbol of the restrained atom of each ion, e.g. Na Cl or N N')
    parser.add_argument('-w', '--water', required=True, choices=['TIP3P'])
    parser.add_argument('-m', '--concentrations', nargs='+', type=float, required=True, help='mol/kg')
    parser.add_argument('-rn', '--repnumber', type=int, help='Run replicates 0 .. N-1')
    parser.add_argument('--rep_index', type=int, help='Run only this replicate (e.g. a Slurm array task)')
    parser.add_argument('-ff', '--ff_files', nargs='+', required=True,
                        help='OFFXML files: paths, or names of installed force fields. Keep the water file first.')
    parser.add_argument('--extra_ff', type=Path)
    parser.add_argument('-r', '--restraint_type', choices=['HP', 'FBP'], required=True)
    parser.add_argument('--salt_data', required=True, help='Per-box salt_data_*.py file')
    parser.add_argument('--pdb_suffix', default='',
                        help='Text before the replicate number in PDB names, e.g. "l" gives nacl_35m_lr0.pdb')
    parser.add_argument('-k', type=float, help='Spring constant (kJ/mol/nm^2); default from --salt_data')
    parser.add_argument('--lz_nm', type=float, help='Box length in z; default from --salt_data')
    parser.add_argument('--z_center_nm', '--z_center', type=float, help='Restraint center; default from --salt_data')
    parser.add_argument('--delta_z', type=float, help='FBP half width; default from --salt_data')
    parser.add_argument('-du', '--distance_unit', default='nanometer',
                        choices=['angstrom', 'angstroms', 'nanometer', 'nanometers'])
    parser.add_argument('--pressure_bar', type=float, default=1.01325, help='Lateral barostat pressure')
    parser.add_argument('--surface_tension_bar_nm', type=float, default=0.0)
    parser.add_argument('--barostat_freq', type=int, default=100)
    parser.add_argument('--temperature_K', type=float, help='Default from --salt_data')
    parser.add_argument('--time_step_fs', type=float, default=2.0, help='NPT and production (NVT uses 1 fs)')
    parser.add_argument('--equil_nvt_ps', type=float, default=50.0)
    parser.add_argument('--equil_npt_ns', type=float, default=5.0)
    parser.add_argument('--prod_ns', type=float, default=20.0)
    parser.add_argument('--nvt_samples', type=int, default=100, help='Saved frames in NVT and in NPT')
    parser.add_argument('--prod_samples', type=int, default=1000)
    parser.add_argument('--wallforce_interval_ps', type=float, default=0.5, help='FBP only; 0 = off')
    parser.add_argument('--ion_charge_method', default='auto',
                        help="Charges of polyatomic ions; 'auto' = the force field's own model (NAGL)")
    parser.add_argument('--no_tracking', action='store_true',
                        help='Do not refresh the experiment tracker tables in <cwd>/tracking')
    parser.add_argument('--allow_cpu', action='store_true', help='Allow running without a GPU (tests only)')
    args = parser.parse_args(argv)

    if (args.repnumber is None) == (args.rep_index is None):
        parser.error("give exactly one of -rn or --rep_index")
    args.replicates = [args.rep_index] if args.rep_index is not None else list(range(args.repnumber))

    args.SD = load_salt_data(args.salt_data)
    box = args.SD.BOX
    args.salt_name = ''.join(args.salt)
    args.rows = {m: args.SD.lookup(args.salt_name, m) for m in args.concentrations}
    first = args.rows[args.concentrations[0]]

    unit = getattr(openmm.unit, args.distance_unit)
    args.lz_nm = box['lz'] if args.lz_nm is None else args.lz_nm
    args.z_center_nm = box['z_center'] if args.z_center_nm is None else args.z_center_nm
    args.temperature_K = box['temperature'] if args.temperature_K is None else args.temperature_K
    args.delta_z = first.delta_z_FBP if args.delta_z is None else args.delta_z
    if args.k is None:
        args.k = first.k_HP if args.restraint_type == 'HP' else first.k_FBP_wall
    args.k = float(args.k)
    args.ktag = k_to_tag(args.k)
    args.k_quantity = args.k * kilojoule_per_mole / nanometer ** 2
    args.delta_z_q = args.delta_z * unit
    args.lz = args.lz_nm * unit
    args.z_center = args.z_center_nm * unit
    args.wdir = (args.cwd / args.name).resolve()

    for stage, schedule in make_schedule(args, "check").items():
        steps, samples = schedule.integ_params.num_steps, schedule.integ_params.num_samples
        if steps % samples:
            parser.error(f"{stage}: {steps} steps cannot be divided into {samples} equally spaced samples; "
                         "the last frame must fall on the last step")
    return args


def make_schedule(args, postfix) -> dict:
    def parameters(time_step, total_time, samples, **reporter):
        return SimulationParameters(
            integ_params=IntegratorParameters(time_step=time_step, total_time=total_time, num_samples=samples),
            thermo_params=ThermoParameters(
                thermostat_params=ThermostatParameters(temperature=args.temperature_K * kelvin)),
            reporter_params=ReporterParameters(**reporter))

    nvt, npt, prod = (stages.stage_name(s, postfix) for s in stages.STAGES)
    time_step = args.time_step_fs * femtoseconds
    return {
        nvt: parameters(1.0 * femtoseconds, args.equil_nvt_ps * picosecond, args.nvt_samples, traj_ext="dcd"),
        npt: parameters(time_step, args.equil_npt_ns * nanosecond, args.nvt_samples, traj_ext="dcd"),
        prod: parameters(time_step, args.prod_ns * nanosecond, args.prod_samples),
    }


def run_settings(args, molality) -> dict:
    """A partly finished replicate may only be continued with exactly these settings."""
    return dict(
        restraint_type=args.restraint_type, salt=list(args.salt), centerion=list(args.centerion),
        water=args.water, molality=molality, n_pairs=args.rows[molality].num_particles,
        pdb_suffix=args.pdb_suffix, k=args.k, delta_z_nm=args.delta_z_q.value_in_unit(nanometer),
        z_center_nm=args.z_center.value_in_unit(nanometer), lz_nm=args.lz.value_in_unit(nanometer),
        temperature_K=args.temperature_K, pressure_bar=args.pressure_bar,
        surface_tension_bar_nm=args.surface_tension_bar_nm, barostat_freq=args.barostat_freq,
        time_step_fs=args.time_step_fs, equil_nvt_ps=args.equil_nvt_ps, equil_npt_ns=args.equil_npt_ns,
        prod_ns=args.prod_ns, nvt_samples=args.nvt_samples, prod_samples=args.prod_samples,
        wallforce_interval_ps=args.wallforce_interval_ps,
        handoff="NPT and production continue positions, velocities and box; no minimization")


def describe_differences(old, new, prefix="") -> list:
    found = []
    for key in sorted(set(old) | set(new)):
        a, b = old.get(key), new.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            found += describe_differences(a, b, f"{prefix}{key}.")
        elif a != b:
            found.append(f"{prefix}{key}: {a!r} -> {b!r}")
    return found


def load_force_field(args):
    specifiers = [str(f) for f in args.ff_files]
    if args.extra_ff is not None:
        if not args.extra_ff.exists():
            raise FileNotFoundError(f"missing extra force field file: {args.extra_ff}")
        specifiers.append(str(args.extra_ff))
    for spec in specifiers:
        LOGGER.info(f"force field {spec}: {'local file' if Path(spec).exists() else 'installed force field'}")
    return ForceField(*specifiers)


def input_paths(args, molality, replicate) -> dict:
    ion1, ion2 = (s.lower() for s in args.salt)
    folder = args.structures_dir
    return dict(
        pdb=folder / f"{ion1}{ion2}_{format_molality(molality)}m_{args.pdb_suffix}r{replicate}.pdb",
        sdf=[folder / f"{ion1}.sdf", folder / f"{ion2}.sdf"])


def preflight_inputs(args):
    """Stop before running anything if an input file is missing or a PDB has no CRYST1 record."""
    problems = []
    for molality in args.concentrations:
        for replicate in args.replicates:
            paths = input_paths(args, molality, replicate)
            missing = [str(p) for p in [paths['pdb'], *paths['sdf']] if not p.is_file()]
            problems += [f"missing {p}" for p in missing]
            if str(paths['pdb']) not in missing:
                try:
                    system_build.read_cryst1(paths['pdb'])
                except ValueError as error:
                    problems.append(str(error))
    if problems:
        raise SystemExit("Input problems:\n  " + "\n  ".join(dict.fromkeys(problems)))


def check_gpu_available(allow_cpu):
    system = openmm.System()
    system.addParticle(1.0)
    context = openmm.Context(system, openmm.VerletIntegrator(0.001))
    name = context.getPlatform().getName()
    LOGGER.info(f"OpenMM {openmm.__version__}, default platform: {name}")
    if name not in ("CUDA", "OpenCL") and not allow_cpu:
        raise SystemExit(f"No GPU: OpenMM's default platform is {name}. Check the job's GPU allocation "
                         "(Setup/check_gpu.sbatch). Use --allow_cpu only for tests.")


# =========================
# Metadata for the analysis
# =========================
def forces_in_system(system) -> list:
    """The restraint force(s) as the System really holds them (nm, kJ/mol, kJ/mol/nm^2)."""
    found = []
    for i in range(system.getNumForces()):
        force = system.getForce(i)
        if isinstance(force, CustomExternalForce):
            found.append(dict(
                index=i, type="CustomExternalForce", energy=force.getEnergyFunction(),
                n_particles=force.getNumParticles(),
                global_parameters={force.getGlobalParameterName(p): force.getGlobalParameterDefaultValue(p)
                                   for p in range(force.getNumGlobalParameters())}))
    return found


def run_metadata(args, molality, replicate, system) -> dict:
    """Same layout as the restraint_metadata json of 1026_FBP."""
    row = args.rows[molality]
    k_row = row.k_FBP_wall if args.restraint_type == 'FBP' else row.k_HP
    delta_z = args.delta_z_q.value_in_unit(nanometer)
    box = args.SD.BOX
    return dict(
        dispatch=dict(script=Path(__file__).name, version=DISPATCH_VERSION, written=records.now(),
                      openmm=openmm.__version__),
        restraint_type=args.restraint_type,
        units=dict(length="nm", k="kJ/mol/nm^2", temperature="K", time="ps"),
        salt=args.salt_name, ion1=args.salt[0], ion2=args.salt[1], center_atoms=list(args.centerion),
        molality=molality, molarity=row.molarity, n_pairs=row.num_particles,
        experimental_osmotic_coefficient=row.osmotic_coefficient,
        restraint=dict(
            k=args.k, k_salt_data=k_row, k_overridden=not math.isclose(args.k, k_row, rel_tol=1e-12),
            delta_z=delta_z, delta_z_salt_data=row.delta_z_FBP,
            delta_z_overridden=not math.isclose(delta_z, row.delta_z_FBP, rel_tol=1e-12),
            z0=args.z_center.value_in_unit(nanometer), z0_salt_data=box["z_center"]),
        box=dict(lx_salt_data=box["lx"], ly_salt_data=box["ly"], area_salt_data=box["area"],
                 lz=args.lz.value_in_unit(nanometer), n_water=box["n_water"]),
        thermo=dict(temperature=args.temperature_K, pressure_bar=args.pressure_bar,
                    surface_tension_bar_nm=args.surface_tension_bar_nm, barostat_freq_steps=args.barostat_freq),
        schedule=dict(time_step_fs=args.time_step_fs, equil_nvt_ps=args.equil_nvt_ps,
                      equil_npt_ns=args.equil_npt_ns, prod_ns=args.prod_ns, prod_samples=args.prod_samples,
                      wallforce_interval_ps=args.wallforce_interval_ps),
        salt_data=dict(path=str(args.salt_data), name=Path(args.salt_data).name,
                       sha256=records.sha256(args.salt_data)),
        replicates={f"r{replicate}": dict(forces_in_system=forces_in_system(system))},
    )


def _device_name(simulation):
    platform = simulation.context.getPlatform()
    if "DeviceName" in platform.getPropertyNames():
        return platform.getPropertyValue(simulation.context, "DeviceName")
    return None


# =========================
# One replicate
# =========================
class Replicate:
    def __init__(self, args, ff, molality, index):
        self.args, self.ff, self.molality, self.index = args, ff, molality, index
        self.mi = format_molality(molality)
        self.postfix = f"{self.mi}m_{args.ktag}_r{index}"
        self.wdir = args.wdir
        self.record = records.ReplicateRecord(self.wdir, self.postfix)
        self.build_path = self.wdir / "builds" / f"build_{self.postfix}.pkl"
        self.build_info_path = self.build_path.with_suffix(".json")
        self.metadata_path = self.wdir / f"restraint_metadata_{self.mi}m_{args.ktag}_r{index}.json"
        self.schedule = make_schedule(args, self.postfix)
        self.lock = self.record.lock()
        self.step = "setup"             # what is being done now, for error reports

    def stage_dirs(self):
        return [self.wdir / name for name in self.schedule]

    # ---------- entry point ----------
    def run(self) -> str:
        if not self.lock.acquire():
            holder = self.lock.holder()
            owner = records.job_label(holder[0]) if holder and holder[0] else "another job"
            state = holder[1] if holder else "alive"
            hint = ""
            if state == "unknown":
                hint = (" Its state cannot be determined from here. If you are sure it has stopped: "
                        f"python Simulate/replicate_status.py {self.wdir} --unlock {self.postfix}")
            LOGGER.warning(f"{self.postfix}: skipped, held by {owner} ({state}).{hint}")
            return "held by another job"
        try:
            self.record.reload()        # it may have changed before we got the lock
            return self._run_locked()
        except records.LockLost as error:
            LOGGER.error(f"{self.postfix}: {error}; leaving its files alone")
            return "lock lost"
        except Exception as error:
            return self._handle_failure(error)
        finally:
            self.lock.release()

    def _run_locked(self) -> str:
        record = self.record
        settings = self._settings()
        differences = describe_differences(record.data["settings"] or settings, settings)

        if record.data["complete"]:
            if differences:
                return self._refuse("finished with different settings; not touched", differences)
            if not record.data.get("measurements"):
                self._measure()
            if not record.data["exported"]:
                self._export()
                return "complete (results exported now)"
            LOGGER.info(f"{self.postfix}: already complete, skipped")
            return "already complete"

        if record.data["manual_cleanup"]:
            remaining = [p for p in record.data["manual_cleanup"] if Path(p).exists()]
            if remaining:
                return self._refuse("waiting for manual removal after a failure; delete these, then rerun",
                                    remaining)
            record.data["manual_cleanup"] = []
            record.data["created"] = [str(p.relative_to(self.wdir))
                                      for p in record.created_paths() if p.exists()]
            record.event("manually removed files are gone; replicate may run again")

        if differences and record.data["stages"]:
            return self._refuse("has finished stages that were run with different settings. Use the same "
                                "settings, another working directory (-n), or remove its files yourself",
                                differences)

        unknown = [str(p) for p in [*self.stage_dirs(), self.build_path, self.build_info_path]
                   if p.exists() and not record.is_ours(p)]
        if unknown:
            return self._refuse("files exist that this code has no record of creating. Check them and move "
                                "or delete them yourself", unknown)

        record.data["settings"] = settings
        record.save()

        build = self._load_or_build()
        system = self._restrained_system(build)
        record.data["provenance"] = self._provenance()
        record.data["composition"] = self._composition(build['topology'])
        record.save()
        self._run_stages(build, system)
        self._measure()
        self._export()
        return "complete"

    # ---------- what differs for other kinds of system (see pure_water.py) ----------
    def _settings(self) -> dict:
        return run_settings(self.args, self.molality)

    def _composition(self, topology) -> dict:
        return measure.composition(topology, *self.args.salt)

    def _lz_nm(self):
        """Z length imposed on every stage."""
        return self.args.lz.value_in_unit(nanometer)

    def _barostat(self):
        args = self.args
        return stages.membrane_barostat(
            args.pressure_bar, args.surface_tension_bar_nm, args.temperature_K, args.barostat_freq)

    def _write_metadata(self, system):
        self.record.mark_created(self.metadata_path)
        metadata = run_metadata(self.args, self.molality, self.index, system)
        records.write_json(self.metadata_path, metadata)
        return metadata

    def _after_stages(self, metadata):
        self._report_wall_pressure(metadata)

    def _build_system(self):
        paths = input_paths(self.args, self.molality, self.index)
        LOGGER.info(f"{self.postfix}: building from {paths['pdb']}")
        return system_build.build_replicate(
            self.args.restraint_type, paths['pdb'], paths['sdf'], self.ff, self.args.water, self.args.lz,
            self.args.ion_charge_method)

    def _refuse(self, reason, details) -> str:
        message = f"{self.postfix}: NOT run: {reason}:\n    " + "\n    ".join(details)
        LOGGER.error(message)
        records.append_failure_log(self.wdir, message)
        return "not run (see failed_replicates.log)"

    # ---------- build ----------
    def _fingerprint(self) -> dict:
        paths = input_paths(self.args, self.molality, self.index)
        return dict(
            recipe=system_build.BUILD_RECIPE_VERSION, restraint_type=self.args.restraint_type,
            water=self.args.water, ion_charge_method=self.args.ion_charge_method,
            lz_nm=self.args.lz.value_in_unit(nanometer),
            pdb_sha256=records.sha256(paths['pdb']), sdf_sha256=[records.sha256(p) for p in paths['sdf']],
            force_field_sha256=hashlib.sha256(self.ff.to_string().encode()).hexdigest(),
            versions=system_build.software_versions())

    def _load_or_build(self):
        fingerprint = self._fingerprint()
        record = self.record
        if self.build_path.exists() or self.build_info_path.exists():
            try:
                info = records.read_json(self.build_info_path)
                reasons = describe_differences(info["fingerprint"], fingerprint)
                if not reasons and records.sha256(self.build_path) != info["build_sha256"]:
                    reasons = ["the saved build file is incomplete or has changed"]
            except (OSError, ValueError, KeyError) as error:
                reasons = [f"the saved build record cannot be read ({error})"]
            if not reasons:
                LOGGER.info(f"{self.postfix}: reusing the saved build")
                with open(self.build_path, "rb") as fh:
                    return pickle.load(fh)
            message = "rebuilding because the saved build no longer matches:\n    " + "\n    ".join(reasons)
        elif record.data["stages"]:
            message = "rebuilding because the saved build is missing"
        else:
            message = None

        if message:
            if record.data["stages"]:
                message += f"\n    finished stages used the old build and are discarded: {list(record.data['stages'])}"
            LOGGER.warning(f"{self.postfix}: {message}")
            record.event(message)
            records.append_failure_log(self.wdir, f"{self.postfix}: {message}")
            self._discard_from(0)
            self._remove_or_raise([self.build_path, self.build_info_path])

        self.step = "system build"
        build = self._build_system()
        self.lock.verify()
        self.build_path.parent.mkdir(parents=True, exist_ok=True)
        record.mark_created(self.build_path)
        record.mark_created(self.build_info_path)
        with open(self.build_path, "wb") as fh:
            pickle.dump(build, fh)
        records.write_json(self.build_info_path, dict(
            fingerprint=fingerprint, build_sha256=records.sha256(self.build_path), built=records.now(),
            job=records.job_label()))
        return build

    def _restrained_system(self, build):
        args = self.args
        system = stages.copy_system(build['system'])
        atoms = system_build.restrained_atoms(
            build['topology'], *args.salt, *args.centerion, args.rows[self.molality].num_particles)
        system_build.add_restraint(system, args.restraint_type, atoms, args.k_quantity, args.delta_z_q,
                                   args.z_center, args.lz)
        system.setDefaultPeriodicBoxVectors(
            *stages.with_lz(system.getDefaultPeriodicBoxVectors(), args.lz.value_in_unit(nanometer)))
        return system

    # ---------- facts for the experiment tracker ----------
    def _provenance(self) -> dict:
        args = self.args
        paths = input_paths(args, self.molality, self.index)
        fingerprint = records.read_json(self.build_info_path)["fingerprint"]
        row = args.rows[self.molality]
        box = args.SD.BOX
        return dict(
            force_fields=[Path(f).name for f in [*args.ff_files, *([args.extra_ff] if args.extra_ff else [])]],
            force_field_sha256=fingerprint["force_field_sha256"], ion_charge_method=args.ion_charge_method,
            pdb=paths['pdb'].name, pdb_sha256=fingerprint["pdb_sha256"],
            salt_data=Path(args.salt_data).name, salt_data_sha256=records.sha256(args.salt_data),
            nominal_box_nm=[box["lx"], box["ly"], args.lz.value_in_unit(nanometer)],
            experimental_osmotic_coefficient=row.osmotic_coefficient,
            versions=fingerprint["versions"], dispatch_version=DISPATCH_VERSION)

    def _measure(self):
        """Box area and reservoir density. A failure here never undoes completion."""
        prod = list(self.schedule)[-1]
        folder = self.wdir / prod
        try:
            # The topology must come from the build: residue numbers repeat in large PDB files, and
            # OpenMM's PDB reader then drops atoms.
            with open(self.build_path, "rb") as fh:
                topology = pickle.load(fh)['topology']
            centers = {ion.upper(): element for ion, element in zip(self.args.salt, self.args.centerion)}
            found = measure.production_measurements(
                folder / f"{prod}_trajectory.dcd", topology, centers,
                self.args.z_center.value_in_unit(nanometer))
            self.record.data["measurements"] = found
            self.record.save()
            LOGGER.info(f"{self.postfix}: production mean area {found['area_mean_nm2']:.4f} nm^2, reservoir "
                        f"density {found['reservoir_density_g_cm3']:.4f} g/cm^3 "
                        f"({found['reservoir_ions_mean']:.2f} ions in the reservoir slabs on average)")
        except Exception:
            LOGGER.exception(f"{self.postfix}: could not measure area / reservoir density (rerun to retry)")

    # ---------- stages ----------
    def _remove_or_raise(self, paths):
        self.lock.verify()
        left = self.record.remove(paths)
        if left:
            raise OSError("could not delete: " + "; ".join(f"{p} ({why})" for p, why in left))

    def _discard_from(self, first_index):
        """Forget and delete stage number first_index and everything after it."""
        names = list(self.schedule)[first_index:]
        for name in names:
            self.record.data["stages"].pop(name, None)
        self.record.data["complete"] = None
        self.record.data["exported"] = None
        self.record.data["measurements"] = None
        self.record.save()
        self._remove_or_raise([self.wdir / name for name in names])

    def _stage_is_finished(self, name) -> bool:
        done = self.record.data["stages"].get(name)
        state = stages.final_state_path(self.wdir, name)
        return bool(done) and state.is_file() and records.sha256(state) == done["final_state_sha256"]

    def _check_charges(self, system, topology):
        paths = input_paths(self.args, self.molality, self.index)
        return checks.check_system_charges(
            system, topology, self.args.water, system_build.ion_residue_info(*self.args.salt, paths['sdf']),
            self.args.rows[self.molality].num_particles)

    def _run_stages(self, build, system):
        args = self.args
        names = list(self.schedule)
        first = next((i for i, n in enumerate(names) if not self._stage_is_finished(n)), len(names))
        if first < len(names):
            self._discard_from(first)
            if first:
                LOGGER.info(f"{self.postfix}: resuming at {names[first]}; keeping {names[:first]}")
        lz_nm = self._lz_nm()
        metadata = self._write_metadata(system)

        for index in range(first, len(names)):
            name, params = names[index], self.schedule[names[index]]
            summary = self._check_charges(system, build['topology'])
            LOGGER.info(f"{self.postfix}: charge check passed: {summary}")
            self.lock.verify()
            self.record.mark_created(self.wdir / name)
            self.step = name
            LOGGER.info(f"[{name}] starting | {records.job_label()}")
            if index == 0:
                simulation, paths, start_box = stages.run_first_stage(
                    self.wdir, name, params, build['topology'], system, build['positions'], lz_nm)
            else:
                barostat = self._barostat()
                simulation, paths, start_box = stages.run_continuation(
                    self.wdir, name, params, build['topology'], system,
                    stages.final_state_path(self.wdir, names[index - 1]), lz_nm, barostat, args.allow_cpu)
            platform = stages.check_platform(simulation, args.allow_cpu)
            device = _device_name(simulation)
            checks.check_finite_energy(simulation.context)
            # check the charges again on the System that was actually simulated
            self._check_charges(simulation.system, simulation.topology)

            self.lock.verify()
            final_state = stages.final_state_path(self.wdir, name)
            stages.save_final_state(simulation, final_state)
            end_box = checks.check_stage_outputs(
                paths, final_state, system.getNumParticles(), params.integ_params.num_samples,
                params.integ_params.num_steps, params.integ_params.time_step)
            self.record.data["stages"][name] = dict(
                finished=records.now(), job=records.job_label(), platform=platform, device=device,
                code=measure.code_version(),
                start_box_nm=start_box, end_box_nm=end_box,
                final_state_sha256=records.sha256(final_state))
            self.record.data["n_atoms"] = system.getNumParticles()
            self.record.save()
            LOGGER.info(f"[{name}] passed checks | box (nm) start "
                        f"{' x '.join(f'{v:.4f}' for v in start_box)} | end "
                        f"{' x '.join(f'{v:.4f}' for v in end_box)} | {records.job_label()}")
            del simulation

        self.record.data["complete"] = dict(time=records.now(), job=records.job_label())
        self.record.save()
        LOGGER.info(f"{self.postfix}: COMPLETE")
        self._after_stages(metadata)

    def _report_wall_pressure(self, metadata):
        """FBP equilibration check; reports only, nothing is changed or discarded."""
        try:
            npt, prod = list(self.schedule)[1:]
            summary = wall_force.wallforce_summary(
                self.wdir / npt / f"{npt}_wallforce.csv", self.wdir / prod / f"{prod}_wallforce.csv")
            if not summary:
                return
            metadata['replicates'][f'r{self.index}']['wallforce_summary'] = summary
            records.write_json(self.metadata_path, metadata)
            for stage, s in summary.items():
                LOGGER.info(f"[{self.postfix}] wall pressure {stage}: blocks (bar) "
                            f"{', '.join(f'{m:.1f}' for m in s['block_means_bar'])}; "
                            f"last-first = {s['drift_bar']:+.1f} bar ({s['drift_sigma']:+.1f} sigma, approx); "
                            f"lower-upper = {s['lower_minus_upper_bar']:+.1f} bar")
            if 'prod' in summary and abs(summary['prod']['drift_sigma']) > 3.0:
                LOGGER.warning(f"[{self.postfix}] production wall pressure still drifts: consider a longer NPT "
                               "equilibration or discarding the start of production")
        except Exception:
            LOGGER.exception(f"[{self.postfix}] could not summarise the wall-force record")

    def _export(self):
        """A failed export does not undo completion: rerunning retries only the export."""
        self.step = "result export"
        prod = list(self.schedule)[-1]
        self.lock.verify()
        outputs.export_replicate(self.record, self.wdir, self.mi, self.args.ktag, self.index, self.postfix,
                                 self.record.data["n_atoms"], self.schedule[prod].integ_params.num_samples)
        self.record.data["exported"] = records.now()
        self.record.save()

    # ---------- failures ----------
    def _handle_failure(self, error) -> str:
        summary = f"{type(error).__name__}: {error}"
        LOGGER.error(f"{self.postfix}: {summary}", exc_info=error)
        record = self.record
        finished = [n for n in self.schedule if n in record.data["stages"]]
        running = self.step

        if record.data["complete"]:
            category, action = "export", "replicate is complete; its files are kept. Rerun to retry the export"
        elif checks.is_clear_simulation_failure(error):
            category = "simulation"
            action = self._clean_up_failed_replicate()
        else:
            category = "kept"
            action = ("not a clear simulation failure: files kept. A rerun reuses the build and finished "
                      f"stages {finished} and redoes the rest")
        message = f"{self.postfix} | during {running} | {summary} | {action}"
        try:
            record.data["failures"].append(dict(
                time=records.now(), job=records.job_label(), stage=running, category=category, error=summary))
            record.save()
        except OSError:
            LOGGER.exception("could not update the replicate record")
        try:
            records.append_failure_log(self.wdir, message)
        except OSError:
            LOGGER.exception(f"could not write {records.FAILURE_LOG}")
        LOGGER.error(message)
        return {"simulation": "failed (simulation)", "kept": "unfinished (error, files kept)",
                "export": "complete, export failed"}[category]

    def _clean_up_failed_replicate(self) -> str:
        try:
            self.lock.verify()
            self.record.data["stages"] = {}
            self.record.data["measurements"] = None
            self.record.save()
            left = self.record.remove(self.record.created_paths())
        except records.LockLost:
            return "lock lost: nothing deleted"
        except OSError as error:
            left = [(str(p), str(error)) for p in self.record.created_paths() if p.exists()]
        if not left:
            return "clear simulation failure: deleted this replicate's generated files, including its build"
        self.record.data["manual_cleanup"] = [p for p, _ in left]
        listing = "; ".join(f"{p} ({why})" for p, why in left)
        return ("clear simulation failure, but some files could not be deleted. DELETE THESE MANUALLY before "
                f"rerunning (other builds can still be reused): {listing}")


def refresh_tracking(args):
    """Update the experiment tables after each replicate. Never allowed to affect a run."""
    if args.no_tracking:
        return
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Tracking"))
        import track
        if track.DEFAULT_PLAN.is_file():
            track.refresh(args.cwd.resolve(), track.DEFAULT_PLAN)
    except Exception:
        LOGGER.warning("could not refresh the experiment tracker; run Tracking/track.py by hand", exc_info=True)


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args(argv)
    LOGGER.info(f"{DISPATCH_VERSION} | {records.job_label()}")
    LOGGER.info(f"{args.restraint_type} ({RESTRAINT_NAMES[args.restraint_type]}), k={args.k} ({args.ktag}), "
                f"Lz={args.lz_nm} nm, z0={args.z_center_nm} nm, delta_z={args.delta_z}, T={args.temperature_K} K, "
                f"salt data {args.salt_data}")
    preflight_inputs(args)
    check_gpu_available(args.allow_cpu)
    ff = load_force_field(args)
    args.wdir.mkdir(parents=True, exist_ok=True)

    if args.restraint_type == 'FBP' and args.wallforce_interval_ps > 0:
        wall_force.install_wall_force_hook(args.wallforce_interval_ps)

    results = {}
    for molality in args.concentrations:
        for index in args.replicates:
            replicate = Replicate(args, ff, molality, index)
            results[replicate.postfix] = replicate.run()
            refresh_tracking(args)

    LOGGER.info("Summary:\n  " + "\n  ".join(f"{name}: {result}" for name, result in results.items()))
    return results


if __name__ == '__main__':
    main()
