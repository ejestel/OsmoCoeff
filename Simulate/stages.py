"""
Run one simulation stage and hand its end state to the next.

NVT   starts from the built system: polymerist's runner, which minimizes and starts with zero velocities.
NPT   starts from NVT's final state:  same positions, velocities and box; no minimization.
prod  starts from NPT's final state:  same positions, velocities and box; no minimization.

Each stage writes <stage>_final_state.xml only after its last step. The next stage (also when resuming
an interrupted job, on any GPU) starts from that file. polymerist's <stage>_state.xml is rewritten during
the run, so its existence does not show that a stage finished.

Box: every replicate keeps its own X and Y. Z is set to the requested Lz. The membrane barostat
(XY isotropic, Z fixed) is active in NPT and production.
"""
import logging
import os
from pathlib import Path

import numpy as np
import openmm
from openmm import MonteCarloMembraneBarostat, Vec3, XmlSerializer
from openmm.unit import bar, kelvin, nanometer
from polymerist.mdtools.openmmtools import execution as polymerist_execution
from polymerist.mdtools.openmmtools.serialization.system import serialize_system
from polymerist.mdtools.openmmtools.serialization.topology import serialize_topology_from_simulation

import checks

LOGGER = logging.getLogger(__name__)
STAGES = ("equil_sim_NVT", "equil_sim_NPT", "prod_sim")


def stage_name(stage, postfix):
    return f"{stage}_{postfix}"


def final_state_path(wdir, name):
    return Path(wdir) / name / f"{name}_final_state.xml"


def copy_system(system):
    return XmlSerializer.deserialize(XmlSerializer.serialize(system))


def with_lz(box_vectors, lz_nm):
    """Same box, with the length of the third vector set to lz_nm (None: unchanged, for pure water)."""
    a, b, c = box_vectors
    if lz_nm is None:
        return a, b, c
    xyz = c.value_in_unit(nanometer)
    length = float(np.linalg.norm([xyz[0], xyz[1], xyz[2]]))
    if length == 0:
        raise ValueError("periodic box vector has zero length")
    return a, b, Vec3(*(v * lz_nm / length for v in xyz)) * nanometer


def set_topology_box(topology, box_vectors):
    """Topology wants one Quantity holding all three vectors; this also fixes the CRYST1 line of saved PDBs."""
    topology.setPeriodicBoxVectors([v.value_in_unit(nanometer) for v in box_vectors] * nanometer)


def membrane_barostat(pressure_bar, surface_tension_bar_nm, temperature_K, frequency):
    return MonteCarloMembraneBarostat(
        pressure_bar * bar,
        surface_tension_bar_nm * bar * nanometer,
        temperature_K * kelvin,
        MonteCarloMembraneBarostat.XYIsotropic,
        MonteCarloMembraneBarostat.ZFixed,
        frequency)


def save_final_state(simulation, path):
    """Atomic, so that this file exists only when it is complete."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    simulation.saveState(str(tmp))
    os.replace(tmp, path)


def check_platform(simulation, allow_cpu):
    name = simulation.context.getPlatform().getName()
    if name not in ("CUDA", "OpenCL") and not allow_cpu:
        raise RuntimeError(f"OpenMM chose the {name} platform instead of a GPU (use --allow_cpu for tests)")
    return name


def run_first_stage(wdir, name, params, topology, system, positions, lz_nm):
    """NVT from the built system. Returns (simulation, paths, start box in nm)."""
    system = copy_system(system)
    box = with_lz(system.getDefaultPeriodicBoxVectors(), lz_nm)
    system.setDefaultPeriodicBoxVectors(*box)
    set_topology_box(topology, box)
    history = polymerist_execution.run_simulation_schedule(
        working_dir=Path(wdir), schedule={name: params}, init_top=topology,
        init_sys=system, init_pos=positions, return_history=True)
    return history[name]["simulation"], history[name]["paths"], checks.box_lengths_nm(box)


def prepare_continuation(wdir, name, params, topology, system, previous_final_state, lz_nm, barostat):
    """Create the next stage's Simulation holding the previous stage's positions, velocities and box.

    No step has been taken when this returns, and nothing is minimized.
    """
    previous = checks.load_state(previous_final_state)
    box = with_lz(previous.getPeriodicBoxVectors(), lz_nm)
    system = copy_system(system)
    system.addForce(barostat)
    system.setDefaultPeriodicBoxVectors(*box)
    set_topology_box(topology, box)
    # looked up on the module at call time, so that the wall-force reporter hook applies
    simulation, paths = polymerist_execution.initialize_simulation_and_files(
        out_dir=Path(wdir) / name, prefix=name, sim_params=params,
        topology=topology, system=system, positions=previous.getPositions(), state=None)
    simulation.context.setPeriodicBoxVectors(*box)
    simulation.context.setPositions(previous.getPositions())
    simulation.context.setVelocities(previous.getVelocities())
    return simulation, paths, checks.box_lengths_nm(box)


def run_continuation(wdir, name, params, topology, system, previous_final_state, lz_nm, barostat, allow_cpu):
    Path(wdir).mkdir(exist_ok=True)
    simulation, paths, start_box = prepare_continuation(
        wdir, name, params, topology, system, previous_final_state, lz_nm, barostat)
    check_platform(simulation, allow_cpu)
    checks.check_finite_energy(simulation.context)
    serialize_topology_from_simulation(paths.topology_path, simulation)   # the configuration at stage start
    serialize_system(paths.system_path, simulation.system)
    LOGGER.info(f"[{name}] continuing from {Path(previous_final_state).name} without minimization")
    simulation.step(params.integ_params.num_steps)
    return simulation, paths, start_box
