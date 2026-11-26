"""
Checks that decide whether a system may be run and whether a stage's output may be accepted.
"""
import csv
import math
import re
import struct
from pathlib import Path

import numpy as np
import openmm
from openmm.unit import elementary_charge, kilojoule_per_mole, nanometer, picosecond

TIP3P_CHARGES = {"O": -0.834, "H": 0.417}     # e, Jorgensen et al. 1983
CHARGE_TOL = 1e-4
SYSTEM_CHARGE_TOL = 1e-3
BOX_TOL_NM = 1e-4


class ChargeCheckError(RuntimeError):
    """The system about to be simulated has wrong charges or wrong composition."""


class OutputCheckError(RuntimeError):
    """A stage's output files are incomplete or damaged (not evidence that the physics failed)."""


class SimulationBlewUp(RuntimeError):
    """Non-finite coordinates, velocities or energy: a clear simulation failure."""


_BLEW_UP = re.compile(r"(Particle (coordinate|position)|Energy) is (NaN|infinite)")


def is_clear_simulation_failure(error) -> bool:
    """Only these delete a replicate's files. GPU, disk, software and unknown errors keep them."""
    return isinstance(error, SimulationBlewUp) or bool(_BLEW_UP.search(str(error)))


# =========================
# Charges and composition
# =========================
def check_system_charges(system, topology, water_model, ion_info, expected_pairs):
    """Check the charges OpenMM will actually use.

    ion_info: {residue name: (formal charge, number of atoms)} for the two ions.
    """
    if water_model != "TIP3P":
        raise ChargeCheckError(f"no reference charges for water model {water_model!r}; only TIP3P is supported")
    nonbonded = [f for f in system.getForces() if isinstance(f, openmm.NonbondedForce)]
    if len(nonbonded) != 1:
        raise ChargeCheckError(f"expected exactly one NonbondedForce, found {len(nonbonded)}")
    force = nonbonded[0]
    q = np.array([force.getParticleParameters(i)[0].value_in_unit(elementary_charge)
                  for i in range(force.getNumParticles())])
    if len(q) != topology.getNumAtoms():
        raise ChargeCheckError(f"System has {len(q)} particles but the topology has {topology.getNumAtoms()}")
    if force.getNumParticleParameterOffsets():
        raise ChargeCheckError("NonbondedForce has parameter offsets; the charges cannot be verified")

    ion_counts = {name: 0 for name in ion_info}
    n_water = 0
    for residue in topology.residues():
        atoms = list(residue.atoms())
        charges = q[[a.index for a in atoms]]
        if residue.name in ion_info:
            formal, n_atoms = ion_info[residue.name]
            if len(atoms) != n_atoms or abs(charges.sum() - formal) > CHARGE_TOL:
                raise ChargeCheckError(f"ion {residue.name}: {len(atoms)} atoms with net charge "
                                       f"{charges.sum():+.5f}, expected {n_atoms} atoms and {formal:+.0f}")
            ion_counts[residue.name] += 1
            continue
        elements = sorted(a.element.symbol for a in atoms)
        if elements != ["H", "H", "O"]:
            raise ChargeCheckError(f"residue {residue.name} with elements {elements} is neither water nor an ion")
        for atom, charge in zip(atoms, charges):
            if abs(charge - TIP3P_CHARGES[atom.element.symbol]) > CHARGE_TOL:
                raise ChargeCheckError(f"water {atom.element.symbol} charge is {charge:+.4f} e, expected "
                                       f"{TIP3P_CHARGES[atom.element.symbol]:+.3f} (atom {atom.index})")
        n_water += 1

    for name, count in ion_counts.items():
        if count != expected_pairs:
            raise ChargeCheckError(f"{count} {name} ions, salt data expects {expected_pairs}")
    if abs(q.sum()) > SYSTEM_CHARGE_TOL:
        raise ChargeCheckError(f"system net charge is {q.sum():+.4f} e")
    return dict(n_water=n_water, ions=ion_counts, net_charge=float(q.sum()))


# =========================
# Trajectory and state files
# =========================
def read_dcd_boxes(path, n_atoms, n_frames):
    """Verify the byte layout of an OpenMM DCD file and return the box lengths (nm), shape (n_frames, 3).

    Every byte is accounted for: this detects truncated files and files that two processes wrote to,
    both of which can still carry a normal-looking header.
    """
    path = Path(path)
    if not path.is_file():
        raise OutputCheckError(f"{path} does not exist")
    size = path.stat().st_size
    with open(path, "rb") as fh:
        def read(n):
            data = fh.read(n)
            if len(data) != n:
                raise OutputCheckError(f"{path}: file ends inside the header or a frame")
            return data

        def integer():
            return struct.unpack("<i", read(4))[0]

        if integer() != 84 or read(4) != b"CORD":
            raise OutputCheckError(f"{path}: not an OpenMM DCD file")
        header_frames = integer()
        read(76)
        if integer() != 84:
            raise OutputCheckError(f"{path}: damaged header")
        title = integer()
        read(title)
        if integer() != title:
            raise OutputCheckError(f"{path}: damaged title block")
        marker, file_atoms, end = integer(), integer(), integer()
        if marker != 4 or end != 4:
            raise OutputCheckError(f"{path}: damaged atom-count block")
        if file_atoms != n_atoms:
            raise OutputCheckError(f"{path}: {file_atoms} atoms, expected {n_atoms}")
        if header_frames != n_frames:
            raise OutputCheckError(f"{path}: header lists {header_frames} frames, expected {n_frames}")
        header_size = fh.tell()
        frame_size = 56 + 3 * (8 + 4 * n_atoms)
        expected = header_size + n_frames * frame_size
        if size != expected:
            raise OutputCheckError(f"{path}: size is {size} bytes, expected {expected} for {n_frames} frames")

        boxes = np.empty((n_frames, 3))
        for frame in range(n_frames):
            fh.seek(header_size + frame * frame_size)
            if integer() != 48:
                raise OutputCheckError(f"{path}: bad box record in frame {frame}")
            cell = struct.unpack("<6d", read(48))
            boxes[frame] = cell[0], cell[2], cell[5]
            if integer() != 48:
                raise OutputCheckError(f"{path}: bad box record in frame {frame}")
            for _ in range(3):
                if integer() != 4 * n_atoms:
                    raise OutputCheckError(f"{path}: bad coordinate record in frame {frame}")
                xyz = np.frombuffer(read(4 * n_atoms), dtype="<f4")
                if integer() != 4 * n_atoms:
                    raise OutputCheckError(f"{path}: bad coordinate record in frame {frame}")
                if not np.isfinite(xyz).all():
                    raise SimulationBlewUp(f"{path}: Particle coordinate is NaN or infinite in frame {frame}")
    if not (np.isfinite(boxes).all() and (boxes > 0).all()):
        raise OutputCheckError(f"{path}: invalid box lengths")
    return boxes / 10.0


def check_state_data(path, n_rows, last_step):
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        raise OutputCheckError(f"{path} is empty")
    header = [h.lstrip("#").strip('"') for h in rows[0]]
    body = rows[1:]
    if len(body) != n_rows or any(len(r) != len(header) for r in body):
        raise OutputCheckError(f"{path}: expected {n_rows} complete rows, found {len(body)}")
    try:
        steps = [int(r[header.index("Step")]) for r in body]
        values = [float(r[i]) for r in body for i, name in enumerate(header)
                  if name.startswith(("Potential", "Temperature", "Box Volume"))]
    except ValueError as error:
        raise OutputCheckError(f"{path}: unreadable value ({error})") from error
    if not all(map(math.isfinite, values)):
        raise SimulationBlewUp(f"{path}: Energy is NaN or infinite in the state data")
    if any(b <= a for a, b in zip(steps, steps[1:])) or steps[-1] != last_step:
        raise OutputCheckError(f"{path}: steps are not increasing up to {last_step} (last is {steps[-1]})")


def load_state(path):
    with open(path) as fh:
        return openmm.XmlSerializer.deserialize(fh.read())


def box_lengths_nm(box_vectors):
    """Lengths of the three box vectors (orthorhombic boxes)."""
    return [float(np.linalg.norm(v.value_in_unit(nanometer) if hasattr(v, "value_in_unit") else v))
            for v in box_vectors]


def check_stage_outputs(paths, final_state_path, n_atoms, n_frames, n_steps, time_step):
    """Raise unless this stage ran to its last step and its files agree with each other."""
    state = load_state(final_state_path)
    positions = state.getPositions(asNumpy=True).value_in_unit(nanometer)
    velocities = state.getVelocities(asNumpy=True).value_in_unit(nanometer / picosecond)
    if not (np.isfinite(positions).all() and np.isfinite(velocities).all()):
        raise SimulationBlewUp(f"{final_state_path}: Particle position is NaN or infinite")
    if len(positions) != n_atoms:
        raise OutputCheckError(f"{final_state_path}: {len(positions)} atoms, expected {n_atoms}")
    expected_time = n_steps * time_step.value_in_unit(picosecond)
    if state.getStepCount() != n_steps or abs(state.getTime().value_in_unit(picosecond) - expected_time) > 1e-3:
        raise OutputCheckError(f"{final_state_path}: step {state.getStepCount()}, expected {n_steps}")

    check_state_data(paths.state_data_path, n_frames, n_steps)
    boxes = read_dcd_boxes(paths.trajectory_path, n_atoms, n_frames)
    final_box = box_lengths_nm(state.getPeriodicBoxVectors())
    if np.max(np.abs(boxes[-1] - final_box)) > BOX_TOL_NM:
        raise OutputCheckError(f"{paths.trajectory_path}: last frame box {boxes[-1].round(4).tolist()} does not "
                               f"match the final state {np.round(final_box, 4).tolist()}")
    return final_box


def check_xtc_matches_dcd(xtc_path, dcd_boxes):
    """The converted copy must hold the same frames as the DCD."""
    from mdtraj.formats import XTCTrajectoryFile
    try:
        with XTCTrajectoryFile(str(xtc_path)) as xtc:
            _, _, _, vectors = xtc.read()
    except Exception as error:
        raise OutputCheckError(f"{xtc_path} cannot be read: {error}") from error
    if len(vectors) != len(dcd_boxes):
        raise OutputCheckError(f"{xtc_path}: {len(vectors)} frames, DCD has {len(dcd_boxes)}")
    if np.max(np.abs(np.linalg.norm(vectors, axis=2) - dcd_boxes)) > BOX_TOL_NM:
        raise OutputCheckError(f"{xtc_path}: box sizes differ from the DCD")


def check_finite_energy(context):
    energy = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilojoule_per_mole)
    if not math.isfinite(energy):
        raise SimulationBlewUp("Energy is NaN or infinite")
