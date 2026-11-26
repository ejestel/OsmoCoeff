"""
Flat-bottom wall-force recording and the equilibration drift report.

Carried over unchanged from osmotic_sim_dispatch_1026_bonded.py (introduced in 1026_FBP).
"""
import logging
from pathlib import Path

import numpy as np
import openmm
from openmm import CustomExternalForce
from openmm.unit import nanometer, picosecond
from polymerist.mdtools.openmmtools import execution as _polymerist_execution

LOGGER = logging.getLogger(__name__)
KJMOL_NM3_TO_BAR = 16.6053907      # 1 kJ/mol/nm^3 in bar


def _find_wall_force(system):
    """The flat-bottom force in a System (the CustomExternalForce with an 'rbf' parameter), or None."""
    for i in range(system.getNumForces()):
        f = system.getForce(i)
        if isinstance(f, CustomExternalForce) and any(
                f.getGlobalParameterName(p) == 'rbf' for p in range(f.getNumGlobalParameters())):
            return f
    return None


class WallForceReporter:
    """OpenMM reporter: total flat-bottom wall force on each wall, every `interval_steps` steps.

    Same definition as the restraint force (0.5*k*max(0, |z-z0|-rbf)^2, NOT periodic), reading k, rbf and z0
    from the Context so it always matches what the integrator is using.
    Columns: step, time_ps, Lx_nm, Ly_nm, Lz_nm, F_lower, F_upper (kJ/mol/nm, magnitude, summed over ions),
             n_lower, n_upper (ions past each wall), E_wall (kJ/mol, the restraint energy).
    Pressure on a wall = F / (Lx*Ly).
    """
    HEADER = "step,time_ps,Lx_nm,Ly_nm,Lz_nm,F_lower_kJ_mol_nm,F_upper_kJ_mol_nm,n_lower,n_upper,E_wall_kJ_mol\n"

    def __init__(self, path, atom_indices, interval_steps):
        self._file = open(path, "w", buffering=1)
        self._file.write(self.HEADER)
        self._idx = np.asarray(atom_indices, dtype=int)
        self._interval = max(1, int(interval_steps))

    def describeNextReport(self, simulation):
        steps = self._interval - simulation.currentStep % self._interval
        return {'steps': steps, 'periodic': None, 'include': ['positions']}

    def report(self, simulation, state):
        ctx = simulation.context
        k, rbf, z0 = (ctx.getParameter(n) for n in ('k', 'rbf', 'z0'))
        pos = state.getPositions(asNumpy=True).value_in_unit(nanometer)
        a, b, c = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(nanometer)
        dz = pos[self._idx, 2] - z0
        pu = (dz - rbf)[dz - rbf > 0.0]          # penetration beyond the upper wall
        pl = (-dz - rbf)[-dz - rbf > 0.0]        # penetration beyond the lower wall
        e_wall = 0.5 * k * (np.sum(pu ** 2) + np.sum(pl ** 2))
        self._file.write(
            f"{simulation.currentStep},{state.getTime().value_in_unit(picosecond):.6f},"
            f"{np.linalg.norm(a):.6f},{np.linalg.norm(b):.6f},{np.linalg.norm(c):.6f},"
            f"{k * pl.sum():.8g},{k * pu.sum():.8g},{pl.size},{pu.size},{e_wall:.8g}\n")

    def __del__(self):
        try:
            self._file.close()
        except Exception:
            pass


def install_wall_force_hook(interval_ps: float):
    """Attach a WallForceReporter to every stage Simulation that contains a flat-bottom force.

    run_simulation_schedule builds and runs each Simulation internally and has no reporter hook, so this wraps
    polymerist's initialize_simulation_and_files (looked up by name when a stage starts). A failure here is
    logged and the run goes on without the wall-force file.
    """
    original = getattr(_polymerist_execution, 'initialize_simulation_and_files', None)
    if original is None:
        LOGGER.warning("this polymerist has no execution.initialize_simulation_and_files; "
                       "the wall force will NOT be recorded")
        return
    if int(openmm.__version__.split('.')[0]) < 8:
        LOGGER.warning(f"OpenMM {openmm.__version__} < 8.0 does not support dict-style reporters; "
                       f"the wall force will NOT be recorded")
        return

    def wrapped(*a, **kw):
        simulation, sim_paths = original(*a, **kw)
        try:
            fbp = _find_wall_force(simulation.system)
            if fbp is not None:
                out = Path(kw['out_dir']) / f"{kw['prefix']}_wallforce.csv"
                dt_ps = simulation.integrator.getStepSize().value_in_unit(picosecond)
                steps = max(1, int(round(interval_ps / dt_ps)))
                atoms = [fbp.getParticleParameters(i)[0] for i in range(fbp.getNumParticles())]
                simulation.reporters.append(WallForceReporter(out, atoms, steps))
                LOGGER.info(f"wall-force reporter: {out.name} every {steps} steps ({steps * dt_ps:.3f} ps), "
                            f"{len(atoms)} restrained ions")
        except Exception:
            LOGGER.exception("could not attach the wall-force reporter; continuing without it")
        return simulation, sim_paths

    _polymerist_execution.initialize_simulation_and_files = wrapped


def _load_wallforce(path):
    d = np.atleast_1d(np.genfromtxt(path, delimiter=',', names=True))
    area = d['Lx_nm'] * d['Ly_nm']
    conv = KJMOL_NM3_TO_BAR / area
    return d['time_ps'], d['F_lower_kJ_mol_nm'] * conv, d['F_upper_kJ_mol_nm'] * conv


def _block_drift(p, nblocks=5):
    """Block means of a time series and the first-vs-last block difference.

    The significance treats each block as AR(1): n_eff = n (1-r1)/(1+r1) from the lag-1 autocorrelation. It is an
    approximation meant to flag a drift worth looking at, not a statistical test."""
    p = np.asarray(p, float)
    n = p.size // nblocks
    if n < 5:
        return None
    blocks = p[:n * nblocks].reshape(nblocks, n)
    means = blocks.mean(axis=1)
    dev = blocks - means[:, None]                       # within-block deviations, so a drift does not inflate r1
    r1 = float(np.clip(np.sum(dev[:, :-1] * dev[:, 1:]) / np.sum(dev ** 2), 0.0, 0.99))
    n_eff = max(n * (1.0 - r1) / (1.0 + r1), 2.0)
    se = blocks.std(axis=1, ddof=1) / np.sqrt(n_eff)
    drift = float(means[-1] - means[0])
    denom = float(np.hypot(se[0], se[-1]))
    return dict(n_frames=int(p.size), block_means_bar=[float(m) for m in means], drift_bar=drift,
                drift_sigma=drift / denom if denom > 0.0 else 0.0, lag1_autocorr=r1)


def wallforce_summary(npt_csv, prod_csv) -> dict:
    """Pressure on the walls (bar) over the NPT equilibration and the production run, split into blocks.

    P(t) = mean of the lower- and upper-wall force / area (what the analysis averages). Only reports."""
    out = {}
    for label, path in (('npt', npt_csv), ('prod', prod_csv)):
        if not Path(path).exists():
            continue
        _, p_lo, p_up = _load_wallforce(path)
        s = _block_drift(0.5 * (p_lo + p_up))
        if s is not None:
            s['lower_minus_upper_bar'] = float(np.mean(p_lo) - np.mean(p_up))
            out[label] = s
    return out
