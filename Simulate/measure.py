"""
Facts and quick measurements saved in each replicate's record, for the experiment tracker.

These are bookkeeping numbers computed from ALL production frames. They do not replace the analysis,
which may treat the data differently (for example by discarding frames).
"""
import hashlib
import subprocess
from pathlib import Path

import numpy as np

RESERVOIR_SLAB_NM = 1.0
_AMU_PER_NM3_TO_G_PER_CM3 = 1.66053907e-3


def composition(topology, ion1, ion2) -> dict:
    """Number of ions of each kind and of waters (every other residue)."""
    names = [r.name for r in topology.residues()]
    n_ion1, n_ion2 = names.count(ion1.upper()), names.count(ion2.upper())
    return dict(n_ion1=n_ion1, n_ion2=n_ion2, n_ion_pairs=n_ion1 if n_ion1 == n_ion2 else None,
                n_water=len(names) - n_ion1 - n_ion2, n_atoms=topology.getNumAtoms())


def code_version() -> dict:
    """Hash of the simulation code, plus the git commit when it can be read (not on a Globus copy)."""
    folder = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(folder.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    found = dict(code_sha256=digest.hexdigest()[:16], git_commit=None)

    def git(*args):
        return subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, timeout=30)

    try:
        head = git("rev-parse", "--short", "HEAD")
        if head.returncode == 0:
            changed = git("status", "--porcelain", "--", str(folder))
            found["git_commit"] = head.stdout.strip() + ("+uncommitted" if changed.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        pass
    return found


def molecule_sites(topology, ion_centers) -> tuple:
    """One site per molecule: (atom indices, molecule masses in amu, is_ion flags).

    ion_centers: {ion residue name: element symbol of its center atom}. Water is placed at its oxygen.
    """
    sites, masses, is_ion = [], [], []
    for residue in topology.residues():
        atoms = list(residue.atoms())
        element = ion_centers.get(residue.name, "O")
        centers = [a.index for a in atoms if a.element.symbol == element]
        if len(centers) != 1:
            raise ValueError(f"residue {residue.name} has {len(centers)} atoms of element {element}")
        sites.append(centers[0])
        masses.append(sum(a.element.mass._value for a in atoms))
        is_ion.append(residue.name in ion_centers)
    return np.array(sites), np.array(masses), np.array(is_ion)


def production_measurements(dcd, topology, ion_centers, z_center_nm, slab_nm=RESERVOIR_SLAB_NM,
                            chunk=100) -> dict:
    """Box area and reservoir density over all production frames.

    Reservoir: molecules at least Lz/2 - slab_nm from the restraint center (periodic distance), i.e.
    the outermost slab_nm at each end of the box. Density = their mass / (2 * slab_nm * Lx * Ly).
    This is the definition of reservoir_density() in the HP analysis.
    """
    from mdtraj.formats import DCDTrajectoryFile
    sites, masses, is_ion = molecule_sites(topology, ion_centers)
    areas, densities, ions_there, lz_values = [], [], [], []
    with DCDTrajectoryFile(str(dcd)) as handle:
        while True:
            xyz, lengths, _ = handle.read(chunk)
            if len(xyz) == 0:
                break
            z = xyz[:, sites, 2] / 10.0
            box = lengths / 10.0
            lz = box[:, 2][:, None]
            from_center = z - z_center_nm
            from_center -= lz * np.round(from_center / lz)
            inside = np.abs(from_center) >= lz / 2 - slab_nm
            area = box[:, 0] * box[:, 1]
            densities.extend((inside * masses).sum(axis=1) / (2 * slab_nm * area) * _AMU_PER_NM3_TO_G_PER_CM3)
            ions_there.extend((inside & is_ion).sum(axis=1))
            areas.extend(area)
            lz_values.extend(box[:, 2])
    return dict(
        n_frames=len(areas),
        area_mean_nm2=float(np.mean(areas)), area_std_nm2=float(np.std(areas)),
        lz_mean_nm=float(np.mean(lz_values)),
        reservoir_density_g_cm3=float(np.mean(densities)),
        reservoir_density_frame_std=float(np.std(densities)),
        reservoir_ions_mean=float(np.mean(ions_there)),
        reservoir_slab_nm=slab_nm)
