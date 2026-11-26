"""
Build one replicate's OpenMM system and add the HP or FBP restraint.

The force-field, charge, box and restraint code is carried over from osmotic_sim_dispatch_1026_bonded.py.
Intended differences:
  * a PDB without a CRYST1 record is an error (it used to fall back to the atom bounding box);
  * building and adding the restraint are separate functions; saving/reusing builds is in dispatch code.
Tests/test_regression_old_dispatch.py compares the resulting Systems with the old script's.

Requirements for a polyatomic ion X: <structures>/x.pdb with CONECT records, <structures>/x.sdf with the
right formal charge, and PDB residue name = ion name in upper case (NH4, NO3). Use element symbols for
the center atoms (e.g. -ci N N).
"""
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import openmm
from openmm import CustomExternalForce
from openmm.app import PDBFile
from openmm.unit import angstrom, nanometer
from openff.toolkit import Molecule, Topology
from openff.units import unit as off_unit
from polymerist.mdtools.openfftools import GTR, boxvectors
from polymerist.mdtools.openfftools.solvation.solvents import water_TIP3P
from polymerist.mdtools.openfftools.unitsys import openff_to_openmm

# Increase this whenever a change below can alter a built system: saved builds are then rebuilt.
BUILD_RECIPE_VERSION = 1


def software_versions() -> dict:
    found = {"openmm": openmm.__version__}
    for package in ("polymerist", "openff-toolkit", "openff-interchange", "openff-nagl",
                    "openff-nagl-models", "rdkit", "openeye-toolkits"):
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = None
    return found


def read_cryst1(pdb_path):
    """Box lengths (Angstrom) from the PDB CRYST1 record, i.e. the packed box (e.g. 48x48x180 A)."""
    with open(pdb_path) as fh:
        for line in fh:
            if line.startswith('CRYST1'):
                return np.array([float(line[6:15]), float(line[15:24]), float(line[24:33])])
    raise ValueError(f"no CRYST1 record in {pdb_path}: add the packed box size to the PDB before running "
                     "(the atom bounding box is smaller by the packmol tolerance)")


def box_from_cryst1(pdb_path):
    return boxvectors.xyz_to_box_vectors(read_cryst1(pdb_path) * off_unit.angstrom)


def _symmetrize_charges(mol):
    """Average partial charges over atoms that are equivalent by graph symmetry (elements + connectivity only;
    bond orders and formal charges are ignored, so the three O of NO3- are equivalent despite the Kekule form).
    Keeps the total charge exactly."""
    import networkx as nx
    from networkx.algorithms.isomorphism import GraphMatcher
    g = nx.Graph()
    for a in mol.atoms:
        g.add_node(mol.atom_index(a), z=a.atomic_number)
    for b in mol.bonds:
        g.add_edge(mol.atom_index(b.atom1), mol.atom_index(b.atom2))
    orbit = {i: {i} for i in g.nodes}
    for auto in GraphMatcher(g, g, node_match=lambda a, b: a['z'] == b['z']).isomorphisms_iter():
        for i, j in auto.items():
            orbit[i].add(j)
    q = np.array([float(x.m_as(off_unit.elementary_charge)) for x in mol.partial_charges])
    q_sym = np.array([np.mean([q[j] for j in orbit[i]]) for i in range(len(q))])
    mol.partial_charges = q_sym * off_unit.elementary_charge


def resolve_ion_charge_method(ff, requested):
    """'auto' = the charge model the force field itself would use (NAGL model of openff-2.3.0, else am1bcc)."""
    if requested != 'auto':
        return requested
    try:
        return ff.get_parameter_handler('NAGLCharges').model_file
    except Exception:
        return 'am1bcc'


def load_ion_molecules(sdf_paths, ff, charge_method):
    """Read the ion SDFs. Polyatomic ions get partial charges assigned here (once) with the model from
    --ion_charge_method (default: the force field's own), symmetrised over equivalent atoms; monatomic ions keep
    the force field's library charges (as before). Returns (molecules, polyatomic_ions_with_charges)."""
    mols = [Molecule.from_file(p) for p in sdf_paths]
    method = resolve_ion_charge_method(ff, charge_method)
    charged = []
    for m in mols:
        if m.n_atoms > 1:
            if method.endswith('.pt'):          # NAGL model: needs the NAGL wrapper, which GTR may not include
                m.assign_partial_charges(method)
            else:
                m.assign_partial_charges(method, toolkit_registry=GTR)
            _symmetrize_charges(m)
            charged.append(m)
            print(f"  {m.to_smiles()}: method {method}, total charge {m.total_charge}, partial charges "
                  f"{[round(float(q.m), 4) for q in m.partial_charges]}")
    return mols, charged


def topology_from_packmol_pdb(pdb_path, ion_mols):
    """OpenFF Topology (with positions) for a packmol box of TIP3P-type water + the given ions.

    All-monatomic ions: Topology.from_pdb, exactly as before. Otherwise: from_pdb's polymer perception cannot
    handle charged polyatomic ions, so use the OpenMM PDB topology (bonds from CONECT / water templates) and match
    each molecule to its template by graph isomorphism (formal charges and bond orders come from the templates)."""
    if all(m.n_atoms == 1 for m in ion_mols):
        return Topology.from_pdb(pdb_path, unique_molecules=ion_mols)

    pdb = PDBFile(pdb_path)
    water = Molecule.from_mapped_smiles("[H:1][O:3][H:2]")      # H, H, O: the order in structures/water.pdb
    top = Topology.from_openmm(pdb.topology, unique_molecules=[water, *ion_mols])

    # the positions below are taken in PDB order, so the OpenFF atom order and bonds must be identical to the PDB's
    omm_el = [a.element.atomic_number for a in pdb.topology.atoms()]
    off_el = [a.atomic_number for a in top.atoms]
    omm_bonds = {tuple(sorted((b.atom1.index, b.atom2.index))) for b in pdb.topology.bonds()}
    off_bonds = {tuple(sorted((top.atom_index(b.atom1), top.atom_index(b.atom2)))) for b in top.bonds}
    if omm_el != off_el or omm_bonds != off_bonds:
        raise RuntimeError(
            f"{pdb_path}: OpenFF topology atom order/bonds differ from the PDB "
            f"(elements equal: {omm_el == off_el}, bonds equal: {omm_bonds == off_bonds}). "
            "Missing CONECT records in the ion templates, or atoms in a different order than structures/<ion>.sdf?")
    top.set_positions(np.array(pdb.positions.value_in_unit(angstrom)) * off_unit.angstrom)
    return top


def create_interchange_for(ff, off_top, water, polyatomic_ions):
    """ff.create_interchange with TIP3P water charges plus the pre-charged polyatomic ions."""
    if water == 'TIP3P':
        return ff.create_interchange(topology=off_top, toolkit_registry=GTR,
                                     charge_from_molecules=[water_TIP3P, *polyatomic_ions])
    if polyatomic_ions:
        return ff.create_interchange(topology=off_top, toolkit_registry=GTR,
                                     charge_from_molecules=list(polyatomic_ions))
    return ff.create_interchange(topology=off_top, toolkit_registry=GTR)


# =========================
# Build one replicate
# =========================
def _tetragonal_box_with_Lz(bbox, Lz_total_openmm):
    """Tetragonal box in reduced form: Lx = Ly = max(Lx, Ly) of bbox, Z length = Lz_total_openmm."""
    bbox = boxvectors.box_vectors_flexible(bbox)
    u = bbox.units
    B = bbox.m_as(u)
    Lx, Ly, _ = np.linalg.norm(B, axis=1) * u
    Lxy = max(Lx, Ly)
    q = openff_to_openmm(1.0 * u)
    Lz_target = Lz_total_openmm.value_in_unit(q.unit) * u
    xyz = np.array([Lxy.m_as(u), Lxy.m_as(u), Lz_target.m_as(u)]) * u
    return boxvectors.xyz_to_box_vectors(xyz)


def build_replicate(restraint_type, pdb_path, sdf_paths, ff, water, lz_total, ion_charge_method='auto'):
    """Return {'topology', 'positions', 'system'} without any restraint."""
    cryst1 = read_cryst1(pdb_path)          # fail before the expensive steps
    (POL1, POL2), poly_ions = load_ion_molecules([str(p) for p in sdf_paths], ff, ion_charge_method)
    off_top = topology_from_packmol_pdb(str(pdb_path), [POL1, POL2])
    inc = create_interchange_for(ff, off_top, water, poly_ions)

    if restraint_type == 'FBP':
        # XY from CRYST1, Z set to lz_total
        box = boxvectors.xyz_to_box_vectors(np.array([cryst1[0], cryst1[1], 1.0]) * off_unit.angstrom)
        inc.box = _tetragonal_box_with_Lz(box, lz_total)
        u = inc.box.units
        lens = np.linalg.norm(inc.box.m_as(u), axis=1) * u
        lens_nm = [openff_to_openmm(L).value_in_unit(nanometer) for L in lens]
        z_target_nm = lz_total.value_in_unit(nanometer)
        if abs(lens_nm[2] - z_target_nm) > 1e-6 or abs(lens_nm[0] - lens_nm[1]) > 1e-6:
            raise ValueError(f"unexpected box {lens_nm} nm, expected Lx == Ly and Lz = {z_target_nm}")
        omm_top = inc.to_openmm_topology(collate=True)
    elif restraint_type == 'HP':
        inc.box = box_from_cryst1(pdb_path)   # final Lz is enforced on the System before running
        omm_top = inc.to_openmm_topology()
    else:
        raise ValueError(f"unknown restraint type {restraint_type!r}")

    return dict(
        topology=omm_top,
        positions=openff_to_openmm(inc.get_positions(include_virtual_sites=True)),
        system=inc.to_openmm_system(combine_nonbonded_forces=False, add_constrained_forces=True),
    )


# =========================
# Restraints
# =========================
def restrained_atoms(topology, ion1, ion2, center_atom1, center_atom2, expected_pairs):
    atoms = []
    for residue in topology.residues():
        for name, element in ((ion1, center_atom1), (ion2, center_atom2)):
            if residue.name == name.upper():
                atoms.extend(a.index for a in residue.atoms() if a.element.symbol == element)
    if len(atoms) != 2 * expected_pairs:
        raise RuntimeError(f"PDB has {len(atoms)} restrained ions, salt data expects {2 * expected_pairs} "
                           f"({expected_pairs} pairs). The structure file does not match the salt_data file.")
    return atoms


def add_restraint(system, restraint_type, atoms, k, delta_z, z_center, lz_total):
    """Add the restraint to `system` (modified in place). Arguments are OpenMM quantities."""
    if restraint_type == 'FBP':
        # flat-bottom potential along z; NOT periodic
        force = CustomExternalForce('0.5*k*(max(0, abs(z-z0)-rbf)^2)')
        force.addGlobalParameter('k', k)
        force.addGlobalParameter('rbf', delta_z)
        force.addGlobalParameter('z0', z_center)
    elif restraint_type == 'HP':
        # periodic in z (minimum-image distance to z0), so that the energy does not change when the
        # membrane barostat translates a molecule by Lz
        force = CustomExternalForce('0.5*k*(dz-Lz*floor(dz/Lz+0.5))^2; dz=z-z0')
        force.addGlobalParameter('k', k)
        force.addGlobalParameter('z0', z_center)
        force.addGlobalParameter('Lz', lz_total)
    else:
        raise ValueError(f"unknown restraint type {restraint_type!r}")
    for index in atoms:
        force.addParticle(index, [])
    system.addForce(force)
    return force


def ion_residue_info(ion1, ion2, sdf_paths):
    """{residue name: (formal charge, number of atoms)}, taken from the ion SDF files."""
    info = {}
    for name, path in zip((ion1, ion2), sdf_paths):
        mol = Molecule.from_file(str(path))
        info[name.upper()] = (float(mol.total_charge.m_as(off_unit.elementary_charge)), mol.n_atoms)
    return info
