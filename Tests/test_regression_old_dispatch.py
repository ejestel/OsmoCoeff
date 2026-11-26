"""
The new builder + restraint must give the same OpenMM System, positions and atoms as the old merged
script, for the real input boxes.

Skipped unless OSMOCOEFF_OLD_REPO points to the old project folder (it needs
osmotic_sim_dispatch_1026_bonded.py and structures/):

    OSMOCOEFF_OLD_REPO=/path/to/osmcoeff-salts python -m pytest Tests/test_regression_old_dispatch.py

Both sides run in the current environment, so this compares code, not software versions.
"""
import importlib.util
import os
from pathlib import Path

import numpy as np
import openmm
import pytest
from openmm.unit import nanometer
from openff.toolkit import ForceField

import checks
import osmotic_dispatch as dispatch
import stages
import system_build

OLD = os.environ.get("OSMOCOEFF_OLD_REPO")
pytestmark = pytest.mark.skipif(not OLD, reason="OSMOCOEFF_OLD_REPO is not set")

CASES = [
    # restraint, salt, centre atoms, salt_data file, PDB suffix
    ("HP", ("Na", "Cl"), ("Na", "Cl"), "salt_data_48x48x144.py", ""),
    ("HP", ("Na", "Cl"), ("Na", "Cl"), "salt_data_48x48x180_clone.py", "lc"),
    ("FBP", ("Na", "Cl"), ("Na", "Cl"), "salt_data_48x48x180.py", "l"),
    ("HP", ("NH4", "NO3"), ("N", "N"), "salt_data_48x48x180_clone.py", "lc"),
    ("FBP", ("NH4", "NO3"), ("N", "N"), "salt_data_48x48x180_clone.py", "lc"),
]


@pytest.fixture(scope="module")
def force_field():
    return ForceField("tip3p.offxml", "openff-2.3.0.offxml")


@pytest.mark.parametrize("restraint, salt, centres, salt_data, suffix", CASES)
def test_same_system_as_old_script(tmp_path, monkeypatch, force_field, restraint, salt, centres, salt_data, suffix):
    old_repo = Path(OLD).resolve()
    structures = old_repo / "structures"
    monkeypatch.chdir(tmp_path)                       # the old script writes a log and pickles here
    (tmp_path / "structures").symlink_to(structures)

    args = dispatch.parse_args([
        "-n", "x", "-c", str(tmp_path), "-s", *salt, "-ci", *centres, "-w", "TIP3P", "-m", "3.5",
        "--rep_index", "0", "-ff", "tip3p.offxml", "-r", restraint, "--salt_data", str(structures / salt_data),
        "--pdb_suffix", suffix, "--structures_dir", str(structures)])
    paths = dispatch.input_paths(args, 3.5, 0)
    if not paths["pdb"].is_file():
        pytest.skip(f"{paths['pdb'].name} is not available")
    pairs = args.rows[3.5].num_particles

    # ---- new ----
    build = system_build.build_replicate(restraint, paths["pdb"], paths["sdf"], force_field, "TIP3P", args.lz)
    new_system = stages.copy_system(build["system"])
    atoms = system_build.restrained_atoms(build["topology"], *salt, *centres, pairs)
    system_build.add_restraint(new_system, restraint, atoms, args.k_quantity, args.delta_z_q, args.z_center, args.lz)
    new_system.setDefaultPeriodicBoxVectors(*stages.with_lz(new_system.getDefaultPeriodicBoxVectors(), args.lz_nm))

    # ---- old ----
    spec = importlib.util.spec_from_file_location("old_dispatch", old_repo / "osmotic_sim_dispatch_1026_bonded.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    salt_dict = old.load_salt_info(args.SD, *salt)
    builder = old.build_system_FBP if restraint == "FBP" else old.build_system_HP
    result = builder(
        concentration=3.5, repnum=[0], ion1=salt[0], ion2=salt[1], wdir=tmp_path, ff=force_field, water="TIP3P",
        salt_dict=salt_dict, center_atom1=centres[0], center_atom2=centres[1], k=args.k_quantity,
        delta_z=args.delta_z_q, z_center=args.z_center, lz_total=args.lz, expected_pairs=pairs, pdb_suffix=suffix)["r0"]
    old_system = result["system"]
    registry = old.ReplicateZRegistry()
    registry.set_target_for_key("3.5m", args.lz_nm)
    registry.enforce_on_system(old_system, "3.5m")

    # The box may differ by floating-point rounding (14.4 vs 14.400000000000002 nm); all else must be identical.
    def box(system):
        return [v.value_in_unit(nanometer) for v in system.getDefaultPeriodicBoxVectors()]

    np.testing.assert_allclose(np.array(box(new_system)), np.array(box(old_system)), rtol=0, atol=1e-12)
    new_copy, old_copy = stages.copy_system(new_system), stages.copy_system(old_system)
    new_copy.setDefaultPeriodicBoxVectors(*old_system.getDefaultPeriodicBoxVectors())
    assert openmm.XmlSerializer.serialize(new_copy) == openmm.XmlSerializer.serialize(old_copy)
    np.testing.assert_array_equal(build["positions"].value_in_unit(nanometer),
                                  result["positions"].value_in_unit(nanometer))

    def atom_list(topology):
        return [(a.name, a.element.symbol, a.residue.name, a.residue.index) for a in topology.atoms()]

    assert atom_list(build["topology"]) == atom_list(result["topology"])
    ion_info = system_build.ion_residue_info(*salt, paths["sdf"])
    checks.check_system_charges(new_system, build["topology"], "TIP3P", ion_info, pairs)
