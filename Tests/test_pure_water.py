"""Pure-water runs: the formulas on data with known answers, and a very short real run."""
import math
import pickle
import sys

import numpy as np
import openmm
import pytest

import osmotic_dispatch as dispatch
import pure_water
import records
from conftest import ROOT, dispatch_args

sys.path.insert(0, str(ROOT / "Tracking"))
import track   # noqa: E402

T = 298.15


# =========================
# Formulas
# =========================
def test_A_matches_the_definition_used_by_the_hp_analysis():
    # values quoted in the HP analysis: eps 59.1 gives 1.7964 per sqrt(mol/L) at 298.15 K
    assert pure_water.debye_huckel_A_molar(59.1, T) == pytest.approx(1.7964, abs=2e-4)
    # textbook water (eps 78.36, 0.99705 kg/L): A_phi = 0.3915 (kg/mol)^0.5
    a_phi = pure_water.debye_huckel_A_molar(78.36, T) * math.sqrt(0.99705) / 3
    assert a_phi == pytest.approx(0.3915, abs=5e-4)


def test_density_and_compressibility_recover_known_values():
    rng = np.random.default_rng(1)
    n, kappa_per_bar, v0 = 2000, 5.0e-5, 61.0                        # nm^3
    sd = math.sqrt(pure_water.KB * T * v0 * 1e-27 * kappa_per_bar * 1e-5) * 1e27
    volumes = rng.normal(v0, sd, 400_000)
    assert pure_water.compressibility_per_bar(volumes, T) == pytest.approx(kappa_per_bar, rel=0.02)
    assert pure_water.density_g_cm3(np.full(3, v0), n) == pytest.approx(
        n * 18.01528 / 6.02214076e23 / (v0 * 1e-21))


def test_dielectric_recovers_known_value_and_ignores_a_constant_offset():
    rng = np.random.default_rng(2)
    eps, volume = 94.0, 61.0
    total_variance = (eps - 1) * 3 * pure_water.EPS0 * volume * 1e-27 * pure_water.KB * T     # (C m)^2
    sd = math.sqrt(total_variance / 3) / (pure_water.E_CHARGE * 1e-9)                          # e nm
    dipoles = rng.normal(0, sd, (400_000, 3))
    volumes = np.full(len(dipoles), volume)
    assert pure_water.dielectric_constant(dipoles, volumes, T) == pytest.approx(eps, rel=0.02)
    assert pure_water.dielectric_constant(dipoles + 5.0, volumes, T) == pytest.approx(eps, rel=0.02)


def test_single_precision_input_gives_the_same_results():
    rng = np.random.default_rng(3)
    volumes, dipoles = rng.normal(61.0, 0.3, 1000), rng.normal(0, 2.0, (1000, 3))
    double = pure_water.properties(volumes, dipoles, 2000, T)
    single = pure_water.properties(volumes.astype(np.float32), dipoles.astype(np.float32), 2000, T)
    for key in pure_water.PROPERTIES:
        assert single[key] == pytest.approx(double[key], rel=1e-4)


def test_dipoles_do_not_depend_on_periodic_wrapping():
    # TIP3P geometry: O-H 0.09572 nm, H-O-H 104.52 degrees
    half = math.radians(104.52 / 2)
    water = np.array([[0, 0, 0], [math.sin(half), math.cos(half), 0],
                      [-math.sin(half), math.cos(half), 0]]) * 0.09572
    box = np.array([[3.0, 3.0, 3.0]])
    whole = (water + [0.01, 1.0, 1.0])[None]
    wrapped = whole - box[:, None, :] * np.floor(whole / box[:, None, :])
    assert not np.allclose(whole, wrapped)
    sites, charges = np.array([[0, 1, 2]]), np.array([[-0.834, 0.417, 0.417]])
    for xyz in (whole, wrapped):
        total, molecular = pure_water.water_dipoles(xyz, box, sites, charges)
        assert total[0] == pytest.approx([0, 0.834 * 0.09572 * math.cos(half), 0])
        assert molecular * pure_water.E_CHARGE * 1e-9 / pure_water.DEBYE == pytest.approx(2.347, abs=2e-3)


# =========================
# A very short run
# =========================
def water_args(wdir, extra=()):
    return ["-n", wdir.name, "-c", str(wdir.parent), "--rep_index", "0", "--n_water", "600",
            "--equil_nvt_ps", "0.2", "--equil_npt_ns", "0.001", "--prod_ns", "0.002",
            "--nvt_samples", "5", "--prod_samples", "20", "--barostat_freq", "10",
            "--allow_cpu", "--no_tracking", *extra]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    wdir = tmp_path_factory.mktemp("water") / "WATER"
    assert pure_water.main(water_args(wdir)) == {"water_r0": "complete"}
    return wdir, records.ReplicateRecord(wdir, "water_r0")


def test_short_run_completes_with_all_properties(run):
    _, record = run
    data = record.data
    assert data["complete"] and data["exported"] and len(data["stages"]) == 3
    assert data["composition"] == dict(n_ion1=0, n_ion2=0, n_ion_pairs=0, n_water=600, n_atoms=1800)
    found = data["measurements"]
    assert found["n_frames"] == 20 and 0.8 < found["density_g_cm3"] < 1.2
    assert found["molecular_dipole_debye"] == pytest.approx(2.347, abs=3e-3)
    assert all(math.isfinite(found[key]) for key in pure_water.PROPERTIES)


def test_box_changes_equally_in_all_directions(run):
    _, record = run
    npt = record.data["stages"]["equil_sim_NPT_water_r0"]
    for key in ("start_box_nm", "end_box_nm"):
        assert np.ptp(npt[key]) < 1e-6
    assert not np.allclose(npt["start_box_nm"], npt["end_box_nm"])


def test_no_restraint_and_isotropic_barostat_in_the_simulated_system(run):
    wdir, _ = run
    text = (wdir / "prod_sim_water_r0" / "prod_sim_water_r0_system.xml").read_text()
    system = openmm.XmlSerializer.deserialize(text)
    kinds = [type(f).__name__ for f in system.getForces()]
    assert kinds.count("MonteCarloBarostat") == 1 and "MonteCarloMembraneBarostat" not in kinds
    assert "CustomExternalForce" not in kinds


def interaction_settings(system):
    found = []
    for force in system.getForces():
        if isinstance(force, openmm.NonbondedForce):
            found.append(("NonbondedForce", force.getNonbondedMethod(), force.getCutoffDistance(),
                          force.getUseSwitchingFunction(), force.getSwitchingDistance(),
                          force.getUseDispersionCorrection(), force.getEwaldErrorTolerance()))
        elif isinstance(force, openmm.CustomNonbondedForce):
            found.append(("CustomNonbondedForce", force.getEnergyFunction(), force.getNonbondedMethod(),
                          force.getCutoffDistance(), force.getUseSwitchingFunction(),
                          force.getSwitchingDistance(), force.getUseLongRangeCorrection()))
    return sorted(found, key=str)


def test_same_interaction_settings_as_a_salt_run(run, inputs, tmp_path_factory):
    wdir, _ = run
    salt_wdir = tmp_path_factory.mktemp("salt") / "salt"
    dispatch.main(dispatch_args(inputs, salt_wdir))
    systems = []
    for folder, replicate in ((wdir, "water_r0"), (salt_wdir, "1m_k2_r0")):
        with open(folder / "builds" / f"build_{replicate}.pkl", "rb") as fh:
            systems.append(pickle.load(fh)["system"])
    assert interaction_settings(systems[0]) == interaction_settings(systems[1])


def test_rerun_skips_and_changed_settings_are_refused(run):
    wdir, _ = run
    assert pure_water.main(water_args(wdir)) == {"water_r0": "already complete"}
    assert "not run" in pure_water.main(water_args(wdir, ["--pressure_bar", "2.0"]))["water_r0"]


def test_summary_and_tracker(run, tmp_path):
    wdir, record = run
    result = pure_water.main(["--summary", str(wdir)])
    assert result["n_replicates"] == 1 and (wdir / "pure_water_summary.json").exists()
    assert result["properties"]["density_g_cm3"]["mean"] == record.data["measurements"]["density_g_cm3"]
    assert "sem_between_replicates" not in result["properties"]["density_g_cm3"]
    plan = tmp_path / "plan.csv"
    plan.write_text((ROOT / "Config" / "experiments.csv").read_text().splitlines()[0] + "\n")
    rows, table = track.refresh(wdir.parent, plan, queue=[])
    assert rows[0]["experiment"] == "pure water" and rows[0]["status"] == "To analyze"
    assert table[0]["water_density_g_cm3"] == record.data["measurements"]["density_g_cm3"]
