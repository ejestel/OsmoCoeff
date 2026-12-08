"""Checks of the setup protocol (box_setup.py). Run:  python -m pytest Setup/test_box_setup.py -q"""
import importlib.util
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import box_setup as ts  # noqa: E402

WATER = ts.WATER["TIP3P"]
BOX = (4.8, 4.8, 14.4)


def nacl():
    inputs = ts.salt_inputs("NaCl", 3.5)
    return ts.Model(WATER, inputs["v_salt"], inputs["phi"], m_max=inputs["m_max"])


def test_water_molar_volume_matches_density():
    assert ts.Model(WATER, 0.0).v_water == pytest.approx(ts.M_WATER / WATER["density_g_cm3"], rel=2e-4)


def test_dilute_ideal_profile_is_the_exact_gaussian():
    model = ts.Model(dict(WATER, kappa_per_bar=0.0), 0.0)
    k = 0.7
    z, c, _ = model.profile(0.005, k, 7.2)
    exact = np.exp(-k * z ** 2 / (2 * ts.R * 298.15 / 1000))
    sel = z < 5
    np.testing.assert_allclose(c[sel] / c[0], exact[sel], rtol=2e-4)


def test_design_gives_target_in_both_methods_with_the_same_n():
    model = nacl()
    d = ts.design(model, BOX, 3.5)
    for kind in ("HP", "FBP"):
        p = ts.predict(model, BOX, 3.5, d["n_pairs"], d["n_water"], kind, k=d["k_HP"], delta_z=d["delta_z_FBP"])
        assert p["centre_molality"] == pytest.approx(3.5, abs=0.02)
        assert p["area_nm2"] == pytest.approx(BOX[0] * BOX[1], rel=2e-3)
    assert d["delta_z_FBP"] == pytest.approx(2.4)
    # ion count follows from molality and the water in the central part
    assert d["n_pairs"] == round(3.5 * ts.M_WATER / 1000 * d["n_water_center"])


def test_water_regions_are_atmospheric_and_the_barostat_adds_the_mean_restraint_pressure():
    model = nacl()
    d = ts.design(model, BOX, 3.5)
    assert d["mean_pi_FBP_bar"] == pytest.approx(model.pressure(3.5) / 3, rel=1e-6)
    assert d["barostat_bar_FBP"] == pytest.approx(ts.P_BARO + d["mean_pi_FBP_bar"])
    assert d["barostat_bar_HP"] == pytest.approx(ts.P_BARO + d["mean_pi_HP_bar"])
    assert 30 < d["mean_pi_HP_bar"] < d["pi_target_bar"] / 2        # the HP profile falls off, FBP's is flat
    for kind in ("HP", "FBP"):
        p = ts.with_density(ts.predict(model, BOX, 3.5, d["n_pairs"], d["n_water"], kind, k=d["k_HP"],
                                       delta_z=d["delta_z_FBP"]), WATER)
        assert p["reservoir_pressure_bar"] == pytest.approx(ts.P_BARO)
        assert p["reservoir_density_g_cm3"] == pytest.approx(WATER["density_g_cm3"])
        assert p["barostat_bar"] == pytest.approx(ts.P_BARO + p["mean_pi_bar"])
        assert p["barostat_bar"] == pytest.approx(d[f"barostat_bar_{kind}"], abs=2.0)    # the design is self-consistent


def test_the_simulated_salt_volume_is_used_when_measured_and_never_extrapolated(tmp_path):
    got = ts.salt_inputs("NaCl", 3.5, references=tmp_path)
    assert 17.2 < got["v_salt"] < 17.6 and got["sources"]["salt_volume"].startswith("SIMULATED")
    assert got["warnings"] == []
    for molality in (0.5, 4.0):                                       # outside the measured range
        outside = ts.salt_inputs("NaCl", molality, references=tmp_path)
        assert outside["sources"]["salt_volume"].startswith("EXPERIMENTAL")
        assert any("EXPERIMENTAL SALT VOLUME" in w for w in outside["warnings"])
    warm = ts.salt_inputs("NaCl", 3.5, 310.0, tmp_path)                # measured at 298.15 K only
    assert warm["sources"]["salt_volume"].startswith("BACKUP: generic")


def test_experimental_volume_matches_the_apparent_molar_volume_of_the_density_table():
    reference = ts.load_reference()
    assert ts.experimental_volume("NaCl", 3.5, 298.15, reference) == pytest.approx(20.26, abs=0.05)
    assert ts.experimental_volume("NaCl", 3.5, 310.0, reference) is None          # 25 C table only
    assert ts.experimental_volume("NaCl", 9.0, 298.15, reference) is None         # outside the table


@pytest.mark.parametrize("salt", ["CsBr", "NH4NO3"])
def test_other_univalent_salts_get_experimental_data_and_a_design(salt, tmp_path):
    got = ts.salt_inputs(salt, 3.5, references=tmp_path)
    assert got["phi"] is not None and not got["backup"]                  # Hamer & Wu covers them
    assert any("EXPERIMENTAL SALT VOLUME" in w for w in got["warnings"])
    phi, ions = got["phi"], ts.IONS[salt]
    d = ts.design(ts.Model(WATER, got["v_salt"], phi, m_max=got["m_max"]), BOX, 3.5)
    assert d["n_pairs"] > 150 and d["barostat_bar_FBP"] > ts.P_BARO
    for name in ions:
        for kind in ("pdb", "sdf"):
            assert (Path(ts.DEFAULT_TEMPLATES) / f"{name}.{kind}").stat().st_size > 0


@pytest.mark.skipif(shutil.which("packmol") is None, reason="packmol not found")
@pytest.mark.parametrize("salt, residues", [("NaCl", {"NA", "CL"}), ("CsBr", {"CS", "BR"}), ("NH4NO3", {"NH4", "NO3"})])
def test_a_small_box_is_built_for_every_supported_salt(salt, residues, tmp_path):
    ts.main(["--box", "2.4", "2.4", "7.2", "--salt", salt, "--molality", "1.0", "--replicates", "1",
             "--out", str(tmp_path)])
    name = salt.lower()
    pdb = (tmp_path / f"{name}_1m_r0.pdb").read_text().splitlines()
    found = {line[17:20].strip() for line in pdb if line.startswith(("ATOM", "HETATM"))}
    assert residues <= found
    assert (tmp_path / f"salt_data_24x24x72_1m.py").exists() and (tmp_path / f"design_24x24x72_{salt}_1m.json").exists()
    for ion in ts.IONS[salt]:
        assert (tmp_path / f"{ion}.sdf").stat().st_size > 0
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        ts.main(["--box", "2.4", "2.4", "7.2", "--salt", salt, "--molality", "1.0", "--replicates", "1",
                 "--out", str(tmp_path)])


def test_missing_data_warns_with_instructions_and_uses_a_labelled_backup(tmp_path):
    for salt, molality, temperature in [("KBr", 3.5, 298.15), ("NaCl", 6.5, 298.15), ("NaCl", 3.5, 310.0)]:
        got = ts.salt_inputs(salt, molality, temperature, tmp_path)
        text = " ".join(got["warnings"])
        assert got["phi"] is None and got["backup"] and got["m_max"] > molality
        assert "NO EXPERIMENTAL DATA" in text and "TEMPLATE.csv" in text and "BACKUP IN USE" in text
        assert got["sources"]["osmotic_coefficient"].startswith("BACKUP")
    assert ts.salt_inputs("NaCl", 3.5, references=tmp_path)["warnings"] == []


def test_user_data_replaces_the_backup(tmp_path):
    (tmp_path / "mine.csv").write_text(
        "salt,cation_count,anion_count,temperature_K,pressure_bar,molality,osmotic_coefficient,"
        "coefficient_type,source\n"
        "NaCl,1,1,298.15,1.01325,6.4,1.31,molal,Book\nNaCl,1,1,298.15,1.01325,6.6,1.33,molal,Book\n")
    got = ts.salt_inputs("NaCl", 6.5, references=tmp_path)
    assert not got["backup"] and float(got["phi"](6.5)) == pytest.approx(1.32)
    assert "SETUP uses your data" in " ".join(got["warnings"])


def test_no_water_properties_stops_with_instructions():
    assert ts.water_properties(298.15) is ts.WATER["TIP3P"]
    with pytest.raises(SystemExit, match="water-properties"):
        ts.water_properties(310.0)


def test_salt_data_takes_experimental_values_only_from_the_benchmark(tmp_path):
    reference = Path(__file__).resolve().parents[1] / "Analysis/HP_analysis/salt_data/salt_reference.py"
    design = dict(n_pairs=216, n_water=10690, k_HP=0.8, delta_z_FBP=2.4, barostat_bar_HP=58.6, barostat_bar_FBP=62.6)
    for name, molality, expected in [("a.py", 3.5, 1.080), ("b.py", 6.5, None)]:
        inputs = ts.salt_inputs("NaCl", molality, references=tmp_path)
        ts.write_salt_data(tmp_path / name, reference, "NaCl", BOX, molality, design, 298.15, inputs, tmp_path)
        spec = importlib.util.spec_from_file_location("sd_" + name[0], tmp_path / name)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        row = module.lookup("NaCl", molality)
        assert row.osmotic_coefficient == expected and row.num_particles == 216
        assert module.SETUP_EXPERIMENTAL["backup"] == (expected is None)
        first = {e["molality"]: e["osmotic_coefficient"] for e in module.salt_infos}
        assert first[0.1] == 0.933                                   # Hamer & Wu, not salt_reference.py


def test_molality_key_matches_the_dispatcher():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Simulate"))
    import osmotic_dispatch as dispatch
    for m in (0.1, 0.5, 1.0, 1.4, 2.0, 2.5, 3.0, 3.5, 4.0):
        assert ts.molality_key(m) == dispatch.format_molality(m), m


def test_the_ions_always_occupy_the_central_third_and_it_is_not_an_option():
    assert ts.CENTRAL_FRACTION == pytest.approx(1 / 3)
    assert ts.design(nacl(), BOX, 3.5)["delta_z_FBP"] == pytest.approx(BOX[2] / 6)
    source = Path(ts.__file__).read_text()
    assert "--central-fraction" not in source and 'default="th"' not in source


def test_a_clone_keeps_ions_k_and_central_water_and_refills_the_outer_water():
    model = nacl()
    d0 = ts.design(model, BOX, 3.5)
    source = dict(protocol=ts.PROTOCOL, molality=3.5, box_nm=list(BOX), design=d0)
    long_box = (4.8, 4.8, 18.0)
    d = ts.design_clone(model, long_box, 3.5, source)
    for key in ("n_pairs", "k_HP", "n_water_center", "delta_z_FBP", "pi_target_bar"):
        assert d[key] == d0[key]
    assert d["central_fraction"] == pytest.approx(4.8 / 18.0)
    assert d["n_water_outer"] == round(model.n_w * 4.8 * 4.8 * (18.0 - 4.8))
    assert d["n_water"] == d["n_water_center"] + d["n_water_outer"] > d0["n_water"]
    # the same restraint pressure profile is averaged over a longer box, so the barostat is lower
    assert d["barostat_bar_HP"] < d0["barostat_bar_HP"] and d["barostat_bar_FBP"] < d0["barostat_bar_FBP"]
    assert d["mean_pi_FBP_bar"] == pytest.approx(d0["mean_pi_FBP_bar"] * 14.4 / 18.0, rel=1e-9)
    # the clone of a design into its own box length is that design
    same = ts.design_clone(model, BOX, 3.5, source)
    assert same["n_water"] == d0["n_water"] and same["barostat_bar_HP"] == pytest.approx(d0["barostat_bar_HP"])


def test_a_clone_refuses_a_different_molality_width_or_setup():
    model = nacl()
    d0 = ts.design(model, BOX, 3.5)
    source = dict(protocol=ts.PROTOCOL, molality=3.5, box_nm=list(BOX), design=d0)
    with pytest.raises(SystemExit, match="mol/kg"):
        ts.design_clone(model, (4.8, 4.8, 18.0), 3.0, source)
    with pytest.raises(SystemExit, match="only the box length"):
        ts.design_clone(model, (6.8, 6.8, 18.0), 3.5, source)
    with pytest.raises(SystemExit, match="made by"):
        ts.design_clone(model, (4.8, 4.8, 18.0), 3.5, dict(source, protocol="old"))


@pytest.mark.skipif(shutil.which("packmol") is None, reason="packmol not found")
def test_a_small_clone_is_built_with_the_ion_slab_in_the_middle(tmp_path):
    base = tmp_path / "base"
    ts.main(["--box", "2.4", "2.4", "7.2", "--salt", "NaCl", "--molality", "1.0", "--replicates", "1",
             "--out", str(base)])
    design_file = base / "design_24x24x72_NaCl_1m.json"
    out = tmp_path / "clone"
    ts.main(["--box", "2.4", "2.4", "9.0", "--salt", "NaCl", "--molality", "1.0", "--replicates", "1",
             "--clone-of", str(design_file), "--out", str(out)])
    record = __import__("json").loads((out / "design_24x24x90_clone_NaCl_1m.json").read_text())
    first = __import__("json").loads(design_file.read_text())["design"]
    assert record["design"]["n_pairs"] == first["n_pairs"] and record["design"]["k_HP"] == first["k_HP"]
    assert record["clone_of"] == str(design_file)
    assert (out / "salt_data_24x24x90_clone_1m.py").exists()
    pdb = (out / "nacl_1m_lcr0.pdb").read_text().splitlines()
    assert pdb[0].startswith("CRYST1") and "90.000" in pdb[0]
    ions = [float(l[46:54]) for l in pdb if l.startswith(("ATOM", "HETATM")) and l[17:20].strip() in ("NA", "CL")]
    half_slab = first["delta_z_FBP"] * 10
    assert min(ions) >= 45.0 - half_slab - 1e-6 and max(ions) <= 45.0 + half_slab + 1e-6


def test_a_clone_with_another_k_keeps_the_ions_and_gets_its_own_barostat():
    model = nacl()
    d0 = ts.design(model, BOX, 3.5)
    source = dict(protocol=ts.PROTOCOL, molality=3.5, box_nm=list(BOX), design=d0)
    box = (4.8, 4.8, 18.0)
    base = ts.design_clone(model, box, 3.5, source)
    stiff = ts.design_clone(model, box, 3.5, source, k=2 * d0["k_HP"])
    soft = ts.design_clone(model, box, 3.5, source, k=0.5 * d0["k_HP"])
    for d in (stiff, soft):
        assert d["n_pairs"] == base["n_pairs"] and d["n_water"] == base["n_water"]
        assert d["barostat_bar_FBP"] == pytest.approx(base["barostat_bar_FBP"])     # FBP does not depend on k
    assert stiff["k_HP"] == pytest.approx(2 * d0["k_HP"]) and soft["k_HP"] == pytest.approx(0.5 * d0["k_HP"])
    # the same ions held by a stiffer spring sit closer to the centre, where the pressure is higher
    assert soft["barostat_bar_HP"] < base["barostat_bar_HP"] < stiff["barostat_bar_HP"]


@pytest.mark.skipif(shutil.which("packmol") is None, reason="packmol not found")
def test_clones_with_other_k_reuse_the_clone_structures(tmp_path):
    ts.main(["--box", "2.4", "2.4", "7.2", "--salt", "NaCl", "--molality", "1.0", "--replicates", "1",
             "--out", str(tmp_path / "base")])
    design_file = tmp_path / "base" / "design_24x24x72_NaCl_1m.json"
    out = tmp_path / "out"
    common = ["--box", "2.4", "2.4", "9.0", "--salt", "NaCl", "--molality", "1.0", "--replicates", "1",
              "--clone-of", str(design_file), "--out", str(out)]
    ts.main(common)
    pdb = out / "nacl_1m_lcr0.pdb"
    before = pdb.read_bytes()
    ts.main(common + ["--k-factor", "2", "--reuse-structures"])
    assert pdb.read_bytes() == before                                   # untouched
    k2 = ts.k_label(2 * __import__("json").loads((out / "design_24x24x90_clone_NaCl_1m.json").read_text())["design"]["k_HP"])
    record = __import__("json").loads((out / f"design_24x24x90_clone_{k2}_NaCl_1m.json").read_text())
    base = __import__("json").loads((out / "design_24x24x90_clone_NaCl_1m.json").read_text())
    assert record["design"]["k_HP"] == pytest.approx(2 * base["design"]["k_HP"])
    assert record["design"]["n_pairs"] == base["design"]["n_pairs"]
    assert (out / f"salt_data_24x24x90_clone_{k2}_1m.py").exists()
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        ts.main(common + ["--k-factor", "2", "--reuse-structures"])
    with pytest.raises(SystemExit, match="has box"):                      # structures of another box length
        ts.main(["--box", "2.4", "2.4", "10.0", "--salt", "NaCl", "--molality", "1.0", "--replicates", "1",
                 "--clone-of", str(design_file), "--label", "wrong", "--reuse-structures", "--out", str(out)])
    with pytest.raises(SystemExit, match="need --clone-of"):
        ts.main(["--box", "2.4", "2.4", "7.2", "--salt", "NaCl", "--molality", "1.0", "--k-factor", "2",
                 "--out", str(tmp_path / "x")])


def test_k_labels_follow_the_dispatcher_tags():
    assert ts.k_label(0.5087) == "k0p509" and ts.k_label(1.5926) == "k1p59" and ts.k_label(0.3982) == "k0p398"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Analysis" / "FBP_analysis"))
    import FBP_analysis_replicates as fbp
    for k in (0.5087, 1.5926, 0.3982, 0.6606):
        assert ts.k_label(k) == fbp.k_tag(k)
