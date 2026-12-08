"""Molal coefficient, central molality, V_w choice and experimental warnings (synthetic inputs)."""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import FBP_analysis_replicates as fbp


class Group:
    """Stands in for an MDAnalysis AtomGroup: z in angstrom, one frame."""

    def __init__(self, z_nm):
        self.positions = np.column_stack([np.zeros(len(z_nm)), np.zeros(len(z_nm)), np.asarray(z_nm) * 10.0])

    def __len__(self):
        return len(self.positions)


class Universe:
    def __init__(self, water_z, lz=14.4):
        self.water = Group(water_z)
        self.trajectory = [SimpleNamespace(dimensions=[48.0, 48.0, lz * 10, 90, 90, 90])]

    def select_atoms(self, selection):
        return self.water if selection == "resname HOH and name O*" else Group([])


def test_central_molality_counts_only_the_region_away_from_the_walls():
    # walls at 7.2 +/- 2.4, margin 0.5: the centre is |z - 7.2| < 1.9
    ions = Group([7.2] * 20 + [7.2 + 2.2] * 50)                 # 10 pairs inside, 25 near a wall
    u = Universe([7.2] * 555 + [7.2 + 2.2] * 999 + [0.1] * 999)
    m = fbp.core_molality(u, ions, 7.2, 2.4, 2, margin_nm=0.5)
    assert m == pytest.approx(10 / (555 * 18.01528 / 1000))
    with pytest.raises(ValueError):
        fbp.core_molality(u, ions, 7.2, 0.4, 2, margin_nm=0.5)


def test_molal_coefficient_inverts_the_defining_relation():
    phi, nu, m, T, vw = 1.08, 2, 3.5, 298.15, 17.95
    ln_aw = -phi * nu * m * 18.01528 / 1000
    pressure_bar = -fbp.R_J * T * ln_aw / (vw * 1e-6) / 1e5
    assert pressure_bar == pytest.approx(188.1, abs=0.1)
    assert fbp.molal_osmotic_coefficient(pressure_bar, vw, m, nu, T) == pytest.approx(phi)


def config(**kwargs):
    return fbp.FBPConfig(salt_data_path="x", results_dir="x", ion1="Na", ion2="Cl", center_atom1="Na",
                         center_atom2="Cl", N_replicates=2, molalities=[3.5], **kwargs)


def context(T=298.15, salt="NaCl", box=None):
    return SimpleNamespace(T=T, salt=salt, vant_hoff=2, SD=SimpleNamespace(BOX=dict(box or {})), run_pressure=None)


def test_pure_water_vw_is_the_fallback_and_is_announced(tmp_path):
    out = fbp.molal_results(config(), context(), [180.0, 182.0], [3.4, 3.42])
    assert out["source"].startswith("pure water") and "approximation" in out["warnings"][0]
    assert out["vw"][0] == pytest.approx(18.01528 / 0.98572)
    none = fbp.molal_results(config(), context(T=310.0), [180.0, 182.0], [3.4, 3.42])
    assert none["phi"] is None and "NO MOLAL COEFFICIENT" in none["warnings"][0]
    given = fbp.molal_results(config(pure_water_density=0.98), context(T=310.0), [180.0, 182.0], [3.4, 3.42])
    assert given["vw"][0] == pytest.approx(18.01528 / 0.98)


def hp_folder(tmp_path, water="TIP3P", ion2="Cl"):
    np.savez(tmp_path / "thermo_curves.npz", m_grid=np.linspace(0.02, 3.5, 50),
             maximum_likelihood_Vw=np.full(50, 18.0))
    (tmp_path / "run_inputs.json").write_text(json.dumps(
        {"run_analysis": {"ion1": "Na", "ion2": ion2, "water": water, "n_expansion_terms": 2}}))
    return str(tmp_path / "thermo_curves.npz")


def test_matching_hp_vw_is_used_and_pure_water_is_kept_for_comparison(tmp_path):
    out = fbp.molal_results(config(vw_hp_curves=hp_folder(tmp_path)), context(), [180.0, 182.0], [3.4, 3.42])
    assert out["source"] == "solution V_w from the HP analysis" and out["vw"] == [18.0, 18.0]
    assert out["warnings"] == [] and out["phi_pure"][0] > out["phi"][0]


@pytest.mark.parametrize("kwargs, molalities, words", [
    ({}, [3.4, 3.6], "outside the HP curve"),
    ({"water": "OPC"}, [3.4, 3.42], "is for"),
    ({"ion2": "Br"}, [3.4, 3.42], "is for"),
])
def test_unsuitable_hp_vw_falls_back_with_a_reason(tmp_path, kwargs, molalities, words):
    out = fbp.molal_results(config(vw_hp_curves=hp_folder(tmp_path, **kwargs)), context(), [180.0, 182.0],
                            molalities)
    assert out["source"].startswith("pure water") and words in out["warnings"][0]


def test_summary_compares_at_the_measured_molality_and_warns_without_data(tmp_path):
    cfg = config(literature_dir=str(tmp_path))
    molal = fbp.molal_results(cfg, context(), [180.0, 182.0], [3.4, 3.42])
    s = fbp.molal_summary(cfg, context(), [3.4, 3.42], molal)
    assert s["mean_core_molality"] == pytest.approx(3.41)
    assert s["experimental_osmotic_coefficient_molal"] == pytest.approx(1.073, abs=0.002)
    assert "eq 3.11" in s["experimental_source"]
    ctx = context(salt="KBr")
    s = fbp.molal_summary(cfg, ctx, [3.4, 3.42], fbp.molal_results(cfg, ctx, [180.0, 182.0], [3.4, 3.42]))
    assert s["experimental_osmotic_coefficient_molal"] is None
    assert s["mean_osmotic_coefficient_molal"] is not None             # simulation results are still reported
    assert any("NO EXPERIMENTAL DATA" in w for w in s["warnings"])


def test_the_note_says_how_the_water_regions_were_treated(tmp_path):
    cfg = config(literature_dir=str(tmp_path))
    for box, words in [({}, "not corrected"), ({"reservoir_bar": 1.01325, "barostat_bar_FBP": 62.56}, "held near 1 atm")]:
        ctx = context(box=box)
        molal = fbp.molal_results(cfg, ctx, [180.0, 182.0], [3.4, 3.42])
        assert words in fbp.molal_summary(cfg, ctx, [3.4, 3.42], molal)["note"]
        assert words in fbp._plot_note([("x", [1], [1])], dict(Vw_Sources=[], Experimental_At_Core=[1.0]), True,
                                       ctx.SD.BOX)


def test_the_note_follows_the_pressure_the_run_used_not_only_the_box_design():
    box = {"reservoir_bar": 1.01325, "barostat_bar_FBP": 62.5626}
    assert "held near 1 atm" in fbp.water_region_note(box, "FBP", 62.5626)
    assert "held near 1 atm" in fbp.water_region_note(box, "FBP", None)          # unknown: as designed
    unmodified = fbp.water_region_note(box, "FBP", 1.01325)
    assert "barostat at 1.01325 bar" in unmodified and "not corrected" in unmodified
    assert "not corrected" in fbp.water_region_note({}, "FBP", 1.01325)           # older boxes


def test_the_run_pressure_is_read_from_the_replicate_records(tmp_path):
    folder = tmp_path / "run"
    (folder / "run_records" / "35m_k4184_r0").mkdir(parents=True)
    (folder / "run_records" / "35m_k4184_r0" / "record.json").write_text(json.dumps({"settings": {"pressure_bar": 62.56}}))
    assert fbp.run_barostat_pressure(folder / "result_files" / "k4184_35m") == pytest.approx(62.56)
    assert fbp.run_barostat_pressure(tmp_path / "nothing" / "result_files" / "k4184_35m") is None


def test_the_run_pressure_is_that_of_the_molality_when_a_folder_holds_several(tmp_path):
    folder = tmp_path / "run"
    for name, bar in (("01m_k4184_r0", 2.53), ("1m_k4184_r0", 16.25), ("1m_k4184_r1", 16.25), ("35m_k4184_r0", 62.56)):
        (folder / "run_records" / name).mkdir(parents=True)
        (folder / "run_records" / name / "record.json").write_text(json.dumps({"settings": {"pressure_bar": bar}}))
    for key, bar in (("01", 2.53), ("1", 16.25), ("35", 62.56)):
        assert fbp.run_barostat_pressure(folder / "result_files" / f"k4184_{key}m") == pytest.approx(bar)
