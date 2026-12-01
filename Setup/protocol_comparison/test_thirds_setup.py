"""Checks of the prototype's physics. Run:  python -m pytest Setup/protocol_comparison -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import thirds_setup as ts  # noqa: E402

WATER = ts.WATER["TIP3P"]
BOX = (4.8, 4.8, 14.4)


def nacl():
    phi, v, *_ = ts.salt_inputs("NaCl")
    return ts.Model(WATER, v, phi)


def test_hamer_wu_equation_reproduces_printed_table():
    printed = {0.1: .933, 0.5: .921, 1.0: .936, 2.0: .984, 3.0: 1.045, 3.5: 1.080, 5.0: 1.191, 6.0: 1.270}
    for m, value in printed.items():
        assert ts.phi_hamer_wu(m, ts.HAMER_WU["NaCl"]) == pytest.approx(value, abs=6e-4)


def test_water_molar_volume_matches_density():
    assert ts.Model(WATER, 0.0).v_water == pytest.approx(ts.M_WATER / WATER["density_g_cm3"], rel=2e-4)


def test_dilute_ideal_profile_is_the_exact_gaussian():
    model = ts.Model(dict(WATER, kappa_per_bar=0.0), 0.0)
    k = 0.7
    z, c, _ = model.profile(0.005, k, 7.2, mean_pi=0.0)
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


def test_option_a_reservoir_is_below_one_bar_by_the_mean_osmotic_pressure():
    model = nacl()
    d = ts.design(model, BOX, 3.5)
    p = ts.predict(model, BOX, 3.5, d["n_pairs"], d["n_water"], "FBP", delta_z=d["delta_z_FBP"])
    assert p["reservoir_pressure_bar"] == pytest.approx(ts.P_BARO - p["mean_pi_bar"])
    assert p["mean_pi_bar"] == pytest.approx(model.pressure(p["centre_molality"]) / 3, rel=1e-6)


def test_missing_data_uses_backups_and_warns():
    phi, v, _, sources, warnings = ts.salt_inputs("KBr")
    assert phi is None and v == ts.GENERIC_VOLUME and len(warnings) == 2
    assert all(w.startswith("APPROXIMATION") for w in warnings)
    assert all(s.startswith("BACKUP") for s in sources.values())
    assert ts.salt_inputs("NaCl")[4] == []
