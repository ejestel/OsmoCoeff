"""SEM text for plot legends, and the molal coefficient with its standard error over replicates."""
import numpy as np

import HP_analysis_replicates_thermo as hp


def test_sem_text_uses_the_target_or_the_highest_shared_point():
    m = np.linspace(0.1, 4.0, 40)
    sem = m / 100
    assert hp.sem_text(m, sem, 3.5) == "SEM 0.035 at 3.50 mol/kg"
    assert hp.sem_text(m, sem, 3.5, m_all=3.0) == "SEM 0.030 at 3.00 mol/kg"
    assert hp.sem_text(m, np.full(40, np.nan), 3.5) == "SEM not available"


def _profile(scales):
    """Per-replicate profiles: salt falling from 3 mol/L, water falling as salt rises."""
    z = np.linspace(0.05, 7.15, 143)
    cs = [3.0 * s * np.exp(-z ** 2 / 6) for s in scales]
    cw = [(1000 / 18.01528) * (1 - 0.035 * c) for c in cs]
    prof = dict(z=z, cs_reps=cs, cw_reps=cw,
                rho_reps=[(w * 18.01528 + c * 58.443) / 1000 for c, w in zip(cs, cw)])
    c_s, c_w = np.mean(cs, axis=0), np.mean(cw, axis=0)
    prof.update(c_s=c_s, c_w=c_w, rho=(c_w * 18.01528 + c_s * 58.443) / 1000,
                m=c_s / (c_w * 18.01528 / 1000))
    return prof


def _fit(a1):
    params = np.array([1.2, a1, 0.01])
    c = np.linspace(0.02, 2.9, 200)
    op, oc = hp.osmotic_pressure(c, params, nu=2, nterms=2, T=298.15)
    return dict(params=params, c_molar=c, op_bar=np.asarray(op), oc=np.asarray(oc))


def _run(a1_per_replicate):
    return hp.molal_with_replicate_sem(
        _profile([1.0, 1.0, 1.0]), pooled={"x": _fit(0.1)},
        replicates={"x": [(i, _fit(a)) for i, a in enumerate(a1_per_replicate)]},
        molar_mass_salt=58.443, vant_hoff=2, T=298.15, A_fit=0.817, kappa=5.73e-5)["x"]


def test_identical_replicates_have_zero_sem_and_different_ones_do_not():
    same, spread = _run([0.1, 0.1, 0.1]), _run([0.08, 0.1, 0.12])
    assert same["n_rep"] == 3
    assert np.nanmax(same["sem"]) < 1e-10
    i = np.argmin(np.abs(spread["m"] - 2.0))
    assert spread["sem"][i] > 1e-3 and spread["n"][i] == 3


def test_a_replicate_without_a_usable_curve_is_left_out_and_counted():
    broken = _fit(0.1)
    broken["c_molar"] = np.full_like(broken["c_molar"], np.nan)
    out = hp.molal_with_replicate_sem(
        _profile([1.0, 1.0, 1.0]), pooled={"x": _fit(0.1)},
        replicates={"x": [(0, _fit(0.09)), (1, broken), (2, _fit(0.11))]},
        molar_mass_salt=58.443, vant_hoff=2, T=298.15, A_fit=0.817, kappa=5.73e-5)["x"]
    assert out["n_rep"] == 2 and out["n"].max() == 2


def test_curves_stop_where_the_fits_stop():
    out = _run([0.08, 0.1, 0.12])
    top = float(np.max(hp.make_local_molal(_profile([1.0]), 18.01528)(_fit(0.1)["c_molar"])))
    assert out["m"].max() <= top + 1e-9
    assert out["m_all"] <= top + 1e-9


def test_a_method_without_a_usable_pooled_curve_does_not_stop_the_others():
    broken = _fit(0.1)
    broken["op_bar"] = np.full_like(broken["op_bar"], np.nan)
    broken["oc"] = np.full_like(broken["oc"], np.nan)
    good = [(i, _fit(a)) for i, a in enumerate([0.08, 0.1, 0.12])]
    out = hp.molal_with_replicate_sem(
        _profile([1.0, 1.0, 1.0]), pooled={"bad": broken, "x": _fit(0.1)}, replicates={"bad": good, "x": good},
        molar_mass_salt=58.443, vant_hoff=2, T=298.15, A_fit=0.817, kappa=5.73e-5)
    assert list(out) == ["x"]
    np.testing.assert_allclose(out["x"]["phi"], _run([0.08, 0.1, 0.12])["phi"])
