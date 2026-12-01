"""The eq-23 compressibility follows the water model: built in for TIP3P only, requested for anything else."""
import pytest


@pytest.mark.parametrize("name", ["TIP3P", "tip3p", "TIP-3P"])
def test_tip3p_gets_the_builtin_value(hp_mod, name, capsys):
    assert hp_mod.resolve_kappa(name) == pytest.approx(5.74e-5)
    assert "WARNING" not in capsys.readouterr().out


@pytest.mark.parametrize("name", ["TIP4P/2005", "OPC3", "TIP3P-FB", "water", "", None])
def test_other_water_without_a_value_warns_and_asks(hp_mod, name, capsys):
    with pytest.raises(ValueError, match="compressibility required"):
        hp_mod.resolve_kappa(name)
    assert "WARNING" in capsys.readouterr().out


def test_other_water_with_a_value_uses_it_and_warns(hp_mod, capsys):
    assert hp_mod.resolve_kappa("TIP4P/2005", 3.95e-5) == 3.95e-5
    assert "WARNING" in capsys.readouterr().out


def test_tip3p_override_warns_and_zero_is_allowed(hp_mod, capsys):
    assert hp_mod.resolve_kappa("TIP3P", 0.0) == 0.0
    assert "WARNING" in capsys.readouterr().out


@pytest.mark.parametrize("bad", [57.4, -1e-5, float("nan")])
def test_implausible_values_are_rejected(hp_mod, bad):
    with pytest.raises(ValueError):
        hp_mod.resolve_kappa("TIP3P", bad)


def test_run_analysis_stops_before_reading_anything(hp_mod):
    with pytest.raises(ValueError, match="compressibility required"):
        hp_mod.run_analysis(salt_data_path="does_not_exist.py", results_dir="does_not_exist", ion1="Na",
                            ion2="Cl", molality=3.5, N_replicates=1, water="OPC3")
