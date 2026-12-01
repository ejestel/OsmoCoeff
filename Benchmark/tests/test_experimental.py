"""Run from the repository root:  python -m pytest Benchmark -q"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import experimental as ex  # noqa: E402

HEADER = ",".join(ex.USER_COLUMNS) + "\n"


@pytest.fixture
def refs(tmp_path):
    def add(*lines, name="mine.csv"):
        (tmp_path / name).write_text(HEADER + "".join(line + "\n" for line in lines))
        return tmp_path
    add(name="TEMPLATE.csv")
    return add


def row(salt="CaCl2", c=1, a=2, T=298.15, P=1.01325, m=1.0, phi=1.0, kind="molal", source="Book A, Table 1"):
    return f'{salt},{c},{a},{T},{P},{m},{phi},{kind},"{source}"'


# ---- Hamer & Wu transcription ------------------------------------------------
@pytest.mark.parametrize("salt", sorted(ex.HAMER_WU))
def test_equation_reproduces_every_printed_value(salt):
    """Two independent transcriptions (constants and table) must agree."""
    p = ex.HAMER_WU[salt]
    assert len(p["molality"]) == len(p["phi"]) and np.all(np.diff(p["molality"]) > 0)
    difference = np.abs(ex.hamer_wu_equation(salt, p["molality"]) - np.array(p["phi"]))
    assert difference.max() <= 0.00055, dict(zip(p["molality"], np.round(difference, 4)))   # table rounding


def test_table_ranges():
    assert ex.hamer_wu_range("NaCl") == (0.001, 6.144)
    assert ex.hamer_wu_range("CsBr") == (0.001, 5.0)
    assert ex.hamer_wu_range("NH4NO3") == (0.001, 25.954)


def test_lookup_uses_printed_values_and_the_equation_between_them(refs):
    out = ex.lookup("NaCl", [3.5, 3.25], 298.15, refs())
    assert out["phi"][0] == 1.080 and "Table 16" in out["source"][0]
    assert out["phi"][1] == pytest.approx(ex.hamer_wu_equation("NaCl", 3.25)) and "eq 3.11" in out["source"][1]
    assert out["warnings"] == []


# ---- the three situations that must warn ------------------------------------
@pytest.mark.parametrize("salt, m, T, words", [
    ("CaCl2", 1.0, 298.15, "no 2:1"),
    ("NaCl", 1.0, 310.0, "Hamer & Wu is for 298.15 K"),
    ("CsBr", 5.5, 298.15, "outside the Hamer & Wu range"),
    ("NaCl", 6.2, 298.15, "outside the Hamer & Wu range"),
])
def test_unavailable_values_are_nan_with_instructions(refs, salt, m, T, words):
    out = ex.lookup(salt, [m], T, refs())
    assert np.isnan(out["phi"][0]) and out["source"] == [""]
    text = " ".join(out["warnings"])
    assert "NO EXPERIMENTAL DATA" in text and words in text
    assert "literature_references" in text and "TEMPLATE.csv" in text


# ---- user data ---------------------------------------------------------------
def test_user_data_fills_a_gap_and_is_named(refs):
    folder = refs(row(m=1.0, phi=1.0), row(m=2.0, phi=1.2))
    out = ex.lookup("CaCl2", [1.0, 1.5, 2.5], 298.15, folder)
    np.testing.assert_allclose(out["phi"][:2], [1.0, 1.1])
    assert np.isnan(out["phi"][2])                                   # never extrapolated
    assert out["source"][0] == "user data: Book A, Table 1"
    assert ex.ion_count("CaCl2", 298.15, folder) == 3


def test_hamer_wu_has_priority_over_user_data(refs):
    folder = refs(row("NaCl", 1, 1, m=3.5, phi=2.0), row("NaCl", 1, 1, m=6.5, phi=1.3),
                  row("NaCl", 1, 1, m=7.0, phi=1.35))
    out = ex.lookup("NaCl", [3.5, 6.7], 298.15, folder)
    assert out["phi"][0] == 1.080
    assert out["phi"][1] == pytest.approx(1.32) and out["source"][1].startswith("user data")
    segments = ex.curve("NaCl", 298.15, folder)
    assert [s[0] for s in segments] == ["Hamer & Wu", "user data: Book A, Table 1"]
    np.testing.assert_allclose(segments[1][1], [6.5, 7.0])           # only what Hamer & Wu lacks


def test_user_data_must_match_temperature_and_pressure(refs):
    folder = refs(row(T=310.0), row(P=10.0, m=2.0))
    assert np.isnan(ex.lookup("CaCl2", [1.0], 298.15, folder)["phi"][0])
    assert ex.lookup("CaCl2", [1.0], 310.0, folder)["phi"][0] == 1.0
    assert np.isnan(ex.lookup("CaCl2", [2.0], 298.15, folder)["phi"][0])
    assert ex.lookup("CaCl2", [1.0], 298.15, refs(row(P=1.0), name="bar.csv"))["phi"][0] == 1.0


@pytest.mark.parametrize("line, words", [
    (row(kind="molar"), "only molal"),
    (row(kind=""), "only molal"),
    (row(kind="rational"), "only molal"),
    (row(phi=""), "missing or unreadable"),
    (row(source=""), "source are required"),
    (row(m=-1.0), "finite and positive"),
])
def test_bad_rows_are_rejected_with_a_reason(refs, line, words):
    folder = refs(line)
    rows, problems = ex.load_user_data(folder)
    assert rows == [] and words in problems[0] and "mine.csv, data row 1" in problems[0]
    assert words in " ".join(ex.lookup("CaCl2", [1.0], 298.15, folder)["warnings"])


def test_conflicts_and_inconsistent_ion_counts_are_not_used(refs):
    out = ex.lookup("CaCl2", [1.0], 298.15, refs(row(phi=1.0), row(phi=1.1)))
    assert np.isnan(out["phi"][0]) and "conflicting values" in " ".join(out["warnings"])
    rows, problems = ex.load_user_data(refs(row(a=2), row(a=1, m=2.0)))
    assert rows == [] and "different ion counts" in problems[0]


def test_two_sources_that_disagree_are_not_chosen_between(refs):
    folder = refs(row(phi=1.0), row(phi=1.05, source="Book B"))
    out = ex.lookup("CaCl2", [1.0], 298.15, folder)
    assert np.isnan(out["phi"][0]) and "sources disagree" in " ".join(out["warnings"])


def test_plot_curve_starts_at_0p1_but_lookups_use_the_whole_table(refs):
    label, m, phi = ex.curve("NaCl", 298.15, refs())[0]
    assert m.min() == 0.1 and m.max() == 6.144 and len(m) == len(phi)
    assert ex.lookup("NaCl", [0.001], 298.15, refs())["phi"][0] == 0.988


def test_pressure_is_the_documented_approximation():
    assert float(ex.pressure_from_phi(1.080, 2, 3.5, 298.15)) == pytest.approx(186.9, abs=0.1)


# ---- setup -------------------------------------------------------------------
def test_design_phi_never_extrapolates_and_says_what_it_used(refs):
    hw = ex.design_phi("NaCl", 3.5, 298.15, refs())
    assert hw["m_max"] == 6.144 and hw["warnings"] == [] and float(hw["phi"](3.5)) == pytest.approx(1.080, abs=1e-3)
    outside = ex.design_phi("NaCl", 6.5, 298.15, refs())
    assert outside["phi"] is None and "NO EXPERIMENTAL DATA" in outside["warnings"][0]
    mine = ex.design_phi("CaCl2", 1.5, 298.15, refs(row(m=1.0, phi=1.0), row(m=2.0, phi=1.2)))
    assert mine["m_max"] == 2.0 and float(mine["phi"](1.5)) == pytest.approx(1.1)
    assert float(mine["phi"](0.0)) == 1.0 and "SETUP uses your data" in mine["warnings"][-1]
