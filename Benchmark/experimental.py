"""
Experimental osmotic coefficients for setup and analysis. All values are MOLAL (practical) coefficients.

Order of use, for each salt, temperature and molality:
  1. Hamer & Wu, J. Phys. Chem. Ref. Data 1972, 1, 1047 (25 C), where it covers them
  2. the user's own files in <repository>/literature_references/*.csv
  3. nothing: the value is NaN and a warning says how to add data

Nothing is extrapolated, converted between coefficient types, or taken from any other source.
"""
import csv
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCES = REPO / "literature_references"

R_L_BAR = 0.083144626            # L bar / (mol K)
RHO_WATER_25C = 0.99705          # kg/L, real water at 25 C (used only for the APPROXIMATE pressure)
T_HAMER_WU = 298.15
HW_T_TOLERANCE = 0.01            # K
USER_T_TOLERANCE = 0.05          # K
REFERENCE_PRESSURE_BAR = 1.01325
PRESSURE_TOLERANCE_BAR = 0.02    # accepts 1 bar and 1 atm
A_DH = 0.5108                    # Hamer & Wu, eq 2.3 (25 C, molality basis)

PLOT_FROM_MOLALITY = 0.1        # Hamer & Wu table points below this are not drawn (lookups use them all)

PRESSURE_LABEL = "approximate: phi x nu x m x 0.99705 kg/L x R x T"

# ---------------------------------------------------------------------------
# Hamer & Wu: constants of eq 3.11 and the printed tables, checked against the page images.
# Only these salts are transcribed. m_max is the last tabulated molality.
# ---------------------------------------------------------------------------
_M_STD = [.001, .002, .005, .01, .02, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]

HAMER_WU = {
    "NaCl": dict(
        where="Table 16, p. 1067", B=1.4495, beta=2.0442e-2, C=5.7927e-3, D=-2.8860e-4,
        molality=_M_STD + [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.144],
        phi=[.988, .984, .976, .968, .959, .944, .933, .924, .921, .920, .921, .923, .926, .929, .932, .936,
             .944, .953, .962, .973, .984, 1.013, 1.045, 1.080, 1.116, 1.153, 1.191, 1.231, 1.270, 1.281]),
    "CsBr": dict(
        where="Table 46, p. 1081", B=1.05, beta=-2.6208e-2, C=8.7500e-3, D=-7.1511e-4,
        molality=_M_STD + [2.5, 3.0, 3.5, 4.0, 4.5, 5.0],
        phi=[.988, .984, .975, .966, .954, .935, .917, .897, .885, .877, .870, .865, .861, .858, .856, .853,
             .851, .849, .849, .849, .850, .856, .864, .874, .884, .894, .902]),
    "NH4NO3": dict(
        where="Table 57, p. 1086", B=9.2500e-1, beta=-3.4748e-2, C=1.1978e-3, D=-1.9075e-5,
        molality=_M_STD + [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0,
                           14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0, 25.0, 25.954],
        phi=[.988, .983, .975, .965, .953, .932, .912, .889, .873, .862, .853, .845, .837, .831, .825, .820,
             .810, .801, .792, .784, .777, .760, .744, .730, .717, .705, .693, .682, .672, .654, .638, .624,
             .612, .601, .592, .584, .578, .572, .566, .562, .557, .552, .548, .543, .537, .531, .524, .516,
             .507]),
}

USER_COLUMNS = ["salt", "cation_count", "anion_count", "temperature_K", "pressure_bar", "molality",
                "osmotic_coefficient", "coefficient_type", "source"]


def hamer_wu_equation(salt, molality):
    """Eq 3.11. Use inside the salt's tabulated range only (the lookup functions enforce this)."""
    p = HAMER_WU[salt]
    m = np.maximum(np.asarray(molality, float), 1e-8)
    x = 1 + p["B"] * np.sqrt(m)
    ln10 = np.log(10.0)
    return (1 - ln10 * A_DH / (p["B"] ** 3 * m) * (x - 2 * np.log(x) - 1 / x)
            + ln10 * (p["beta"] * m / 2 + 2 * p["C"] * m ** 2 / 3 + 3 * p["D"] * m ** 3 / 4))


def hamer_wu_range(salt):
    p = HAMER_WU[salt]
    return p["molality"][0], p["molality"][-1]


def hamer_wu_status(salt, molality, temperature_K):
    """'' if Hamer & Wu covers the case, otherwise the reason it does not."""
    if salt not in HAMER_WU:
        return (f"Hamer & Wu data for {salt} are not in this code (only {', '.join(HAMER_WU)} are transcribed "
                f"and checked; the paper covers other salts of two univalent ions, not yet transcribed, and "
                f"no 2:1 or higher salts)")
    if abs(temperature_K - T_HAMER_WU) > HW_T_TOLERANCE:
        return f"Hamer & Wu is for {T_HAMER_WU} K, not {temperature_K} K"
    low, high = hamer_wu_range(salt)
    if not low - 1e-9 <= molality <= high + 1e-9:
        return f"{molality:g} mol/kg is outside the Hamer & Wu range for {salt} ({low:g} to {high:g} mol/kg)"
    return ""


# ---------------------------------------------------------------------------
# user files
# ---------------------------------------------------------------------------
def load_user_data(references=None):
    """(accepted rows, messages about rejected rows) from every .csv file in the references folder."""
    folder = Path(references) if references else DEFAULT_REFERENCES
    rows, problems = [], []
    for path in sorted(folder.glob("*.csv")) if folder.is_dir() else []:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            reader = csv.DictReader(line for line in fh if not line.lstrip().startswith("#"))
            missing = [c for c in USER_COLUMNS if c not in (reader.fieldnames or [])]
            if missing:
                problems.append(f"{path.name}: file ignored, missing column(s) {', '.join(missing)}")
                continue
            for number, raw in enumerate(reader, start=1):
                if not any((v or "").strip() for v in raw.values() if isinstance(v, str)):
                    continue
                where = f"{path.name}, data row {number}"
                text = {c: (raw.get(c) or "").strip() for c in USER_COLUMNS}
                if text["coefficient_type"].lower() != "molal":
                    problems.append(f"{where}: rejected, coefficient_type is "
                                    f"{text['coefficient_type'] or '(missing)'!r}; only molal values are used "
                                    f"(nothing is converted)")
                    continue
                try:
                    row = dict(salt=text["salt"], cation_count=int(text["cation_count"]),
                               anion_count=int(text["anion_count"]),
                               temperature_K=float(text["temperature_K"]),
                               pressure_bar=float(text["pressure_bar"]), molality=float(text["molality"]),
                               phi=float(text["osmotic_coefficient"]), source=text["source"],
                               file=path.name)
                except ValueError:
                    problems.append(f"{where}: rejected, a number is missing or unreadable")
                    continue
                numbers = [row[k] for k in ("temperature_K", "pressure_bar", "molality", "phi")]
                if not (row["salt"] and row["source"]):
                    problems.append(f"{where}: rejected, salt and source are required")
                elif not (all(np.isfinite(numbers)) and min(numbers) > 0
                          and min(row["cation_count"], row["anion_count"]) > 0):
                    problems.append(f"{where}: rejected, numbers must be finite and positive")
                else:
                    rows.append(row)
    counts = {}
    for row in rows:
        counts.setdefault(row["salt"], set()).add((row["cation_count"], row["anion_count"]))
    for salt, found in counts.items():
        if len(found) > 1:
            problems.append(f"{salt}: all rows rejected, they give different ion counts {sorted(found)}")
    return [r for r in rows if len(counts[r["salt"]]) == 1], problems


def _user_curves(rows, salt, temperature_K):
    """{source: (molalities, phi)} for rows at this salt and temperature near 1 atm; conflicts removed."""
    curves, problems = {}, []
    by_source = {}
    for r in rows:
        if (r["salt"] == salt and abs(r["temperature_K"] - temperature_K) <= USER_T_TOLERANCE
                and abs(r["pressure_bar"] - REFERENCE_PRESSURE_BAR) <= PRESSURE_TOLERANCE_BAR):
            by_source.setdefault(r["source"], {}).setdefault(round(r["molality"], 8), set()).add(r["phi"])
    for source, points in by_source.items():
        bad = sorted(m for m, values in points.items() if len(values) > 1)
        if bad:
            problems.append(f"{salt} from {source!r}: conflicting values at {bad} mol/kg; "
                            f"this source is not used")
            continue
        m = np.array(sorted(points))
        curves[source] = (m, np.array([next(iter(points[x])) for x in m]))
    return curves, problems


def _from_user(curves, molality):
    """(phi, source, problem) interpolated inside one user source; sources that disagree are not chosen."""
    found = [(float(np.interp(molality, m, phi)), source) for source, (m, phi) in curves.items()
             if m[0] - 1e-9 <= molality <= m[-1] + 1e-9]
    if not found:
        return np.nan, "", ""
    if max(v for v, _ in found) - min(v for v, _ in found) > 0.001:
        names = ", ".join(repr(s) for _, s in found)
        return np.nan, "", f"your sources disagree at {molality:g} mol/kg ({names}); none is used"
    return found[0][0], found[0][1], ""


def how_to_add(salt, temperature_K, references=None):
    folder = Path(references) if references else DEFAULT_REFERENCES
    return (f"To add experimental data: copy {folder / 'TEMPLATE.csv'} to a new .csv file in {folder}, enter "
            f"molal osmotic coefficients for {salt} at {temperature_K} K and 1 atm (with their source), and "
            f"rerun. See {folder / 'README.md'}.")


# ---------------------------------------------------------------------------
# lookups
# ---------------------------------------------------------------------------
def lookup(salt, molalities, temperature_K, references=None):
    """Experimental value at each molality.

    Returns dict(phi=array (NaN where unavailable), source=list of str ('' where unavailable),
    warnings=list of str: why values are missing, plus rejected user rows).
    """
    molalities = np.atleast_1d(np.asarray(molalities, float))
    rows, problems = load_user_data(references)
    curves, conflicts = _user_curves(rows, salt, temperature_K)
    phi, sources, missing = np.full(molalities.shape, np.nan), [], {}
    disagreements = []
    for i, m in enumerate(molalities):
        reason = hamer_wu_status(salt, float(m), temperature_K)
        if not reason:
            table = HAMER_WU[salt]
            j = int(np.argmin(np.abs(np.array(table["molality"]) - m)))
            if abs(table["molality"][j] - m) < 1e-6:
                phi[i] = table["phi"][j]
                sources.append(f"Hamer & Wu 1972, {table['where']}")
            else:
                phi[i] = float(hamer_wu_equation(salt, m))
                sources.append("Hamer & Wu 1972, eq 3.11")
            continue
        value, source, disagreement = _from_user(curves, float(m))
        phi[i] = value
        sources.append(f"user data: {source}" if source else "")
        if disagreement:
            disagreements.append(f"{salt}: {disagreement}")
        if not np.isfinite(value):
            key = reason if "outside" not in reason else "outside"
            missing.setdefault(key, []).append((float(m), reason))
    warnings = problems + conflicts + disagreements
    for key, items in missing.items():
        values = ", ".join(f"{m:g}" for m, _ in items)
        reason = items[0][1] if key != "outside" else (
            f"outside the Hamer & Wu range for {salt} ({'%g to %g' % hamer_wu_range(salt)} mol/kg)")
        warnings.append(f"NO EXPERIMENTAL DATA for {salt} at {values} mol/kg, {temperature_K} K: {reason}, and "
                        f"no suitable file in literature_references covers it. "
                        f"{how_to_add(salt, temperature_K, references)}")
    return dict(phi=phi, source=sources, warnings=warnings)


def curve(salt, temperature_K, references=None):
    """Experimental points for plotting, one segment per source: [(label, molality, phi), ...].

    Hamer & Wu: its printed table from 0.1 mol/kg. User data: only the user's points that Hamer & Wu does not cover.
    """
    segments = []
    if salt in HAMER_WU and abs(temperature_K - T_HAMER_WU) <= HW_T_TOLERANCE:
        m, phi = np.array(HAMER_WU[salt]["molality"]), np.array(HAMER_WU[salt]["phi"])
        segments.append(("Hamer & Wu", m[m >= PLOT_FROM_MOLALITY - 1e-9], phi[m >= PLOT_FROM_MOLALITY - 1e-9]))
    rows, _ = load_user_data(references)
    for source, (m, phi) in _user_curves(rows, salt, temperature_K)[0].items():
        keep = np.array([bool(hamer_wu_status(salt, x, temperature_K)) for x in m], bool)
        if keep.any():
            segments.append((f"user data: {source}", m[keep], phi[keep]))
    return segments


def ion_count(salt, temperature_K, references=None, default=2):
    """nu from the user's files for salts that Hamer & Wu does not list."""
    if salt in HAMER_WU:
        return 2
    for r in load_user_data(references)[0]:
        if r["salt"] == salt:
            return r["cation_count"] + r["anion_count"]
    return default


def pressure_from_phi(phi, nu, molality, temperature_K):
    """APPROXIMATE experimental osmotic pressure (bar) from a molal coefficient: the water's molar volume
    in the solution is approximated by that of real water at 25 C."""
    return np.asarray(phi, float) * nu * np.asarray(molality, float) * RHO_WATER_25C * R_L_BAR * temperature_K


# ---------------------------------------------------------------------------
# for the setup, which needs phi(m) from 0 up to the target
# ---------------------------------------------------------------------------
def design_phi(salt, molality, temperature_K, references=None):
    """dict(phi=function or None, m_max=float or None, source=str, warnings=list).

    phi is None when no data cover the target: the caller must use a clearly labelled backup.
    """
    found = lookup(salt, [molality], temperature_K, references)
    warnings = list(found["warnings"])
    if not hamer_wu_status(salt, molality, temperature_K):
        return dict(phi=lambda m: hamer_wu_equation(salt, m), m_max=hamer_wu_range(salt)[1],
                    source="Hamer & Wu 1972, eq 3.11", warnings=warnings)
    if not found["source"][0]:
        return dict(phi=None, m_max=None, source="", warnings=warnings)
    name = found["source"][0].split("user data: ", 1)[1]
    rows, _ = load_user_data(references)
    m, phi = _user_curves(rows, salt, temperature_K)[0][name]
    warnings.append(f"SETUP uses your data for {salt} ({name}), not Hamer & Wu. Below its lowest point "
                    f"({m[0]:g} mol/kg) the setup joins it to phi = 1 at zero molality (approximation).")
    xs, ys = np.concatenate([[0.0], m]), np.concatenate([[1.0], phi])
    return dict(phi=lambda x: np.interp(x, xs, ys), m_max=float(m[-1]), source=found["source"][0],
                warnings=warnings)
