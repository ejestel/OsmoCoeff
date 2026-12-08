#!/usr/bin/env python3
"""
The setup protocol: how every simulation box is built (adopted 2026-12-01). It is the only protocol; a
different setup would be a different program, kept in history/. The reasons, the results and the comparison
with the literature are in Setup/SETUP_DECISIONS.md.

    python Setup/box_setup.py --box 4.8 4.8 14.4 --salt NaCl --molality 3.5 --replicates 6 \
        --templates <folder with water.pdb, na.pdb, cl.pdb> --out <runs>/structures

One call designs ONE molality (the water count depends on it). Writes, for box tag <tag> (e.g. 48x48x144) and
molality key <mi> (3.5 -> 35, 0.1 -> 01):
    salt_data_<tag>_<mi>m.py                     read by the dispatcher and the analyses
    <salt>_<mi>m_<suffix>r<i>.pdb                one packmol structure per replicate
    design_<tag>_<salt>_<mi>m.json               every input, where it came from, and the predictions
The ion .sdf files the dispatcher needs are copied next to them. A series of molalities (FBP) is built by
calling it once per molality. --suffix labels a second set of replicates of the same system (different seeds);
it does not change the setup. Salts of two univalent ions only (NaCl, CsBr, NH4NO3 so far).

A box-length clone (same ions, k and central water, other Lz) is built with --clone-of <design json of the
shorter box>:
    python Setup/box_setup.py --box 4.8 4.8 18.0 --salt NaCl --molality 3.5 --replicates 6 \\
        --clone-of <runs>/structures/design_48x48x144_NaCl_35m.json --templates <folder> --out <runs>/structures
It keeps the ion count, k, ion-slab thickness and central water, puts the slab in the middle, fills the rest of
the box with water at the atmospheric density, and sets the barostat for the new box (the mean restraint pressure
is averaged over a different length). Files are tagged 'clone' (salt_data_48x48x180_clone_35m.py) and the
replicates are labelled 'lc' unless --suffix says otherwise.

Protocol
  * The central third of Lz (CENTRAL_FRACTION) holds the ions. N is set by FBP: N pairs in the central volume give
    the target molality there. HP uses the SAME N, and its k is solved so the CENTRE reaches the target
    (its tails may leave the central part).
  * The water regions are held at atmospheric pressure. The barostat sets the box-average lateral pressure, which
    is the water-region pressure plus the mean restraint pressure <Pi>, so the barostat is set to
    1.01325 bar + <Pi> (different for HP and FBP; both are written to the salt data file and the plan passes the right
    one to the dispatcher). Local pressure is P(z) = 1.01325 bar + Pi(z), and water counts use the density there.
  * Volume model: solution volume = water volume (compressibility kappa) + pairs * v_salt. v_salt is the
    effective volume of the salt in the SIMULATED solution when it has been measured (Setup/data/), otherwise the
    experimental value with a warning.
  * Force balance for HP:  dPi/dz = -nu c(z) k (z - z0),  with  Pi = nu m phi(m) M_w R T / V_w.

Experimental osmotic coefficients: Benchmark/experimental.py (Hamer & Wu, then your files in
literature_references/). If neither covers the salt, temperature and molality, the setup WARNS, says how
to add data, and continues with a labelled backup (ideal ions, phi = 1). Nothing is extrapolated.
Water properties are stored for TIP3P at 298.15 K only: for another temperature give --water-properties,
otherwise the setup stops.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Benchmark"))
import experimental as benchmark  # noqa: E402

R = 8.31446261815324            # J/(mol K)
NA = 6.02214076e23
NA24 = NA * 1e-24               # (nm^-3) per (mol/L)
M_WATER = 18.01528              # g/mol
P_BARO = 1.01325                # bar
K_FBP_WALL = 4184.0             # kJ/mol/nm^2
CENTRAL_FRACTION = 1 / 3        # the ions occupy the central third of the box
PROTOCOL = "box_setup v2 (2026-12-01)"
WATER_MODEL = "TIP3P"
FORCE_FIELD = "openff-2.3.0"
HERE = Path(__file__).resolve().parent
DEFAULT_TEMPLATES = HERE / "templates"
DEFAULT_REFERENCE = HERE.parent / "Analysis/HP_analysis/salt_data/salt_reference.py"
SIMULATED_VOLUMES = HERE / "data" / "simulated_salt_volumes.json"
RHO_WATER_25C = 0.99705         # kg/L, real water (experimental apparent molar volumes)

# TIP3P water, 298.15 K, 1.01325 bar: this project's PURE_WATER_TIP3P runs (4 x 20 ns)
WATER = {"TIP3P": dict(density_g_cm3=0.98572, number_density_nm3=32.950, kappa_per_bar=5.73e-5,
                       temperature_K=298.15, source="PURE_WATER_TIP3P, code 55d94d327e7cd70f")}

GENERIC_VOLUME = 38.0           # median over 22 1:1 salts of salt_reference.py (apparent molar volume, cm^3/mol)
# ion template names (Setup/templates/<name>.pdb and .sdf): salts of two univalent ions
IONS = {"NaCl": ("na", "cl"), "CsBr": ("cs", "br"), "NH4NO3": ("nh4", "no3")}


# ---------------------------------------------------------------------------
# salt and water relations
# ---------------------------------------------------------------------------
class Model:
    """Pi(m) and c(m, gauge pressure) for one salt in one water model. Gauge pressure is measured from the
    water regions, which are at atmospheric pressure."""

    def __init__(self, water, v_salt_cm3, phi=None, temperature=298.15, nu=2, m_max=6.0):
        self.n_w = water["number_density_nm3"]
        self.kappa = water["kappa_per_bar"]
        self.v_water = NA24 / self.n_w * 1000                    # cm^3/mol
        self.v_salt = v_salt_cm3
        self.nu, self.T = nu, temperature
        self.m = np.linspace(0.0, m_max, 20001)
        phi_m = np.ones_like(self.m) if phi is None else phi(self.m)
        self.pi = nu * self.m * phi_m * (M_WATER / 1000) * R * temperature / (self.v_water * 1e-6) / 1e5
        if np.any(np.diff(self.pi) <= 0):
            raise ValueError("osmotic pressure is not increasing with molality")

    def pressure(self, m):
        return np.interp(m, self.m, self.pi)

    def concentration(self, m, gauge_bar):
        """mol/L at molality m where the local pressure is atmospheric + gauge_bar."""
        water_cm3 = 1000 / M_WATER * self.v_water / (1 + self.kappa * np.asarray(gauge_bar))
        return 1000 * np.asarray(m) / (water_cm3 + np.asarray(m) * self.v_salt)

    def profile(self, m_center, k, half_box, n=3000):
        """z (nm), c (mol/L), Pi (bar) from the centre outwards. k in kJ/mol/nm^2."""
        z = np.linspace(0.0, half_box, n + 1)
        pi = np.zeros_like(z)
        pi[0] = self.pressure(m_center)

        def slope(pressure, height):            # bar per nm
            m = np.interp(max(pressure, 0.0), self.pi, self.m)
            c = self.concentration(m, pressure)
            return -self.nu * c * 1000 * k * 1000 * height * 1e9 / 1e5 * 1e-9

        for i in range(1, len(z)):
            h = z[i] - z[i - 1]
            mid = pi[i - 1] + h / 2 * slope(pi[i - 1], z[i - 1])
            pi[i] = max(pi[i - 1] + h * slope(mid, z[i - 1] + h / 2), 0.0)
        m_z = np.interp(pi, self.pi, self.m)
        return z, self.concentration(m_z, pi), pi

    def hp_profile(self, m_center, k, half_box):
        """z, c, Pi and the mean restraint pressure <Pi> over the box."""
        z, c, pi = self.profile(m_center, k, half_box)
        return z, c, pi, trapezoid(pi, z) / half_box


def molality_key(molality):
    """2.0 -> '2', 3.5 -> '35', 0.1 -> '01': the dispatcher's key for file names (osmotic_dispatch.format_molality)."""
    if float(molality) % 1 == 0:
        return str(int(molality))
    return f"{molality:.1f}".replace(".", "")


def pairs_in(z, c, area):
    return 2 * area * trapezoid(c, z) * NA24


# ---------------------------------------------------------------------------
# the design and its predictions
# ---------------------------------------------------------------------------
def design(model, box, molality):
    fraction = CENTRAL_FRACTION
    lx, ly, lz = box
    area, half = lx * ly, lz / 2
    v_center, v_outer = fraction * area * lz, (1 - fraction) * area * lz
    pi_target = float(model.pressure(molality))
    n_center = model.n_w * (1 + model.kappa * pi_target)          # central third: atmospheric + Pi
    n_outer = model.n_w                                            # water regions: atmospheric
    a = molality * M_WATER / 1000
    v_pair = model.v_salt / (NA24 * 1000)                         # nm^3
    water_center = n_center * v_center / (1 + a * v_pair * n_center)
    n_pairs = int(round(a * water_center))
    water_outer = n_outer * v_outer
    k = brentq(lambda k_: pairs_in(*model.hp_profile(molality, k_, half)[:2], area) - n_pairs, 0.05, 20,
               xtol=1e-6)
    mean_hp = model.hp_profile(molality, k, half)[3]
    return dict(n_pairs=n_pairs, n_water_center=int(round(water_center)),
                n_water_outer=int(round(water_outer)),
                n_water=int(round(water_center)) + int(round(water_outer)),
                k_HP=float(k), delta_z_FBP=fraction * half, pi_target_bar=pi_target,
                mean_pi_HP_bar=float(mean_hp), mean_pi_FBP_bar=float(fraction * pi_target),
                barostat_bar_HP=float(P_BARO + mean_hp), barostat_bar_FBP=float(P_BARO + fraction * pi_target),
                realised_molality=molality * n_pairs / (a * water_center))


def design_clone(model, box, molality, source):
    """The same ions, k and central water as the design in `source` (its design JSON, read as a dict), in a box
    of another length. The ion slab keeps its thickness and sits in the middle; the longer (or shorter) box
    changes only the outer water, filled at the atmospheric density. Only the box length may differ."""
    d0 = source["design"]
    src_box = source["box_nm"]
    if source.get("protocol") != PROTOCOL:
        raise SystemExit(f"--clone-of: the design was made by {source.get('protocol')!r}, this is {PROTOCOL!r}")
    if abs(source["molality"] - molality) > 1e-9:
        raise SystemExit(f"--clone-of: the design is for {source['molality']} mol/kg, not {molality}")
    if abs(src_box[0] - box[0]) > 1e-9 or abs(src_box[1] - box[1]) > 1e-9:
        raise SystemExit(f"--clone-of: only the box length may change (design {src_box[0]} x {src_box[1]} nm, "
                         f"asked {box[0]} x {box[1]} nm)")
    lx, ly, lz = box
    area, half = lx * ly, lz / 2
    width = 2 * d0["delta_z_FBP"]                         # thickness of the ion slab, nm
    if width >= lz:
        raise SystemExit(f"--clone-of: the ion slab ({width:.2f} nm) does not fit in a box of {lz} nm")
    fraction = width / lz
    water_outer = int(round(model.n_w * area * (lz - width)))     # atmospheric density
    k = d0["k_HP"]
    mean_hp = model.hp_profile(molality, k, half)[3]
    pi_target = d0["pi_target_bar"]
    return dict(n_pairs=d0["n_pairs"], n_water_center=d0["n_water_center"], n_water_outer=water_outer,
                n_water=d0["n_water_center"] + water_outer, k_HP=float(k), delta_z_FBP=d0["delta_z_FBP"],
                pi_target_bar=pi_target, mean_pi_HP_bar=float(mean_hp), mean_pi_FBP_bar=float(fraction * pi_target),
                barostat_bar_HP=float(P_BARO + mean_hp), barostat_bar_FBP=float(P_BARO + fraction * pi_target),
                realised_molality=d0["realised_molality"], central_fraction=fraction)


def predict(model, box, molality_guess, n_pairs, n_water, restraint, k=None, delta_z=None):
    """What a (n_pairs, n_water, restraint) setup should give with the barostat set as designed: equilibrated
    area, centre molality, mean restraint pressure, ions in the central third, salt where the outer 1 nm starts."""
    lz = box[2]
    half = lz / 2
    v_pair = model.v_salt / (NA24 * 1000)
    mean = 0.0
    for _ in range(6):                  # the area depends on the mean restraint pressure, which depends on the area
        area = (n_pairs * v_pair + n_water / (model.n_w * (1 + model.kappa * mean))) / lz
        if restraint == "HP":
            m_center = brentq(lambda m: pairs_in(*model.hp_profile(m, k, half)[:2], area) - n_pairs,
                              0.05, model.m[-1], xtol=1e-6)
            z, c, _, new = model.hp_profile(m_center, k, half)
            third = trapezoid(c[z <= lz / 6], z[z <= lz / 6]) / trapezoid(c, z)
            salt_1nm = float(np.interp(half - 1, z, c))
        else:                           # flat bottom: uniform inside +/- delta_z (hard walls)
            fraction = delta_z / half
            c_flat = n_pairs / (2 * delta_z * area * NA24)
            m_center = brentq(lambda m: model.concentration(m, model.pressure(m)) - c_flat, 1e-4, model.m[-1])
            new = fraction * float(model.pressure(m_center))
            third, salt_1nm = min(1.0, (lz / 6) / delta_z), 0.0
        if abs(new - mean) < 0.05:
            mean = new
            break
        mean = new
    return dict(area_nm2=float(area), centre_molality=float(m_center),
                reservoir_pressure_bar=float(P_BARO), reservoir_density_g_cm3=None,
                mean_pi_bar=float(mean), barostat_bar=float(P_BARO + mean),
                ions_in_central_third=float(third), salt_at_outer_1nm_mM=1000 * salt_1nm)


def with_density(prediction, water):
    prediction["reservoir_density_g_cm3"] = water["density_g_cm3"] * (
        1 + water["kappa_per_bar"] * (prediction["reservoir_pressure_bar"] - P_BARO))
    return prediction


# ---------------------------------------------------------------------------
# salt volume
# ---------------------------------------------------------------------------
def load_reference(path=None):
    import importlib.util
    spec = importlib.util.spec_from_file_location("_salt_reference", path or DEFAULT_REFERENCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def simulated_volume(salt, molality, temperature):
    """(cm^3/mol, source) from measurements in this project's simulations, or None. Never extrapolated."""
    for entry in json.loads(SIMULATED_VOLUMES.read_text())["entries"]:
        if ((entry["salt"], entry["water_model"], entry["force_field"]) == (salt, WATER_MODEL, FORCE_FIELD)
                and abs(entry["temperature_K"] - temperature) < 0.01):
            m = entry["molality"]
            if m[0] - 1e-9 <= molality <= m[-1] + 1e-9:
                return float(np.interp(molality, m, entry["volume_cm3_mol"])), entry["source"]
    return None


def experimental_volume(salt, molality, temperature, reference):
    """Apparent molar volume (cm^3/mol) from the experimental density table (25 C only), or None."""
    if abs(temperature - 298.15) > 0.01 or salt not in reference.MOLAR_MASS:
        return None
    rows = sorted((float(r["molality"]), float(r["density"])) for r in reference.SALT_REFERENCE if r["salt"] == salt)
    if len(rows) < 2 or not rows[0][0] <= molality <= rows[-1][0]:
        return None
    rho = float(np.interp(molality, [r[0] for r in rows], [r[1] for r in rows]))
    return reference.MOLAR_MASS[salt] / rho - 1000 * (rho - RHO_WATER_25C) / (molality * rho * RHO_WATER_25C)


def salt_inputs(salt, molality, temperature=298.15, references=None, reference=None):
    """dict(phi, v_salt, m_max, sources, warnings, backup). Backups are announced, never silent.

    phi is None when no experimental data cover the target (ideal-ion backup). m_max is the highest
    molality of the pressure table used by the solvers.
    """
    found = benchmark.design_phi(salt, molality, temperature, references)
    warnings, sources = list(found["warnings"]), {}
    phi = found["phi"]
    if phi is None:
        m_max = max(6.0, 1.5 * molality)
        sources["osmotic_coefficient"] = "BACKUP: ideal ions (phi = 1), NOT experimental data"
        warnings.append(f"BACKUP IN USE: ideal ions (phi = 1) for {salt} at {molality:g} mol/kg. The central "
                        "concentration and the pressure estimates may miss their targets.")
    else:
        sources["osmotic_coefficient"] = found["source"]
        # a user table may end at the target: the 5 % margin is only for the numerical solvers
        m_max = found["m_max"] if found["source"].startswith("Hamer") else 1.05 * found["m_max"]

    measured = simulated_volume(salt, molality, temperature)
    if measured is not None:
        v, sources["salt_volume"] = measured
    else:
        experimental = experimental_volume(salt, molality, temperature, load_reference(reference))
        if experimental is not None:
            v = experimental
            sources["salt_volume"] = (f"EXPERIMENTAL (apparent molar volume at {molality:g} mol/kg from the density table "
                                      f"of salt_reference.py, source not traced); not measured in simulations")
            warnings.append(f"EXPERIMENTAL SALT VOLUME ({v:.1f} cm^3/mol) for {salt} at {molality:g} mol/kg: the "
                            "simulated salt volume has not been measured for this salt, water model and force "
                            "field. For NaCl in TIP3P it was 14% below experiment, which put about 1% too few "
                            "waters in the central third. Add a measurement to Setup/data/simulated_salt_volumes.json "
                            "after the first runs.")
        else:
            v = GENERIC_VOLUME
            sources["salt_volume"] = f"BACKUP: generic {GENERIC_VOLUME} cm^3/mol"
            warnings.append(f"APPROXIMATION: no salt volume available for {salt} at {molality:g} mol/kg, {temperature} K; "
                            f"using the generic {GENERIC_VOLUME} cm^3/mol. Ion and water counts may be off by "
                            "several percent.")
    return dict(phi=phi, v_salt=v, m_max=m_max, sources=sources, warnings=warnings,
                backup=found["phi"] is None)


WATER_KEYS = ["density_g_cm3", "number_density_nm3", "kappa_per_bar", "temperature_K", "source"]


def water_properties(temperature, path=None, model="TIP3P"):
    """Properties of the simulated pure water at this temperature; stops if there are none."""
    water = json.loads(Path(path).read_text()) if path else WATER[model]
    missing = [k for k in WATER_KEYS if k not in water]
    if missing:
        raise SystemExit(f"water properties are missing {missing}")
    if abs(water["temperature_K"] - temperature) > 0.01:
        raise SystemExit(
            f"STOPPED: no {model} water properties at {temperature} K (available: {water['temperature_K']} K). "
            f"Measure them (Simulate/pure_water.py) and give --water-properties FILE.json with the keys "
            f"{', '.join(WATER_KEYS)}. Experimental osmotic data alone cannot replace them.")
    return water


# ---------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------
def write_salt_data(path, reference, salt, box, molality, d, temperature, inputs=None, references=None):
    """Write the salt data file in the layout the dispatcher and the analyses read."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("_ref", reference)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    lx, ly, lz = box
    mass_water = d["n_water"] * M_WATER / NA * 1e-3
    box_dict = dict(lx=lx, ly=ly, lz=lz, area=lx * ly, volume_nm3=lx * ly * lz,
                    volume_L=lx * ly * lz * 1e-24, n_water=d["n_water"], mass_water_kg=mass_water,
                    temperature=temperature, reference_temperature=298.15, k_HP=d["k_HP"],
                    delta_z_FBP=d["delta_z_FBP"], k_FBP_wall=K_FBP_WALL, z_center=lz / 2,
                    molal_factor=mass_water / (lx * ly * lz * 1e-24), protocol=PROTOCOL,
                    designed_molality=molality, reservoir_bar=P_BARO,
                    barostat_bar_HP=d["barostat_bar_HP"], barostat_bar_FBP=d["barostat_bar_FBP"])
    densities = {float(r["molality"]): float(r["density"]) for r in ref.SALT_REFERENCE if r["salt"] == salt}
    molalities = sorted(set(densities) | (set() if any(abs(x - molality) < 1e-6 for x in densities)
                                          else {float(molality)}))
    experimental = benchmark.lookup(salt, molalities, temperature, references)
    rows = []
    for m, phi, source in zip(molalities, experimental["phi"], experimental["source"]):
        designed = abs(m - molality) < 1e-6
        rows.append(dict(salt=salt, molality=m,
                         osmotic_coefficient=float(phi) if np.isfinite(phi) else None,
                         density=densities.get(m), num_particles=d["n_pairs"] if designed else 0,
                         k_HP=d["k_HP"], delta_z_FBP=d["delta_z_FBP"], k_FBP_wall=K_FBP_WALL))
    setup = dict(backup=bool(inputs and inputs["backup"]),
                 sources=inputs["sources"] if inputs else {},
                 warnings=inputs["warnings"] if inputs else [])
    text = f'''"""
{path.name}  (generated by box_setup.py - do not edit by hand)

Designed for {salt} at {molality} mol/kg ONLY: water count and ion count belong to that molality.
Rows with num_particles = 0 are kept for the experimental comparison curve and cannot be simulated.
`osmotic_coefficient`: molal, from Benchmark/experimental.py (Hamer & Wu or your literature_references
files); None where unavailable. `density` is from salt_reference.py (its source is not traced), None if
that file has no row. SETUP_EXPERIMENTAL records what the box was designed with. BOX["barostat_bar_HP"] and
["barostat_bar_FBP"] are the barostat pressures that hold the water regions at atmospheric pressure.
"""
from dataclasses import dataclass

BOX = {box_dict!r}


@dataclass(frozen=True)
class SaltData:
    salt: str
    molality: float
    osmotic_coefficient: float
    density: float
    num_particles: int
    k_HP: float
    delta_z_FBP: float
    k_FBP_wall: float

    @property
    def molarity(self) -> float:
        if self.density is None:
            return float("nan")
        mm = MOLAR_MASS[self.salt]
        return 1000.0 * self.molality * self.density / (1000.0 + self.molality * mm)


def lookup(salt, molality, tol=1e-6):
    for d in salt_infos:
        if d["salt"] == salt and abs(d["molality"] - molality) < tol and d["num_particles"] > 0:
            return SaltData(**d)
    raise KeyError(f"{{salt}} at {{molality}} mol/kg was not designed in {path.name}")


SETUP_EXPERIMENTAL = {setup!r}
MOLAR_MASS = {dict(ref.MOLAR_MASS)!r}
VANT_HOFF = {dict(ref.VANT_HOFF)!r}
salt_infos = {rows!r}
'''
    path.write_text(text)


def packmol_input(templates, output, box, d, ions, seed, margin=0.5, tolerance=2.0):
    fraction = d.get("central_fraction", CENTRAL_FRACTION)
    lx, ly, lz = (10 * x for x in box)                           # Angstrom
    low, high = lz / 2 * (1 - fraction), lz / 2 * (1 + fraction)
    below = d["n_water_outer"] // 2
    blocks = [("water.pdb", below, margin, low),
              ("water.pdb", d["n_water_center"], low, high),
              ("water.pdb", d["n_water_outer"] - below, high, lz - margin),
              (f"{ions[0]}.pdb", d["n_pairs"], low + margin, high - margin),     # inside the FBP walls
              (f"{ions[1]}.pdb", d["n_pairs"], low + margin, high - margin)]
    text = f"tolerance {tolerance}\nfiletype pdb\nseed {seed}\noutput {output}\n"
    for name, number, z0, z1 in blocks:
        text += (f"\nstructure {templates / name}\n  number {number}\n"
                 f"  inside box {margin} {margin} {z0:.2f} {lx - margin:.2f} {ly - margin:.2f} {z1:.2f}\n"
                 "end structure\n")
    return text


def build_structure(templates, path, box, d, ions, seed):
    packmol = shutil.which("packmol")
    if packmol is None:
        raise SystemExit("packmol not found: activate the polymerist-osmocoeff environment")
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        for name in ("water.pdb", f"{ions[0]}.pdb", f"{ions[1]}.pdb"):
            shutil.copy(templates / name, folder / name)
        (folder / "pack.inp").write_text(packmol_input(Path("."), "packed.pdb", box, d, ions, seed))
        with open(folder / "pack.inp") as stdin:
            run = subprocess.run([packmol], stdin=stdin, cwd=folder, capture_output=True, text=True,
                                 timeout=3600)
        if run.returncode != 0 or "Success!" not in run.stdout:
            raise SystemExit(f"packmol did not succeed for {path.name}:\n{run.stdout[-3000:]}")
        lines = (folder / "packed.pdb").read_text().splitlines(keepends=True)
    a, b, c = (10 * x for x in box)
    cryst = f"CRYST1{a:9.3f}{b:9.3f}{c:9.3f}  90.00  90.00  90.00 P 1           1\n"
    path.write_text(cryst + "".join(l for l in lines if not l.startswith("CRYST1")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--box", nargs=3, type=float, required=True, metavar=("LX", "LY", "LZ"))
    parser.add_argument("--salt", required=True)
    parser.add_argument("--molality", type=float, required=True)
    parser.add_argument("--replicates", type=int, default=6)
    parser.add_argument("--suffix", default="", help="label for a second set of replicates (new seeds)")
    parser.add_argument("--clone-of", type=Path, metavar="DESIGN_JSON",
                        help="reuse the ions, k and central water of this design (design_*.json of the same salt, "
                             "molality and box width) in a box of another length; the outer water follows the new "
                             "length. Files are tagged 'clone' and the replicate label defaults to 'lc'")
    parser.add_argument("--seed0", type=int, default=1000)
    parser.add_argument("--temperature", type=float, default=298.15)
    parser.add_argument("--water-properties", type=Path, help="needed away from 298.15 K")
    parser.add_argument("--literature-dir", type=Path, help="default: <repository>/literature_references")
    parser.add_argument("--templates", type=Path, default=DEFAULT_TEMPLATES, help="default: Setup/templates")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    inputs = salt_inputs(args.salt, args.molality, args.temperature, args.literature_dir, args.reference)
    for text in inputs["warnings"]:
        print("WARNING:", text, file=sys.stderr)
    water = water_properties(args.temperature, args.water_properties)
    if args.salt not in IONS:
        raise SystemExit(f"STOPPED: this setup can only pack {sorted(IONS)} (salts of two univalent ions); "
                         f"it cannot build {args.salt} yet, with or without experimental data. Other salts need the "
                         f"ion counts, the packing and the simulation code extended, and ion parameters in the force field.")
    model = Model(water, inputs["v_salt"], inputs["phi"], temperature=args.temperature, m_max=inputs["m_max"])
    clone_source = None
    if args.clone_of:
        clone_source = json.loads(args.clone_of.read_text())
        d = design_clone(model, args.box, args.molality, clone_source)
        args.suffix = args.suffix or "lc"
    else:
        d = design(model, args.box, args.molality)

    tag = f"{round(args.box[0] * 10)}x{round(args.box[1] * 10)}x{round(args.box[2] * 10)}"
    if clone_source:
        tag += "_clone"
    args.out.mkdir(parents=True, exist_ok=True)
    mi = molality_key(args.molality)
    salt_data = args.out / f"salt_data_{tag}_{mi}m.py"
    names = [args.out / f"{args.salt.lower()}_{mi}m_{args.suffix}r{r}.pdb" for r in range(args.replicates)]
    design_file = args.out / f"design_{tag}_{args.salt}_{mi}m.json"
    existing = [p.name for p in [salt_data, design_file, *names] if p.exists()]
    if existing:
        raise SystemExit(f"refusing to overwrite: {existing}")

    write_salt_data(salt_data, args.reference, args.salt, args.box, args.molality, d, args.temperature,
                    inputs, args.literature_dir)
    ions = IONS[args.salt]
    for ion in ions:                     # the dispatcher reads <ion>.sdf from the structures folder
        target = args.out / f"{ion}.sdf"
        if not target.exists():
            shutil.copy(args.templates / f"{ion}.sdf", target)
    for r, path in enumerate(names):
        build_structure(args.templates.resolve(), path, args.box, d, ions, args.seed0 + r)
        print("wrote", path.name, flush=True)

    predictions = {
        kind: with_density(predict(model, args.box, args.molality, d["n_pairs"], d["n_water"], kind,
                                   k=d["k_HP"], delta_z=d["delta_z_FBP"]), water)
        for kind in ("HP", "FBP")}
    record = dict(protocol=PROTOCOL, written=datetime.now().isoformat(timespec="seconds"),
                  box_nm=args.box, salt=args.salt, molality=args.molality,
                  central_fraction=d.get("central_fraction", CENTRAL_FRACTION),
                  clone_of=str(args.clone_of) if clone_source else None, pressure=dict(water_regions_bar=P_BARO, barostat_bar_HP=d["barostat_bar_HP"], barostat_bar_FBP=d["barostat_bar_FBP"],
                                note="barostat = 1.01325 bar + mean restraint pressure, so the water regions sit at atmospheric pressure"),
                  water=water, temperature_K=args.temperature, v_salt_cm3_mol=inputs["v_salt"],
                  sources=inputs["sources"], warnings=inputs["warnings"], experimental_backup=inputs["backup"],
                  design=d,
                  predictions=predictions, seeds=[args.seed0 + r for r in range(args.replicates)])
    design_file.write_text(json.dumps(record, indent=2))
    print(json.dumps(dict(design=d, predictions=predictions), indent=2))


if __name__ == "__main__":
    main()
