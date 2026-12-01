# Simulation setup: decisions and their reasons

Notes for writing the methodology. Everything here is dated, and each number says where it comes from.
Status of this file: written 2026-12-01, when the setup described here became the **only** setup. Everything
is now built this way; a different setup would be a different program, kept in `history/`, not an option.
Files and folders made before the setup lost its working name "thirds" keep that word in their names
(for example `HP_NaCl_TIP3P_144_thirds`, `salt_data_48x48x144_thirds.py`, structure suffix `th`), because the run
records refer to them.

**Versions of the setup.** Two versions exist, both from 2026-12-01.

| | Version 1 (morning) | Version 2 (afternoon; waiting for its first check) |
|---|---|---|
| Pressure | barostat 1.01325 bar; the water regions ended about 60 bar below atmospheric | barostat = 1.01325 bar + mean restraint pressure (58.6 bar HP, 62.6 bar FBP, written by the setup), so the water regions sit near 1 atm |
| Salt volume in the design | experimental, 20.3 cm^3/mol | simulated, 17.4 cm^3/mol (measured in version 1's runs) |
| 14.4 nm, NaCl 3.5 mol/kg | 216 pairs, 10690 waters, HP `k` 0.8096 | **219 pairs, 10760 waters, HP `k` 0.7963** |
| Runs | `HP_NaCl_TIP3P_144_thirds`, `FBP_NaCl_TIP3P_144_thirds` (`HP_144_prev`, `FBP_144_prev` in the plan); sections 4 and 5 describe these | `HP_NaCl_TIP3P_144`, `FBP_NaCl_TIP3P_144` (`HP_144`, `FBP_144`); boxes built, not run yet |

Version 2 becomes the setup for everything else only if its 14.4 nm runs pass the checks in section 7. Version 1's runs then move to `history/`. The same boxes are also run with the barostat at 1.01325 bar (`HP_144_p1atm`, `FBP_144_p1atm`), which isolates the effect of the pressure treatment (section 7).

**Contents**
1. [What the setup has to achieve](#1-what-the-setup-has-to-achieve)
2. [The original protocol and the setup](#2-the-original-protocol-and-the-setup)
3. [The setup in detail](#3-the-setup-in-detail)
4. [What the two protocols gave](#4-what-the-two-protocols-gave-14-4-nm-nacl-35-molkg-6-replicates-each)
5. [Comparison with the literature](#5-comparison-with-the-literature)
6. [Decision log](#6-decision-log)
7. [Limitations and open questions](#7-limitations-and-open-questions)
8. [Where things are, and how to reproduce](#8-where-things-are-and-how-to-reproduce)

---

## 1. What the setup has to achieve

An osmotic coefficient is measured from a box in which salt is confined to the middle and the water is free
to move everywhere, so the water's chemical potential is the same throughout.

- **HP (harmonic potential):** a harmonic restraint `U = k (z - z0)^2 / 2` on every ion. The ions form a
  concentration profile that decays toward the ends of the box. The osmotic pressure is found by fitting
  that profile.
- **FBP (flat-bottom potential):** ions are free inside walls at `z0 ± delta_z` and pushed back by a harmonic
  wall (`k = 4184 kJ/mol/nm^2`) outside them. The osmotic pressure is the mean force on the walls divided
  by the box area (Luo and Roux 2010).

Requirements chosen for this project:

1. The inputs are the **box size, the salt and the highest molality** wanted at the centre.
2. HP and FBP use the **same number of ions** (the same structure files), so one build serves both.
3. The molality in the middle of the box should reach the target, in FBP over the whole central region.
4. It must work for other salts and box sizes, using approximations **with warnings** when data are missing.
5. No preliminary simulations are required before the production runs.

---

## 2. The original protocol and the setup

All other settings were the same: NaCl in TIP3P water (Sage 2.3.0, `tip3p.offxml` + `openff-2.3.0.offxml`),
box 4.8 x 4.8 x 14.4 nm, 298.15 K, lateral barostat 1.01325 bar (box area free, `Lz` fixed),
50 ps NVT + 5 ns NPT + 20 ns production, 2 fs time step, 6 replicates each.

### Original protocol (used by the first runs; now historical)
Built by `build_salt_data.py`, now in `<repo>/history/original_protocol/` (not in git). The ideas, as written in that file:

- The whole box is filled with water at **55.5 mol/L**: 11089 waters in 4.8 x 4.8 x 14.4 nm.
- The target is a whole-box molality: ions per kg of that water. Salt volume and non-ideal behaviour are ignored.
- The HP restraint is chosen from the box alone, so that an **ideal Gaussian** profile falls to 0.1% of its
  centre value at the box edge: `K = -ln(0.001) / (Lz/2)^2` and `k = 2RT K`. For `Lz = 14.4 nm`, `k = 0.6606 kJ/mol/nm^2`.
- The ion count follows from the Gaussian's normalisation, giving **236 ion pairs**.
- The FBP half-width is the Gaussian's half-width integral, `delta_z = 0.5 sqrt(pi/K) = 2.4278 nm`, so
  the same ions are spread uniformly over the same width.
- Ions were first packed within 3.64 nm of the centre.

Consequences found when the runs were analysed (section 4):

- It aims at a molality using an ideal-solution picture. Real NaCl solution at 3.5 mol/kg is 3.26 mol/L, and
  the model does not know that.
- FBP came out at **3.575 mol/kg**, 2.1% above the target.
- HP's concentration within 0.5 nm of the centre came out at **3.29 mol/kg**, 6% below the target.

### The setup (the only protocol from 2026-12-01)
Built by [`box_setup.py`](box_setup.py). Details are in section 3. In short:

- The ions occupy the **central third** of the box (`delta_z = Lz/6`, **2.4 nm** here).
- The number of ions is set so that **FBP reaches the target molality** in that third, using experimental data
  for the salt (osmotic coefficient and an effective salt volume) and the water's compressibility.
- HP uses the **same ion count**. Its restraint `k` is solved so that **the centre reaches the target**, even if
  the tails of the profile extend beyond the central third.

| | Original | Setup v1 | Setup v2 |
|---|---|---|---|
| Ion pairs | 236 | 216 | **219** |
| Waters | 11089 | 10690 (3428 central + 7262 outer) | 10760 (3472 + 7288) |
| HP `k` (kJ/mol/nm^2) | 0.6606 | 0.8096 | 0.7963 |
| FBP wall half-width (nm) | 2.4278 | 2.4000 | 2.4000 |
| FBP wall `k` (kJ/mol/nm^2) | 4184 | 4184 | 4184 |
| Initial ion packing (nm from centre) | 3.64 | 2.40 | 2.40 |
| Restraint energy at the box edge (HP), my arithmetic | 6.9 kT | 8.5 kT | 8.3 kT |
| Barostat (bar) | 1.01325 | 1.01325 | 58.61 (HP), 62.56 (FBP) |

This is a comparison of **whole protocols**: ion count, water count, `k`, wall position and initial packing
all differ. It does not isolate any single choice.

---

## 3. The setup in detail

### Inputs
Box size, salt, target molality, central fraction (default 1/3), temperature (default 298.15 K).

| Input | Source | If unavailable |
|---|---|---|
| Osmotic coefficient `phi(m)` (molal) | Hamer and Wu 1972, then your files in [`literature_references/`](../literature_references/README.md) (`Benchmark/experimental.py`) | warns, explains how to add data, uses ideal ions (`phi = 1`) and labels it a **backup** |
| Effective volume of the salt (apparent molar volume at the target molality) | **Simulated** value, when measured in this project's runs for this salt, water model and force field (`Setup/data/simulated_salt_volumes.json`; NaCl in TIP3P with Sage 2.3.0: 17.4 cm^3/mol at 3.5 mol/kg, measured 2026-12-01). Otherwise the experimental value from the density table of `salt_reference.py` (NaCl: 20.3; source not traced, but three independent ThermoML papers agree), with a warning | generic 38 cm^3/mol, with a warning |
| Water: density, compressibility, molecules per nm^3 | this project's pure-water runs (TIP3P, 298.15 K, 1.01325 bar: 0.98572 g/cm^3, 5.73e-5 /bar) | **stops** at another temperature unless `--water-properties` is given |

### Model
- Osmotic pressure from the coefficient: `Pi = nu m phi(m) M_w R T / V_w`.
- Solution volume: water volume (with compressibility) + salt volume per ion pair.
- Force balance in HP: `dPi/dz = -nu c(z) k (z - z0)`, solved from the centre outward.
- The box-average lateral pressure equals the barostat's. To hold the water regions at atmospheric pressure the
  barostat is set to `1.01325 bar + <Pi>`, where `<Pi>` is the mean restraint pressure over the box (HP: from
  the profile; FBP: one third of the osmotic pressure). The local pressure is then `P(z) = 1.01325 bar + Pi(z)`,
  and the water counts use the density there (version 1 left the barostat at 1.01325 bar).

### Steps
1. FBP: the central third has the target molality. Its water count follows from the water density at the
   local pressure (atmospheric + the osmotic pressure) and the salt volume. The ion count `N` is
   `round(m M_w/1000 x water_in_centre)`.
2. The outer two thirds are filled with water at the density of the water regions (atmospheric pressure).
3. HP: `k` is solved (Brent's method) so that `N` ions in a box of this area give the target at the centre.
4. Structures are packed with packmol: ions only in the central third, shrunk by 0.5 nm from the walls.
5. The design is saved with every input, its source, the warnings, and predictions of the results.

### What the design predicted for 14.4 nm, NaCl, 3.5 mol/kg
**Version 1:** 216 pairs, 10690 waters, `k = 0.8096`, FBP at 2.4 nm. The predictions below were written down
before its runs, using the same model for both protocols (Hamer and Wu coefficients, salt volume 20.3 cm^3/mol),
so the original protocol's row is **not** what that protocol itself assumed. FBP assumes perfectly hard walls.

**Version 2:** 219 pairs, 10760 waters, `k = 0.7963`; predicted centre molality 3.50 (HP) and 3.50 (FBP), area
23.04 nm^2, water regions at 1.013 bar and 0.9857 g/cm^3, HP salt where the outer 1 nm starts about 6 mM, 81% of
the HP ions in the central third.

Version 1's predictions (and the original protocol's, with the same model):

| | HP original | HP setup | FBP original | FBP setup |
|---|---|---|---|---|
| Central molality (mol/kg; HP: at the centre) | 3.34 | 3.50 | 3.65 | 3.50 |
| Box area (nm^2) | 23.92 | 23.04 | 23.92 | 23.04 |
| Pressure in the water regions (bar) | -59 | -56 | -64 | -60 |
| Density in the water regions (g/cm^3) | 0.9823 | 0.9825 | 0.9820 | 0.9822 |
| HP ions in the central third | 76% | 81% | - | - |
| HP salt where the outer 1 nm starts (mM) | 18 | 6 | - | - |

For HP the average over |z| < 0.5 nm was predicted to be about 0.03 mol/kg below the value at the centre,
so the HP central molality in section 4 is compared with 3.31 and 3.47.

---

## 4. What the original protocol and setup version 1 gave (14.4 nm, NaCl, 3.5 mol/kg, 6 replicates each)

The comparison was run on 2026-12-01 (runs submitted 2026-11-30). The script, the results files and the
original-protocol runs are in `history/` folders, which are **not in git**
(`<repo>/history/protocol_comparison/`, `<runs>/history/protocol_comparison/`,
`<runs>/history/original_protocol_144/`). The quantities and their definitions are therefore written out here.

### Definitions
All use every production frame (1000 frames of 20 ns). Water is counted at its oxygen. Distances are from the
centre of the box, `z0`, with periodic wrapping. "Replicates": mean ± standard error between the 6 replicates.

| Quantity | Definition |
|---|---|
| Central molality | mol of salt (mean of the Na and Cl counts) per kg of water, both counted in the same region. HP: `|z| < 0.5 nm`. FBP: `|z| <` wall half-width `- 0.5 nm` |
| FBP flatness | molality of the middle half of the FBP central region minus that of its outer half |
| Convergence | central molality in the second half of production minus the first half |
| Water regions | the outer 1 nm at each end of the box (`|z| >= Lz/2 - 1 nm`). Density = their mass / (2 x 1 nm x area) |
| Salt where the outer 1 nm starts | salt molarity within 0.1 nm of that boundary |
| Ions in the central third | fraction of ions with `|z| < Lz/6` |
| Mean restraint pressure `<Pi>` | HP: `2<U>/V` (`U` = restraint energy, `V` = box volume). FBP: `(2 delta_z / Lz)` x wall pressure |
| Pressure in the water regions | barostat pressure minus `<Pi>`. Because the barostat sets the box-average lateral pressure, the ends sit below it |
| FBP wall pressure | mean force on the two walls / box area, from the 0.5 ps wall-force records |

### Results
In brackets: what the model predicted beforehand (section 3).

| | HP original | HP setup | FBP original | FBP setup |
|---|---|---|---|---|
| Central molality (mol/kg) | 3.294 ± 0.017 [3.31] | **3.464 ± 0.014** [3.47] | 3.575 ± 0.003 [3.65] | 3.420 ± 0.004 [3.50] |
| Central molality, 2nd half - 1st half | +0.024 ± 0.036 | +0.042 ± 0.033 | +0.005 ± 0.008 | -0.009 ± 0.008 |
| FBP flatness, middle - outer (mol/kg) | - | - | +0.001 ± 0.010 | -0.002 ± 0.013 |
| Box area (nm^2) | 23.787 ± 0.001 [23.92] | 22.917 ± 0.001 [23.04] | 23.837 ± 0.001 [23.92] | 22.951 ± 0.000 [23.04] |
| Density in the water regions (g/cm^3) | 0.9832 ± 0.0001 [0.9823] | 0.9828 ± 0.0001 [0.9825] | 0.9825 ± 0.0001 [0.9820] | 0.9826 ± 0.0002 [0.9822] |
| Salt in the outer 1 nm (mM) | 11.6 ± 0.7 | 2.8 ± 0.3 | 0.0 | 0.0 |
| Salt where the outer 1 nm starts (mM) | 23.3 ± 1.1 [18] | 7.5 ± 0.7 [6] | 0.0 | 0.0 |
| Ions in the central third | 75.5 ± 0.2% [76] | 80.5 ± 0.1% [81] | 97.4 ± 0.0% | 98.6 ± 0.0% |
| `<Pi>` (bar) | 62.4 ± 0.4 | 59.1 ± 0.3 | 64.0 ± 0.3 | 60.7 ± 0.3 |
| Pressure in the water regions (bar, relative to atmospheric) | -61.4 ± 0.4 [-59] | -58.1 ± 0.3 [-56] | -63.0 ± 0.3 [-64] | -59.7 ± 0.3 [-60] |
| FBP wall pressure (bar) | - | - | 189.8 ± 1.0 | 182.0 ± 1.0 |

![Concentration profiles, original protocol and setup](figures/protocol_comparison_profiles.png)

*Figure: salt molality against distance from the centre of the box, averaged over 6 replicates (bands: standard
error, mostly hidden by the lines), 0.05 nm bins, both halves of the box folded together. Left: HP. Right: FBP.
Dotted line: the 3.5 mol/kg target. Dashed line: 2.4 nm, the edge of the central third (the original FBP wall is at
2.43 nm).*

### Points to remember
- **HP with the setup reaches the target at the very centre** (3.494 ± 0.023 mol/kg in the first 0.2 nm). The |z| < 0.5 nm
  average is lower because the profile falls off.
- **FBP with the setup is 2.3% below the target** (3.420). Measured pieces: about 1.4% because ions sit just beyond
  the soft walls (about 3 pairs, on average 20 pm past them, which is what `k = 4184` gives at 298.15 K),
  and about 0.7% because the central region holds more water than designed. The explanation for the extra
  water (the simulated solution being denser than the experimental data suggest) is **not tested**.
- FBP profiles are flat from the centre to the walls in both protocols, with a small layering feature just inside
  each wall. The walls are as steep as in the previous project's FBP runs (concentration falls from 90% to 10% over
  about 0.07 nm).
- No sign of drift: the second-half minus first-half differences are within about 1.3 standard errors of zero.
- In molarity terms, the setup matches the experimental value: its box-average concentration
  (ion pairs / area / wall separation) is 3.256 mol/L, against 3.259 mol/L experimental at 3.5 mol/kg.
- The model predicted the area and the pressure in the water regions within about 0.5% and 3 bar.
- The previous project's FBP runs (20 replicates, water-oxygen charge -0.843 e) are **not** comparable: the
  oxygen charge was a software error, which gave the box a net charge of -99.8 e.

### Osmotic results from the same runs
These do not decide between the protocols: **the molal coefficients differ by 0.008 to 0.016, about 1 to 1.5
combined standard errors.** Water-region pressure is not fully corrected, so all are provisional.

HP, maximum-likelihood fit with 2 alpha terms, molal coefficient ± standard error between replicates
(files in `<runs>/analysis/HP/`, `<runs>/history/original_protocol_144/analysis/HP/`):

| mol/kg | Original | Setup | Hamer and Wu |
|---|---|---|---|
| 0.5 | 0.996 ± 0.008 | 0.988 ± 0.009 | 0.921 |
| 1.0 | 1.020 ± 0.008 | 1.008 ± 0.008 | 0.936 |
| 2.0 | 1.056 ± 0.008 | 1.040 ± 0.007 | 0.984 |
| 3.0 | 1.076 ± 0.009 | 1.064 ± 0.007 | 1.045 |
| 3.5 | not reached | 1.072 ± 0.005 (5 replicates, end of the curve) | 1.080 |

FBP at the measured central molality (the original's concentration lies outside the matching HP curve, so its
water volume comes from pure water; the setup uses the solution volume from HP, and with pure water it would be
1.091 ± 0.018 - compare only results using the same method):

| | Original | Setup |
|---|---|---|
| Central molality (mol/kg) | 3.575 | 3.420 |
| Osmotic pressure (bar) | 188.6 ± 1.9 | 182.4 ± 3.0 |
| Approximate experimental pressure at that molality (bar) | 191.7 | 181.6 |
| Molal coefficient | 1.079 ± 0.012 | 1.073 ± 0.018 |
| Hamer and Wu at that molality | 1.085 | 1.074 |
| Molar coefficient (`Pi / (nu c R T)`, as in the previous analysis) | 1.123 ± 0.012 | 1.130 ± 0.019 |

---

## 5. Comparison with the literature

I read Luo and Roux directly. The other two entries are from earlier reading of the papers and should be
checked against the PDFs before being quoted.

| | Luo and Roux, J. Phys. Chem. Lett. 2010, 1, 183 (FBP) | Gillespie and Milner 2020 (HP) | Hosseini and Ashbaugh 2023 (HP) | **Setup** |
|---|---|---|---|---|
| Box | 48 x 48 x 96 Å; also a test with a 3x longer water region | cubes of 2.5 and 5 nm | 3 x 3 x 10 nm | 4.8 x 4.8 x 14.4 nm |
| Ion pairs | from the molar target: 217 for 3.259 mol/L | 10 and 80 | 60 | **216** |
| Restraint | walls ±24 Å, 10 kcal/mol/Å^2 | `k` 13 and 3.25 kJ/mol/nm^2, 4 kT at the boundary | `k` 2.5 kJ/mol/nm^2 | walls ±24.0 Å, **same wall `k`**; HP `k` = 0.81 (8.5 kT) |
| Pressure | 1 atm along z at fixed area, then fixed volume | no reservoir or barostat treatment found | water count tuned so the end density matched pure water at 1 atm, 0.997 ± 0.0005 g/cm^3 | lateral barostat at 1.01325 bar; ends about 60 bar below |
| Water | CHARMM TIP3P | not recorded here | TIP4P/2005 | TIP3P |
| Duration | 10 x 1.5 ns | 80 and 10 ns | 25 + 200 ns | 6 x 20 ns |
| Result reported | osmotic pressure against mol/L | | | pressure, molal and molar coefficients |

What follows from this:

- **The setup uses the same wall positions, wall `k` and ion-count recipe as Luo and Roux** (216 against 217 pairs),
  so FBP is easy to justify. The original protocol's 236 pairs and 2.4278 nm do not follow it.
- Luo and Roux define the concentration as ions over the **volume between the walls**, with no correction for
  ions slightly beyond them. The setup does the same, so **the walls were not moved** (a correction was considered
  and rejected on 2026-12-01).
- Our restraint at the box edge is about 7 to 8.5 kT, compared with 4 kT for Gillespie and Milner, so very little
  salt reaches the water regions.
- Of the three papers, only Hosseini and Ashbaugh deals explicitly with the pressure of the water regions.
- **None of them sets its target as a molality in the middle of the box.** That is a project requirement,
  and it is the part of the design with the least literature support.

---

## 6. Decision log

| Date | Decision | Reason |
|---|---|---|
| 2026-11-30 | The ion count `N` is set by FBP's central molality; HP uses the same `N` and must reach the target at the centre | one structure serves both methods; the target is defined where the measurement is made |
| 2026-11-30 | Experimental inputs are only `phi(m)` and an effective salt volume; missing data give a backup **with a warning** | the setup must adapt to other salts and boxes without preliminary runs |
| 2026-11-30 | **Pressure option A:** the barostat is 1.01325 bar and the analysis corrects for the water regions | chosen by the project owner over option B (barostat raised so the ends are at 1 bar) |
| 2026-11-30 | Compare the two protocols side by side before adopting either | the design was new and the original protocol was in use |
| 2026-12-01 | FBP wall `k` = 4184 kJ/mol/nm^2, as in Luo and Roux | project owner's instruction; identical to 10 kcal/mol/Å^2 |
| 2026-12-01 | **Hamer and Wu is the only built-in experimental source;** others go in `literature_references/`. Missing data warn at setup and in the analysis; nothing is extrapolated | keeps the reference traceable |
| 2026-12-01 | Missing data at setup: warn and continue with `phi = 1`; stop if the water properties are missing at that temperature | decided by the project owner |
| 2026-12-01 | **The setup becomes the only setup.** It has no options for another design (a different setup would be separate code in `history/`) | it reaches the HP target and follows Luo and Roux for FBP; one protocol keeps every experiment comparable |
| 2026-12-01 | All boxes (18 nm, 28.8 nm, 6.8 nm wide) and all other experiments are built with the setup, each box designed on its own, not cloned from another. Experiments that used the original protocol are redone | decision of the project owner |
| 2026-12-01 | **Setup version 2:** (a) the salt volume in the design is the simulated one when measured (17.4 cm^3/mol for NaCl, TIP3P, Sage 2.3.0); (b) the barostat is raised by the mean restraint pressure so the water regions sit near 1 atm. Accepted for a 14.4 nm check before anything else is built | (a) three measurements agree the simulated salt takes 14% less volume than experiment, which explains the extra 0.7% of water in the FBP centre; (b) this was the original requirement. The effect of (b) on the coefficient, about 0.5% by my estimate, is below what 6 replicates can resolve, so the reasons are the requirement and the removal of a correction, not a measured difference |
| 2026-12-01 | **Pressure comparison:** the same 14.4 nm boxes are also run with the barostat left at 1.01325 bar (`HP_144_p1atm`, `FBP_144_p1atm`; "p1atm" = barostat at 1 atm, no correction), so the two treatments differ in nothing else. Replicate i of both starts from the same structure | the project owner asked for a direct comparison of the pressure treatment; the water-region pressure is the main open choice in the setup |
| 2026-12-01 | Checks and limits for setup version 2 accepted (section 7). **Divalent ions (MgCl2) are deferred** | project owner |
| 2026-12-01 | Salts next: **CsBr, NH4NO3** (two univalent ions: the setup builds them now, with the experimental salt volume and a warning until it is measured) and **MgCl2** (**blocked**, see section 7) | the project owner's list; Hamer and Wu covers the first two |
| 2026-12-01 | The setup writes **one salt data file per molality** (`salt_data_<box>_<mi>m.py`), because the water count depends on the molality | the dispatcher reads one water count per file; the plan uses `{mi}` in the file name |
| 2026-12-01 | The tests no longer depend on the original protocol: they write their own synthetic salt data | the original builder moved to `history/` |
| 2026-12-01 | The target stays in **mol/kg** at the centre | project requirement. Setting the ion count from the experimental mol/L (as Luo and Roux do) was considered and set aside |
| 2026-12-01 | The original protocol's runs, structures, analyses and builder were moved to `history` folders | kept for reference; not the default |

---

## 7. Limitations and open questions

1. **Pressure in the water regions.** Version 1 left them about 60 bar below atmospheric (density 0.9826 to
   0.9832 g/cm^3 against 0.9857 for pure TIP3P at 1 bar). Version 2 sets the barostat to 1.01325 bar plus the
   mean restraint pressure, which the model predicted to within about 2 bar. **Not yet confirmed:** the 14.4 nm
   runs (`HP_144`, `FBP_144`) will show whether the water regions reach 0.9857 g/cm^3. The effect on the
   osmotic coefficient (about 0.5% at 3.4 mol/kg by my rough estimate) is smaller than what 6 replicates can resolve.
2. **FBP is about 2% below its molality target** (section 4); the 0.7% part is not understood.
3. **Salt volume.** The simulated value (17.4 cm^3/mol for NaCl) was measured three ways, in the HP density
   fits and in the FBP boxes, and is 14% below experiment (20.0 to 20.5 in three independent ThermoML papers and in
   the density table of `salt_reference.py`). It is stored in `Setup/data/simulated_salt_volumes.json` for 1 to
   3.6 mol/kg; elsewhere, and for other salts, the experimental value is used with a warning. After the first
   runs of a new salt, add its measured volume.
4. **Salts.** The setup builds NaCl, CsBr and NH4NO3 (salts of two univalent ions). **Divalent ions are deferred
   (decision of 2026-12-01). MgCl2 cannot be built or simulated yet,** for two separate reasons: (i) **Sage 2.3.0 has no Mg2+ parameters** (it covers Li+, Na+, K+, Rb+,
   Cs+ and the halides), so an ion model has to be chosen; (ii) the simulation code, the checks and the analyses
   count ion *pairs* and expect equal numbers of the two ions, so a 1:2 salt needs them extended (and a new code
   fingerprint). Hamer and Wu does not cover 2:1 salts either, so MgCl2 coefficients must come from your own data in
   `literature_references/`. Water properties exist only for TIP3P at 298.15 K.
5. **Hamer and Wu coverage:** only NaCl, CsBr and NH4NO3 are transcribed (checked against the page images);
   other univalent salts are in the paper but not yet entered.
6. **FBP molal coefficient** needs the water's volume in solution. It uses the HP analysis when its concentration
   range covers the run, and otherwise pure water, which was 1.7% higher in one test.
7. **Longer and wider boxes are not built yet.** The plan (`Config/experiments.csv`) now lists the 18 nm, 28.8 nm and
   6.8 nm experiments with the setup, as `confirmed = no` until their boxes exist. Each box is designed on its
   own, so a longer box also has a different ion count and `k`: the box-length comparison compares designed
   boxes, not boxes with identical restraint and ions (clones of one design were an option of the original
   builder). At low molalities a box holds few ion pairs (0.1 mol/kg in 18 nm: 8 pairs), so the realised molality
   cannot reach the target exactly (0.098). The FBP analysis reads one salt data file, so a series of molalities is
   analysed one molality at a time until it is extended.
8. **Wall-position effect on FBP:** with `k = 4184` a few ions sit past the walls (section 4). The wall
   pressure itself is measured from the actual forces, so this affects the concentration, not the pressure.

---

### Checks for setup version 2 (14.4 nm, NaCl 3.5 mol/kg, 6 replicates of HP and of FBP)
Limits **agreed 2026-12-01**. They are evaluated by [`check_boxes.py`](check_boxes.py).

| Check | Limit | Applies to |
|---|---|---|
| Concentration at the very centre (first 0.2 nm) | 3.50 ± 0.05 mol/kg | HP |
| Concentration in the flat region (excluding 0.5 nm at each wall) | 3.50 ± 0.05 mol/kg | FBP |
| Density of the water regions (outer 1 nm at each end) | within 0.0005 g/cm^3 of pure TIP3P at 1.01325 bar (0.9857), allowing for the salt that is there | HP and FBP |
| Salt in those water regions (average over the outer 1 nm) | below 10 mM; this is the same limit as the density one, since 10 mM of NaCl raises the density by about 0.0004 g/cm^3 | HP (FBP has none by construction) |
| Drift: second half minus first half of production | within 2 standard errors of zero | HP and FBP |
| Box area against the prediction | within 1% | HP and FBP |

If version 2 passes, it is the setup for every other experiment and version 1's runs move to `history/`. If it
does not, the setup is adjusted and the 14.4 nm runs repeated before anything else is built, because about 660
runs are planned and redoing them is expensive.

### Comparing the pressure treatment (`*_p1atm` runs)
The 12 check runs (`HP_144`, `FBP_144`) hold the water regions near 1 atm. Twelve more runs use **the same boxes and
structures** with the barostat at 1.01325 bar (`HP_144_p1atm`, `FBP_144_p1atm`), so that the only difference is
the barostat. Replicate *i* of a pair starts from the same structure, so compare pairs as well as means.

What to look at, with the 6 replicates of each: the pressure and density of the water regions (should differ by
about 60 bar and 0.003 g/cm^3), the concentration at the centre, the box area, the mean restraint pressure and the
wall pressure, and the osmotic coefficients. The effect on the coefficient is expected to be about 0.5% (my
estimate), below what 6 replicates resolve (about 1%), so a result inside the uncertainty means "no detectable
effect", not "no effect". The `*_p1atm` runs are not part of the check of section 7 and go to `history/` afterwards.

## 8. Where things are, and how to reproduce

| What | Where |
|---|---|
| The setup | [`Setup/box_setup.py`](box_setup.py) |
| Checks of finished runs against the limits in section 7 | [`Setup/check_boxes.py`](check_boxes.py) |
| Its tests | [`Setup/test_box_setup.py`](test_box_setup.py) |
| Original protocol's builder (not in git) | `<repo>/history/original_protocol/build_salt_data.py` |
| Comparison script and its notes (not in git) | `<repo>/history/protocol_comparison/` |
| Experimental data and warnings | [`Benchmark/experimental.py`](../Benchmark/experimental.py), [`literature_references/`](../literature_references/README.md) |
| Ion templates (`.pdb` and `.sdf`) and measured salt volumes used by the setup | `Setup/templates/`, `Setup/data/simulated_salt_volumes.json` |
| Plan of runs | `Config/experiments.csv` |
| Original-protocol runs, structures, analysis and logs (not in git) | `<runs>/history/original_protocol_144/` |
| Runs made with the setup so far, and their design record | `<runs>/HP_NaCl_TIP3P_144_thirds`, `<runs>/FBP_NaCl_TIP3P_144_thirds`, `<runs>/structures/design_48x48x144_NaCl_35m_thirds.json` |
| Comparison results files (not in git); the numbers and the figure are in section 4 | `<runs>/history/protocol_comparison/` |

Software for these runs: polymerist 1.1.0, OpenMM 8.2, simulation code fingerprint `55d94d327e7cd70f`
(the checksum of `Simulate/*.py`, saved in every replicate's record).

To build a box (from the repository root, in the `polymerist-osmocoeff` environment):

    python Setup/box_setup.py --box 4.8 4.8 14.4 --salt NaCl --molality 3.5 --replicates 6 \
        --templates <folder with water.pdb, na.pdb, cl.pdb> --out <runs>/structures

It prints warnings first, then writes `salt_data_48x48x144_35m.py`, `nacl_35m_r0.pdb` ... and
`design_48x48x144_NaCl_35m.json` (every input and its source). It designs one molality per call and refuses
to overwrite existing files. `--suffix` labels a second set of replicates with new seeds.
