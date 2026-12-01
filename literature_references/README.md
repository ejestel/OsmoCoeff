# Your experimental data

Hamer & Wu (1972) is used first (see `Benchmark/experimental.py`; NaCl, CsBr and NH4NO3 at 25 C are in the code).
Put your own data here only for cases it does not cover: another salt (including 2:1 salts), another temperature,
or a molality outside its range. Your files never replace a Hamer & Wu value.

## How to add data

1. Copy `TEMPLATE.csv` to a new `.csv` file in this folder (any name).
2. Enter one row per molality. Lines starting with `#` are ignored.
3. Rerun the setup or the analysis.

| column | meaning |
|---|---|
| `salt` | name as used in the setup and analysis, e.g. `CaCl2` |
| `cation_count`, `anion_count` | ions per salt unit, e.g. 1 and 2 |
| `temperature_K` | experimental temperature (must match the run within 0.05 K) |
| `pressure_bar` | experimental pressure; only 1 bar to 1 atm data are used |
| `molality` | mol per kg of water |
| `osmotic_coefficient` | experimental value |
| `coefficient_type` | must be `molal` |
| `source` | citation or DOI, with the table or equation |

## Rules

- Only **molal** (practical) coefficients are used. Rows marked molar, rational or left empty are rejected;
  nothing is converted. The code cannot check that a value labelled `molal` really is molal: check the
  source's defining equation. A molal coefficient is defined from water activity,
  phi = -ln(a_w) / (nu m M_w).
- Values are interpolated linearly **between your points of one source**, never beyond them. At one molality,
  two sources that differ by more than 0.001 are both left unused.
- Incomplete rows, conflicting values and inconsistent ion counts are rejected, with a warning that says why.
- Results name your source, so they are not presented as Hamer & Wu.
- If a system was set up without data (ideal-ion backup), adding data later lets the analysis compare with
  experiment, but does not change how the system was built.
- The setup prototype can currently build only NaCl boxes, and has water properties only for TIP3P at 25 C.

Do not commit copyrighted papers (PDF files here are ignored by git). Check that you may share any data you commit.
