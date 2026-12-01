# FBP_analysis: flat-bottom-potential osmotic pressure and coefficient

Method after Luo and Roux, J. Phys. Chem. Lett. 2010, 1, 183 (doi 10.1021/jz900079w).

| path | contents |
|---|---|
| `FBP_analysis_replicates.py` | the analysis library (its docstring lists the history) |
| `run_scripts/run_FBP_analysis.py` | edit the "USER INPUTS" block and run |
| `FBP_tests/` | unit tests on synthetic inputs, no trajectories needed |
| `structures/salt_data_48x48x144.py` | 14.4 nm salt data (needed by the tests) |

## Origin

Copied from `FBP_analysis/` in the previous analysis repository (commit `41a27ba` plus its uncommitted
changes; copied 2026-12-01). The Python files, `pytest.ini` and the salt data file are byte-identical
copies, so comments and default paths inside them still refer to the previous folder layout. This README is new.
Not copied: the plotting and CsBr / NH4NO3 / 18 nm run scripts, results and the paper.

## What is reported

- **Osmotic pressure** (bar): mean restraint force on the two walls / box area, per frame, on equilibrated
  and decorrelated frames.
- **Osmotic coefficient**: pressure / (nu c R T), with c = ion pairs / (box area x wall separation). This is
  a molar concentration.
- `ocs.png` and `ops.png` plot both against the **target** molality; errors are the SEM over replicates.
- `concprof_*.png` are concentration profiles in mol/L with 0.05 nm bins; the black line is the experimental
  molarity at the target molality.

## Things to keep in mind when reading the plots

- The coefficient above is molar, while the experimental coefficient on `ocs.png` (Hamer & Wu) is molal.
- The experimental line on `ops.png` is (molal coefficient) x nu x (experimental molarity) x R T. The HP
  analysis uses molality x 0.99705 kg/L instead of the molarity. At NaCl 3.5 mol/kg these give 174.5 and
  186.9 bar.
- The simulated concentration is not exactly the target: the plots place each point at the target molality.
- No correction is made for the pressure of the water regions.

## Run

From this folder, in the `polymerist-osmocoeff` environment:

    python -m pytest                               # 26 tests
    python run_scripts/run_FBP_analysis.py

Before running on new simulations, set these in the "USER INPUTS" block:

    SALT_DATA    = "<runs>/structures/<the salt data file the simulation used>"
    RESULTS_DIR  = "<runs>/<run folder>/result_files/{ktag}_{mi}m"
    OUT_DIR      = "<runs>/analysis/FBP/<run folder>"
    N_REPLICATES = <number of replicates>
    OLD_RESULTS  = False

MDAnalysis writes a hidden frame index next to each trajectory it reads. Results are not yet reported to the
experiment tracker.
