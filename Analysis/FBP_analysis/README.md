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
changes; copied 2026-12-01). The first commit of this folder is a byte-identical copy that reproduces the
previous results. Later changes are listed in the library's docstring (items 10-12): the experimental
comparison and an added molal coefficient. The pressure and molar-coefficient calculations are unchanged.
Not copied: the plotting and CsBr / NH4NO3 / 18 nm run scripts, results and the paper.

## What is reported

- **Osmotic pressure** (bar): mean restraint force on the two walls / box area, per frame, on equilibrated
  and decorrelated frames.
- **Molal osmotic coefficient** (new; comparable with experiment): Pi V_w / (nu m R T M_w), per replicate.
  - m: mol salt per kg water where |z - z0| < wall half width - 0.5 nm, over all frames.
  - V_w: from a matching 2-alpha HP analysis (`VW_HP_CURVES`) if the measured molality is inside its curve;
    otherwise the molar volume of pure simulated water, with a warning. In one NaCl test (3.42 mol/kg) the
    pure-water version was 1.7 % higher. Both versions are saved in the JSON files
    (`mean_osmotic_coefficient_molal_pure_water_Vw`): compare runs using the same V_w method.
- **Molar osmotic coefficient** (as before): pressure / (nu c R T), c = ion pairs / (box area x wall
  separation). Saved as `mean_osmotic_coefficient`; not plotted against molal experimental data.
- `ocs.png` (molal coefficient) and `ops.png` (pressure) plot the simulation at the **measured** central
  molality; errors are the SEM over replicates.
- `concprof_*.png`: concentration profiles in mol/L, 0.05 nm bins. The black line is the experimental
  molarity at the target molality, which uses salt data densities whose source is not traced.

## Experimental comparison

[`Benchmark/experimental.py`](../../Benchmark/experimental.py): Hamer & Wu first, then your files in
[`literature_references/`](../../literature_references/README.md). Missing values give warnings (log,
JSON, plot) and no experimental point; simulation results are still reported. The experimental pressure
is **approximate**: phi x nu x m x 0.99705 kg/L x R x T. **No correction is made for the pressure of the
water regions.**

## Run

From this folder, in the `polymerist-osmocoeff` environment:

    python -m pytest                               # 34 tests
    python run_scripts/run_FBP_analysis.py

Before running on new simulations, set these in the "USER INPUTS" block:

    SALT_DATA    = "<runs>/structures/<the salt data file the simulation used>"
    RESULTS_DIR  = "<runs>/<run folder>/result_files/{ktag}_{mi}m"
    OUT_DIR      = "<runs>/analysis/FBP/<run folder>"
    N_REPLICATES = <number of replicates>
    OLD_RESULTS  = False
    VW_HP_CURVES = None, or "<runs>/analysis/HP/<run folder>/alpha2/thermo_curves_<salt>_<m>m.npz"

MDAnalysis writes a hidden frame index next to each trajectory it reads. Results are not yet reported to the
experiment tracker.
