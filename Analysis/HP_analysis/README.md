# HP_analysis: harmonic-potential osmotic coefficients

| path | contents |
|---|---|
| `HP_analysis_replicates_thermo.py` | the analysis; call `run_analysis()` |
| `run_hp.py` | runs the analysis on one run folder, with inputs from the records |
| `salt_data/salt_reference.py` | experimental reference data, independent of box size |
| `../../Setup/box_setup.py` | builds the boxes and writes the per-box `salt_data_*.py` files (see `Setup/SETUP_DECISIONS.md`) |
| `HP_tests_thermo/` | tests on synthetic data ([how to run](HP_tests_thermo/README.md)) |

## Origin

Copied from `thermo_analysis/` and `structures/` in the previous analysis repository (commit `41a27ba` plus
its uncommitted changes; copied 2026-11-30). The `salt_data/` files are unchanged. Changes so far: the
helper search path in `HP_tests_thermo/conftest.py`, the test README, and the default number of alpha terms
in `run_analysis()` (`n_expansion_terms`, now 2; was 1).

Check of the copy (before the alpha default changed): rerunning the old 18 nm NaCl 3.5 m analysis (2 alphas,
500 bootstraps) reproduced the concentration profiles, the unweighted results and the weighted central curve.
See "Known issues" for what differed.

Not copied: run and plotting scripts, results, caches and reference-paper material.
`test_compare_to_reference.py` was left out because the script it tests is not part of this folder.

## Running on new runs

`run_hp.py` takes the salt data file, k, molality and replicates from the run records, and A and the
compressibility from `<runs>/PURE_WATER_TIP3P/pure_water_summary.json`:

    python Analysis/HP_analysis/run_hp.py --runs <runs folder> --folder HP_NaCl_TIP3P_144 --alphas 2

On the cluster, from the runs folder (CPU job; array task = number of alpha terms):

    sbatch --partition=blanca-shirts,blanca --qos=preemptable --array=1-3 \
        $REPO/Analysis/slurm/run_hp_analysis.sbatch --folder HP_NaCl_TIP3P_144

Results go to `<runs>/analysis/HP/<folder>/alpha<N>/`. `--record` (applies to 2 alphas only) reports the result at the
target molality to the experiment tracker.

## What is reported

In `<salt>_final_results_<m>m.csv` (maximum-likelihood fit):

- **Molal osmotic coefficient**: the main result, and the one comparable with experimental values. It is the
  molal description from the thermodynamic extras.
- **Molar coefficient** Pi/(nu c R T): kept for reference; do not compare it with experiment.
- **Errors** are the standard error over replicates (SEM), not 95 % intervals. For the molal value, every
  replicate gets its own fit and its own measured water profile. `Replicates in molal SEM` says how many
  replicate curves reach that molality.
- The bootstrap half-widths are kept in separate columns. In the first 14.4 nm NaCl runs they were several
  times smaller than the replicate SEM for the maximum-likelihood fit, so they are likely too narrow.

Plot legends give the SEM at the target molality, or at the highest molality that every replicate reaches
below it. The molal curves and SEMs of all three fits are saved in `molal_<salt>_<m>m_<N>alphas.npz`.

## Experimental comparison

Experimental values come from [`Benchmark/experimental.py`](../../Benchmark/experimental.py), not from the
salt data file: Hamer & Wu (molal) first, then your files in
[`literature_references/`](../../literature_references/README.md). The salt data file only sets which
molalities appear in the results table. Missing values stay blank, with a warning in the log, in
`experimental_<salt>_<m>m.json` and on the plots; the simulation results are reported either way.
The experimental pressure is **approximate**: phi x nu x m x 0.99705 kg/L x R x T. The water-region
(reservoir) pressure is not fully corrected, and the plots say so.

## Not yet updated for the new simulations

The calculations are still those of the previous workflow. `run_hp.py` passes A, the compressibility and k;
the other items below still apply:

- **A** (Debye-Hueckel slope): the module default is `dielectric_constant=59.1` (TIP4P/2005). Pass the value
  for the water model that was simulated (`Simulate/pure_water.py` measures it).
- **Pure-water density**: the simulated water's density enters through the fitted `rho_w0` / `rho_w0_ref`.
- **Compressibility**: built in for TIP3P as 5.74e-5 /bar.
- **Reference pressure**: eq 23 converts densities assuming the water reservoirs are at 1 bar.
- **k**: taken from the `salt_data` file unless `k_override` is given; it is not read from the run records.
- Results are not yet reported to the experiment tracker.

## Known issues (postponed until the new HP results can show whether they matter)

- Weighted fit: `osmotic_pressure()` loses precision when the fitted B is close to 0, which can make the
  weighted replicate error bars very wrong.
- Maximum-likelihood fit: the result depends on the starting point (up to about 0.2% in the osmotic
  coefficient in the check above). Its error bars differed by up to about 20% from the saved run.
- 1 alpha: the density-based extras fail, so there is no molal coefficient; molar results are written.
- 3 alphas: the extras use only the first two molar alphas, so **molal values are unreliable**. They are not
  blocked; the log and the molal plots carry a warning.
