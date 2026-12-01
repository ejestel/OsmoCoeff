# Running simulations

`osmotic_dispatch.py` runs HP (harmonic) or FBP (flat-bottom) restraint simulations. Set up the
environment first (`Setup/README.md`).

| File | Purpose |
|---|---|
| `osmotic_dispatch.py` | Command line and the per-replicate workflow |
| `system_build.py` | Force field, charges, box and restraint |
| `stages.py` | Running a stage and handing its end state to the next |
| `checks.py` | Charge, trajectory and state checks; which errors count as simulation failures |
| `records.py` | One-job-per-replicate locks, records, cleanup, failure log |
| `outputs.py` | Export of PDB, XTC, wall-force and metadata files |
| `wall_force.py` | FBP wall-force recording and drift report |
| `replicate_status.py` | Shows the state of each replicate |

## Command

Run from a folder that contains your `salt_data_*.py` file and a `structures/` folder, or give their
locations with `--salt_data` and `--structures_dir`. `$REPO` is this repository.

```bash
python -u $REPO/Simulate/osmotic_dispatch.py \
  -n HP_NaCl_TIP3P_180 -s Na Cl -ci Na Cl -w TIP3P -m 3.5 -rn 6 -r HP \
  -ff tip3p.offxml openff-2.3.0.offxml \
  --salt_data structures/salt_data_48x48x180_clone.py --pdb_suffix lc
```

Inputs: `structures/<salt>_<molality>m_<suffix>r<N>.pdb` (it **must** have a `CRYST1` line giving the
packed box) and `structures/<ion>.sdf`. Molality in file names drops the decimal point (3.5 → `35`).
`--rep_index N` runs one replicate (for Slurm array tasks). `-ff` accepts local files or the names of
installed force fields. Lz, T, k, `delta_z` and z0 come from the salt data file unless given. Defaults:
50 ps NVT, 5 ns NPT, 20 ns production, 1.01325 bar, zero surface tension.

## On the cluster

`Simulate/slurm/run_dispatch.sbatch` requests one GPU, checks the environment and GPU, then runs the
dispatcher with the arguments you give it. Submit it from the run folder (the one with `structures/`):

```bash
sbatch --partition=blanca-shirts,blanca --qos=preemptable $REPO/Simulate/slurm/run_dispatch.sbatch -n <name> ... --rep_index 0
```

The log is `<job name>_<job id>.log` in the run folder; a requeued job appends to it. The `#SBATCH`
lines are for CU Boulder's `blanca-shirts`; change them for another cluster. Keep run folders outside
the repository. `sbatch --partition=blanca-shirts,blanca --qos=preemptable Tests/run_tests.sbatch` (from the repository root) runs the tests on a GPU.

## Stages and box

| Stage | Starts from | Minimized | Velocities | Barostat |
|---|---|---|---|---|
| NVT (1 fs) | the built system | yes | start at zero | off |
| NPT | final state of NVT | no | continued | XY isotropic, Z fixed |
| Production | final state of NPT | no | continued | XY isotropic, Z fixed |

Each replicate keeps its **own** X and Y; they are not forced to be equal between replicates. Z is
fixed at Lz. The starting and ending box of every stage is logged and stored in the replicate's record.
Analysis should take the box from each trajectory frame.

**Difference from runs made before November 2026:** those minimized again and started with zero
velocities at the beginning of NPT and of production. (They also used a wrong TIP3P oxygen charge.)

## Rerunning and failures

Rerun the same command. A replicate counts as complete only after production has finished and its
trajectory, state data and final state pass the checks.

| Situation | What happens |
|---|---|
| Complete | Skipped (a failed result export is retried) |
| Job preempted, timed out or killed | Build and finished stages are kept. The interrupted stage is deleted and redone from the previous stage's final state; any GPU will do. An interrupted NVT restarts from the build |
| GPU, disk, software or unknown error; failed charge or output check | Same: files are kept |
| Clear simulation failure (NaN or infinite values) | This replicate's generated files, including its build, are deleted |
| ...and something cannot be deleted | It is listed in `failed_replicates.log`; delete it yourself. The replicate will not run until it is gone |
| Another job holds the replicate | Skipped |
| Saved build no longer matches PDB, SDF, force field, build settings or software versions | Rebuilt, with the reason logged. **Finished stages of that unfinished replicate are discarded.** Complete replicates are not touched |
| Run settings differ from those of finished stages (k, pressure, lengths, ...) | Not run, nothing deleted |
| Stage folders exist that this code did not record creating | Not run, nothing deleted |

An error in one replicate does not stop the others, and **the exit status stays 0**: a Slurm job shown
as completed does not mean every replicate finished. Check:

```bash
python $REPO/Simulate/replicate_status.py HP_NaCl_TIP3P_180
```

Locks identify their job. A job takes over a replicate only if `squeue` shows the owner is gone, or it
is the same job after a requeue. If the owner's state cannot be determined (for example it ran on
another Slurm cluster), the replicate is skipped. After confirming that job has stopped:

```bash
python $REPO/Simulate/replicate_status.py <working dir> --unlock <replicate>
```

Use a separate working directory (`-n`) for each box and restraint type. Don't point the new code at
working directories from old runs.

## In a working directory

```
<stage>_<replicate>/         stage files; <stage>_..._final_state.xml exists only after the last step
builds/                      saved build and what it was made from, one per replicate
run_records/<replicate>/     record.json (settings, stages, boxes, failures) and locks
result_files/<k>_<m>m/       PDB, XTC (checked against the DCD), wall force, restraint metadata
failed_replicates.log        errors and refusals only
```

`<stage>_..._topology.pdb` shows the configuration at the **start** of its stage (NVT: after
minimization), with that stage's starting box. `<stage>_..._state.xml` is rewritten during the run, so
it does not show that a stage finished.

## Pure water

`pure_water.py` runs pure TIP3P water to get the values the salt simulations are compared with: density,
isothermal compressibility, dielectric constant and the Debye-Hueckel slope A. It uses the same force-field
build, run lengths per stage, time step, thermostat, output checks, resuming and locks as a salt run.
The differences: no ions or restraint, and an **isotropic** barostat (1.01325 bar).

```bash
# on the cluster, from the runs folder: four independent replicates
sbatch --partition=blanca-shirts,blanca --qos=preemptable --array=0-3 $REPO/Simulate/slurm/run_pure_water.sbatch -n PURE_WATER_TIP3P
# when they have finished
python $REPO/Simulate/pure_water.py --summary PURE_WATER_TIP3P
```

Defaults: 2100 waters (about a 4.0 nm cube), 50 ps NVT, 1 ns NPT, 20 ns production saved every 2 ps
(about 0.8 GB of trajectory per replicate). Starting boxes are packed with packmol (seed 1000 + replicate).
`--summary` writes `pure_water_summary.json` with the mean over replicates and two standard errors:
between replicates (use this with 3 or more) and from 10 blocks within each replicate. The tracker lists
these runs as `pure water`.

`A_molar` has the same definition as `debye_huckel_A_molar()` in the HP analysis (slope of ln(gamma+-),
per sqrt(mol/L)); `A_molal = A_molar * sqrt(density)`; `A_phi = A_molal / 3`.

## Tests

From the repository root, with the environment active:

```bash
python -m pytest Tests
```

They run very short simulations on small boxes (about 5 minutes on a workstation GPU). They check the
workflow, not physical accuracy. To also compare built systems with the old script (needs the old
project folder; builds large boxes, so it is much slower):

```bash
OSMOCOEFF_OLD_REPO=/path/to/osmcoeff-salts python -m pytest Tests/test_regression_old_dispatch.py
```
