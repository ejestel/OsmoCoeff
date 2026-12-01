# Experiment tracking

You maintain one file, the plan: `Config/experiments.csv`. Everything else is filled in from the
records that runs and analyses leave behind.

```bash
python Tracking/track.py --runs <folder that holds the run folders and structures/>
```

This writes to `<runs>/tracking/`:

| File | Contents |
|---|---|
| `summary.md` | Count of replicates in each status, and what needs attention |
| `experiments.csv` | One row per experiment and concentration: facts, averages, analysis values |
| `replicates.csv` | One row per replicate |

They are rewritten every time, so **do not edit them**. The dispatcher also refreshes them after each
replicate finishes (when `Config/experiments.csv` is in the copy of the repository it runs from, and the
job is submitted from the runs folder). Run the command yourself to see current queued and running jobs.

## The plan

One row per experiment. `molalities` and `force_fields` are space-separated; keep the water force field
first. `run_folder` is the dispatcher's `-n`. `notes` and `checked_by_user` are for you and are copied
into the tables. Set `confirmed` to `yes` only when the row is ready to run, which includes the box having been
built (`Setup/box_setup.py`): the commands are refused while the salt data file is missing.

- **`salt_data`** is relative to the runs folder. The setup writes one file per molality, so write `{mi}` where the
  molality goes: `structures/salt_data_48x48x180_{mi}m.py` becomes `..._35m.py` for 3.5 and `..._01m.py` for 0.1.
- **`barostat_bar`**: empty means the barostat pressure the setup designed (written in the salt data file); a number
  (for example `1.01325`) is used exactly as typed, for comparing pressure treatments. The tracker puts it in the
  command and flags a run whose recorded pressure differs.
- **`k`**: empty means the salt data file's value; a number is used as is (FBP wall `k` is 4184); `xFACTOR`
  (for example `x0.5` or `x2`) means that factor times the salt data file's own `k`, for scans.

```bash
python Tracking/track.py --commands HP_180_k1
```

prints the `sbatch` commands for an experiment (one job array per concentration). It does not submit
them. Using these commands keeps the runs consistent with the plan, and their job names
(`<run_folder>.<molality>m`, array task = replicate) let the tracker recognise queued jobs. Every printed command includes
`--partition=blanca-shirts,blanca --qos=preemptable`.

## Statuses

| Status | Meaning |
|---|---|
| Pending | In the plan; no record and no queued job found |
| Queued | A job with the matching name and array task is in your Slurm queue |
| Running | A job holds the replicate (off the cluster, its state cannot be checked) |
| Needs attention | Failed, interrupted, refused, export missing, or different from the plan |
| To analyze | Complete and exported, without a current analysis |
| Analyzed | An analysis of this production run has been recorded |
| Done | Analyzed, and a verified archived copy has been recorded |

Queued jobs can only be seen from a machine where `squeue` works, on the cluster the jobs are on.

## Where the values come from

| Values | Source |
|---|---|
| Ion pairs, waters, k, box, force fields, salt data, run lengths, T, P, software, code, GPU | Saved in each replicate's record when it runs |
| `molality_target` | The plan. `molality_whole_box` = ion pairs / kg of water in the box; it is **not** the concentration in the middle of the box |
| Production box area | All production frames, after completion |
| Reservoir density | All production frames: mass density in the outermost 1 nm at each end of the box (as `reservoir_density()` in the HP analysis). This is solution density, so check `reservoir_ions_mean` for ions in those slabs |
| `analysis_*` | `record_results.record_analysis` (see `record_results.py`) |
| Done | `record_results.py archive`, which compares checksums of source and copy |

Pending rows show **planned** values from the salt data file. Averages and standard errors in
`experiments.csv` use finished replicates only (standard error of the replicate means). The area and
reservoir values are for monitoring; analysis values are recorded separately.

For FBP the same outer slabs are used; check that this region suits the FBP analysis before relying on it.

## Keeping the records

The permanent information is small: `<run folder>/run_records/` and `<run folder>/analysis_records/`.
Cluster scratch is purged, so sync these back (with `tracking/`) to permanent storage. The tables can be
regenerated from them even after trajectories have been moved.
