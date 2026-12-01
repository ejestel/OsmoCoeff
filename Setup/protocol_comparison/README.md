# Setup-protocol comparison: 14.4 nm box, NaCl 3.5 mol/kg

Compares the **original** setup protocol (`Analysis/HP_analysis/salt_data/build_salt_data.py`) with a
**prototype** "thirds" protocol (`thirds_setup.py`, not adopted yet). 6 replicates each; TIP3P,
openff-2.3.0, 298.15 K, lateral barostat 1.01325 bar in both. Written 2026-11-30, before any of these runs.

## Inputs

| | original | thirds |
|---|---|---|
| Ion pairs | 236 | 216 |
| Waters | 11089 | 10690 |
| HP k (kJ/mol/nm^2) | 0.6606 | 0.8096 |
| FBP half width (nm), wall k 4184 | 2.4278 | 2.4000 |
| Ions packed initially within (nm from centre) | 3.64 | 2.40 |
| `salt_data` in `<runs>/structures/` | `salt_data_48x48x144.py` | `salt_data_48x48x144_thirds.py` |
| Structures | `nacl_35m_r0-5.pdb` (previous project) | `nacl_35m_thr0-5.pdb` (seeds 1000-1005) |
| Plan rows (HP / FBP) | `HP_144` / `FBP_144` | `HP_144_thirds` / `FBP_144_thirds` |

The thirds files were made with:

    python Setup/protocol_comparison/thirds_setup.py --box 4.8 4.8 14.4 --salt NaCl --molality 3.5 \
        --replicates 6 --suffix th --templates <folder with water.pdb, na.pdb, cl.pdb> --out <runs>/structures

Full inputs and sources: `<runs>/structures/design_48x48x144_NaCl_35m_thirds.json`.
The comparison is between whole protocols: ion count, water count, restraint and initial packing all differ.

## Predictions made before the runs

Both rows use the **same** model (the thirds prototype: Hamer & Wu NaCl osmotic coefficients, salt volume
20.3 cm^3/mol), so the original protocol's predictions are not its own design assumptions (ideal ions).
The model uses experimental data, not the simulated force field. FBP assumes perfectly hard walls.

| | HP original | HP thirds | FBP original | FBP thirds |
|---|---|---|---|---|
| Centre molality (mol/kg; HP: at z0) | 3.34 | 3.50 | 3.65 | 3.50 |
| Area (nm^2) | 23.92 | 23.04 | 23.92 | 23.04 |
| Reservoir pressure (bar) | -59 | -56 | -64 | -60 |
| Reservoir density (g/cm^3) | 0.9823 | 0.9825 | 0.9820 | 0.9822 |
| HP ions within central third | 76 % | 81 % | - | - |
| HP salt where outer 1 nm starts (mM) | 18 | 6 | - | - |

For HP, an average over |z| < 0.5 nm should be about 0.03 mol/kg below the value at z0.

## What will be compared (same measurement for both; mean and SEM over the 6 replicates)

1. Centre molality: local salt per kg water. HP: |z| < 0.5 nm. FBP: inside the walls, excluding 0.5 nm
   next to each wall, and its flatness (middle half against the two outer quarters).
2. Box area and reservoir density (outer 1 nm), reservoir salt, ions within the central third.
3. Reservoir pressure from the restraint: <Pi> = 2<U>/V for HP; wall force for FBP.
4. Convergence: first against second half of production.
5. Later: osmotic coefficients from the analysis, and the spread between replicates.

The acceptance limits discussed for the new protocol are not agreed yet; they are not pass/fail rules here.

## Pre-run check

One very short run (2 ps NVT, 20 ps NPT, 20 ps production) of each protocol with HP and FBP ran to
completion on a local GPU with passing charge checks. That tests the inputs, not the physics.

## Measuring the finished runs

    python Setup/protocol_comparison/compare_runs.py --runs <runs folder> --jobs 4

About a minute on 8 cores. Writes `summary.md`, `summary.csv`, `replicates.csv`, `profiles.png` and
`profiles.npz` to `<runs>/analysis/protocol_comparison/`. Definitions are at the top of the script.
The script was written after the runs finished; the quantities are the ones listed above.
