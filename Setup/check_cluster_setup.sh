#!/bin/bash
# Read-only: reports whether the cluster folders are set up for the 14.4 nm check runs. Changes nothing.
# usage: bash Setup/check_cluster_setup.sh [<runs folder> <repository folder>]   (defaults: the cluster paths)
# The expected checksums are those of 2026-12-01 (setup version 2); update them when the code changes.
R="${1:-/scratch/alpine/bamo6610/OsmoCoeff_runs}"; REPO="${2:-/scratch/alpine/bamo6610/OsmoCoeff}"
bad=0
ok()   { printf '  OK       %s\n' "$1"; }
no()   { printf '  PROBLEM  %s\n' "$1"; bad=$((bad+1)); }
gone() { if compgen -G "$R/$1" >/dev/null; then no "still at the top level (should be in history): $1"; else ok "not at the top level: $1"; fi; }
here() { if compgen -G "$R/$1" >/dev/null; then ok "present: $1  ($(compgen -G "$R/$1" | wc -l) item(s))"; else no "missing: $1"; fi; }
count(){ n=$(find "$R/$1" -maxdepth 1 -mindepth 1 -type d 2>/dev/null | wc -l); [ "$n" = "$2" ] && ok "$1 has $n replicate records" || no "$1 has $n replicate records, expected $2"; }
sum()  { got=$(sha256sum "$1" 2>/dev/null | cut -c1-12); [ "$got" = "$2" ] && ok "$3 ($got)" || no "$3: checksum ${got:-MISSING}, expected $2"; }

echo "== 1. Originals must be OUT of the top level"
for p in HP_NaCl_TIP3P_144 FBP_NaCl_TIP3P_144 HP_NaCl_TIP3P_180 TEST_HP_180 analysis/HP/HP_NaCl_TIP3P_144 \
         structures/salt_data_48x48x144.py structures/salt_data_48x48x180_clone.py 'structures/nacl_35m_lcr*.pdb' \
         'hpan_144_[0-9]*.log' 'HP_NaCl_TIP3P_144.35m_*.log' 'FBP_NaCl_TIP3P_144.35m_*.log' 'osmo_*.log' 'HP_NaCl_TIP3P_180.35m_*.log'; do gone "$p"; done
echo "== 2. ...and INSIDE history"
H=history/original_protocol_144
here "$H/HP_NaCl_TIP3P_144/run_records"; here "$H/FBP_NaCl_TIP3P_144/run_records"; here "$H/analysis/HP/HP_NaCl_TIP3P_144"
here "$H/structures/salt_data_48x48x144.py"; here "$H/structures/nacl_35m_r?.pdb"; here "$H/logs/*.log"
count "$H/HP_NaCl_TIP3P_144/run_records" 6; count "$H/FBP_NaCl_TIP3P_144/run_records" 6
sum "$R/$H/structures/nacl_35m_r0.pdb" f7adae619cd0 "history copy of the ORIGINAL structure r0"
H=history/original_protocol_180
here "$H/HP_NaCl_TIP3P_180/run_records"; here "$H/TEST_HP_180/run_records"; here "$H/structures/salt_data_48x48x180_clone.py"
here "$H/structures/nacl_35m_lcr?.pdb"; here "$H/logs/*.log"
count "$H/HP_NaCl_TIP3P_180/run_records" 1; count "$H/TEST_HP_180/run_records" 2
echo "== 3. Things that must stay at the top level"
here PURE_WATER_TIP3P/pure_water_summary.json; here HP_NaCl_TIP3P_144_thirds/run_records; here FBP_NaCl_TIP3P_144_thirds/run_records
here structures/salt_data_48x48x144_thirds.py; here structures/na.sdf; here structures/cl.sdf
echo "== 4. The new 14.4 nm check boxes"
sum "$R/structures/salt_data_48x48x144_35m.py" c5dba84fe624 "new salt data"
sum "$R/structures/nacl_35m_r0.pdb" 0bf9c2c280af "new structure r0"
n=$(ls "$R"/structures/nacl_35m_r?.pdb 2>/dev/null | wc -l); [ "$n" = 6 ] && ok "6 new structures" || no "$n new structures, expected 6"
here structures/design_48x48x144_NaCl_35m.json
echo "== 5. Code (checksums of the files the runs and analyses use)"
sum "$REPO/Analysis/HP_analysis/HP_analysis_replicates_thermo.py" cb7c47497a29 "HP analysis"
sum "$REPO/Analysis/HP_analysis/run_hp.py" 544b120f38a9 "HP launcher"
sum "$REPO/Benchmark/experimental.py" f10f1db8621f "experimental data module"
sum "$REPO/Config/experiments.csv" ffc7a558fabc "plan"
sum "$REPO/Setup/box_setup.py" b1e244229151 "setup"
sum "$REPO/Tracking/track.py" f1a44ada1dae "tracker"
sum "$REPO/Setup/data/simulated_salt_volumes.json" e6db24c672f1 "simulated salt volumes"
fp=$(cd "$REPO" && python -c "import sys;sys.path.insert(0,'Simulate');import measure;print(measure.code_version()['code_sha256'])" 2>/dev/null)
[ "$fp" = 55d94d327e7cd70f ] && ok "simulation code fingerprint $fp (same as every earlier run)" || no "simulation code fingerprint '${fp:-could not be read}', expected 55d94d327e7cd70f"
echo "== 6. Plan and tracker read the new boxes (prints the commands; submits nothing)"
cd "$R" && python "$REPO/Tracking/track.py" --commands HP_144 --runs . 2>&1 | grep -v "new stuff" | sed 's/^/  /'
python "$REPO/Tracking/track.py" --commands FBP_144 --runs . 2>&1 | grep -v "new stuff" | sed 's/^/  /'
echo "== 7. Environment, space and queue"
python - <<'PY' 2>&1 | grep -v "new stuff" | sed 's/^/  /'
import openmm, polymerist
print("openmm", openmm.__version__, "| polymerist", getattr(polymerist, "__version__", "?"))
PY
df -h "$R" | tail -1 | awk '{print "  disk: "$4" free of "$2" ("$5" used)"}'
squeue --me -o "  queue: %.10i %.30j %.3t" 2>/dev/null
echo
[ "$bad" = 0 ] && echo "ALL GOOD: nothing is out of place." || echo "$bad PROBLEM line(s) above. Do not submit yet; send me this whole output."
