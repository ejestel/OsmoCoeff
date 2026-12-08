#!/bin/bash
# Build the 14.4 nm NaCl boxes (10 replicates per molality) for FBP_144, skipping what already exists.
#   bash $REPO/Setup/build_boxes_FBP_144.sh [molality ...]   (default: all 8)
# Run from the runs folder (holds structures/) with the osmocoeff environment active (needs packmol).
# Never overwrites a file in structures/:
#   - a molality with salt data + design + PDBs r0..r9 is skipped;
#   - otherwise it is built in a scratch folder, and only the MISSING files are copied in. If the new salt
#     data or an existing PDB differs from what is already in structures/, nothing is copied for that
#     molality (the finished replicates were run with the old files) and it is reported.
set -uo pipefail
REPO="${REPO:-/scratch/alpine/$USER/OsmoCoeff}"
OUT=structures; REPS=10; TAG=48x48x144
[ $# -gt 0 ] && MOLS=("$@") || MOLS=(0.1 0.5 1.0 1.4 2.0 2.5 3.0 3.5)
[ -d "$OUT" ] || { echo "Run from the runs folder (no structures/)"; exit 1; }
[ -f "$REPO/Setup/box_setup.py" ] || { echo "REPO not found: $REPO"; exit 1; }
command -v packmol >/dev/null || { echo "packmol not found: activate the osmocoeff environment"; exit 1; }

failed=()
for m in "${MOLS[@]}"; do
  mi=${m/./}; case "$m" in *.0) mi=${m%.0};; esac   # 1.0 -> 1, 0.1 -> 01, 3.5 -> 35 (as box_setup.py names files)
  sd="$OUT/salt_data_${TAG}_${mi}m.py"; dj="$OUT/design_${TAG}_NaCl_${mi}m.json"
  missing=()
  for f in "$sd" "$dj" $(seq -f "$OUT/nacl_${mi}m_r%g.pdb" 0 $((REPS-1))); do [ -f "$f" ] || missing+=("$f"); done
  if [ ${#missing[@]} -eq 0 ]; then echo "== $m: complete, skipped"; continue; fi
  echo "== $m: building (${#missing[@]} files missing)"
  tmp=$(mktemp -d "$OUT/.build_${mi}m.XXXX")
  if ! python "$REPO/Setup/box_setup.py" --box 4.8 4.8 14.4 --salt NaCl --molality "$m" \
        --replicates $REPS --templates "$REPO/Setup/templates" --out "$tmp"; then
    echo "!! $m: box_setup failed; scratch kept in $tmp"; failed+=("$m"); continue
  fi
  conflict=0
  for f in "$tmp"/salt_data_*.py "$tmp"/nacl_*.pdb; do
    old="$OUT/$(basename "$f")"
    if [ -f "$old" ] && ! cmp -s "$f" "$old"; then echo "!! $m: $(basename "$f") differs from the existing file"; conflict=1; fi
  done
  if [ $conflict = 1 ]; then
    echo "!! $m: nothing copied; compare in $tmp"; failed+=("$m"); continue
  fi
  for f in "$tmp"/*; do
    old="$OUT/$(basename "$f")"
    [ -e "$old" ] || { cp -p "$f" "$old"; echo "   added $(basename "$f")"; }
  done
  rm -rf "$tmp"
done
[ ${#failed[@]} -eq 0 ] && echo "All requested boxes are in place." || { echo "Needs attention: ${failed[*]}"; exit 1; }
