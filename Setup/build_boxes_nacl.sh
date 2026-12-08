#!/bin/bash
# Build NaCl boxes (one design per molality) and skip what already exists.
#   bash $REPO/Setup/build_boxes_nacl.sh [--lz 14.4] [--reps 20] [--clone-of 14.4] [molality ...]
#       --lz LZ         box length in nm, 4.8 x 4.8 x LZ (default 14.4)
#       --reps N        replicates per molality (default 20)
#       --clone-of LZ0  build each box as a length clone of the design for box length LZ0 in structures/ (same ion
#                       pairs, k and central water; box_setup.py --clone-of). Files are tagged 'clone', replicates 'lc'
#       molality ...    default: 0.1 0.5 1.0 1.4 2.0 2.5 3.0 3.5
# Run from the runs folder (holds structures/) with the osmocoeff environment active (needs packmol).
# Never overwrites a file in structures/:
#   - a molality with its salt data, design and PDBs r0..r<N-1> is skipped;
#   - otherwise it is built in a scratch folder and only the MISSING files are copied in. If the new salt data or an
#     existing PDB differs from what is already in structures/, nothing is copied for that molality (the finished
#     replicates were run with the old files) and it is reported.
# Examples (from the runs folder):
#   bash $REPO/Setup/build_boxes_nacl.sh --reps 20                          # 14.4 nm boxes, replicates 10-19 are new
#   bash $REPO/Setup/build_boxes_nacl.sh --lz 18 --clone-of 14.4 --reps 20  # 18 nm clones of the 14.4 nm designs
set -uo pipefail
REPO="${REPO:-/scratch/alpine/$USER/OsmoCoeff}"
OUT=structures; LZ=14.4; REPS=20; CLONE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --lz) LZ="$2"; shift 2;;
    --reps) REPS="$2"; shift 2;;
    --clone-of) CLONE="$2"; shift 2;;
    --*) echo "unknown option $1"; exit 1;;
    *) break;;
  esac
done
[ $# -gt 0 ] && MOLS=("$@") || MOLS=(0.1 0.5 1.0 1.4 2.0 2.5 3.0 3.5)
[ -d "$OUT" ] || { echo "Run from the runs folder (no structures/)"; exit 1; }
[ -f "$REPO/Setup/box_setup.py" ] || { echo "REPO not found: $REPO"; exit 1; }
command -v packmol >/dev/null || { echo "packmol not found: activate the osmocoeff environment"; exit 1; }
tagof() { awk -v x="$1" 'BEGIN{printf "%d", 10*x+0.5}'; }
TAG="48x48x$(tagof "$LZ")"; SUFFIX=""
if [ -n "$CLONE" ]; then TAG="${TAG}_clone"; SUFFIX="lc"; SRC="48x48x$(tagof "$CLONE")"; fi

failed=()
for m in "${MOLS[@]}"; do
  mi=${m/./}; case "$m" in *.0) mi=${m%.0};; esac   # 1.0 -> 1, 0.1 -> 01, 3.5 -> 35 (as box_setup.py names files)
  sd="$OUT/salt_data_${TAG}_${mi}m.py"; dj="$OUT/design_${TAG}_NaCl_${mi}m.json"
  extra=()
  if [ -n "$CLONE" ]; then
    src="$OUT/design_${SRC}_NaCl_${mi}m.json"
    [ -f "$src" ] || { echo "!! $m: source design $src not found; nothing built for it"; failed+=("$m"); continue; }
    extra=(--clone-of "$src")
  fi
  missing=()
  for f in "$sd" "$dj" $(seq -f "$OUT/nacl_${mi}m_${SUFFIX}r%g.pdb" 0 $((REPS-1))); do [ -f "$f" ] || missing+=("$f"); done
  if [ ${#missing[@]} -eq 0 ]; then echo "== $m: complete, skipped"; continue; fi
  echo "== $m: building (${#missing[@]} files missing)"
  tmp=$(mktemp -d "$OUT/.build_${mi}m.XXXX")
  if ! python "$REPO/Setup/box_setup.py" --box 4.8 4.8 "$LZ" --salt NaCl --molality "$m" \
        --replicates "$REPS" --templates "$REPO/Setup/templates" --out "$tmp" ${extra[@]+"${extra[@]}"}; then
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
