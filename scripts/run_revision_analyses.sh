#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# Default to an isolated fresh replay root for new results, leaving archive intact.
# For replay, pass a new empty directory; frozen source data are always read from ROOT.
OUT="${1:-$ROOT/runs/revision_replay_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT"
if [ -n "$(ls -A "$OUT")" ]; then echo "Output directory must be empty: $OUT" >&2; exit 1; fi
python "$ROOT/code/revision/replay_c2_c4.py" --root "$ROOT" --out "$OUT/c2_c4" | tee "$OUT/c2_c4.log"
python "$ROOT/code/revision/replay_c14_c17.py" --root "$ROOT" --out "$OUT/c14_c17" | tee "$OUT/c14_c17.log"
echo "Full-precision replay results: $OUT"
