#!/usr/bin/env bash
# The locked combined tracker ("X") on a prepared set folder. Labels are never read.
#   run_combined.sh WORK
# WORK needs sets/<dataset>/*.npz (camera + video path) and, for EHLE clips other than the 69 development ones, ehle_ids.txt.
# Writes WORK/preds/X/<dataset>/*.npz and WORK/ehle/X/*.json. Finished files are kept, so it can be restarted.
set -eo pipefail
W=$(realpath "$1"); S=$(cd "$(dirname "$0")" && pwd); V=$(realpath "$S/../.."); ROOT=$(dirname "$V")
R=$ROOT/hand-pose-evals; FAH=$ROOT/FAH; WEIGHTS=${WEIGHTS:-$S/ehle_combined.pt}
export MANO_DIR=${MANO_DIR:-$V/checkpoints/mano}
cd "$ROOT/EHLE"
IDS=$W/ehle_ids.txt; T=$W/combined; mkdir -p "$T"
if [[ ! -e $IDS ]]; then
    python3 -c "import csv;print('\n'.join(r['clip'] for r in csv.DictReader(open('$R/docs/replay/results/overlaps.csv'))))" > "$T/ids.txt"; IDS=$T/ids.txt
fi
"$FAH/.venv/bin/python" "$S/run_d.py" "$W" "$R"                                                     # FAH-H with its own detector (EHLE voter)
PYTHONPATH=$FAH:$R "$FAH/.venv/bin/python" "$S/run_fenhands.py" "$W" "$R"                           # FenHands, preds/H is used
"$FAH/.venv/bin/python" "$S/reread.py" "$W" H "$T/reads3d" '*/*.npz' fah-h                             # extra finger reads, narrow cameras only
"$FAH/.venv/bin/python" "$S/combine_3d.py" "$W" "$T/reads3d" X
"$FAH/.venv/bin/python" "$S/ehle_read.py" "$IDS" "$T/reads_ehle" "$W/ehle/D"
"$V/.venv/bin/python" "$S/ehle_combined.py" run "$IDS" "$T/reads_ehle" "$W/ehle/D" "$WEIGHTS" "$W/ehle/X"
