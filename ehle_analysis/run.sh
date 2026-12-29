#!/bin/sh
# Reproduce the EHLE numbers in PAIN_POINTS.md.
# Usage: ehle_analysis/run.sh EHLE_CHECKOUT COVERAGE_CSV [OUT_DIR]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
cov=$(realpath "$2")
out=$(realpath -m "${3:-$here/../results/ehle_analysis}")
cd "$1"
export PYTHONPATH="$here:$PWD"
py=.venv/bin/python
base=$(dirname "$(find runs/vidihand2 -name system.json | head -1)")
mkdir -p "$out"
$py "$here/joint_errors.py" "$out/joint_errors.json"
$py "$here/fuse.py" "$out/hamer_keypoints" hamer
$py "$here/subset.py" "$cov" Historical "$out/same_clips"
score() { $py -m ehle.evaluate --data "$1" --pred "$2" --workers 8 --out "$out/$3.json" >/dev/null; }
score data "$out/hamer_keypoints" full_hamer
score "$out/same_clips" "$base" same_vidihand2
score "$out/same_clips" "$out/hamer_keypoints" same_hamer
$py - "$out" <<'PY'
import json, sys
for n in ("full_hamer", "same_vidihand2", "same_hamer"):
    a = json.load(open(f"{sys.argv[1]}/{n}.json"))["views"]["left"]["groups"]["all"]
    print(n, a["clips"], {k: round(a[k], 4) for k in ("wearer_recall", "wearer_ap50", "kp_recall@0.1", "side_error", "side_flips_per_100")})
PY
