"""Build an EHLE data root holding only the clips FenHands was traced on, for a same-clip comparison.

COVERAGE is docs/analysis/coverage.csv from hand-pose-evals. PANEL is Historical or Fresh.

Run from the EHLE checkout:  python subset.py COVERAGE PANEL OUT_ROOT"""
import csv, json, os, sys
from ehle.data import load_metadata

def main(coverage, panel, out):
    meta = load_metadata("data")
    ids = [r["clip"].removeprefix("ehle_") for r in csv.DictReader(open(coverage)) if r["dataset"] == "EHLE" and r["panel"] == panel]
    full = [next(m for m in meta if m.startswith(i) or i.endswith(m)) for i in ids]
    os.makedirs(f"{out}/metadata", exist_ok=True)
    if not os.path.exists(f"{out}/clips"):
        os.symlink(os.path.abspath("data/clips"), f"{out}/clips")
    open(f"{out}/metadata/clips.jsonl", "w").write("".join(json.dumps(meta[i]) + "\n" for i in full))
    print(panel, len(full), "clips")

if __name__ == "__main__":
    main(*sys.argv[1:])
