# ViDiHand2 pain points

- [PAIN_POINTS.md](PAIN_POINTS.md): what goes wrong, in plain words.
- [blog/index.html](blog/index.html): how the model works, where it struggles and what we are doing.

## Scripts

| Script | What it does |
| --- | --- |
| `joint_errors.py` | Splits finger-joint errors into missed hands, position, size and shape |
| `fuse.py` | Keeps ViDiHand2's hands and borrows finger points from another model |
| `subset.py` | Picks the clips FenHands was tested on, for a same-clip comparison |
| `run.sh` | Runs all of the above and scores them with the official EHLE scorer |
| `stages.py` | Runs ViDiHand2 on a GPU and scores the finger points after each step (not part of `run.sh`) |

You need an [EHLE](https://github.com/Ropedia/EHLE) checkout with its data and released predictions, and
`coverage.csv` from hand-pose-evals:

    ehle_analysis/run.sh ../EHLE ../hand-pose-evals/docs/analysis/coverage.csv

For the step test, from the repository root, with the model's requirements installed:

    PYTHONPATH=.:../EHLE python ehle_analysis/stages.py ../EHLE/data results/stages.json 300

The finger swap was picked by looking at test-set results (HaMeR alone, WiLoR alone and both were tried),
so treat it as a first look, not a final score. EHLE is for non-commercial use (CC BY-NC 4.0).
Check the terms of HaMeR, MANO and ViDiHand2 before any commercial use.
