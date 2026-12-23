# ViDiHand2 on EgoDex: first trial

Runs the released ViDiHand2 checkpoint on ten EgoDex test clips (one per task, seed 0) and scores it with HART-21's published
rules, as far as its page states them. Data, weights and outputs are not committed; EgoDex and MANO have their own licences.

Needs a `.venv` at the repo root with the repo's requirements (without nvdiffrast) plus `h5py` and `remotezip`.
Run from the repo root:

    export PYTHONPATH=.:egodex_trial
    .venv/bin/python egodex_trial/fetch.py 10 0
    .venv/bin/python egodex_trial/run.py
    .venv/bin/python egodex_trial/score.py       # egodex_trial/results/scores.json
    .venv/bin/python egodex_trial/diagnose.py    # depth, bone length and 2D breakdown
    .venv/bin/python egodex_trial/offset.py      # single camera offset per clip

## Result and open issue

7,047 reference hands: all found, no left/right swaps, 8.8 mm hand-shape error, 83.7 mm position error.
The position error is not yet trustworthy: predicted depth is about 1.24x the reference. In three spot checks (`zoom.py`) the
prediction fits the visible hand and the reference skeleton spills past it. The cause is not established: it may be the EgoDex
reference, its camera pose, or how these scripts read them.
