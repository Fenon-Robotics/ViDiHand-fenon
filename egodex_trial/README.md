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

## HOT3D test split (29 clips, motion-capture reference)

    .venv/bin/python egodex_trial/fetch_hot3d.py
    .venv/bin/python egodex_trial/run_hot3d.py
    .venv/bin/python egodex_trial/score_hot3d.py                  # HART-21-style rules
    (cd ../EgoHandBench && ../ViDiHand-fenon/.venv/bin/python -m metrics.evaluator \
        --gt ../ViDiHand-fenon/egodex_trial/data/hot3d_bench/datasets/hot3d/mano \
        --pred ../ViDiHand-fenon/egodex_trial/results/hot3d \
        --output ../ViDiHand-fenon/egodex_trial/results/hot3d_official_metrics.json)

The official evaluator reproduces the ViDiHand2 paper (Table S6): 23.03 mm absolute, 11.24 mm root-relative and 5.56 mm
aligned joint error. Under the HART-21-style rules: 5.5 mm hand-shape error and 21.3 mm position error. This suggests the
large EgoDex position error is specific to the EgoDex data or to how these scripts read it.

## Owner rule: appearance and arm outline (EgoHands)

Run in order: `egohands_track.py`, `arm_check.py`, `arm_detector.py` (FAH checkout), then `egohands_gate.py`, `egohands_clips.py OUT_DIR` (repository root).
`identity_check.py` is the first try, appearance only, which missed its bar. Results are in `results/identity_check.json`, `arm_check.json`, `arm_detector.json` and `egohands_gate.json`.
`ehle_arm.py` ran this rule once, unchanged, on EHLE and it failed: wearer hands found 88% to 66% (`results/ehle_arm_*.json`). Not compared with HART-21.

## Block-by-block inference (not yet run on the real weights)

`vidihand_v2/layerwise.py` opens the 16 transformer blocks: time each one, stop after any of them, or leave any out. The sweep
runs all 31 variants on the HOT3D test split and scores them:

    .venv/bin/python egodex_trial/fetch_hot3d.py
    .venv/bin/python egodex_trial/layer_sweep.py 1     # one clip first; a second run resumes
    .venv/bin/python egodex_trial/layer_sweep.py
    .venv/bin/python egodex_trial/layer_score.py       # results/layers/scores.json

The variant, or average of variants, is chosen on half of the recordings and reported on the other half. Its shape error is not
comparable with HART-21's 3.98 mm, which is on 98 other HOT3D clips: a winner has to be rerun there with `run_fah98.py`'s protocol.
Tests run on CPU with a tiny random tower: `PYTHONPATH=.:egodex_trial .venv/bin/python -m pytest tests`.

## Evidence filter

`evidence_filter.py` removes a ViDiHand2 hand only when the detector sees no hand there in nearby frames either; it does not judge
whose hand it is. It targets false boxes on empty frames (EHLE: ViDiHand2 0.12 per frame, HART-21 0.012 published). It needs no GPU,
only the files cached by `egohands_track.py`, `egohands_gate.py` and `ehle_layer.py`:

    .venv/bin/python egodex_trial/evidence_filter.py egohands    # chooses and freezes the settings: results/evidence_filter.json
    cd ../EHLE && PYTHON_WITH_EHLE ../ViDiHand-fenon/egodex_trial/evidence_filter.py ehle    # once; do not tune on EHLE

EgoHands has few empty frames, so there it measures outputs on no labelled hand, some of which are real hands with a poor box.

**Result** (settings chosen on EgoHands, then one EHLE run over all 3,600 clips; `results/evidence_filter*.json`). Chosen: overlap 0.1,
15 frames each way. On the EgoHands reporting half it removed 21 of 116 outputs on no labelled hand and no wearer hands.

| EHLE, all clips | ViDiHand2 | Filtered |
|---|---|---|
| False boxes per frame with no hands | 0.123 | 0.020 |
| Precision | 84.5% | 89.6% |
| Wearer recall | 88.2% | 86.5% |
| Wearer AP50 | 84.3 | 82.9 |
| Others taken as wearer | 3.4% | 3.4% |

It removes most empty-frame false boxes but loses 1.7 points of wearer recall, more than the 1% allowed when choosing on EgoHands.
It uses later frames, so it is for recorded video only. The detector is for non-commercial research only.
