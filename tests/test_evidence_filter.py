"""The evidence filter on made-up boxes, including the EgoHands command end to end on a small fake dataset."""
import json

import numpy as np
import scipy.io

import evidence_filter as ef

A, FAR = np.array([100., 100, 200, 200]), np.array([600., 400, 700, 500])
NONE = np.zeros((0, 4))


def test_nearby_frame_counts_and_distant_does_not():
    boxes = [NONE] * 10 + [A[None]] + [NONE] * 10
    assert ef.seen(A, boxes, 10, 0.1, 0)
    assert ef.seen(A, boxes, 5, 0.1, 5) and ef.seen(A, boxes, 15, 0.1, 5)
    assert not ef.seen(A, boxes, 4, 0.1, 5) and not ef.seen(A, boxes, 16, 0.1, 5)
    assert not ef.seen(FAR, boxes, 10, 0.1, 5)
    assert not ef.seen(A, boxes, 40, 0.1, 5)        # detections ended before this frame


def frames(gap):
    """20 frames: a real wearer hand the detector missed for `gap` frames, and an output on nothing."""
    boxes = [NONE] * 40 + [A[None]] + [NONE] * 40
    return [([A, FAR], [dict(box=A, own=True)], boxes, 40 + gap)] * 20


def test_choice_protects_real_hands():
    best, base, _ = ef.choose(frames(gap=10))
    assert best["window"] >= 15 and base["out_nothing"] == 20
    assert ef.count(frames(10), best) == dict(own=20, own_kept=20, other=0, outputs=20, out_own=20, out_other=0, out_nothing=0)


def test_no_setting_when_real_hands_would_be_lost():
    assert ef.choose(frames(gap=35))[0] is None


def test_filter_clip_leaves_kept_hands_unchanged():
    hand = lambda b, s: dict(box=b.tolist(), score=0.9, side=s)
    pred = dict(left=[dict(frame=0, hands=[hand(A, "left"), hand(FAR, "right")]), dict(frame=1, hands=[])])
    assert ef.filter_clip(pred, [A[None], NONE], dict(min_iou=0.1, window=5)) == (2, 1)
    assert pred["left"][0]["hands"] == [hand(A, "left")]


def test_egohands_command(tmp_path, monkeypatch):
    for d in ("results", "data/egohands/detections"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "egohands_check.py").write_text((ef.here / "egohands_check.py").read_text())
    monkeypatch.setattr(ef, "here", tmp_path)
    monkeypatch.setattr(ef, "FROZEN", tmp_path / "results/evidence_filter.json")
    square = np.array([[100., 100], [200, 100], [200, 200], [100, 200]])
    polygons = np.zeros((1, 100), dtype=[(n, object) for n in ("myleft", "myright", "yourleft", "yourright")])
    for i in range(100):
        polygons[0, i] = (square, np.zeros((0, 0)), np.zeros((0, 0)), np.zeros((0, 0)))
    outputs = {}
    for name in ("CARDS_OFFICE_B_S", "CARDS_OFFICE_S_B", "CARDS_OFFICE_H_T", "CARDS_OFFICE_T_H"):
        folder = tmp_path / "data/egohands/labeled/_LABELLED_SAMPLES" / name
        folder.mkdir(parents=True)
        scipy.io.savemat(folder / "polygons.mat", dict(polygons=polygons))
        np.savez(tmp_path / f"data/egohands/detections/{name}.npz", boxes=np.repeat(A[None], 100, 0), count=np.ones(100, int), index=np.arange(100))
        outputs.update({f"{name}_{i}": [[*A, 0], [*FAR, 1]] for i in range(5, 100, 10)})
    (tmp_path / "data/egohands/vidihand_480.json").write_text(json.dumps(outputs))
    ef.egohands()
    r = json.loads(ef.FROZEN.read_text())
    assert r["setting"] and r["reporting"]["unfiltered"]["out_nothing"] == 20
    assert r["reporting"]["filtered"]["own_kept"] == 20 and r["reporting"]["filtered"]["out_nothing"] == 0
