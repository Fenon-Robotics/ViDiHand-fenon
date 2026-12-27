"""Evidence filter: remove a ViDiHand2 hand only when the hand detector sees no hand there, now or in nearby frames.
It never asks whose hand it is, so it cannot repair a hand drawn on another person.

    python egodex_trial/evidence_filter.py egohands                # choose the settings and freeze them
    (cd ../EHLE && python .../egodex_trial/evidence_filter.py ehle) # run once with the frozen settings, then score

No GPU: `egohands` reads what egohands_track.py and egohands_gate.py cached, `ehle` the boxes cached by ehle_layer.py and
ViDiHand2's released predictions. The detector is FAH's, for non-commercial research only.

Fixed before the first run: the grid below; the settings are chosen on the videos worn by B and S and reported on those worn by
H and T; at most 1% of the wearer hands found may be lost; within that, remove the most outputs that lie on no labelled hand."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from egohands_link import iou  # noqa: E402

GRID = [dict(min_iou=m, window=w) for m in (0.05, 0.1, 0.3) for w in (0, 5, 15, 30)]    # window in frames at 30 fps, each way
CHOOSE, REPORT, MAX_LOSS = ("B", "S"), ("H", "T"), 0.01
FROZEN = here / "results/evidence_filter.json"


def seen(box, boxes, t, min_iou, window):
    """Does any detector box overlap `box` within `window` frames of frame t? boxes: one [n, 4] array per frame."""
    return any(iou(box, b) >= min_iou for bs in boxes[max(0, t - window):t + window + 1] for b in bs)


def count(frames, setting):
    """frames: (outputs, labelled hands as dict(box, own), detector boxes per frame, t). setting None: no filter."""
    c = dict.fromkeys(("own", "own_kept", "other", "outputs", "out_own", "out_other", "out_nothing"), 0)
    for preds, gt, boxes, t in frames:
        kept = preds if setting is None else [p for p in preds if seen(p, boxes, t, **setting)]
        cost = np.array([[iou(p, g["box"]) for g in gt] for p in kept]).reshape(len(kept), len(gt))
        match = {r: k for r, k in zip(*linear_sum_assignment(-cost)) if cost[r, k] >= 0.3} if cost.size else {}
        c["own"] += sum(bool(g["own"]) for g in gt)
        c["other"] += sum(not g["own"] for g in gt)
        c["outputs"] += len(kept)
        for r in range(len(kept)):
            what = "nothing" if r not in match else "own" if gt[match[r]]["own"] else "other"
            c["out_" + what] += 1
            c["own_kept"] += what == "own"
    return c


def choose(frames):
    """The setting that removes most outputs on no labelled hand while losing at most MAX_LOSS of the wearer hands; None if none helps."""
    base = count(frames, None)
    rows = [(s, count(frames, s)) for s in GRID]
    fair = [(s, c) for s, c in rows if c["own_kept"] >= (1 - MAX_LOSS) * base["own_kept"] and c["out_nothing"] < base["out_nothing"]]
    best = min(fair, key=lambda x: (x[1]["out_nothing"], -x[1]["own_kept"]), default=(None, None))[0]
    return best, base, rows


def egohands():
    import glob, os
    import scipy.io     # noqa: F401  (used by the shared loader)
    src = (here / "egohands_check.py").read_text()
    space = dict(glob=glob, os=os, scipy=scipy, np=np, root=here / "data/egohands/labeled/_LABELLED_SAMPLES")
    exec("NAMES =" + src.split("NAMES =")[1].split("W, H = 1280")[0], space)
    exec("videos = []" + src.split("videos = []")[1].split("def feats")[0], space)
    outputs = json.loads((here / "data/egohands/vidihand_480.json").read_text())
    half = {CHOOSE: [], REPORT: []}
    for v in space["videos"]:
        z = np.load(here / f"data/egohands/detections/{v['name']}.npz")
        boxes = np.split(z["boxes"], np.cumsum(z["count"])[:-1])
        group = next(g for g in half if v["actor"] in g)
        for i in range(5, 100, 10):
            preds = [np.array(p[:4]) for p in outputs[f"{v['name']}_{i}"]]
            half[group].append((preds, v["hands"][i], boxes, int(z["index"][i])))
    best, base, rows = choose(half[CHOOSE])
    res = dict(setting=best, max_loss=MAX_LOSS, choosing=dict(worn_by=CHOOSE, unfiltered=base, grid=[dict(s, **c) for s, c in rows]),
               reporting=dict(worn_by=REPORT, unfiltered=count(half[REPORT], None), filtered=count(half[REPORT], best) if best else None))
    FROZEN.write_text(json.dumps(res, indent=1))
    print(json.dumps(dict(setting=best, reporting=res["reporting"]), indent=1))


def filter_clip(pred, boxes, setting):
    """Filter one EHLE prediction file in place; returns (hands before, hands after)."""
    before = after = 0
    for f in pred["left"]:
        kept = [h for h in f["hands"] if seen(np.array(h["box"], float), boxes, f["frame"], **setting)]
        before, after = before + len(f["hands"]), after + len(kept)
        f["hands"] = kept
    return before, after


def ehle():
    from ehle.evaluate import evaluate
    setting = json.loads(FROZEN.read_text())["setting"] if FROZEN.exists() else None
    if setting is None:
        sys.exit("no frozen setting: run `evidence_filter.py egohands` first (if it chose none, there is nothing to run)")
    released, out = Path("runs/vidihand2/vidihand2"), Path("runs/fenon_evidence")
    if (out / "system.json").exists():
        sys.exit(f"{out} exists: this filter is run on EHLE once and not tuned there")
    files = sorted(released.glob("????????.json"))
    missing = [p.stem for p in files if not (here / f"data/ehle_detections/{p.name}").with_suffix(".npz").exists()]
    if not files or missing:
        sys.exit(f"{len(files)} predictions, {len(missing)} without cached detections: run ehle_layer.py first")
    out.mkdir(parents=True, exist_ok=True)
    hands = np.zeros(2, int)
    for p in files:
        pred, z = json.loads(p.read_text()), np.load(here / f"data/ehle_detections/{p.stem}.npz")
        hands += filter_clip(pred, np.split(z["boxes"], np.cumsum(z["count"])[:-1]), setting)
        (out / p.name).write_text(json.dumps(pred))
    system = json.loads((released / "system.json").read_text())
    system.update(name="Evidence filter on ViDiHand2", context="video; detector boxes from nearby frames, both directions")
    (out / "system.json").write_text(json.dumps(system, indent=1))
    keys = ("wearer_recall", "precision", "others_as_wearer", "fp_per_image_no_hands_window", "side_error", "wearer_ap50")
    score = lambda d: {k: g.get(k) for g in [evaluate("data", str(d), n_boot=0, workers=16)["views"]["left"]["groups"]["all"]] for k in keys}
    res = dict(setting=setting, clips=len(files), hands_before=int(hands[0]), hands_after=int(hands[1]),
               vidihand2=score(released), filtered=score(out))
    (here / "results/evidence_filter_ehle.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    modes = dict(egohands=egohands, ehle=ehle)
    if len(sys.argv) != 2 or sys.argv[1] not in modes:
        sys.exit(__doc__)
    modes[sys.argv[1]]()
