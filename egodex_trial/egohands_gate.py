"""ViDiHand2 on the 480 EgoHands frames, gated by the appearance + arm outline owner rule (arm_detector.py), matched at IoU 0.3.

Primary rule, fixed before the run (fail open): drop an output only when its box matches a detected hand judged someone else's
(track score below 0.5) better than any detected hand judged the wearer's. Also reported: keep only outputs on wearer boxes.
ViDiHand2's outputs are cached so egohands_clips.py and reruns do not repeat them.

Run from the repository root after arm_detector.py: python egodex_trial/egohands_gate.py"""
import json
from pathlib import Path
here = Path(__file__).resolve().parent
src = (here / "egohands_video.py").read_text()
exec(src.split("def retry(")[0].replace("Path(__file__).resolve().parent", "here"))
from egohands_link import link

tracks = json.loads((here / "data/egohands/arm_tracks.json").read_text())

def judged(name):
    """Per video frame: (detector box, wearer?) with unknown tracks left out, so they never cause a drop."""
    z = np.load(here / f"data/egohands/detections/{name}.npz")
    boxes = np.split(z["boxes"], np.cumsum(z["count"])[:-1])
    ids = link(boxes)
    p = tracks[name]
    return [[(b, p[str(i)] > 0.5) for b, i in zip(bs, row) if str(i) in p] for bs, row in zip(boxes, ids)], z["index"]

def gate(preds, boxes, rule):
    best = lambda p, mine: max((iou(p, b) for b, m in boxes if m == mine), default=0)
    if rule == "fail open":
        return [(p, s) for p, s in preds if not (best(p, False) >= 0.3 and best(p, False) > best(p, True))]
    return [(p, s) for p, s in preds if best(p, True) >= 0.3 and best(p, True) >= best(p, False)]

def read(name):
    a, b, c, d = SWAPPED.get(name, name).split("_")
    cap = cv2.VideoCapture(str(here / f"data/egohands/videos/{a.lower()}_{b.lower()}_{c}_{d}.mp4"))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            return frames
        frames.append(f[..., ::-1])

if __name__ == "__main__":
    RULES = ("ViDiHand2 alone", "fail open", "wearer only")
    keys = ("own", "own_kept", "own_kept_right_side", "other", "outputs", "out_own", "out_other", "out_nothing")
    tot = {r: dict.fromkeys(keys, 0) for r in RULES}
    frames_tally = {r: dict(better=0, same=0, worse=0) for r in RULES[1:]}
    cache, per_frame = {}, []
    for n, v in enumerate(videos):
        frames = read(v["name"])
        by_frame, index = judged(v["name"])
        for i in range(5, 100, 10):
            t = int(index[i])
            ids = np.clip(np.arange(t - 10, t + 11), 0, len(frames) - 1)
            preds = hands(np.stack([frames[j] for j in ids]), K, ids, f"{v['name']}_{i}")
            cache[f"{v['name']}_{i}"] = [[*map(float, p), int(s)] for p, s in preds]
            gt, err = v["hands"][i], {}
            for rule in RULES:
                kept = preds if rule == RULES[0] else gate(preds, by_frame[t], rule)
                cost = np.array([[iou(p, g["box"]) for g in gt] for p, _ in kept]).reshape(len(kept), len(gt))
                match = {r: k for r, k in zip(*linear_sum_assignment(-cost)) if cost[r, k] >= 0.3} if cost.size else {}
                back = {k: r for r, k in match.items()}
                c = dict.fromkeys(keys, 0)
                for k, g in enumerate(gt):
                    c["own" if g["own"] else "other"] += 1
                    if g["own"] and k in back:
                        c["own_kept"] += 1
                        c["own_kept_right_side"] += int(kept[back[k]][1] == g["side"])
                for r in range(len(kept)):
                    c["outputs"] += 1
                    c["out_nothing" if r not in match else "out_own" if gt[match[r]]["own"] else "out_other"] += 1
                for k in keys:
                    tot[rule][k] += c[k]
                err[rule] = (c["own"] - c["own_kept"]) + c["out_other"]     # wearer hands missed + outputs on the other person
            for rule in RULES[1:]:
                d = err[rule] - err[RULES[0]]
                frames_tally[rule]["better" if d < 0 else "worse" if d > 0 else "same"] += 1
            per_frame.append(dict(video=v["name"], k=i, t=t, errors=err))
        print(n + 1, "/", len(videos), v["name"], flush=True)
    res = {r: dict(c, own_found_pct=round(100 * c["own_kept"] / c["own"], 1), precision_pct=round(100 * c["out_own"] / c["outputs"], 1),
                   on_other_pct=round(100 * c["out_other"] / c["outputs"], 1)) for r, c in tot.items()}
    res["frames better / same / worse than ViDiHand2 alone"] = frames_tally
    (here / "data/egohands/vidihand_480.json").write_text(json.dumps(cache))
    (here / "data/egohands/gate_frames.json").write_text(json.dumps(per_frame))
    (here / "results/egohands_gate.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
