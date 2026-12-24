"""arm_check.py with the detector's boxes in place of labelled ones: gives every track one owner and writes, for egohands_gate.py,
which boxes are the wearer's. A track's score averages detector boxes only (every 5th frame plus the labelled frames).

Run from the FAH checkout after arm_check.py: python arm_detector.py"""
import json
from pathlib import Path
here = Path.home() / "fenon/ViDiHand-fenon/egodex_trial"
exec((here / "arm_check.py").read_text().split("RULES =")[0])

owners, tot = {}, {r: [0, 0, 0, 0] for r in ("old: position and size", "appearance + outline, track average")}
touch_tot = {r: [0, 0] for r in tot}
for n, (d, v) in enumerate(zip(data, videos)):
    z = np.load(here / f"data/egohands/detections/{v['name']}.npz")
    boxes = np.split(z["boxes"], np.cumsum(z["count"])[:-1])
    ids, index = link(boxes), [int(t) for t in z["index"]]
    key = frozenset(actor(v))
    saved = cache / f"det_{v['name']}.npz"
    if saved.exists():
        emb = np.load(saved)["emb"]
    else:
        name = SWAPPED.get(v["name"], v["name"]).split("_")
        cap = cv2.VideoCapture(str(here / f"data/egohands/videos/{name[0].lower()}_{name[1].lower()}_{name[2]}_{name[3]}.mp4"))
        crops, arms, t, want = {}, {}, 0, set(index)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if t in want and len(boxes[t]):
                masks = people(frame, 1.0)
                crops[t] = [crop(frame, b, 1.0) for b in boxes[t]]
                arms[t] = [outline(masks, b, 1.0) for b in boxes[t]]
            t += 1
        flat = [c for t in index for c in crops.get(t, [])]
        emb = np.c_[embed(flat), np.array([a for t in index for a in arms.get(t, [])]).reshape(len(flat), 9)]
        np.savez(saved, emb=emb)
    p_lab = sig(with_bias(emb) @ classifiers[key])
    at = [(t, r) for t in index for r in range(len(boxes[t]))]
    scores = {}
    for (t, r), p in zip(at, p_lab):
        scores.setdefault(ids[t][r], []).append(p)
    sample = [i for i, w in enumerate(d["items"]) if not w[3]]
    p_s = sig(with_bias(d["emb"][1.0][sample]) @ classifiers[key]) if sample else []
    for i, p in zip(sample, p_s):
        scores.setdefault(d["items"][i][2], []).append(p)
    track = {int(i): float(np.mean(p)) for i, p in scores.items()}
    owners[v["name"]] = track
    for k, t in enumerate(index):
        gt, bs = v["hands"][k], boxes[t]
        cost = np.array([[iou(g["box"], b) for b in bs] for g in gt]).reshape(len(gt), len(bs))
        if not cost.size:
            continue
        for j, r in zip(*linear_sum_assignment(-cost)):
            if cost[j, r] < 0.5:
                continue
            h = gt[j]
            said = (feats(bs[r]) @ position[key] > 0, track[ids[t][r]] > 0.5)
            touch = any(o["own"] != h["own"] and overlap(h["box"], o["box"]) for o in gt)
            for rule, say in zip(tot, said):
                c = 0 if h["own"] else 2
                tot[rule][c] += bool(say) == h["own"]
                tot[rule][c + 1] += 1
                if touch:
                    touch_tot[rule][0] += bool(say) != h["own"]
                    touch_tot[rule][1] += 1
    print(n + 1, "/", len(videos), v["name"], flush=True)

res = {r: dict(own_correct=round(100 * a / b, 1), other_correct=round(100 * c / e, 1), error=round(100 * (b - a + e - c) / (b + e), 1),
               hands=b + e, touching_error=round(100 * touch_tot[r][0] / touch_tot[r][1], 1), touching_hands=touch_tot[r][1])
       for r, (a, b, c, e) in tot.items()}
(here / "data/egohands/arm_tracks.json").write_text(json.dumps(owners))
(here / "results/arm_detector.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
