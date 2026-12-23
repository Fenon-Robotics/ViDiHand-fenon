"""Two measures on EHLE that its own report does not give, for the released predictions of each system (left view).

1. Coworker events: the reference box of a wearer hand is overlapped by another person's hand. From the start of the event to
   0.5 s after it, the system either keeps the wearer's hand (same side, at least half of the frames after the event), lets it be
   taken over (claims that side on the other person's hand while the wearer's hand is unmatched), or loses it.
2. Recall and left/right errors of wearer hands by on-screen speed (box-centre motion in box diagonals per second).

Run from the EHLE checkout:  python ehle_wearer.py OUT.json RUN_NAME ..."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from ehle.data import load_clip, load_metadata
from ehle.matching import iou_matrix
from ehle.predictions import load_clip_predictions, load_system

ROOT, AFTER_S, COVER = "data", 0.5, 0.10
BINS = (0.5, 1.5, 3.0)                       # diagonals per second

def covered(a, b):
    """Share of box a covered by box b."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)

def one_clip(job):
    meta, run_dir, threshold = job
    clip = load_clip(ROOT, meta)
    preds = (load_clip_predictions(run_dir, clip.clip_id) or {}).get("left", {})
    fps, frames = meta["fps"], clip.reviewed_frames
    tracks, others, on_other = {}, [], []
    for i, refs in enumerate(clip.refs["left"]):
        hands = []
        for h in preds.get(frames[i], []):
            box = clip.scoring.box(h["box"], clip_to_area=True)
            if box is not None and (threshold is None or h["score"] is None or h["score"] >= threshold):
                hands.append((box, h["side"]))
        targets = [r for r in refs if r.role in "WO" and r.box is not None]
        iou = iou_matrix([b for b, _ in hands], [r.box for r in targets])
        match = {}
        if iou.size:
            rows, cols = linear_sum_assignment(np.where(iou >= 0.5, 1 - iou, 1e6))
            match = {c: r for r, c in zip(rows, cols) if iou[r, c] >= 0.5}
        others.append([r for r in targets if r.role == "O"])
        on_other.append({hands[p][1] for c, p in match.items() if targets[c].role == "O"})
        for c, r in enumerate(targets):
            if r.role == "W":
                side = hands[match[c]][1] if c in match else None
                tracks.setdefault((r.track, r.side), {})[i] = dict(box=r.box, found=c in match, side=side)
    speed = [[0, 0, 0] for _ in range(len(BINS) + 1)]      # hands, found, wrong side
    events = dict(kept=0, taken=0, lost=0)
    detail = {}
    for (_, side), seen in tracks.items():
        for i, s in seen.items():
            if i - 1 not in seen:
                continue
            a, b = np.array(seen[i - 1]["box"]), np.array(s["box"])
            dt = (frames[i] - frames[i - 1]) / fps
            moved = np.hypot(*((b[:2] + b[2:]) - (a[:2] + a[2:])) / 2)
            k = int(np.searchsorted(BINS, moved / max(np.hypot(*(b[2:] - b[:2])), 1) / max(dt, 1e-3)))
            speed[k][0] += 1
            speed[k][1] += s["found"]
            speed[k][2] += s["found"] and s["side"] not in (None, side)
        hit = sorted(i for i, s in seen.items() if any(covered(s["box"], o.box) >= COVER for o in others[i]))
        runs = []
        for i in hit:
            runs.append([i, i]) if not runs or i > runs[-1][1] + 1 else runs[-1].__setitem__(1, i)
        for start, end in runs:
            last = frames[end] + AFTER_S * fps
            after = [i for i in seen if i > end and frames[i] <= last]
            if not after:
                continue
            window = [i for i in seen if i >= start and frames[i] <= last]
            if any(not seen[i]["found"] and side in on_other[i] for i in window):
                outcome = "taken"
            elif np.mean([seen[i]["found"] and seen[i]["side"] == side for i in after]) >= 0.5:
                outcome = "kept"
            else:
                outcome = "lost"
            events[outcome] += 1
            detail[f"{meta['clip_id']}:{side}:{start}-{end}"] = outcome
    return meta["session"], speed, events, detail

def main(out, names):
    import ehle.predictions as P
    assert set(P.SIDES.values()) - {None} == {"L", "R"}, P.SIDES
    meta = load_metadata(ROOT)
    report, details = {}, {}
    with Pool(16) as pool:
        for name in names:
            run_dir = str(next(Path("runs", name).rglob("system.json")).parent)
            system = load_system(run_dir)
            res = pool.map(one_clip, [(m, run_dir, system["score_threshold"]) for m in meta.values()], chunksize=16)
            speed = np.sum([r[1] for r in res], axis=0)
            by_session = {}
            for session, _, e, _ in res:
                by_session.setdefault(session, np.zeros(3))
                by_session[session] += (e["kept"], e["taken"], e["lost"])
            counts = np.array([v for v in by_session.values() if v.sum()])
            total = counts.sum(0)
            rng = np.random.default_rng(0)
            boot = counts[rng.integers(0, len(counts), (2000, len(counts)))].sum(1)
            share = lambda i: dict(pct=round(100 * total[i] / total.sum(), 1),
                                   ci95=[round(float(x), 1) for x in np.percentile(100 * boot[:, i] / boot.sum(1), [2.5, 97.5])])
            report[system["name"]] = dict(
                events=int(total.sum()), sessions=len(counts), kept=share(0), taken=share(1), lost=share(2),
                speed=[dict(hands=int(n), recall=round(100 * f / max(n, 1), 1), side_error=round(100 * w / max(f, 1), 2)) for n, f, w in speed])
            print(system["name"], total.tolist(), flush=True)
            details[system["name"]] = {k: v for r in res for k, v in r[3].items()}
    Path(out).write_text(json.dumps(report, indent=1))
    Path(out).with_name("wearer_events.json").write_text(json.dumps(details, indent=1))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
