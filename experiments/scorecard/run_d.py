"""Setup D, fixed before scoring: FAH-H as released with its own hand detector, side call and tracking.

Video mode where the clip runs at 15 fps or more, image mode below that (InterHand2.6M is sampled at 1 fps). Per frame and side
the highest-scoring hand is kept. No ViDiHand2 anywhere. Run with FAH's Python from the EHLE checkout.

python run_d.py WORK HAND_POSE_EVALS_CHECKOUT
"""
import csv, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import cv2
import numpy as np
import fah
from ehle.data import load_clip, load_metadata

work, repo = Path(sys.argv[1]), Path(sys.argv[2])
loaded = {}


def tracker(fps):
    mode = 'video' if fps >= 15 else 'image'
    key = (mode, round(fps))
    if key not in loaded:
        loaded[key] = fah.load('fah-h', mode=mode, device='cuda', fps=float(fps))
    loaded[key].reset()
    return loaded[key]


def per_side(found):
    """{0: left hand, 1: right hand}, the best-scoring one of each."""
    best = {}
    for h in found:
        j = np.asarray(h['joints3d'], float)
        s = int(bool(h['is_right']))
        if np.isfinite(j).all() and (j[:, 2] > 0).all() and (s not in best or h['score'] > best[s]['score']):
            best[s] = h
    return best


for ref in sorted((work / 'sets').glob('*/*.npz')):
    out = work / 'preds/D' / ref.parent.name / ref.name
    if out.exists():
        continue
    out.parent.mkdir(parents=True, exist_ok=True)
    with np.load(ref) as z:
        d = {k: z[k] for k in z.files}
    n, t0 = len(d['frame_ids']), time.time()
    xyz, valid, score = np.zeros((n, 2, 21, 3)), np.zeros((n, 2), bool), np.zeros((n, 2))
    model = tracker(float(d['fps']))
    cap = cv2.VideoCapture(str(d['video']))
    for t in range(n):
        ok, img = cap.read(); assert ok, ref
        for s, h in per_side(model(img, d['K'].astype(np.float32))).items():
            xyz[t, s], valid[t, s], score[t, s] = h['joints3d'], True, h['score']
    cap.release()
    np.savez_compressed(out.with_suffix('.tmp.npz'), xyz=xyz, valid=valid, score=score, K=d['K'], size=d['size'],
                        fps=d['fps'], frame_ids=d['frame_ids'])
    out.with_suffix('.tmp.npz').replace(out)
    print(ref.parent.name, ref.stem, n, int(valid.sum()), round(time.time() - t0, 1), flush=True)

# EHLE: the 69 clips. Box = the 21 image joints plus 15 %, the rule of the released ViDiHand2 boxes.
E_DIR = Path.cwd()
ids_file = work / 'ehle_ids.txt'
ids = ids_file.read_text().split() if ids_file.exists() else [r['clip'] for r in csv.DictReader(open(repo / 'docs/replay/results/overlaps.csv'))]
meta = load_metadata(str(E_DIR / 'data'))
release = next((E_DIR / 'runs/vidihand2').rglob('system.json')).parent
(work / 'ehle/D').mkdir(parents=True, exist_ok=True)
system = json.loads((release / 'system.json').read_text()); system['name'] = 'fah-h'
(work / 'ehle/D/system.json').write_text(json.dumps(system))
for cid in ids:
    out = work / f'ehle/D/{cid}.json'
    if out.exists():
        continue
    clip = load_clip(str(E_DIR / 'data'), meta[cid])
    c = json.loads((E_DIR / 'data/clips' / cid / 'calib.json').read_text())['left']
    K = np.array([[c['fx'], 0, c['cx']], [0, c['fy'], c['cy']], [0, 0, 1]], np.float32)
    cap = cv2.VideoCapture(str(E_DIR / 'data/clips' / cid / 'left.mp4'))
    model = tracker(cap.get(cv2.CAP_PROP_FPS))
    wanted, frames = set(clip.reviewed_frames), []
    for t in range(max(wanted) + 1):
        ok, img = cap.read(); assert ok, cid
        found = per_side(model(img, K))
        if t not in wanted:
            continue
        hands = []
        for s, h in found.items():
            p = np.asarray(h['joints2d'], float); lo, hi = p.min(0), p.max(0); pad = 0.15 * (hi - lo)
            hands.append(dict(box=np.r_[lo - pad, hi + pad].tolist(), score=float(h['score']), side=('left', 'right')[s],
                              track_id='LR'[s], kp2d=p.tolist()))
        frames.append(dict(frame=t, hands=hands))
    cap.release()
    out.write_text(json.dumps(dict(clip_id=cid, left=frames)))
    print('EHLE', cid, flush=True)
