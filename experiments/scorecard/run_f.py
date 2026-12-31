"""Setup F: FAH-H reads each hand inside the box of ViDiHand2's joints (+15%); which hands exist, their side and confidence stay
ViDiHand2's. Also does the 69 EHLE clips. Run with FAH's Python from the EHLE checkout.

python run_f.py WORK HAND_POSE_EVALS_CHECKOUT
"""
import csv, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))                       # the EHLE checkout, for its evaluator package
import cv2
import numpy as np
import fah
from ehle.data import load_clip, load_metadata
from ehle.predictions import load_clip_predictions

work, repo = Path(sys.argv[1]), Path(sys.argv[2])
est = fah.load('fah-h', mode='image', device='cuda', mesh='none', tips=True).method.est


def hands(img, boxes, right, K):
    out = est.process_image(img, boxes=np.array(boxes, np.float32), is_right=np.array(right), cam_int=np.array(K, np.float32))
    assert len(out) == len(boxes)
    return out


def project(x, K):
    h = x @ K.T
    return h[..., :2] / h[..., 2:]


for ref in sorted((work / 'sets').glob('*/*.npz')):
    src = work / 'preds/V' / ref.parent.name / ref.name
    out = work / 'preds/F' / ref.parent.name / ref.name
    if out.exists() or not src.exists():
        continue
    out.parent.mkdir(parents=True, exist_ok=True)
    with np.load(src) as z:
        v = {k: z[k] for k in z.files}
    with np.load(ref) as z:
        cap = cv2.VideoCapture(str(z['video']))
    xyz, valid = v['xyz'].copy(), v['valid'].copy(); t0 = time.time()
    for t in range(len(valid)):
        ok, img = cap.read(); assert ok, ref
        sides = np.flatnonzero(valid[t])
        if not len(sides):
            continue
        boxes = []
        for s in sides:
            p = project(v['xyz'][t, s], v['K']); lo, hi = p.min(0), p.max(0); pad = 0.15 * (hi - lo)
            boxes.append(np.r_[lo - pad, hi + pad])
        for s, o in zip(sides, hands(img, boxes, sides == 1, v['K'])):
            j = np.asarray(o['keypoints_3d_mano'], float)
            if np.isfinite(j).all() and (j[:, 2] > 0).all():          # otherwise ViDiHand2's joints stay
                xyz[t, s] = j
    cap.release()
    np.savez_compressed(out.with_suffix('.tmp.npz'), **dict(v, xyz=xyz))
    out.with_suffix('.tmp.npz').replace(out)
    print(ref.parent.name, ref.stem, len(valid), round(time.time() - t0, 1), flush=True)

# EHLE: 2D only. Boxes, sides and scores stay ViDiHand2's released ones; only the 21 image points change.
E_DIR = Path.cwd(); meta = load_metadata(str(E_DIR / 'data'))
release = next((E_DIR / 'runs/vidihand2').rglob('system.json')).parent
ids_file = work / 'ehle_ids.txt'                          # a different clip list (the fresh set)
ids = ids_file.read_text().split() if ids_file.exists() else [r['clip'] for r in csv.DictReader(open(repo / 'docs/replay/results/overlaps.csv'))]
for name in ('V', 'F', 'M'):
    (work / f'ehle/{name}').mkdir(parents=True, exist_ok=True)
    (work / f'ehle/{name}/system.json').write_text((release / 'system.json').read_text())
for cid in ids:
    if (work / f'ehle/M/{cid}.json').exists():
        continue
    clip = load_clip(str(E_DIR / 'data'), meta[cid])
    runs = {n: json.loads((release / f'{cid}.json').read_text()) for n in ('V', 'F', 'M')}
    index = {n: {int(f['frame']): f for f in d['left']} for n, d in runs.items()}
    c = json.loads((E_DIR / 'data/clips' / cid / 'calib.json').read_text())['left']
    K = [[c['fx'], 0, c['cx']], [0, c['fy'], c['cy']], [0, 0, 1]]
    cap = cv2.VideoCapture(str(E_DIR / 'data/clips' / cid / 'left.mp4'))
    wanted = set(clip.reviewed_frames)
    for frame in range(max(wanted) + 1):
        ok, img = cap.read(); assert ok, cid
        if frame not in wanted or frame not in index['V']:
            continue
        hs = index['V'][frame]['hands']
        use = [i for i, h in enumerate(hs) if h.get('kp2d') and h.get('side') and h.get('box')]
        if not use:
            continue
        got = hands(img, [hs[i]['box'] for i in use], [str(hs[i]['side'])[0].upper() == 'R' for i in use], K)
        for i, o in zip(use, got):
            a = np.array([p[:2] for p in hs[i]['kp2d']], float)
            b = np.asarray(o.get('keypoints_2d_mano', o['keypoints_2d']), float)
            index['F'][frame]['hands'][i]['kp2d'] = b.tolist()
            index['M'][frame]['hands'][i]['kp2d'] = ((a + b) / 2).tolist()
    cap.release()
    for n, d in runs.items():
        (work / f'ehle/{n}/{cid}.json').write_text(json.dumps(d))
    print('EHLE', cid, flush=True)
