"""FAH-H vs other models' finger points inside ViDiHand2's boxes, same hands, on a random sample of labelled EHLE frames. CPU only."""
import collections, json, random, sys, time
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from ehle.data import load_clip, load_metadata
from ehle.matching import iou_matrix
from ehle.predictions import load_clip_predictions
import fah

E = (Path.home() / 'fenon/EHLE'); R = str(E / 'data')
runs = {n: str(next((E / 'runs' / n).rglob('system.json')).parent) for n in ('vidihand2', 'hamer', 'wilor')}
meta = load_metadata(R)
model = fah.load('fah-h', mode='image', device='cpu', mesh='none', tips=True)
est = model.method.est
hits, total, n_hands, clips, t0 = collections.Counter(), collections.Counter(), 0, 0, time.time()
ids = sorted(meta); random.Random(7).shuffle(ids)
records = []
for cid in ids:
    if n_hands >= int(sys.argv[2]):
        break
    clip = load_clip(R, meta[cid])
    idx = [i for i, refs in enumerate(clip.refs['left']) if any(r.role == 'W' and r.kp2d is not None for r in refs)]
    if not idx:
        continue
    i = random.Random(cid).choice(idx); frame = clip.reviewed_frames[i]; refs = [r for r in clip.refs['left'][i] if r.role in 'WO']
    preds = {n: (load_clip_predictions(d, cid) or {}).get('left', {}).get(frame, []) for n, d in runs.items()}
    def match(hands):
        hs = [(clip.scoring.box(h['box'], clip_to_area=True), h) for h in hands]
        hs = [x for x in hs if x[0] is not None]
        iou = iou_matrix([b for b, _ in hs], [r.box for r in refs])
        if not iou.size:
            return {}
        a, b = linear_sum_assignment(np.where(iou >= 0.5, 1 - iou, 1e6))
        return {t: hs[p][1] for p, t in zip(a, b) if iou[p, t] >= 0.5}
    found = {n: match(h) for n, h in preds.items()}
    want = [(t, h) for t, h in found['vidihand2'].items() if refs[t].role == 'W' and refs[t].kp2d is not None and h['side'] and h['kp2d']]
    if not want:
        continue
    cap = cv2.VideoCapture(str(Path(R) / 'clips' / cid / 'left.mp4')); cap.set(cv2.CAP_PROP_POS_FRAMES, frame); ok, img = cap.read(); cap.release()
    assert ok, cid
    c = json.loads((Path(R) / 'clips' / cid / 'calib.json').read_text())['left']
    K = np.array([[c['fx'], 0, c['cx']], [0, c['fy'], c['cy']], [0, 0, 1]], np.float32)
    out = est.process_image(img, boxes=np.array([h['box'] for _, h in want], np.float32), is_right=np.array([h['side'] == 'R' for _, h in want]), cam_int=K)
    assert len(out) == len(want)
    clips += 1
    for (t, h), o in zip(want, out):
        ref = refs[t]
        gt = np.array([[p[0], p[1]] if p is not None else [np.nan, np.nan] for p in ref.kp2d], float)
        good = np.isfinite(gt).all(1); tol = 0.1 * max(ref.box[2] - ref.box[0], ref.box[3] - ref.box[1])
        got = {'ViDiHand2': h['kp2d'], 'FAH-H': o.get('keypoints_2d_mano', o['keypoints_2d'])}
        for n, label in (('hamer', 'HaMeR'), ('wilor', 'WiLoR')):
            d = found[n].get(t)
            got[label] = d['kp2d'] if d and d.get('kp2d') else h['kp2d']      # same fallback as fuse.py
            total[label + ' own_hands'] += int(d is not None)
        n_hands += 1
        rec = dict(clip=cid, size=max(h['box'][2] - h['box'][0], h['box'][3] - h['box'][1]) / img.shape[1],
                   hamer=found['hamer'].get(t) is not None, joints=int(good.sum()), hit={})
        records.append(rec)
        for label, kp in got.items():
            q = np.array([clip.scoring.point(p[0], p[1]) for p in kp], float)
            hit = np.linalg.norm(q - gt, axis=1) <= tol
            tips = np.isin(np.arange(21), [4, 8, 12, 16, 20]) & good
            rec['hit'][label] = int(hit[good].sum())
            hits[label] += int(hit[good].sum()); total[label] += int(good.sum())
            hits[label + ' tips'] += int(hit[tips].sum()); total[label + ' tips'] += int(tips.sum())
    if clips % 10 == 0 or n_hands >= int(sys.argv[2]):
        def share(rs, label):
            return round(100 * sum(r['hit'][label] for r in rs) / max(sum(r['joints'] for r in rs), 1), 1)
        order = sorted(records, key=lambda r: r['size']); k = len(order) // 3
        groups = dict(small=order[:k], middle=order[k:2 * k], large=order[2 * k:], hamer_found=[r for r in records if r['hamer']])
        by = {g: dict(hands=len(rs), max_size=round(max((r['size'] for r in rs), default=0), 3),
                      **{n: share(rs, n) for n in ('ViDiHand2', 'FAH-H', 'HaMeR')}) for g, rs in groups.items()}
        rep = dict(by_group=by, clips=clips, hands=n_hands, minutes=round((time.time() - t0) / 60, 1),
                   hands_hamer_found=total['HaMeR own_hands'], hands_wilor_found=total['WiLoR own_hands'],
                   pct_correct={k: round(100 * hits[k] / total[k], 1) for k in hits})
        Path(sys.argv[1]).write_text(json.dumps(rep, indent=1)); print(json.dumps(rep), flush=True)
