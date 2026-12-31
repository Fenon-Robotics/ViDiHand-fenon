"""FAH-H reads the strongest hand hypotheses of every EHLE clip, once as a left and once as a right hand. No labels.

python ehle_read.py CLIP_LIST_FILE OUT_FOLDER FAH_DETECTIONS_FOLDER        (FAH's Python, from the EHLE checkout)
"""
import json, sys, time
from pathlib import Path
import cv2
import numpy as np
import fah
import ehle_fuse as F
from ehle.data import load_metadata

ids, out, det = Path(sys.argv[1]).read_text().split(), Path(sys.argv[2]), sys.argv[3]
MOST = 4
est = fah.load('fah-h', mode='image', device='cuda', mesh='none', tips=True).method.est
meta = load_metadata(str(F.E_DIR / 'data')); out.mkdir(parents=True, exist_ok=True)
for cid in ids:
    if (out / f'{cid}.npz').exists():
        continue
    t0 = time.time(); m = meta[cid]; size = (m['width'], m['height'])
    frames = json.loads((F.E_DIR / 'data/clips' / cid / 'labels.json').read_text())['reviewed_frames']     # only the frame list
    r = F.rows(cid, size, frames, [('fah_run', det)])
    support = r['s'].sum(1) * (r['s'] > 0).sum(1) ** .5
    c = json.loads((F.E_DIR / 'data/clips' / cid / 'calib.json').read_text())['left']
    K = np.array([[c['fx'], 0, c['cx']], [0, c['fy'], c['cy']], [0, 0, 1]], np.float32)
    n = len(r['t']); kp = np.full((n, 2, 21, 2), np.nan, np.float32); xyz = np.full((n, 2, 21, 3), np.nan, np.float32); q = np.zeros((n, 2, 2), np.float32)
    cap = cv2.VideoCapture(str(F.E_DIR / 'data/clips' / cid / 'left.mp4')); at = {f: t for t, f in enumerate(frames)}
    for f in range(max(frames) + 1):
        ok, img = cap.read(); assert ok, cid
        if f not in at:
            continue
        h = np.flatnonzero(r['t'] == at[f]); h = h[np.argsort(-support[h])][:MOST]
        if not len(h):
            continue
        b = r['box'][h]; pad = .07 * np.tile(b[:, 2:] - b[:, :2], 2) * [-1, -1, 1, 1]
        res = est.process_image(img, boxes=np.repeat(b + pad, 2, 0).astype(np.float32), is_right=np.tile([False, True], len(h)), cam_int=K)
        for a, o in enumerate(res):
            i, s = h[a // 2], a % 2
            kp[i, s] = o.get('keypoints_2d_mano', o['keypoints_2d']); xyz[i, s] = o['keypoints_3d_mano']
            q[i, s] = o.get('presence', 1), o.get('side_score', 1)
    cap.release()
    np.savez_compressed(out / f'{cid}.npz', kp=kp, xyz=xyz, q=q, box=r['box'], t=r['t'])
    print(cid, n, round(time.time() - t0, 1), flush=True)
