"""Test-time views: FAH reads each tracked hand again from several crop sizes and camera rolls.

python reread.py WORK SOURCE_SETUP OUT_FOLDER DATASET_GLOB MODEL(fah|fah-h)   (FAH's Python). No labels are read.
"""
import sys, time
from pathlib import Path
import cv2
import numpy as np
import fah

work, src, out, sets, name = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4], sys.argv[5]
VIEWS = [(0, 1.0), (0, 1.25), (0, 1.6), (25, 1.15), (-25, 1.15), (90, 1.15), (-90, 1.15)]      # roll in degrees, crop scale
# Only for cameras whose vertical focal length is at least the image height (vertical view under 53 degrees: studio cameras).


def project(x, K):
    h = x @ K.T
    return h[..., :2] / h[..., 2:]


if __name__ == '__main__':
    est = fah.load(name, mode='image', device='cuda', mesh='none', tips=True).method.est
    for ref in sorted((work / 'sets').glob(sets)):
        o = out / ref.parent.name / ref.name
        if o.exists():
            continue
        o.parent.mkdir(parents=True, exist_ok=True); t0 = time.time()
        with np.load(ref) as z:                              # camera and video only
            K, video, z_size = z['K'].astype(float), str(z['video']), z['size']
        with np.load(work / f'preds/{src}' / ref.parent.name / ref.name) as z:
            xyz, valid = z['xyz'].astype(float), z['valid']
        if K[1, 1] < z_size[1]:                             # wide head-camera lens: extra reads made HOT3D worse, FenHands' pose stays
            continue
        got = np.full((*valid.shape, len(VIEWS), 21, 3), np.nan, np.float32); q = np.zeros((*valid.shape, len(VIEWS), 2), np.float32)
        cap = cv2.VideoCapture(video)
        for t in range(len(valid)):
            ok, img = cap.read(); assert ok, ref
            s = np.flatnonzero(valid[t])
            if not len(s):
                continue
            H, W = img.shape[:2]
            for v, (deg, scale) in enumerate(VIEWS):
                a = np.deg2rad(deg); R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
                uv = project(xyz[t, s] @ R.T, K); lo, hi = uv.min(1), uv.max(1); c = (lo + hi) / 2; h = np.maximum((hi - lo) / 2 * 1.15 * scale, 8)
                im, off = img, np.zeros(2)
                if deg:                                      # exact camera roll about the optical axis, on a canvas that holds the hands
                    o0 = np.floor((c - 2.5 * h).min(0)); size = np.ceil((c + 2.5 * h).max(0) - o0).astype(int).clip(32, 2600)
                    off = o0; T = np.array([[1, 0, -o0[0]], [0, 1, -o0[1]], [0, 0, 1.0]])
                    im = cv2.warpPerspective(img, T @ K @ R @ np.linalg.inv(K), tuple(int(x) for x in size), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
                Kv = K.copy(); Kv[:2, 2] -= off
                box = np.concatenate([c - h - off, c + h - off], 1).astype(np.float32)
                for i, r in zip(s, est.process_image(im, boxes=box, is_right=s == 1, cam_int=Kv.astype(np.float32))):
                    got[t, i, v] = np.asarray(r['keypoints_3d_mano']) @ R
                    q[t, i, v] = r.get('presence', 1), r.get('side_score', 1)
        cap.release()
        np.savez_compressed(o, xyz=got, q=q); print(ref.parent.name, ref.stem, round(time.time() - t0, 1), flush=True)
