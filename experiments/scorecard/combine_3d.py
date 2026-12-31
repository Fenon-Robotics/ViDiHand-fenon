"""The combined tracker's 3D half: FenHands' candidate model decides which hands exist, their side, depth and score; the finger pose
is moved 15 % toward the average of seven FAH-H reads of the same hand (reread.py: three crop sizes, four camera
rolls), on studio-type narrow cameras only.

python combine_3d.py WORK READS OUT_SETUP        No labels are read.
"""
import sys
from pathlib import Path
import numpy as np

SHARE, VIEWS = .15, 7


def align(ref, x):
    """x moved onto ref by the best similarity transform over joints 2-20 (the scored ones)."""
    a, b = ref[:, 2:].mean(1, keepdims=True), x[:, 2:].mean(1, keepdims=True); A, B = ref - a, x - b
    u, s, vh = np.linalg.svd(B[:, 2:].transpose(0, 2, 1) @ A[:, 2:]); d = np.ones_like(s); d[:, -1] = np.sign(np.linalg.det(u @ vh))
    k = (s * d).sum(1) / np.maximum((B[:, 2:] ** 2).sum((1, 2)), 1e-12)
    return (B @ ((u * d[:, None]) @ vh)) * k[:, None, None] + a


def blend(xyz, valid, reads):
    out = xyz.astype(float).copy(); m = valid & np.isfinite(reads[..., :VIEWS, :, :]).all((2, 3, 4)); ref = out[m]
    if len(ref):
        r = reads[m].astype(float); views = np.stack([align(ref, r[:, v]) for v in range(VIEWS)]); mid = np.median(views, 0)
        size = np.linalg.norm(ref[:, 9] - ref[:, 0], axis=-1)[:, None, None]
        w = np.exp(-(np.linalg.norm(views - mid, axis=-1, keepdims=True) / (.12 * size)) ** 2 / 2)      # a read far from the others counts less
        new = (1 - SHARE) * ref + SHARE * (views * w).sum(0) / w.sum(0).clip(1e-6)
        out[m] = np.where((new[..., 2] > .01).all(-1)[:, None, None], new, ref)
    return out


if __name__ == '__main__':
    work, reads, name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    for f in sorted((work / 'preds/H').glob('*/*.npz')):
        with np.load(f) as z:
            p = {k: z[k] for k in z.files}
        r = reads / f.parent.name / f.name
        if r.exists():
            with np.load(r) as z:
                p['xyz'] = blend(p['xyz'], p['valid'], z['xyz'])
        else:
            assert p['K'][1, 1] < p['size'][1], f'extra reads missing for {f}'          # wide lens: FenHands' pose is kept
        o = work / f'preds/{name}' / f.parent.name / f.name; o.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(o, **p)
