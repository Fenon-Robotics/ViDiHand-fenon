"""The combined tracker's head-camera 2D half (EHLE). See ehle_fuse.py for the method.

python ehle_combined.py train  CLIP_LIST READS FAH_DETECTIONS WEIGHTS        fits on the listed clips (the 69 development clips)
python ehle_combined.py run    CLIP_LIST READS FAH_DETECTIONS WEIGHTS OUT    writes one EHLE prediction file per clip, no labels used

ViDiHand-fenon's Python, from the EHLE checkout. READS comes from ehle_read.py, FAH_DETECTIONS from run_d.py (ehle/D).
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import torch
import ehle_fuse as F
from ehle.data import load_metadata

SWAP = np.array([0, 2, 1, 3]); NAMES = F.NAMES + ['fah_run', 'read']; N = len(NAMES) - 1
SYSTEM = dict(name='fenon-combined', score_threshold=.02, box_source='fused boxes of 13 readers, network-corrected',
              outputs=dict(score=True, side=True, owner='wearer_only', track_id=True, kp2d=True))


def views(cid, m, reads, det):
    """The clip and its mirror image, with FAH-H's reads."""
    frames = json.loads((F.E_DIR / 'data/clips' / cid / 'labels.json').read_text())['reviewed_frames']         # only the frame list
    size = np.array((m['width'], m['height'])); r = F.rows(cid, size, frames, [('fah_run', det)])
    with np.load(Path(reads) / f'{cid}.npz') as z:
        z = {k: z[k] for k in z.files}
    return F.with_reads(r, z, size), F.with_reads(F.mirror(r, size, N), F.mirror_reads(z, size), size), r, size, frames


def second(x, p, r):
    return np.concatenate([x, p, F.context(r, p)], 1)


def fit_all(data, groups, seeds=5):
    """data: list of (clip views with y, g, use, size); groups: recording session of each. Returns the three networks."""
    cat = lambda k, d=data: np.concatenate([a[k] for a in d]); use = cat('use'); ses = sorted(set(groups)); inner = [None] * len(data)
    for h in (set(ses[i::3]) for i in range(3)):                 # stage 2 must see honest stage-1 outputs
        rest = [a for a, g in zip(data, groups) if g not in h]; u = cat('use', rest)
        net = [F.fit(cat('x', rest)[u], cat('y', rest)[u], np.ones(u.sum()), 0, 8)]
        for i, g in enumerate(groups):
            if g in h:
                inner[i] = F.prob(net, data[i]['x'])
    y = cat('y')[use]; one = np.ones(use.sum())
    s1 = [F.fit(cat('x')[use], y, one, s, 8) for s in range(seeds)]
    x2 = np.concatenate([second(a['x'], p, a) for a, p in zip(data, inner)])[use]
    s2 = [F.fit(x2, y, one, s, 8) for s in range(seeds)]
    shift, weight = F.box_fit(cat('mem'), cat('g'), cat('s')); bx, bb, bg = [], [], []
    for a in data:
        if len(a['x']):
            b = F.fuse_boxes(a, shift, weight, a['size']); k = np.isfinite(a['g'][:, 0]); bx.append(F.box_inputs(a, b)[k]); bb.append(b[k]); bg.append(a['g'][k])
    s3 = [F.fit_boxes(*(np.concatenate(v) for v in (bx, bb, bg)), s) for s in range(seeds)]
    return dict(s1=s1, s2=s2, s3=s3, shift=shift, weight=weight)


def predict(net, r, size):
    if not len(r['x']):
        return np.zeros((0, 4)), np.zeros((0, 4))
    a = F.prob(net['s1'], r['x']); b = F.prob(net['s2'], second(r['x'], a, r))
    return (a + b) / 2, F.apply_boxes(net['s3'], r, F.fuse_boxes(r, net['shift'], net['weight'], size), size)


def both_views(net, r, m, size):
    (p, b), (q, c) = predict(net, r, size), predict(net, m, size); W = size[0]
    return (p + q[:, SWAP]) / 2, (b + np.stack([W - c[:, 2], c[:, 1], W - c[:, 0], c[:, 3]], -1)) / 2


def save(net, path):
    torch.save(dict({k: [n.state_dict() for n in net[k]] for k in ('s1', 's2', 's3')}, shift=torch.as_tensor(net['shift']),
                    weight=torch.as_tensor(net['weight']), names=NAMES), path)


def load(path):
    d = torch.load(path, weights_only=True); assert d['names'] == NAMES; net = dict(shift=d['shift'].numpy(), weight=d['weight'].numpy())
    for k, cls in (('s1', F.Net), ('s2', F.Net), ('s3', F.BoxNet)):
        net[k] = []
        for s in d[k]:
            n = cls(len(s['m'])); n.load_state_dict(s); net[k].append(n.eval())
    return net


def labelled(a):
    cid, m, reads, det = a; r, w, raw, size, _ = views(cid, m, reads, det); y, g, use = F.labels(cid, m, raw)
    gm = np.stack([size[0] - g[:, 2], g[:, 1], size[0] - g[:, 0], g[:, 3]], -1).astype(np.float32)
    slim = lambda d: {k: v for k, v in d.items() if k not in ('kp', 'kpm', 'seen')}
    return dict(slim(r), y=y, g=g, use=use, size=size), dict(slim(w), y=SWAP[y], g=gm, use=use, size=size)


def one(a):
    cid, m, reads, det, weights, out = a; torch.set_num_threads(1); net = load(weights)
    r, w, _, size, frames = views(cid, m, reads, det); p, b = both_views(net, r, w, size)
    Path(out, f'{cid}.json').write_text(json.dumps(dict(clip_id=cid, left=F.finish(r, p, b, frames, NAMES))))


if __name__ == '__main__':
    what, ids, reads, det, weights = sys.argv[1], Path(sys.argv[2]).read_text().split(), *sys.argv[3:6]
    meta = load_metadata(str(F.E_DIR / 'data'))
    with ProcessPoolExecutor(12) as ex:
        if what == 'train':
            got = list(ex.map(labelled, [(c, meta[c], reads, det) for c in ids])); torch.set_num_threads(8)
            save(fit_all([v for g in got for v in g], [meta[c]['session'] for c in ids for _ in range(2)]), weights)
        else:
            out = Path(sys.argv[6]); out.mkdir(parents=True, exist_ok=True); (out / 'system.json').write_text(json.dumps(SYSTEM))
            list(ex.map(one, [(c, meta[c], reads, det, weights, str(out)) for c in ids]))
    print(what, len(ids), 'clips')
