"""When another hand touches the wearer's, pick the box that looks most like the wearer's hand did before. Never deletes a box.

Appearance comes from the features egodex_trial/ehle_arm.py saved (every 5th frame, FAH detector boxes; non-commercial detector):
384 numbers for the look of the crop and 9 for the arm outline. Only past frames are used. Settings are chosen on half the
sessions and reported on the other half, with follow.py's scoring. Run from the EHLE checkout: python look.py OUT.json"""
import collections, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import follow as F
from ehle.data import load_clip, load_metadata
from ehle.predictions import load_clip_predictions

DATA = Path(__file__).resolve().parents[1] / 'egodex_trial/data'
CLIP = [None]

def unit(x):
    return x / max(np.linalg.norm(x), 1e-9)

def load_features(cid):
    """Per frame: detector boxes, and for each its (look, arm) vector from the latest sampled frame at most 4 back, or None."""
    z, e = np.load(DATA / f'ehle_detections/{cid}.npz'), np.load(DATA / f'ehle_arm_features/{cid}.npz')
    boxes = np.split(z['boxes'].astype(float), np.cumsum(z['count'])[:-1])
    sampled = collections.defaultdict(dict)
    for (t, k), v in zip(e['at'], e['emb']):
        sampled[int(t)][int(k)] = (unit(v[:384]), unit(v[384:]))
    feats = []
    for t, bs in enumerate(boxes):
        s = t - t % 5
        row = []
        for b in bs:
            near = [(F.overlap(b, boxes[s][k]), k) for k in sampled.get(s, {})]
            best = max(near, default=(0, None))
            row.append(sampled[s][best[1]] if best[0] >= 0.3 else None)
        feats.append(row)
    return boxes, feats

def similarity(template, v, arm):
    return (template[0] @ v[0] + arm * (template[1] @ v[1])) / (1 + arm)

def touching(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])

def look(vidi, donor, n_frames, setting, name):
    boxes, feats = CACHE[CLIP[0]]
    template, out = {}, {}
    for f in range(n_frames):
        v = F.boxes('vidihand2', vidi, f)
        chosen = {}
        for b, side in v:
            chosen.setdefault(side, b)
        dets = list(zip(boxes[f], feats[f])) if f < len(boxes) else []
        for side in sorted(s for s in chosen if s is not None):
            own = chosen[side]
            mine = max(range(len(dets)), key=lambda k: F.overlap(own, dets[k][0]), default=None)
            if mine is None or F.overlap(own, dets[mine][0]) < 0.3:
                continue
            others = [k for k in range(len(dets)) if k != mine and F.overlap(dets[mine][0], dets[k][0]) < 0.7
                      and touching(own, dets[k][0])]
            vec = dets[mine][1]
            if not others:                                      # alone: remember what it looks like
                # 'clear': only while every hand the detector sees is one ViDiHand2 also outputs, so no third hand can slip in
                clear = setting.get('learn') != 'clear' or all(any(F.overlap(d, b) >= 0.3 for b in chosen.values()) for d, _ in dets)
                if vec is not None and clear:
                    old = template.get(side)
                    template[side] = vec if old is None else tuple(unit(0.9 * o + 0.1 * x) for o, x in zip(old, vec))
                continue
            if side not in template or vec is None:
                continue
            used = [b for s, b in chosen.items() if s != side]
            cands = [(similarity(template[side], dets[k][1], setting['arm']), k) for k in others
                     if dets[k][1] is not None and all(F.overlap(dets[k][0], u) < 0.5 for u in used)]
            if cands:
                score, k = max(cands)
                if score > similarity(template[side], vec, setting['arm']) + setting['margin']:
                    chosen[side] = dets[k][0]
        out[f] = [(b, s) for s, b in chosen.items()]
    return out

CACHE = {}
_one = F.one
def one(meta):
    CLIP[0] = meta['clip_id']
    CACHE.clear()
    CACHE[CLIP[0]] = load_features(CLIP[0])
    return _one(meta)

def pairs(rows, meta, arm, learn='alone'):
    """On missed frames of failed events: does the box on the wearer look more like the template than ViDiHand2's wrong box?"""
    count = collections.Counter()
    for row in rows:
        cid = row['clip']
        clip, (boxes, feats) = load_clip('data', meta[cid]), load_features(cid)
        vidi = (load_clip_predictions(F.DIR['vidihand2'], cid) or {}).get('left', {})
        at = {clip.reviewed_frames[i]: rs for i, rs in enumerate(clip.refs['left'])}
        template = None
        for f in range(meta[cid]['n_frames']):
            own = [b for b, s in F.boxes('vidihand2', vidi, f) if s == row['side']]
            if not own or f >= len(boxes) or not len(boxes[f]):
                continue
            mine = max(range(len(boxes[f])), key=lambda k: F.overlap(own[0], boxes[f][k]))
            vec = feats[f][mine]
            alone = not any(k != mine and F.overlap(boxes[f][mine], b) < 0.7 and touching(own[0], b) for k, b in enumerate(boxes[f]))
            every = [b for b, _ in F.boxes('vidihand2', vidi, f)]
            if learn == 'clear':
                alone = alone and all(any(F.overlap(d, b) >= 0.3 for b in every) for d in boxes[f])
            if alone and vec is not None and F.overlap(own[0], boxes[f][mine]) >= 0.3:
                template = vec if template is None else tuple(unit(0.9 * o + 0.1 * x) for o, x in zip(template, vec))
            for r in at.get(f, []):
                if r.role != 'W' or r.side != row['side'] or r.box is None or template is None:
                    continue
                iou = [F.overlap(clip.scoring.box(list(b), clip_to_area=True) or [0, 0, 0, 0], r.box) for b in boxes[f]]
                if F.overlap(clip.scoring.box(list(own[0]), clip_to_area=True) or [0, 0, 0, 0], r.box) >= 0.5 or max(iou) < 0.5:
                    continue
                right = int(np.argmax(iou))
                if right != mine and vec is not None and feats[f][right] is not None:
                    count['pairs'] += 1
                    count['right one looks more like the wearer'] += bool(similarity(template, feats[f][right], arm) > similarity(template, vec, arm))
    return dict(count)

F.follow = look
F.GRID = [None] + [dict(donor='hamer', margin=m, arm=a, learn=l) for l in ('alone', 'clear') for m in (0.0, 0.05, 0.15) for a in (0.0, 0.5, 2.0)]

if __name__ == '__main__':
    meta = load_metadata('data')
    failed = [r for r in json.loads((Path(__file__).resolve().parent / 'results/overlap.json').read_text())['rows'] if r['outcome'] != 'kept']
    looks = {f'memory {l}, arm weight {a}': pairs(failed, meta, a, l) for l in ('alone', 'clear') for a in (0.0, 0.5, 2.0)}
    print(json.dumps(looks), flush=True)
    with Pool(8) as pool:
        res = pool.map(one, list(meta.values()), chunksize=8)
    order = sorted({r[0] for r in res})
    dev = [r for r in res if r[0] in set(order[::2])]
    held = [r for r in res if r[0] not in set(order[::2])]
    base = F.summary(dev, 0)
    table = [F.summary(dev, k) for k in range(len(F.GRID))]
    ok = [k for k in range(1, len(F.GRID)) if table[k]['wearer_found_pct'] >= base['wearer_found_pct'] - 0.5]
    best = max(ok, key=lambda k: (table[k]['kept'], table[k]['wearer_found_pct']), default=0)
    out = dict(chosen=F.GRID[best], can_looks_tell=looks,
               choosing=dict(vidihand2=base, chosen=table[best], grid=[dict(setting=g, **t) for g, t in zip(F.GRID, table)]),
               reporting=dict(vidihand2=F.summary(held, 0), chosen=F.summary(held, best)),
               all=dict(vidihand2=F.summary(res, 0), chosen=F.summary(res, best)))
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ('chosen', 'choosing', 'reporting', 'all') if k != 'choosing'}, indent=1))
    for g, t in zip(F.GRID, table):
        print(g, t['kept'], t['taken'], t['lost'], t['wearer_found_pct'])
