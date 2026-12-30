"""look.py, but the memory of each wearer hand comes from every clip of the recording session instead of the current clip's past.

Offline only: it uses later frames and other clips. No labels build the memory. Samples that look least like the rest are dropped,
so a few frames of another person's hand are outvoted. Settings are chosen on half the sessions and reported on the other half,
with follow.py's scoring. Run from the EHLE checkout: python session_look.py OUT.json"""
import collections, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import look as L, follow as F
from ehle.data import load_clip, load_metadata
from ehle.predictions import load_clip_predictions

LEARN = ('alone', 'clear')       # which samples go in: see look.py
TRIM = (0.0, 0.3, 0.6)           # share of least typical samples dropped
MEMORY = {}                      # (session, side, learn, trim) -> (look, arm); filled before the second pool forks

def samples(meta):
    """Feature vectors of ViDiHand2's boxes with no other hand touching them, on the frames that have features."""
    cid = meta['clip_id']
    boxes, feats = L.load_features(cid)
    vidi = (load_clip_predictions(F.DIR['vidihand2'], cid) or {}).get('left', {})
    out = collections.defaultdict(list)
    for f in range(0, min(meta['n_frames'], len(boxes)), 5):
        chosen = {}
        for b, side in F.boxes('vidihand2', vidi, f):
            chosen.setdefault(side, b)
        for side, own in chosen.items():
            if side is None or not len(boxes[f]):
                continue
            mine = max(range(len(boxes[f])), key=lambda k: F.overlap(own, boxes[f][k]))
            vec = feats[f][mine]
            if vec is None or F.overlap(own, boxes[f][mine]) < 0.3:
                continue
            if any(k != mine and F.overlap(boxes[f][mine], b) < 0.7 and L.touching(own, b) for k, b in enumerate(boxes[f])):
                continue
            out[side, 'alone'].append(vec)
            if all(any(F.overlap(d, b) >= 0.3 for b in chosen.values()) for d in boxes[f]):
                out[side, 'clear'].append(vec)
    return meta['session'], dict(out)

def typical(vecs, trim):
    """Mean of the samples closest to the mean, re-estimated a few times."""
    looks, arms = (np.stack([v[i] for v in vecs]) for i in (0, 1))
    keep = np.arange(len(vecs))
    for _ in range(3 if trim else 0):
        centre = L.unit(looks[keep].mean(0))
        keep = np.argsort(-(looks @ centre))[:max(1, int(round(len(vecs) * (1 - trim))))]
    return L.unit(looks[keep].mean(0)), L.unit(arms[keep].mean(0))

def pick(vidi, donor, n_frames, setting, name):
    cid = L.CLIP[0]
    boxes, feats = L.CACHE[cid]
    session, out = META[cid]['session'], {}
    for f in range(n_frames):
        chosen = {}
        for b, side in F.boxes('vidihand2', vidi, f):
            chosen.setdefault(side, b)
        dets = list(zip(boxes[f], feats[f])) if f < len(boxes) else []
        for side in sorted(s for s in chosen if s is not None):
            own = chosen[side]
            mine = max(range(len(dets)), key=lambda k: F.overlap(own, dets[k][0]), default=None)
            template = MEMORY.get((session, side, setting['learn'], setting['trim']))
            if template is None or mine is None or F.overlap(own, dets[mine][0]) < 0.3 or dets[mine][1] is None:
                continue
            used = [b for s, b in chosen.items() if s != side]
            cands = [(L.similarity(template, dets[k][1], setting['arm']), k) for k in range(len(dets))
                     if k != mine and F.overlap(dets[mine][0], dets[k][0]) < 0.7 and L.touching(own, dets[k][0])
                     and dets[k][1] is not None and all(F.overlap(dets[k][0], u) < 0.5 for u in used)]
            if cands:
                score, k = max(cands)
                if score > L.similarity(template, dets[mine][1], setting['arm']) + setting['margin']:
                    chosen[side] = dets[k][0]
        out[f] = [(b, s) for s, b in chosen.items()]
    return out

def pairs(rows, learn, trim, arm):
    """On missed frames of failed events: does the box on the wearer look more like the memory than ViDiHand2's wrong box?
    Labels only score the answer."""
    count = collections.Counter()
    for row in rows:
        cid = row['clip']
        template = MEMORY.get((META[cid]['session'], row['side'], learn, trim))
        if template is None:
            continue
        clip, (boxes, feats) = load_clip('data', META[cid]), L.load_features(cid)
        vidi = (load_clip_predictions(F.DIR['vidihand2'], cid) or {}).get('left', {})
        for i, refs in enumerate(clip.refs['left']):
            f = clip.reviewed_frames[i]
            own = [b for b, s in F.boxes('vidihand2', vidi, f) if s == row['side']]
            if not own or f >= len(boxes) or not len(boxes[f]):
                continue
            mine = max(range(len(boxes[f])), key=lambda k: F.overlap(own[0], boxes[f][k]))
            for r in refs:
                if r.role != 'W' or r.side != row['side'] or r.box is None:
                    continue
                iou = [F.overlap(clip.scoring.box(list(b), clip_to_area=True) or [0, 0, 0, 0], r.box) for b in boxes[f]]
                if F.overlap(clip.scoring.box(list(own[0]), clip_to_area=True) or [0, 0, 0, 0], r.box) >= 0.5 or max(iou) < 0.5:
                    continue
                right = int(np.argmax(iou))
                if right != mine and feats[f][mine] is not None and feats[f][right] is not None:
                    count['pairs'] += 1
                    count['right one looks more like the wearer'] += bool(
                        L.similarity(template, feats[f][right], arm) > L.similarity(template, feats[f][mine], arm))
    return dict(count)

F.follow = pick
F.GRID = [None] + [dict(donor='hamer', margin=m, arm=a, learn=l, trim=t)
                   for l in LEARN for t in TRIM for m in (0.0, 0.05, 0.15) for a in (0.0, 0.5, 2.0)]
META = load_metadata('data')

if __name__ == '__main__':
    pooled = collections.defaultdict(list)
    with Pool(8) as pool:
        for session, found in pool.map(samples, list(META.values()), chunksize=8):
            for (side, learn), vecs in found.items():
                pooled[session, side, learn] += vecs
    for (session, side, learn), vecs in pooled.items():
        for trim in TRIM:
            MEMORY[session, side, learn, trim] = typical(vecs, trim)
    sizes = [len(v) for v in pooled.values()]
    failed = [r for r in json.loads((Path(__file__).resolve().parent / 'results/overlap.json').read_text())['rows'] if r['outcome'] != 'kept']
    looks = {f'{l}, trim {t}, arm weight {a}': pairs(failed, l, t, a) for l in LEARN for t in TRIM for a in (0.0, 0.5, 2.0)}
    print(json.dumps(dict(memories=len(sizes), median_samples=int(np.median(sizes)), can_looks_tell=looks)), flush=True)
    with Pool(8) as pool:
        res = pool.map(L.one, list(META.values()), chunksize=8)
    order = sorted({r[0] for r in res})
    dev = [r for r in res if r[0] in set(order[::2])]
    held = [r for r in res if r[0] not in set(order[::2])]
    base = F.summary(dev, 0)
    table = [F.summary(dev, k) for k in range(len(F.GRID))]
    ok = [k for k in range(1, len(F.GRID)) if table[k]['wearer_found_pct'] >= base['wearer_found_pct'] - 0.5]
    best = max(ok, key=lambda k: (table[k]['kept'], table[k]['wearer_found_pct']), default=0)
    out = dict(chosen=F.GRID[best], memories=len(sizes), median_samples=int(np.median(sizes)), can_looks_tell=looks,
               choosing=dict(vidihand2=base, chosen=table[best], grid=[dict(setting=g, **t) for g, t in zip(F.GRID, table)]),
               reporting=dict(vidihand2=F.summary(held, 0), chosen=F.summary(held, best)),
               all=dict(vidihand2=F.summary(res, 0), chosen=F.summary(res, best)))
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ('chosen', 'reporting', 'all')}, indent=1))
    print('choosing', base['kept'], '->', table[best]['kept'], 'of', base['events'])
