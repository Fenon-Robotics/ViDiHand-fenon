"""Follow each wearer hand: keep ViDiHand2's box while it continues the hand's path; when it jumps, take another model's box that does.
Causal (uses past frames only). Settings chosen on half the sessions, reported on the other half. Left view."""
import collections, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from ehle.data import load_clip, load_metadata
from ehle.matching import iou_matrix
from ehle.predictions import load_clip_predictions, load_system
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'egodex_trial'))
from ehle_wearer import covered, AFTER_S, COVER

DIR = {n: str(next(Path('runs', n).rglob('system.json')).parent) for n in ('vidihand2', 'hamer', 'wilor')}
THR = {n: load_system(d)['score_threshold'] for n, d in DIR.items()}
LOG = None
GRID = [None] + [dict(donor=d, gate=g, memory=m) for d in ('hamer', 'wilor') for g in (0.4, 0.8, 1.5) for m in (5, 15, 45)]

def boxes(name, preds, f):
    t = THR[name]
    return [(np.array(h['box'], float), h['side']) for h in preds.get(f, []) if t is None or h['score'] is None or h['score'] >= t]

def overlap(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    i = max(w, 0) * max(h, 0)
    return i / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i, 1e-9)

def follow(vidi, donor, n_frames, setting, preds_donor_name):
    state, out = {}, {}
    for f in range(n_frames):
        v, d = boxes('vidihand2', vidi, f), boxes(preds_donor_name, donor, f)
        chosen = {}
        for side in sorted({'L', 'R'}):
            own = [b for b, s in v if s == side]
            st = state.get(side)
            if st is not None and f - st[2] > setting['memory']:
                st = state.pop(side) and None
            if st is None:
                if own:
                    chosen[side] = own[0]
                    state[side] = (own[0], np.zeros(2), f)
                continue
            last, vel, seen = st
            centre = (last[:2] + last[2:]) / 2 + vel * min(f - seen, 5)
            diag = max(np.hypot(*(last[2:] - last[:2])), 1.0)
            def cost(b):
                size = max(np.hypot(*(b[2:] - b[:2])), 1.0)
                return np.hypot(*((b[:2] + b[2:]) / 2 - centre)) / diag + abs(np.log(size / diag))
            other = [chosen[s] for s in chosen if s != side]
            pick = own[0] if own and cost(own[0]) <= setting['gate'] else None
            if LOG is not None: LOG[(f, side)] = dict(own_cost=cost(own[0]) if own else None, donor=[(b, cost(b)) for b, _ in d], other=other)
            if pick is None:
                cands = [b for b, _ in d + v if cost(b) <= setting['gate'] and all(overlap(b, o) < 0.5 for o in other)]
                pick = min(cands, key=cost) if cands else None
            if pick is None:
                if own:
                    chosen[side] = own[0]          # nothing continues the path: trust ViDiHand2, keep the old path until it expires
                continue
            chosen[side] = pick
            step = ((pick[:2] + pick[2:]) - (last[:2] + last[2:])) / 2 / (f - seen)
            state[side] = (pick, 0.5 * vel + 0.5 * step, f)
        out[f] = [(b, s) for s, b in chosen.items()]
    return out

def one(meta):
    clip = load_clip('data', meta)
    fr, fps = clip.reviewed_frames, meta['fps']
    raw = {n: (load_clip_predictions(d, clip.clip_id) or {}).get('left', {}) for n, d in DIR.items()}
    refs = clip.refs['left']
    tracks, others = {}, []
    for i, rs in enumerate(refs):
        others.append([r for r in rs if r.role == 'O' and r.box is not None])
        for r in rs:
            if r.role == 'W' and r.box is not None:
                tracks.setdefault((r.track, r.side), {})[i] = r
    events = []
    for (_, side), seen in tracks.items():
        hit = sorted(i for i, r in seen.items() if any(covered(r.box, o.box) >= COVER for o in others[i]))
        groups = []
        for i in hit:
            groups.append([i, i]) if not groups or i > groups[-1][1] + 1 else groups[-1].__setitem__(1, i)
        for a, b in groups:
            last = fr[b] + AFTER_S * fps
            if any(i > b and fr[i] <= last for i in seen):
                events.append((side, seen, b, [i for i in seen if i >= a and fr[i] <= last]))
    res = []
    for setting in GRID:
        hands = {f: boxes('vidihand2', raw['vidihand2'], f) for f in fr} if setting is None else follow(
            raw['vidihand2'], raw[setting['donor']], meta['n_frames'], setting, setting['donor'])
        c = collections.Counter()
        match = []
        for i, rs in enumerate(refs):
            hs = [(clip.scoring.box(list(b), clip_to_area=True), s) for b, s in hands.get(fr[i], [])]
            hs = [x for x in hs if x[0] is not None]
            targets = [r for r in rs if r.role in 'WO' and r.box is not None]
            iou = iou_matrix([b for b, _ in hs], [r.box for r in targets])
            m = {}
            if iou.size:
                x, y = linear_sum_assignment(np.where(iou >= 0.5, 1 - iou, 1e6))
                m = {id(targets[q]): hs[p][1] for p, q in zip(x, y) if iou[p, q] >= 0.5}
            match.append((m, targets))
            c['wearer'] += sum(r.role == 'W' for r in targets)
            c['found'] += sum(r.role == 'W' and id(r) in m for r in targets)
            c['boxes'] += len(hs)
            c['on_other'] += sum(r.role == 'O' and id(r) in m for r in targets)
        for side, seen, b, window in events:
            found = {i: id(seen[i]) in match[i][0] for i in window}
            taken = any(not found[i] and any(match[i][0].get(id(o)) == side for o in match[i][1] if o.role == 'O') for i in window)
            after = [i for i in window if i > b]
            c['taken' if taken else 'kept' if np.mean([found[i] and match[i][0][id(seen[i])] == side for i in after]) >= 0.5 else 'lost'] += 1
        res.append(c)
    return meta['session'], res

def summary(rows, k):
    c = sum((r[1][k] for r in rows), collections.Counter())
    ev = c['kept'] + c['taken'] + c['lost']
    return dict(events=ev, kept=c['kept'], taken=c['taken'], lost=c['lost'], kept_pct=round(100 * c['kept'] / max(ev, 1), 1),
                wearer_found_pct=round(100 * c['found'] / c['wearer'], 2), boxes=c['boxes'], on_other=c['on_other'])

if __name__ == '__main__':
    meta = load_metadata('data')
    with Pool(8) as pool:
        res = pool.map(one, list(meta.values()), chunksize=8)
    order = sorted({r[0] for r in res})
    dev = [r for r in res if r[0] in set(order[::2])]
    held = [r for r in res if r[0] not in set(order[::2])]
    base = summary(dev, 0)
    table = [summary(dev, k) for k in range(len(GRID))]
    ok = [k for k in range(1, len(GRID)) if table[k]['wearer_found_pct'] >= base['wearer_found_pct'] - 0.5]
    best = max(ok, key=lambda k: (table[k]['kept'], table[k]['wearer_found_pct']), default=0)
    out = dict(chosen=GRID[best], sessions=len(order), choosing=dict(vidihand2=base, chosen=table[best], grid=[dict(setting=g, **t) for g, t in zip(GRID, table)]),
               reporting=dict(vidihand2=summary(held, 0), chosen=summary(held, best)), all=dict(vidihand2=summary(res, 0), chosen=summary(res, best)))
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(chosen=GRID[best], choosing=dict(vidihand2=base, chosen=table[best]), reporting=out['reporting'], all=out['all']), indent=1))
