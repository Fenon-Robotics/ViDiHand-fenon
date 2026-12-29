"""For ViDiHand2's coworker events (ehle_wearer.py definition): on frames where it misses the wearer's hand, does another released system have a box on it?"""
import collections, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from ehle.data import load_clip, load_metadata
from ehle.matching import iou_matrix
from ehle.predictions import load_clip_predictions, load_system
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'egodex_trial'))
from ehle_wearer import covered, AFTER_S, COVER

runs = {p.parent.parent.name if p.parent.name == p.parent.parent.name else p.parent.name: str(p.parent) for p in Path('runs').rglob('system.json')}
runs = {n: d for n, d in runs.items() if not n.startswith('fenon')}
system = {n: load_system(d) for n, d in runs.items()}
assert 'vidihand2' in runs, list(runs)
meta = load_metadata('data')
events, frames_total = collections.Counter(), collections.Counter()
rows = []
for cid, m in meta.items():
    clip = load_clip('data', m)
    hit_any = any(r.role == 'O' for refs in clip.refs['left'] for r in refs)
    if not hit_any:
        continue
    fr, fps = clip.reviewed_frames, m['fps']
    tracks, others = {}, []
    for i, refs in enumerate(clip.refs['left']):
        others.append([r for r in refs if r.role == 'O' and r.box is not None])
        for r in refs:
            if r.role == 'W' and r.box is not None:
                tracks.setdefault((r.track, r.side), {})[i] = r
    wanted = []
    for (_, side), seen in tracks.items():
        hit = sorted(i for i, r in seen.items() if any(covered(r.box, o.box) >= COVER for o in others[i]))
        groups = []
        for i in hit:
            groups.append([i, i]) if not groups or i > groups[-1][1] + 1 else groups[-1].__setitem__(1, i)
        for a, b in groups:
            last = fr[b] + AFTER_S * fps
            if any(i > b and fr[i] <= last for i in seen):
                wanted.append((side, seen, a, b, [i for i in seen if i >= a and fr[i] <= last]))
    if not wanted:
        continue
    preds = {n: (load_clip_predictions(d, cid) or {}).get('left', {}) for n, d in runs.items()}
    def match(name, i):
        hands = []
        for h in preds[name].get(fr[i], []):
            box = clip.scoring.box(h['box'], clip_to_area=True)
            thr = system[name]['score_threshold']
            if box is not None and (thr is None or h['score'] is None or h['score'] >= thr):
                hands.append((box, h['side']))
        targets = [r for r in clip.refs['left'][i] if r.role in 'WO' and r.box is not None]
        iou = iou_matrix([b for b, _ in hands], [r.box for r in targets])
        out = {}
        if iou.size:
            x, y = linear_sum_assignment(np.where(iou >= 0.5, 1 - iou, 1e6))
            out = {id(targets[c]): hands[p][1] for p, c in zip(x, y) if iou[p, c] >= 0.5}
        return out, targets
    for side, seen, a, b, window in wanted:
        v = {i: match('vidihand2', i) for i in window}
        found = {i: id(seen[i]) in v[i][0] for i in window}
        taken = any(not found[i] and any(v[i][0].get(id(o)) == side for o in v[i][1] if o.role == 'O') for i in window)
        after = [i for i in window if i > b]
        outcome = 'taken' if taken else 'kept' if np.mean([found[i] and v[i][0][id(seen[i])] == side for i in after]) >= 0.5 else 'lost'
        events[outcome] += 1
        missed = [i for i in window if not found[i]]
        have = collections.Counter()
        for i in missed:
            seers = [n for n in runs if n != 'vidihand2' and id(seen[i]) in match(n, i)[0]]
            have['frames'] += 1
            have['any'] += bool(seers)
            for n in seers:
                have[n] += 1
        frames_total.update({f'{outcome}:{k}': n for k, n in have.items()})
        rows.append(dict(clip=cid, side=side, outcome=outcome, missed=have['frames'], seen_by_another=have['any'], frames=len(window)))
out = dict(events=dict(events), rows=rows, frames=dict(frames_total), systems=sorted(runs))
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
for o in ('taken', 'lost', 'kept'):
    n, k = frames_total[f'{o}:frames'], frames_total[f'{o}:any']
    ev = [r for r in rows if r['outcome'] == o and r['missed']]
    print(o, 'events', events[o], '| missed frames', n, 'seen by another', k, '| events where another saw most missed frames', sum(r['seen_by_another'] > r['missed'] / 2 for r in ev), 'of', len(ev))
    print('   per system', sorted(((frames_total[f'{o}:{s}'], s) for s in runs if s != 'vidihand2'), reverse=True)[:6])
