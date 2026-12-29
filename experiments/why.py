from pathlib import Path
import collections, json, sys
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'egodex_trial'))
import follow as F
import numpy as np
from ehle.data import load_clip, load_metadata
from ehle.predictions import load_clip_predictions
rows = [r for r in json.load(open(sys.argv[1] + '/overlap.json'))['rows'] if r['outcome'] != 'kept']
meta = load_metadata('data'); c = collections.Counter()
for row in rows:
    clip = load_clip('data', meta[row['clip']]); fr = clip.reviewed_frames
    raw = {n: (load_clip_predictions(d, row['clip']) or {}).get('left', {}) for n, d in F.DIR.items()}
    n = meta[row['clip']]['n_frames']
    F.LOG = {}
    F.follow(raw['vidihand2'], raw['hamer'], n, dict(gate=0.4, memory=15), 'hamer'); log = F.LOG; F.LOG = None
    outs = {g: F.follow(raw['vidihand2'], raw['hamer'], n, dict(gate=g, memory=15), 'hamer') for g in (0.4, 1.5)}
    for i, rs in enumerate(clip.refs['left']):
        for r in rs:
            if r.role != 'W' or r.side != row['side'] or r.box is None:
                continue
            if not any(o.role == 'O' and F.covered(r.box, o.box) > 0 for o in rs if o.box is not None):
                continue
            on = lambda hs, same: any(F.overlap(clip.scoring.box(list(b), clip_to_area=True) or [0, 0, 0, 0], r.box) >= 0.5 and (not same or s == r.side) for b, s in hs)
            v = F.boxes('vidihand2', raw['vidihand2'], fr[i])
            if on(v, False):
                continue
            c['missed frames during contact'] += 1
            c['ViDiHand2 had no box for that side'] += not any(s == r.side for _, s in v)
            c['HaMeR has a box on the wearer'] += on(F.boxes('hamer', raw['hamer'], fr[i]), False)
            good = [(b, k) for b, k in log.get((fr[i], r.side), {}).get('donor', []) if on([(b, r.side)], False)]
            if good:
                e = log[(fr[i], r.side)]; b, k = min(good, key=lambda x: x[1])
                oc = e['own_cost']
                c['why: ViDiHand2 box looked continuous' if oc is not None and oc <= 0.4 else
                  'why: right box looked like a jump (path already drifted)' if k > 0.4 else
                  'why: right box overlapped the other hand slot' if any(F.overlap(b, o) >= 0.5 for o in e['other']) else 'why: other'] += 1
                c['right box closer to path than ViDiHand2'] += oc is not None and k < oc
            for g, o in outs.items():
                c[f'rule (gate {g}) got it'] += on(o.get(fr[i], []), False)
print(dict(c))
