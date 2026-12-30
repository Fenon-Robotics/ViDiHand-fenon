"""Label-free, fixed before scoring. Start: median_with_v2. keep = drop a ViDiHand2 box no other system supports (IoU>=.3, +-3 frames).
fill = when a side is missing, add a box on which hands23 and >=2 other systems agree (IoU>=.5), one of them wearer-only, with majority side."""
import json,collections
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from combine_fingers import iou,O
from ehle.predictions import load_clip_predictions,load_system
N=('hands23','hamer','wilor','rtmw','mint','hawor','egohand')
D={n:str(next(Path('runs',n).rglob('system.json')).parent) for n in N};T={n:load_system(d)['score_threshold'] or 0 for n,d in D.items()}
def one(cid):
    P={n:{f:[h for h in hs if h['score'] is None or h['score']>=T[n]] for f,hs in (load_clip_predictions(D[n],cid) or {}).get('left',{}).items()} for n in N}
    base=json.load(open(O/'median_with_v2'/f'{cid}.json'))
    for var in('keep','keep_fill'):
        d=json.loads(json.dumps(base))
        for fr in d['left']:
            f=fr['frame'];hs=fr.get('hands') or []
            hs=[h for h in hs if any(iou(h['box'],o['box'])>=.3 for n in('hands23','hamer','wilor','mint') for g in range(f-3,f+4) for o in P[n].get(g,[]))]
            if var=='keep_fill':
                have={h['side'][0].upper() for h in hs}
                for s in {'L','R'}-have:
                    best=None
                    for a in P['hands23'].get(f,[]):
                        if any(iou(a['box'],h['box'])>=.3 for h in hs): continue
                        sup=[]
                        for n in N[1:]:
                            c=max(P[n].get(f,[]),key=lambda o:iou(a['box'],o['box']),default=None)
                            if c and iou(a['box'],c['box'])>=.5: sup.append((n,c))
                        sides=[a['side']]+[c['side'] for _,c in sup]
                        if len(sup)>=2 and any(n in('mint','hawor','egohand') for n,_ in sup) and sides.count(s)>len(sides)/2 and (best is None or len(sup)>len(best[1])): best=(a,sup)
                    if best:
                        k=[np.array(c['kp2d'],float) for n,c in best[1] if n in('hamer','wilor','rtmw') and c['kp2d']] or [np.array(c['kp2d'],float) for _,c in best[1] if c['kp2d']]
                        hs.append(dict(box=best[0]['box'],score=.3,side='left' if s=='L' else 'right',track_id=s,kp2d=np.median(k,0).round(2).tolist()))
            fr['hands']=hs
        json.dump(d,open(O/var/f'{cid}.json','w'))
if __name__=='__main__':
    for v in('keep','keep_fill'):
        (O/v).mkdir(exist_ok=True);s=json.load(open(O/'median'/'system.json'));s['name']=v;json.dump(s,open(O/v/'system.json','w'))
    list(Pool(8).imap_unordered(one,[p.stem for p in (O/'median').glob('????????.json')],chunksize=16))
