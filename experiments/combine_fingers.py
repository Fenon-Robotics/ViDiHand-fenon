"""Label-free: ViDiHand2 boxes and sides untouched; finger points = per-joint median over the released readers that see the same hand."""
import sys,json,os
from pathlib import Path
from multiprocessing import Pool
import numpy as np
D={n:next(Path('runs',n).rglob('system.json')).parent for n in('vidihand2','hamer','wilor','rtmw')}
O=Path('runs_combined')
def iou(a,b):
    w=min(a[2],b[2])-max(a[0],b[0]);h=min(a[3],b[3])-max(a[1],b[1]);i=max(w,0)*max(h,0)
    return i/max((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i,1e-9)
def one(cid):
    don=[]
    for n in('hamer','wilor','rtmw'):
        p=D[n]/f'{cid}.json'
        don.append({f['frame']:[h for h in f.get('hands') or [] if h.get('kp2d') and h.get('box')] for f in json.load(open(p)).get('left',[])} if p.exists() else {})
    for var in('median','median_with_v2'):
        d=json.load(open(D['vidihand2']/f'{cid}.json'))
        for f in d['left']:
            used=[set(),set(),set()]
            for h in sorted(f.get('hands') or [],key=lambda h:-(h.get('score') or 0)):
                got=[]
                for k,m in enumerate(don):
                    c=[(iou(h['box'],o['box']),j) for j,o in enumerate(m.get(f['frame'],[])) if j not in used[k]]
                    if c and max(c)[0]>=.3: j=max(c)[1];used[k].add(j);got.append(np.array(m[f['frame']][j]['kp2d'],float))
                if not got: continue
                if var=='median_with_v2' : got=got+[np.array(h['kp2d'],float)] if len(got)>1 else got
                h['kp2d']=(np.median(got,0) if len(got)>2 else got[0] if len(got)==1 else np.mean(got,0)).round(2).tolist()
        json.dump(d,open(O/var/f'{cid}.json','w'))
if __name__=='__main__':
    for v in('median','median_with_v2'):
        (O/v).mkdir(parents=True,exist_ok=True);s=json.load(open(D['vidihand2']/'system.json'));s['name']=v;json.dump(s,open(O/v/'system.json','w'))
    ids=[p.stem for p in D['vidihand2'].glob('????????.json')]
    list(Pool(8).imap_unordered(one,ids,chunksize=16))
