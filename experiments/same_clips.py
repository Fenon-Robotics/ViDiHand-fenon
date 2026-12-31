"""ViDiHand2 and our combined setup on the EHLE clips hand-pose-evals scored (69 and 28 sessions), official evaluator.
Paths expect the checkouts under ~/fenon."""
import csv,json,sys
from pathlib import Path
F=Path.home()/'fenon'; sys.path.insert(0,str(F/'EHLE'))
from ehle.evaluate import evaluate
rep=F/'hand-pose-evals'
S69=[r['clip'] for r in csv.DictReader(open(rep/'docs/replay/results/overlaps.csv'))]
S28=list(json.load(open(rep/'tools/eval_summary.json'))['clips'])
d=lambda p: str(next(Path(p).rglob('system.json')).parent)
RUNS={'vidihand2':d(F/'EHLE/runs/vidihand2'),'combined':d(F/'EHLE/runs_combined/keep')}
keys=['wearer_recall','wearer_ap50','kp_recall@0.1','precision','fp_per_image_empty','others_as_wearer','side_error','side_flips_per_100']
out={}
if __name__=='__main__':
    for name,ids in [('69',S69),('28',S28)]:
        for s,p in RUNS.items():
            g=evaluate(str(F/'EHLE/data'),p,clip_ids=ids,n_boot=1000,workers=8)['views']['left']['groups']['all']
            out[f'{name}/{s}']={k:g.get(k) for k in keys}|{'clips':g['clips'],'missing':g['clips_missing'],'ci':{k:g['ci95'].get(k) for k in keys[:3]}}
            print(name,s,json.dumps(out[f'{name}/{s}']),flush=True)
    json.dump(out,open('same_clips.json','w'),indent=1)
