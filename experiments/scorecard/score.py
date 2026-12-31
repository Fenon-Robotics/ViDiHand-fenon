"""Score setups V, F and M against the 27 HART-21 targets, next to FenHands' published figures on the same clips.

M is the plain average of V's and F's joints. Five 3D datasets use hand-pose-evals/score.py; EHLE uses the official evaluator.
A target is cleared by a strictly better value, the same counting rule as hand-pose-evals. Run from the EHLE checkout:

python score.py WORK HAND_POSE_EVALS_CHECKOUT OUT_JSON
"""
import csv, json, sys
from pathlib import Path
import numpy as np

work, repo, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path[:0] = [str(repo), str(Path.cwd())]
from score import measure, summary            # hand-pose-evals
from ehle.evaluate import evaluate

SETUPS = 'VFMDGH' + ('X' if (work / 'preds/X').exists() else '')          # X = the combined tracker (run_combined.sh)
CLIPS = {'HOT3D': 13, 'EgoDex': 20, 'InterHand2.6M': 120, 'GigaHands': 15}
target = list(csv.DictReader(open(repo / 'docs/analysis/hart27.csv')))


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def main():
    got = {s: {} for s in SETUPS}
    for ds, n in CLIPS.items():
        refs = sorted((work / 'sets' / ds).glob('*.npz'))
        assert len(refs) == n, (ds, len(refs))
        parts = {s: [] for s in SETUPS}
        for ref in refs:
            r = load(ref); r['gt'] = r.pop('xyz')
            v, f = load(work / f'preds/V/{ds}/{ref.name}'), load(work / f'preds/F/{ds}/{ref.name}')
            m = dict(v, xyz=(v['xyz'] + f['xyz']) / 2)
            own = [load(work / f'preds/{k}/{ds}/{ref.name}') for k in SETUPS[3:]]
            for s, p in zip(SETUPS, (v, f, m, *own)):
                parts[s].append(measure(p, r))
        for s in SETUPS:
            got[s][ds] = summary(parts[s])
            print(s, ds, json.dumps(got[s][ds]), flush=True)
    ids_file = work / 'ehle_ids.txt'
    ids = ids_file.read_text().split() if ids_file.exists() else [r['clip'] for r in csv.DictReader(open(repo / 'docs/replay/results/overlaps.csv'))]
    for s in SETUPS:
        g = evaluate(str(Path.cwd() / 'data'), str(work / f'ehle/{s}'), clip_ids=ids, n_boot=0, workers=8)['views']['left']['groups']['all']
        assert g['clips_missing'] == 0
        got[s]['EHLE'] = {k: g[k] for k in ('wearer_recall', 'wearer_ap50', 'kp_recall@0.1')}
        print(s, 'EHLE', json.dumps(got[s]['EHLE']), flush=True)

    rows, cleared = [], {s: 0 for s in (*SETUPS, 'FenHands', 'FenHands_candidate')}
    for t in target:
        goal, lower = float(t['hart_target']), t['direction'] == 'lower'
        row = dict(dataset=t['dataset'], metric=t['metric'], target=goal, lower_is_better=lower,
                   FenHands=float(t['original']), FenHands_candidate=float(t['candidate']))
        for s in SETUPS:
            row[s] = got[s][t['dataset']][t['metric']]
        for k in cleared:
            cleared[k] += int(row[k] < goal if lower else row[k] > goal)
        rows.append(row)
    assert len(rows) == 27
    out_path.write_text(json.dumps(dict(cleared_of_27=cleared, rows=rows, all_metrics=got), indent=1))
    print(f"{'':32}{'target':>9}" + ''.join(f'{k[:12]:>13}' for k in cleared))
    for r in rows:
        print(f"{r['dataset'] + ' ' + r['metric']:32}{r['target']:9.3f}" + ''.join(f'{r[k]:13.3f}' for k in cleared))
    print(cleared)


if __name__ == '__main__':
    main()
