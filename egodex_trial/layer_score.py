"""Score the layer sweep. Variants, and averages of the full model with its best variants, are chosen on half of the HOT3D
recordings; the other half is scored only for the choice made. Writes results/layers/scores.json."""
import json, re
from pathlib import Path
import numpy as np
from score import empty, score_clip, summarise

here = Path(__file__).resolve().parent
METRICS = ("found_pct", "shape_mm", "root_relative_mm", "position_mm", "jitter_pred")


def recording(clip):
    m = re.match(r"P\d+_[0-9a-f]+", clip)
    if not m:
        raise ValueError(f"cannot read the recording from clip name {clip!r}")
    return m[0]


def split(clips):
    """Alternate recordings between the choosing half and the held-out half; a recording is never in both."""
    order = sorted({recording(c) for c in clips})
    dev = set(order[::2])
    return [c for c in clips if recording(c) in dev], [c for c in clips if recording(c) not in dev]


def average(preds):
    """Mean joints of several (joints, valid) predictions. The first decides which hands exist; the others vote where they have the hand."""
    joints, valid = preds[0]
    stack = np.stack([np.where(v[..., None, None], j, np.nan) for j, v in preds])
    out = np.full_like(joints, np.nan)
    out[valid] = np.nanmean(stack[:, valid], 0)
    return out, valid


def pooled(ref, preds, clips):
    total = empty()
    for c in clips:
        joints, valid = preds[c]
        r = ref[c]
        for k, v in score_clip(r["ref"], r["K"], joints, valid, r["view"], r["size"]).items():
            total[k] += v
    s = summarise(total)
    return {m: s[m] for m in METRICS}


def interval(ref, a, b, clips, metric, n=2000):
    """95% range of metric(a) - metric(b), resampling recordings. Hand-weighted, over the hands each one found."""
    key = dict(shape_mm="pa", position_mm="abs")[metric]
    groups = {}
    for c in clips:
        r = ref[c]
        g = groups.setdefault(recording(c), np.zeros(4))
        for i, p in enumerate((a, b)):
            e = score_clip(r["ref"], r["K"], *p[c], r["view"], r["size"])[key]
            g[2 * i:2 * i + 2] += sum(e), len(e)
    g = np.stack(list(groups.values()))
    s = g[np.random.default_rng(0).integers(0, len(g), (n, len(g)))].sum(1)
    d = s[:, 0] / s[:, 1] - s[:, 2] / s[:, 3]
    return [float(v) for v in np.percentile(d, (2.5, 97.5))]


def evaluate(ref, preds, metric="shape_mm", top=(1, 2, 3)):
    """ref: clip -> dict(ref, K, view, size); preds: variant -> clip -> (joints, valid), with a "full" variant."""
    dev, held = split(sorted(ref))
    if not dev or not held:
        raise ValueError("the sweep needs clips from at least two recordings")
    table = {name: pooled(ref, p, dev) for name, p in preds.items()}
    full = table["full"]
    # a variant that finds fewer hands would be scored on the easier ones
    usable = [n for n in preds if n != "full" and table[n]["found_pct"] >= full["found_pct"] - 0.5]
    ranked = sorted(usable, key=lambda n: table[n][metric])
    candidates = {n: preds[n] for n in ["full", *ranked]}
    for k in top:
        if k <= len(ranked):
            names = ["full", *ranked[:k]]
            name = "mean(" + "+".join(names) + ")"
            candidates[name] = {c: average([preds[n][c] for n in names]) for c in ref}
            table[name] = pooled(ref, candidates[name], dev)
    best = min(candidates, key=lambda n: table[n][metric])
    report = dict(chosen_by=metric, chosen=best, choosing_clips=len(dev), held_out_clips=len(held),
                  held_out_recordings=len({recording(c) for c in held}), choosing=table,
                  held_out=dict(full=pooled(ref, preds["full"], held)))
    if best != "full":
        report["held_out"][best] = pooled(ref, candidates[best], held)
        report["held_out_change_ci95"] = {m: interval(ref, candidates[best], preds["full"], held, m) for m in ("shape_mm", "position_mm")}
    return report


def main():
    from score_hot3d import clips
    root = here / "results" / "layers"
    names = sorted(d.name for d in root.iterdir() if d.is_dir() and d.name != "trace")
    ref, preds = {}, {}
    for name in names:
        preds[name] = {}
        for clip, r, K, joints, valid, view, size in clips(root / name):
            ref.setdefault(clip, dict(ref=r, K=K, view=view, size=size))
            preds[name][clip] = joints, valid
    for name in names:
        if set(preds[name]) != set(ref):
            raise SystemExit(f"{name} has {len(preds[name])} of {len(ref)} clips: finish layer_sweep.py first")
    report = evaluate(ref, preds)
    (root / "scores.json").write_text(json.dumps(report, indent=1))
    for part in ("choosing", "held_out"):
        print(f"\n{part}")
        for name, r in report[part].items():
            print(f"{name:44s} " + " ".join(f"{k}={v:.2f}" for k, v in r.items()))
    print("\nchosen:", report["chosen"], report.get("held_out_change_ci95", "(the full model stays best)"))


if __name__ == "__main__":
    main()
