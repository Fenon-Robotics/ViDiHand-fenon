"""Score results/*.npz against EgoDex with HART-21's published rules, as far as its page states them.

From the page: 19 joints (wrist and thumb base left out); a prediction counts only with the correct side and its wrist within
0.8 hand widths of the reference; errors are averaged over joints, then over matched hands; missed hands count against recall and PCK.
Our assumptions, which the page does not state: the hand width is the longer side of the reference hand's 2D box and the wrist distance
is measured in pixels; a reference hand is scored when at least 11 of its 21 joints are inside the image."""
import json, sys
from pathlib import Path
import numpy as np
from egodex import load, project, in_view

here = Path(__file__).resolve().parent
KEEP = [j for j in range(21) if j not in (0, 13)]

def procrustes(p, g):
    """p moved, rotated and scaled onto g."""
    mp, mg = p.mean(0), g.mean(0)
    a, b = p - mp, g - mg
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    return (s * d).sum() / (a ** 2).sum() * a @ (u * d) @ vt + mg

def summarise(c):
    mean = lambda v: float(np.mean(v)) if len(v) else float("nan")
    return dict(reference_hands=c["refs"], found_pct=100 * c["found"] / max(c["refs"], 1), side_swapped=c["swapped"],
                extra_hands=c["extra"], shape_mm=mean(c["pa"]), root_relative_mm=mean(c["root"]), position_mm=mean(c["abs"]),
                pck3d_20mm_pct=100 * c["near"] / max(c["refs"] * len(KEEP), 1), jitter_pred=mean(c["jp"]), jitter_ref=mean(c["jr"]),
                wrist_depth_bias_mm=float(np.median(c["dz"])) if c["dz"] else float("nan"))

def empty():
    return dict(refs=0, found=0, swapped=0, extra=0, near=0, pa=[], root=[], abs=[], jp=[], jr=[], dz=[])

def score_clip(ref, K, pred, valid, view, size):
    """Counts and per-hand errors for one clip. ref, pred: [T, 2, 21, 3]; view: which reference hands are scored."""
    c, matched = empty(), np.zeros(valid.shape, bool)
    for t in range(len(ref)):
        for s in range(2):
            px = project(ref[t, s], K)
            if not view[t, s]:
                inside = (ref[t, s, :, 2] > 0) & (px >= 0).all(-1) & (px < size).all(-1)
                c["extra"] += bool(valid[t, s] and not inside.any())
                continue
            c["refs"] += 1
            limit = 0.8 * np.ptp(px, axis=0).max()
            close = lambda k: valid[t, k] and np.linalg.norm(project(pred[t, k, 0], K) - px[0]) <= limit
            if not close(s):
                c["swapped"] += bool(close(1 - s))
                continue
            matched[t, s] = True
            c["found"] += 1
            p, g = pred[t, s], ref[t, s]
            error = np.linalg.norm(p[KEEP] - g[KEEP], axis=-1)
            c["abs"].append(1000 * error.mean())
            c["near"] += int((error <= 0.020).sum())
            c["root"].append(1000 * np.linalg.norm((p - p[0])[KEEP] - (g - g[0])[KEEP], axis=-1).mean())
            c["pa"].append(1000 * np.linalg.norm(procrustes(p[KEEP], g[KEEP]) - g[KEEP], axis=-1).mean())
            c["dz"].append(1000 * (p[0, 2] - g[0, 2]))
    run = matched[2:] & matched[1:-1] & matched[:-2]
    for key, x in (("jp", pred), ("jr", ref)):
        acc = 1000 * np.linalg.norm(x[2:] - 2 * x[1:-1] + x[:-2], axis=-1)[..., KEEP].mean(-1)
        c[key] = list(acc[run])
    return c


def report_on(clips, path):
    """clips: (name, ref, K, pred, valid, view, size). Prints and saves per-clip and pooled results."""
    total, per_clip = empty(), {}
    for name, *clip in clips:
        c = score_clip(*clip)
        per_clip[name] = summarise(c)
        for k, v in c.items():
            total[k] += v
    report = dict(total=summarise(total), clips=per_clip)
    path.write_text(json.dumps(report, indent=1))
    for name, r in [*per_clip.items(), ("ALL", report["total"])]:
        print(f"{name[:34]:34s} " + " ".join(f"{k.split('_')[0]}={v:.1f}" if isinstance(v, float) else f"{k.split('_')[0]}={v}" for k, v in r.items()))


def egodex_clips(sub=""):
    for result in sorted((here / "results" / sub).glob("*.npz")):
        ref, K = load(here / "data" / sub / f"{result.stem}.hdf5")
        z = np.load(result)
        yield result.stem, ref, K, z["joints3d"].astype(float), z["valid"], in_view(ref, K, 1920, 1080), (1920, 1080)


if __name__ == "__main__":
    sub = sys.argv[1] if len(sys.argv) > 1 else ""
    report_on(egodex_clips(sub), here / "results" / sub / "scores.json")
