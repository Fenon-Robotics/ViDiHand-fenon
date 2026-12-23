import sys; exec(open(sys.argv[0].replace("more", "improve")).read().split("score(base, DEV")[0])
import copy

def one_side(c, fr):
    """HART-style: link boxes into tracks by overlap, then give each track its score-weighted majority side."""
    tracks, live = [], []
    for k in sorted(fr):
        hands = [h for h in fr[k] if h["score"] >= 0.05]
        used = set()
        live = [t for t in live if k - t[-1][0] <= 5]
        if hands and live:
            iou = iou_matrix([h["box"] for h in hands], [t[-1][1]["box"] for t in live])
            for i, j in sorted(np.ndindex(iou.shape), key=lambda p: -iou[p]):
                if iou[i, j] >= 0.3 and i not in used and live[j][-1][0] != k:
                    live[j].append((k, hands[i])); used.add(i)
        for i, h in enumerate(hands):
            if i not in used:
                live.append([(k, h)]); tracks.append(live[-1])
    for t in tracks:
        left = sum(h["score"] for _, h in t if h["side"] == "left")
        side = "left" if left > sum(h["score"] for _, h in t) / 2 else "right"
        for _, h in t:
            h["side"] = side
    return fr

def add_missed(other, thr):
    """Add the other system's hand only where ViDiHand2 had that side within 15 frames and has nothing overlapping now."""
    od = run(other)
    def fn(c, fr):
        have = {(k, h["side"]): h for k, v in fr.items() for h in v if h["score"] >= thr}
        for k, hands in read(od, c).items():
            now = [h for h in fr.get(k, []) if h["score"] >= thr]
            for h in hands:
                if not any((k + d, h["side"]) in have for d in range(-15, 16)) or (k, h["side"]) in have:
                    continue
                if now and iou_matrix([h["box"]], [x["box"] for x in now]).max() > 0.2:
                    continue
                near = min((abs(d), d) for d in range(-15, 16) if (k + d, h["side"]) in have)[1]
                if iou_matrix([h["box"]], [have[(k + near, h["side"])]["box"]]).max() > 0.1:
                    fr.setdefault(k, []).append({**h, "score": 1.0, "p_other": 0.0})
        return fr
    return fn

WANT = ["all", "condition=hand_overlap", "condition=crossing_hands", "condition=gloves", "condition=bystander", "condition=no_hands"]
def show(d, label):
    g = evaluate("data", str(d), n_boot=0, workers=16, clip_ids=DEV)["views"]["left"]["groups"]
    out = []
    for n in g:
        if n == "all" or any(s in n for s in ("overlap", "cross", "glove", "bystander", "no_hands")):
            m = g[n]
            f = lambda k: m[k] if isinstance(m.get(k), float) else float("nan")
            out.append(f"  {n}: recall {100*f('wearer_recall'):.1f} side_err {100*f('side_error'):.2f} flips {f('side_flips_per_100'):.3f} fp_nohands {f('fp_per_image_no_hands_window'):.3f}")
    print(label, *out, sep="\n", flush=True)

show(base, "base")
show(write("one_side", one_side), "one_side")
show(write("add_hamer", add_missed("hamer", 0.05)), "add_hamer")
show(write("thr995", lambda c, fr: fr, 0.995), "thr0.995")
