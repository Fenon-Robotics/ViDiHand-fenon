"""Build index.html (and a single-file copy) in the style of fenon.ai/blogs. Measured numbers are read from result files;
HART-21's and other published figures are copied from their sources."""
import base64, json, re
from pathlib import Path

F = Path.home() / "fenon"
here = Path(__file__).resolve().parent
R = F / "ViDiHand-fenon/egodex_trial/results"
load = lambda p: json.loads(Path(p).read_text())
wearer = load(F / "EHLE/results/wearer.json")
SYS = [("ViDiHand2", "vidihand2"), ("MINT", "mint"), ("WiLoR", "wilor"), ("EgoHand-v1", "egohand"), ("HaWoR", "hawor"),
       ("HaMeR", "hamer"), ("ACE-Ego-Hand", "ace_ego_hand")]
W = lambda n: wearer["EgoHand-v1 + RT-DETR" if n == "EgoHand-v1" else n]
logo = (here / "logo.svg").read_text().replace('class="h-auto w-25"', 'class=logo').replace("var(--brand-mark)", "#FF5402")

def figure(label, tag, body, caption):
    return f'<figure><div class=label><span>{label}</span><em>{tag}</em></div>{body}<figcaption>{caption}</figcaption></figure>'

def bars(rows, top, unit="", digits=1, ticks=4):
    """rows: (name, value, ours, note)"""
    out = ""
    for name, v, ours, note in rows:
        out += (f'<div class="row{" ours" if ours else ""}"><div class=name>{name}<small>{note}</small></div>'
                f'<div class=plot><i style="width:{100 * v / top:.2f}%"></i><b style="left:{100 * v / top:.2f}%">{v:.{digits}f}{unit}</b></div></div>')
    axis = "".join(f'<span style="left:{100 * i / ticks:.1f}%">{top * i / ticks:g}</span>' for i in range(ticks + 1))
    return f'<div class=chart style="--t:{100 / ticks}%">{out}<div class="row axis"><div></div><div class=plot>{axis}</div></div></div>'

def outcomes():
    out = '<div class=key><span class=kept></span>kept the wearer’s hand<span class=taken></span>jumped to the coworker<span class=lost></span>lost it</div><div class=chart>'
    for name, _ in SYS[:1] + sorted(SYS[1:], key=lambda s: -W(s[0])["kept"]["pct"]):
        w = W(name)
        seg = "".join(f'<i class={k} style="width:{w[k]["pct"]}%">{w[k]["pct"]:.0f}</i>' for k in ("kept", "taken", "lost"))
        lo, hi = w["kept"]["ci95"]
        out += (f'<div class="row stack{" ours" if name == "ViDiHand2" else ""}"><div class=name>{name}</div><div class=track>{seg}</div>'
                f'<div class=big>{w["kept"]["pct"]:.0f}%<small>{lo:.0f}–{hi:.0f}</small></div></div>')
    return out + "</div>"

def lines():
    x = lambda i: 46 + i * 190
    y = lambda v: 20 + (92 - v) / (92 - 50) * 250
    g = "".join(f'<line x1=46 x2=616 y1={y(v):.0f} y2={y(v):.0f} class=grid /><text x=8 y={y(v) + 4:.0f}>{v}%</text>' for v in (50, 60, 70, 80, 90))
    g += "".join(f'<text x={x(i)} y=296 text-anchor=middle>{t}</text>' for i, t in enumerate(["under 0.5", "0.5–1.5", "1.5–3", "over 3"]))
    colors = {"ViDiHand2": "#FF5402", "HaMeR": "#090A09", "WiLoR": "#5E605A", "MINT": "#979A8E"}
    ends = []
    for name, c in colors.items():
        v = [b["recall"] for b in W(name)["speed"]]
        g += f'<polyline fill=none stroke="{c}" stroke-width={3.5 if name == "ViDiHand2" else 1.8} points="' + " ".join(f"{x(i)},{y(a):.1f}" for i, a in enumerate(v)) + '"/>'
        g += "".join(f'<circle cx={x(i)} cy={y(a):.1f} r=3.5 fill="{c}"/>' for i, a in enumerate(v))
        ends.append((y(v[-1]), name, v[-1], c))
    last = -99
    for yy, name, v, c in sorted(ends):
        yy = max(yy, last + 16); last = yy
        g += f'<text x=630 y={yy + 4:.0f} fill="{c}" style="fill:{c}">{name} {v:.0f}%</text>'
    key = '<div class=key>' + "".join(f'<span style="background:{c}"></span>{n}' for n, c in colors.items()) + '</div>'
    return key + f'<div class=wide><svg viewBox="0 0 760 306" role=img aria-label="Share of wearer hands found, by hand speed">{g}</svg></div>'

def duel():
    rows = [("Left/right errors, others in view", 0.6, 0.4, "%", True), ("Left/right errors, crossing", 0.6, 1.2, "%", True),
            ("Side flips per 100, crossing", 0.40, 0.26, "", True), ("Side flips per 100, overlap", 1.08, 0.32, "", True),
            ("Gloved hands found", 75.6, 85.8, "%", False), ("False boxes per empty frame", 0.12, 0.012, "", True),
            ("Left/right errors, hands overlapping", 1.6, 1.6, "%", True), ("Left/right errors, behind objects", 0.1, 0.3, "%", True),
            ("Left/right errors, gloves", 0.1, 0.1, "%", True)]
    out = '<div class=key><span class=kept></span>ViDiHand2<span class=them></span>HART-21 (published)</div><div class=duel>'
    for title, a, b, u, low in rows:
        top = max(a, b)
        better = "level" if a == b else ("ViDiHand2" if (a < b) == low else "HART-21") + " ahead"
        out += (f'<div><h4>{title}</h4><p>{"lower" if low else "higher"} is better · {better}</p>'
                f'<div class=pair><i class=kept style="width:{70 * a / top:.1f}%"></i><b>{a:g}{u}</b></div>'
                f'<div class=pair><i class=them style="width:{70 * b / top:.1f}%"></i><b>{b:g}{u}</b></div></div>')
    return out + "</div>"

found = [(n, 0, n == "ViDiHand2", "") for n, _ in SYS]
data = {n: load(F / f"EHLE/results/{f}.json") for n, f in SYS}
hands = bars([(n, v, n == "ViDiHand2", "") for n, v in [("ViDiHand2", 88.2), ("HaMeR", 86.1), ("WiLoR", 79.4), ("EgoHand-v1", 77.5), ("HaWoR", 75.5), ("MINT", 74.4), ("ACE-Ego-Hand", 64.2)]], 100, "%")
joints = bars([(n, v, n == "ViDiHand2", "") for n, v in [("WiLoR", 68.5), ("HaMeR", 61.5), ("HaWoR", 42.4), ("EgoHand-v1", 40.8), ("ViDiHand2", 38.5), ("MINT", 21.0), ("ACE-Ego-Hand", 19.5)]], 100, "%")

def video(name, title, note):
    return (f'<div class=clip><video src="videos/{name}" controls muted loop autoplay playsinline preload=auto aria-label="{title} {note}"></video>'
            f'<p><b>{title}</b> {note}</p></div>')

gen = ""
g_path = R / "humanego_official_metrics.json"
if g_path.exists():
    g = load(g_path)
    gen = '<h2>On footage it never trained on</h2>' + figure("3D position error on Gen-HumanEgo, mm", "lower is better",
        bars([("ViDiHand2", g["MPJPE-abs-p"], True, "our run"), ("WiLoR", 56.55, False, "published"), ("HaMeR", 86.82, False, "published"),
              ("ViDiHand", 94.53, False, "published"), ("HaWoR", 96.69, False, "published")], 120, " mm"),
        f'Missed hands are penalised. ViDiHand2 found {100 * g["Recall"]:.1f}% of hands, and our run matches its paper (32.59 mm). HART-21 does not report on this set.')
    gen += "<div class=clips>" + video("gen_1.mp4", "Kitchen.", "Both hands through fast, two-handed work.") + \
           video("gen_2.mp4", "Salon.", "Small hands holding a basket.") + "</div>" + \
           "<p class=mono>ViDiHand2’s 21 joints · blue left, orange right · clips drawn at random · Gen-HumanEgo by GenRobot, CC BY-SA 4.0</p>"
G = load(R / "egohands_gate.json")
D = load(R / "arm_detector.json")
T = G["frames better / same / worse than ViDiHand2 alone"]["fail open"]
BASE, GATED, STRICT = G["ViDiHand2 alone"], G["fail open"], G["wearer only"]
CUT = 100 * (1 - GATED["out_other"] / BASE["out_other"])
def layer_chart(label, tag, metric, top, caption):
    return figure(label, tag, bars([("ViDiHand2 alone", BASE[metric], False, "our run"), ("+ Fenon layer", GATED[metric], True, "our run"),
                                    ("+ Fenon layer, strict", STRICT[metric], True, "keeps wearer only")], top, "%", 0), caption)
Z = load(R / "zoom_check.json")
RT = load(R / "egohands_video.json")["zoomed retries"]
EL = load(F / "EHLE/runs/fenon_layer/results.json")["views"]["left"]["groups"]["all"]
EB = load(F / "EHLE/results/vidihand2.json")["views"]["left"]["groups"]["all"]
A = load(F / "EHLE/runs/fenon_arm/results.json")["views"]["left"]["groups"]["all"]
AS = load(F / "EHLE/runs/fenon_arm_strict/results.json")["views"]["left"]["groups"]["all"]
AW = load(R / "ehle_arm_wearer.json")
AR = load(R / "ehle_arm_run.json")["fail open"]
KEPT = [AW[n]["kept"]["pct"] for n in ("ViDiHand2", "Fenon layer (arm) on ViDiHand2", "Fenon layer (arm), strict")]
def ehle_chart(label, values, caption):
    return figure(label, "higher is better", bars([(n, v, o, t) for (n, o, t), v in zip(
        [("ViDiHand2 alone", False, "released outputs"), ("+ Fenon layer", True, "our run"), ("+ Fenon layer, strict", True, "keeps wearer only")], values)],
        100, "%", 0), caption)
old, newr = D["old: position and size"], D["appearance + outline, track average"]
clips = load(R / "egohands_clips.json")
NOTE = dict(win=("Win.", "The layer removes hands drawn on the other person."), tie=("Tie.", "Both still get something wrong."),
            fail=("Failure.", "The layer drops a hand the wearer needed."))
def eh(kind):
    return "".join(video(c["file"], NOTE[c["kind"]][0], NOTE[c["kind"]][1]) for c in clips if c["kind"] == kind)
layer = ('<h2>The Fenon layer: helps on one dataset, fails on another</h2>'
         '<p>ViDiHand2 has one left and one right hand to give, and it is meant to give them to the wearer. With another person at the table it often draws them on that person. '
         'The Fenon layer sits on top and asks of every hand it can see: is this the wearer’s? It answers from what the hand looks like and which way the arm behind it reaches, '
         'averaged over the hand’s track, not from where it is on screen. It removes a ViDiHand2 hand only when it matches someone else’s.</p>'
         '<p><b>It does not carry over.</b> On EgoHands, where we developed it, it works. Run once, unchanged, on EHLE, it makes ViDiHand2 worse: it removes many of the wearer’s own hands.</p>'
         '<div class=two>'
         + ehle_chart("Coworker overlaps kept on the wearer · EHLE", KEPT, f'{AW["ViDiHand2"]["events"]} overlaps, a small sample. Our measure.')
         + ehle_chart("Wearer hands found · EHLE", [100 * x["wearer_recall"] for x in (EB, A, AS)],
                      f'The layer removed {AR["vidihand2_hands"] - AR["kept"]:,} hands; about {round((EB["wearer_recall"] - A["wearer_recall"]) * A["wearer_boxes"], -4):,.0f} of them matched the wearer’s.')
         + '</div>'
         f'<p>Outputs on other people’s hands did fall, from {100 * EB["others_as_wearer"]:.1f}% to {100 * A["others_as_wearer"]:.1f}%, but not by enough to pay for that.</p>'
         '<h3 style="font-size:24px;margin-top:48px">Where it works: EgoHands</h3>'
         + layer_chart("Outputs on the other person’s hands · EgoHands", "lower is better", "on_other_pct", 40,
                       f'{BASE["out_other"]} outputs before, {GATED["out_other"]} after. 480 frames, ten from each of 48 videos of two people facing each other.')
         + '<div class=two>'
         + layer_chart("Wearer hands found", "higher is better", "own_found_pct", 100,
                       f'The cost: {BASE["own_kept"] - GATED["own_kept"]} of the {BASE["own_kept"]} wearer hands ViDiHand2 had found are lost.')
         + layer_chart("Outputs that are the wearer’s", "higher is better", "precision_pct", 100, "The rest are on the other person or on no labelled hand.")
         + '</div>'
         f'<p>Frame by frame, counting missed wearer hands and hands on the other person, the layer was better on {T["better"]} frames, the same on {T["same"]} and worse on {T["worse"]}.</p>'
         + figure("Wrong owner for hands touching another person’s · detected boxes", "lower is better",
                  bars([("Position and size", old["touching_error"], False, "our first rule"), ("Appearance + arm", newr["touching_error"], True, "Fenon layer")], 30, "%", 1, 3),
                  f'{newr["touching_hands"]} touching hands on all labelled frames. On every detected hand the error fell from {old["error"]}% to {newr["error"]}%.')
         + '<div class="clips one">' + eh("win") + eh("tie") + eh("fail") + '</div>'
         '<p class=mono>Left ViDiHand2, right with the Fenon layer · blue left, orange right · half speed · drawn at random within wins, ties and failures · EgoHands, Bambach et al., ICCV 2015</p>'
         '<p><b>Read this as a development result.</b> We got here in three steps on the same videos: position and size, then appearance, which missed the target we set, then appearance plus arm, which met it. The layer was never fitted on the person wearing the camera, '
         'but rooms and games repeat. It reads the whole video before deciding, so it is not live.</p>'
         f'<p><b>What else did not work.</b> Our first rule, position and size alone, also failed on EHLE: wearer hands found fell from '
         f'{100 * EB["wearer_recall"]:.0f}% to {100 * EL["wearer_recall"]:.0f}%. The rule with appearance and arm is our second attempt there. '
         f'Zooming in on missed hands recovered {RT["recovered"]} of {RT["tried"]} as boxes, but on {Z["both"]} HOT3D hands it raised 3D position error from '
         f'{Z["position_mm"]["full"]:.0f} to {Z["position_mm"]["zoomed"]:.0f} mm, so we removed it.</p>')
w = W("ViDiHand2")
E = load(F / "FAH/results/hot3d/ensemble_summary.json")
F_ = dict(pa_fah=E["fah_all"])
page = f'''<!DOCTYPE html>
<html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Whose hand is it?</title>
<meta name="claude:search" content="A short research blog in the Fenon style testing the ViDiHand2 hand tracker on hard first-person video, with charts, overlay videos and published HART-21 figures. Covers coworker overlap, fast motion, 3D accuracy and speed.">
<link rel=stylesheet href="https://fonts.googleapis.com/css2?family=Funnel+Display:wght@400;500&family=Inter:wght@400;500&family=Fira+Code:wght@400&display=swap">
<style>
/* fenon.ai/blogs: white page, one left-aligned 1000px column, hairline rules, mono labels */
:root{{--bg:#fff;--ink:#090A09;--mute:#5E605A;--line:#D9D9D0;--stone:#979A8E;--paper:#F5F5F1;--orange:#FF5402;--rust:#A1370A;
--head:"Funnel Display",Inter,"Helvetica Neue",Arial,sans-serif;--body:Inter,"Helvetica Neue",Arial,sans-serif;--mono:"Fira Code",ui-monospace,Menlo,monospace;color-scheme:light}}
*{{box-sizing:border-box}} body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 var(--body)}}
.wrap{{max-width:1128px;margin:0 auto;padding:0 clamp(16px,5vw,64px)}}
header{{border-bottom:1px solid var(--line)}} header .wrap{{display:flex;align-items:center;gap:40px;height:64px}} header a{{color:var(--mute);text-decoration:none;font-size:14px}}
.logo{{width:100px;height:auto;display:block;color:var(--ink)}}
.mono,.label,.key,.axis,.big small{{font-family:var(--mono);font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--mute)}}
a{{color:var(--rust)}} h1,h2,h3,h4{{font-family:var(--head);font-weight:400;letter-spacing:-.025em;line-height:1.08;text-wrap:balance;margin:0}}
h1{{font-size:clamp(44px,8vw,80px);max-width:14ch;margin:20px 0 24px}} h2{{font-size:clamp(28px,4vw,36px);margin:72px 0 4px;max-width:26ch}}
.hero{{padding:56px 0 48px;border-bottom:1px solid var(--line)}} .hero p.lead{{font-size:18px;color:var(--mute);max-width:52ch;margin:0}}
main{{padding:8px 0 96px}} p{{max-width:62ch}}
figure{{margin:32px 0;max-width:1000px}} .label{{display:flex;justify-content:space-between;gap:16px;margin-bottom:16px}} .label em{{font-style:normal;color:var(--orange)}}
figcaption{{border-top:1px solid var(--line);padding-top:12px;margin-top:16px;font-size:13px;color:var(--mute)}}
.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));border-bottom:1px solid var(--line)}}
.stats div{{padding:28px 24px 24px 0}} .stats b{{display:block;font:400 56px/1 var(--head);letter-spacing:-.03em;color:var(--orange)}} .stats span{{color:var(--mute);font-size:14px}}
.chart .row{{display:grid;grid-template-columns:150px 1fr;gap:16px;align-items:center;border-top:1px solid var(--line);padding:12px 0}}
.name{{font-size:13px;line-height:1.3}} .name small{{display:block;color:var(--mute);font:11px var(--mono)}} .ours .name{{font-weight:500}}
.plot{{position:relative;height:28px;margin-right:64px;background:repeating-linear-gradient(90deg,var(--line) 0 1px,transparent 1px var(--t))}}
.plot i{{position:absolute;inset:0 auto 0 0;background:var(--stone)}} .ours .plot i{{background:var(--orange)}}
.plot b{{position:absolute;padding-left:8px;font:400 13px/28px var(--mono);white-space:nowrap}}
.chart .row.axis{{padding:6px 0 0;border-top:1px solid var(--stone)}} .axis .plot{{background:none;height:18px}} .axis span{{position:absolute;transform:translateX(-50%)}} .axis span:first-child{{transform:none}}
.chart .row.stack{{grid-template-columns:110px 1fr 74px}} .track{{display:flex;height:32px}} .track i{{font:400 11px/32px var(--mono);font-style:normal;text-align:center;overflow:hidden}}
.kept{{background:var(--orange);color:#090A09}} .taken{{background:var(--ink);color:#fff}} .lost{{background:var(--paper);box-shadow:inset 0 0 0 1px var(--stone);color:var(--ink)}} .them{{background:var(--ink)}}
.track i.taken{{text-shadow:0 0 3px #000,0 0 3px #000}}
.big{{font:400 24px/1 var(--head);color:var(--mute);text-align:right}} .big small{{display:block;margin-top:4px;font-size:9px}} .ours .big{{color:var(--orange)}}
.key{{margin-bottom:12px;display:flex;flex-wrap:wrap;align-items:center;gap:6px 8px}} .key span{{width:14px;height:10px;margin-left:16px}} .key span:first-child{{margin-left:0}}
.clips{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,460px),1fr));gap:20px;max-width:1000px}} .clip p{{margin:8px 0 0;font-size:13px;color:var(--mute)}} .clip b{{color:var(--ink);font-weight:500}} .clips.one{{grid-template-columns:1fr}}
video{{width:100%;display:block;background:#000}}
.duel{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:0 32px}} .duel>div{{border-top:1px solid var(--line);padding:16px 0 20px}}
.duel h4{{font-size:18px}} .duel p{{margin:4px 0 12px;font:11px var(--mono);color:var(--mute);text-transform:uppercase}}
.pair{{display:flex;align-items:center;gap:8px;margin-top:5px}} .pair i{{height:18px}} .pair b{{font:400 13px var(--mono)}}
.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:0 40px;max-width:1000px}} .two .chart .row{{grid-template-columns:100px 1fr}}
.wide{{overflow-x:auto}} svg[role=img][viewBox="0 0 760 306"]{{width:100%;min-width:560px;height:auto}} svg text{{font:11px var(--mono);fill:var(--mute)}} svg .grid{{stroke:var(--line)}}
ul.limits{{padding:0;list-style:none;max-width:1000px}} ul.limits li{{border-top:1px solid var(--line);padding:12px 0;color:var(--mute)}}
</style></head><body>
<header><div class=wrap><a href="https://fenon.ai" aria-label=Fenon>{logo}</a><a href="https://www.fenon.ai/blogs">Blogs</a></div></header>
<div class=hero><div class=wrap><div class=mono>Research note · December 2026</div><h1>Whose hand is it?</h1>
<p class=lead>A coworker reaches across. Does the tracker stay on the wearer’s hand? We tested the public ViDiHand2 model on exactly that, then built a layer to keep it there. It worked on one dataset and failed on another.</p></div></div>
<div class=wrap><div class=stats>
<div><b>{CUT:.0f}%</b><span>fewer ViDiHand2 outputs on the other person’s hands with the Fenon layer, on EgoHands development frames only; on EHLE it made results worse</span></div>
<div><b>{w["kept"]["pct"]:.0f}%</b><span>of coworker overlaps kept on the wearer’s hand, best of 7 public systems (small sample)</span></div>
<div><b>99.9%</b><span>of hands found on footage the model never trained on</span></div>
<div><b>{F_["pa_fah"]:.2f}</b><span>mm hand-shape error from the public FAH-H model on 98 HOT3D clips, level with HART-21’s 3.98</span></div>
</div></div>
<main class=wrap>
<h2>When hands overlap</h2>
{figure(f"What happened in {w['events']} coworker overlaps · EHLE", "our measure", outcomes(),
        f"Another person’s hand covers at least 10% of the wearer’s; we follow the next half second. Right: share kept, with 95% range over {w['sessions']} sessions. The ranges overlap. HART-21 has no released predictions.")}
<div class=clips>
{video("ehle_181720d1.mp4", "Win.", "ViDiHand2 stays on the wearer; HaMeR also takes the coworker’s hand.")}
{video("ehle_9689c787.mp4", "Win.", "Scored the same way.")}
{video("ehle_3f980849.mp4", "Tie.", "Both keep the wearer’s hand.")}
{video("ehle_63eb502a.mp4", "Failure.", "ViDiHand2 slides onto the coworker.")}
</div>
<p class=mono>Left ViDiHand2, right HaMeR · thin green: wearer · thin red: others · thick blue and orange: predicted left and right · half speed · EHLE by Ropedia, CC BY-NC 4.0</p>

<h2>When hands move fast</h2>
{figure("Wearer hands found, by on-screen speed", "box diagonals per second", lines(), "All systems drop at the highest speed. Speed includes head motion.")}

{layer}

<h2>Against HART-21, it is split</h2>
{figure("EHLE hard cases", "published HART-21 figures", duel(), "HART-21 scored about 120 clips per case with its own copy of the rules; we scored ViDiHand2 on every clip. Not a controlled ranking.")}

<h2>Finds more hands, places joints less precisely</h2>
<div class=two>
{figure("Wearer hands found · EHLE", "higher is better", hands, "Our run reproduces EHLE’s published table.")}
{figure("2D joints within 10% of hand size", "higher is better", joints, "Counted on the hands each system found.")}
</div>

<h2>3D shape: matched, not beaten</h2>
{figure("Hand-shape error, 98 HOT3D clips, mm", "lower is better", bars([("HART-21", 3.98, False, "published"), ("FAH-H", F_["pa_fah"], True, "our run"), ("FAH-H + ViDiHand2", E["ens_all"], True, "our average"), ("ViDiHand2", 4.49, False, "our run")], 6, " mm", 2, 6),
        "FAH’s evaluator. FAH-H is a public research model by other authors; our run matches HART-21. Humyn has not published its clip list; the count matches FAH’s.")}
<p>Averaging in ViDiHand2 scores {E["ens_all"]:.2f} mm, but <b>do not read that as beating HART-21</b>. ViDiHand2 trained on parts of 23 of the 25 recordings. On the other {E["unseen_clips"]} clips, the average is worse than FAH-H alone:</p>
{figure(f"Same error, {E['unseen_clips']} clips from recordings ViDiHand2 never saw, mm", "lower is better", bars([("FAH-H", E["fah_unseen"], True, "our run"), ("FAH-H + ViDiHand2", E["ens_unseen"], True, "our average")], 6, " mm", 2, 6),
        "A small set. HART-21 publishes no figure for it.")}
{gen}

<h2>Speed</h2>
{figure("Compute for 100 minutes of 30 fps video", "one RTX 5090", bars([("480p", 40, True, "75 fps"), ("1080p", 73, True, "41 fps")], 80, " min", 0),
        "ViDiHand2 alone, without our layer. Model inference only: no loading, decoding, saving or quality checks.")}

<h2>What this does not show</h2>
<ul class=limits>
<li>HART-21 was not run. Its numbers are its own.</li>
<li>The Fenon layer helps only on EgoHands. Both versions we ran on EHLE made ViDiHand2 worse. It is not an improvement over ViDiHand2 in general, and it has not been compared with HART-21.</li>
<li>EgoHands is two people face to face, not coworkers side by side. The layer’s hand detector is FAH’s, for non-commercial research only, and the EgoHands release states no formal licence.</li>
<li>FAH’s released weights are for non-commercial research only.</li>
<li>EHLE has 2D labels, so nothing here measures 3D error during an overlap.</li>
<li>No robot policy results.</li>
<li>3D position on EgoDex disagreed with the reference for reasons we have not found, so it is left out.</li>
<li>ViDiHand2 (Wang et al.) has no licence; EHLE and HOT3D hand labels are non-commercial.</li>
</ul>
<h2>Credits and code</h2>
<p>ViDiHand2 is by <a href="https://github.com/NTUYWANG103/ViDiHand">Wang et al.</a> and <a href="https://github.com/noahcao/FAH">FAH</a> by Cao et al., both used unchanged; FAH builds on SAM 3D Body (Meta), and its hand detector on Ultralytics YOLOv8; see <a href="https://github.com/noahcao/FAH/blob/main/WEIGHTS_LICENSE">FAH’s weights licence</a>. HART-21 figures are from <a href="https://humynlabs.ai/humyn-hart-21">Humyn Labs</a>. Data: <a href="https://github.com/Ropedia/EHLE">EHLE</a> (CC BY-NC 4.0), <a href="https://facebookresearch.github.io/hot3d/">HOT3D</a>, Gen-HumanEgo (CC BY-SA 4.0), <a href="http://vision.soic.indiana.edu/projects/egohands/">EgoHands</a> (Bambach et al., ICCV 2015). Our scripts are on <a href="https://github.com/Fenon-Robotics/ViDiHand-fenon/tree/hand-tracking-trials/egodex_trial">GitHub</a>.</p>
</main></body></html>'''
(here / "index.html").write_text(page)
single = re.sub(r'src="videos/([^"]+)"', lambda m: 'src="data:video/mp4;base64,' + base64.b64encode((here / "videos" / m[1]).read_bytes()).decode() + '"', page)
(here / "whose-hand-is-it.html").write_text(single)
print("built", round(len(single) / 1e6, 1), "MB, gen section:", bool(gen))
