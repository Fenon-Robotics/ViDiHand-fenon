"""Writes index.html. Numbers are copied from ../PAIN_POINTS.md and the run.sh results.   python3 build.py"""
from pathlib import Path

def bars(rows):
    return "".join(f'<div class="row{" us" if hi else ""}"><span>{name}</span><div><i style="width:{v * .85:.1f}%"></i><b>{v:g}%</b></div></div>'
                   for name, v, hi in rows)

def chart(title, rows, note):
    return f"<figure><h3>{title}</h3>{bars(rows)}<figcaption>{note}</figcaption></figure>"

steps = [("Watch the video", "A video model looks at several frames at once, on a shrunken copy of the picture.", ""),
         ("Ask “where is the left hand? the right?”", "It has exactly two answers to give.", "Can pick a coworker’s hand"),
         ("Mark 21 points on each hand", "Fingertips, knuckles and wrist.", "Right only half the time (tested)"),
         ("Fit a 3D hand", "A standard hand shape is bent to match the points.", "Steps 4 and 5 together lose a little, mostly fingertips (tested)"),
         ("Work out distance and smooth the motion", "Guesses how far away each hand is, then steadies it over time.", "May blur fast moves (not tested)")]
flow = "".join(f'<li><div><b>{t}</b><p>{d}</p></div>{f"<em>{w}</em>" if w else ""}</li>' for t, d, w in steps)

page = f"""<!DOCTYPE html>
<html lang=en><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Where ViDiHand2 struggles</title>
<meta name="claude:search" content="A plain-language research note on the ViDiHand2 hand tracker. It shows the model as five steps, charts where it struggles on first-person video, and lists what we are trying next.">
<style>
:root{{--ink:#090A09;--mute:#5E605A;--line:#D9D9D0;--stone:#979A8E;--orange:#FF5402;--rust:#A1370A}}
body{{margin:0 auto;max-width:720px;padding:40px 20px 80px;background:#fff;color:var(--ink);font:17px/1.65 Inter,"Helvetica Neue",Arial,sans-serif;color-scheme:light}}
h1{{font-size:clamp(34px,7vw,52px);line-height:1.08;margin:8px 0 16px;letter-spacing:-.025em;font-weight:500}}
h2{{font-size:28px;margin:64px 0 8px;font-weight:500;letter-spacing:-.02em}} h3{{font-size:16px;margin:0 0 12px}}
.kicker,em,figcaption{{font-size:13px;color:var(--mute)}} a{{color:var(--rust)}}
ol{{padding:0;list-style:none;counter-reset:s}} ol li{{counter-increment:s;display:flex;flex-wrap:wrap;gap:8px 20px;align-items:center;border-top:1px solid var(--line);padding:14px 0}}
ol li>div{{flex:1 1 340px}} ol li b::before{{content:counter(s) ". "}} ol li p{{margin:0;color:var(--mute);font-size:15px}}
ol li em{{flex:0 1 220px;font-style:normal;border-left:3px solid var(--orange);padding-left:10px;color:var(--ink)}}
figure{{margin:24px 0}} figcaption{{border-top:1px solid var(--line);padding-top:8px;margin-top:10px}}
.row{{display:grid;grid-template-columns:minmax(90px,200px) 1fr;gap:12px;align-items:center;margin:6px 0;font-size:14px}}
.row div{{display:flex;align-items:center;gap:8px}} .row i{{height:20px;background:var(--stone);border-radius:0 4px 4px 0}} .row.us i{{background:var(--orange)}} .row b{{font-weight:500}}
</style></head><body>
<div class=kicker>Fenon research note · December 2026</div>
<h1>Where ViDiHand2 struggles, and what we are doing about it</h1>
<p>ViDiHand2 is a public model, built by researchers at other universities, that follows both hands in video filmed from a person’s own point of view.
It is good at finding hands. It is weaker at knowing whose they are and exactly where the fingers go.</p>

<h2>How it works, in five steps</h2>
<p>The orange notes are where things go wrong. Those marked “tested” we have measured. The others come from reading the code.</p>
<ol>{flow}</ol>

<h2>What it does well</h2>
<p>On 3,600 test clips it found <b>88%</b> of the wearer’s hands, and when it found one it called left and right correctly more than <b>99%</b> of the time.</p>

<h2>Pain point 1: it can follow the wrong person</h2>
<p>A coworker reaches across. The model should stay on your hand. Often it does not.</p>
{chart("What happened in 86 overlaps", [("Stayed on the wearer", 67, False), ("Jumped to the coworker", 26, True), ("Lost the hand", 7, False)], "Our own measure, on a small sample.")}

<h2>Pain point 2: fingers land in the wrong place</h2>
<p>Finding the hand is not enough. On hands it did find, only <b>49%</b> of the finger points were close enough to count.
Even after we used the answers to fix each hand’s position, size and tilt, only 73% were. So the finger shape itself is often wrong.</p>
<p>We then checked the finger points after each step, to find where they go bad.</p>
{chart("Fingertips close enough, after each step", [("First rough guess", 38.7, False), ("Closer read of the picture", 46.9, False), ("Final answer, after the 3D hand", 41.1, True)],
       "300 clips, the same 7,783 hands at every step. Counting all 21 points: 41.0%, 50.1% and 47.8%.")}
<p>Two things show up. The model is already wrong half the time when it first reads the picture. Then fitting the 3D hand makes fingertips a bit worse.</p>

<h2>Pain point 3: small hands get missed</h2>
{chart("Wearer hands found, by how big the hand looks", [("Tiny", 30, True), ("Small", 76, False), ("Medium", 88, False), ("Medium-large", 93, False), ("Large", 95, False)],
       "Size is the hand’s short side as a share of picture height: under 4.5%, 4.5–8%, 8–12%, 12–16%, 16–24%. The tiny group is small (932 examples).")}

<h2>What we are doing</h2>
<h3>Tried: borrow better fingers</h3>
<p>We kept ViDiHand2’s hands and swapped in finger points from HaMeR, another public model that looks closely at each hand. No new training.</p>
{chart("Finger points correct, counting missed hands as wrong", [("ViDiHand2 alone", 31.7, False), ("With HaMeR fingers", 41.3, True)],
       "All 3,600 clips. A first look: we tried three donor setups on the test clips themselves. Humyn’s HART-21, a published system tested on different clips, reports up to 55%.")}
<h3>Next</h3>
<ul>
<li><b>Close-up fingers.</b> Cut out each hand ViDiHand2 finds and study it at full size.</li>
<li><b>Whose hand.</b> Consider every hand in view, then decide which two belong to the wearer and keep following them. Our first add-on for this helped on one dataset and made another worse, so it needs more work.</li>
<li><b>Keep the better reading.</b> Use the points from the closer read for the flat picture, instead of the ones rebuilt from the 3D hand. A small, cheap gain.</li>
</ul>

<h2>Keep in mind</h2>
<p>These are tests on public data, not on real work footage. Labels are 2D, so they say nothing about 3D accuracy. Some of these models and datasets are for non-commercial use only.</p>
<p class=kicker>ViDiHand2: <a href="https://github.com/NTUYWANG103/ViDiHand">Wang et al.</a> · HaMeR: <a href="https://github.com/geopavlakos/hamer">Pavlakos et al.</a> · Test data: <a href="https://github.com/Ropedia/EHLE">EHLE by Ropedia</a>, CC BY-NC 4.0 · <a href="https://humynlabs.ai/humyn-hart-21">HART-21</a></p>
</body></html>
"""
Path(__file__).with_name("index.html").write_text(page)
