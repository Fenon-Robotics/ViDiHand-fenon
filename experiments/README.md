# Experiments

Scripts behind the numbers on the [research note](https://fenon-robotics.github.io/ViDiHand-fenon/). They expect an
[EHLE](https://github.com/Ropedia/EHLE) checkout at `~/fenon/EHLE`; run the EHLE ones from inside it. All scores here are our
own unless a line says it used the official scorer.

| Script | Question | Result |
|---|---|---|
| `stronger.py` | Do close-up models read fingers better inside ViDiHand2's boxes? | `results/stronger.json` (150 hands) |
| `bysize.py` | The same, split by hand size | FAH-H ahead at every size: small hands ViDiHand2 38%, FAH-H 62% (573 hands) |
| `res.py` | Does higher input resolution help? Needs a GPU | Yes: 720 vs 480, finger points right (misses counted) 42.3% to 46.8% on 100 clips; 1088 does not fit on a 32 GB card | `results/res_480.json`, `results/res_720.json` |
| `../egodex_trial/layer_sweep.py`, `layer_score.py` | Can blocks be skipped or the model stopped early? No: full model best on 29 HOT3D clips | `results/layer_sweep.json` |
| `overlap.py` | In failed coworker overlaps, does another model still see the wearer's hand? | `results/overlap.json` |
| `follow.py` | Does following the hand's path fix those overlaps? No | `results/follow.json` |
| `why.py` | Why not | prints counts |
| `look.py` | Does picking the box that looks like the wearer's hand fix them? Not yet: 57 of 86, plain ViDiHand2 58 | `results/look.json` |
| `look_confirmed_memory.py` | Can looks tell the hands apart if the memory is right (uses labels)? Yes, 122 of 143 | prints counts |
| `session_look.py` | Same, with the memory taken from the whole recording session (offline)? Better at telling hands apart (99 of 147), no more overlaps kept: 58 of 86 | `results/session_look.json` |
| `stier_events.py`, `stier_run.py` | Does a published hand picker (STIER) fix the overlaps? A perfect picker could keep 69 of 86 | No: 37 of 86 kept (ViDiHand2 58), with our candidate boxes in place of STIER's own | `results/stier.json` |
| `combine_fingers.py`, then `combine_boxes.py` | Several released readers combined, boxes no other system sees dropped (offline, no labels): official keypoint recall 46.4% (ViDiHand2 31.7%), false boxes 0.020 | `results/combined.json` |
| `scorecard/` (below) | All 27 HART-21 targets on the clips [hand-pose-evals](https://github.com/Fenon-Robotics/hand-pose-evals) used for FenHands | ViDiHand2 + FAH-H clears 12, ViDiHand2 alone 6, FenHands reports 23 | `results/scorecard.json` |
| `scorecard/run_combined.sh` | A combined tracker built on FenHands and 13 released models | 26 of 27 on the clips it was built on | `results/scorecard_combined.json` |
| `same_clips.py` | Our combined setup on FenHands' 69 EHLE clips | Finger points 44.4% (their main model 30.9%, second model 47.4%), hands found 77.2% (72.3%, 75.5%) | `results/same_clips.json` |
| `filter_vids.py`, `finger_vids.py` | Videos for the research note | |

Set `FFMPEG` to an ffmpeg binary for `finger_vids.py` if none is on the path.

## The 27-target scorecard

Three setups, fixed before scoring: **V** is ViDiHand2 as released; **F** keeps ViDiHand2's hands and sides and has FAH-H place the
21 joints inside each box; **M** is the average of the two. Needs a hand-pose-evals checkout (`$R`), its `hand_tracking_toolkit`
commit for HOT3D, MANO files and an empty work folder (`$W`, several GB of public downloads). FAH's weights are non-commercial.

```sh
cd $W                                    # ViDiHand2's Python, PYTHONPATH=$R:/path/to/hand_tracking_toolkit
python $R/tools/hot3d_slices.py; python $R/tools/interhand_views.py
for set in egodex giga hot3d inter; do python $S/scorecard/prepare.py $R $set; done
cd ViDiHand-fenon; PYTHONPATH=. python experiments/scorecard/run_v.py $W
cd EHLE;  MANO_DIR=/path/to/mano FAH_PYTHON $S/scorecard/run_f.py $W $R
cd EHLE;  python $S/scorecard/score.py $W $R scorecard.json
```

`$S` is this `experiments` folder. EHLE uses the official evaluator on 69 clips; the other four sets use `score.py` from
hand-pose-evals. FenHands' figures are copied from that repository, not rerun.

### The combined tracker (setup X)

`scorecard/run_combined.sh WORK` runs everything on a prepared set folder and writes `preds/X` and `ehle/X`; labels are not read.

- **3D sets:** FenHands' candidate model as released. On narrow studio-type cameras (vertical focal length at least the image height)
  the finger pose moves 15 % toward seven extra FAH-H reads of the same hand (`reread.py`, `combine_3d.py`).
- **EHLE:** 12 released systems plus FAH-H's own detector propose boxes; overlapping ones are grouped, FAH-H reads the four strongest
  groups per frame, and small networks pick at most one left and one right wearer hand and correct the box. Joints are a weighted
  median of five readers (`ehle_fuse.py`, `ehle_read.py`, `ehle_combined.py`; weights `ehle_combined.pt`).

The EHLE networks are fitted on the labels of the 69 development clips. Quote only results with recording sessions held out, or on other
clips. `ehle_combined.py run` on those 69 clips is an in-sample result and too good.

On the development clips it clears 26 of the 27 targets (`results/scorecard_combined.json`); the miss is GigaHands hand shape.
These are the clips it was built on. The weights `ehle_combined.pt` are not in the repository.

**Fresh clips** (`fresh_sets.py`, seed 2027, scored once with the code unchanged; `results/scorecard_fresh.json`): V 4, F 9, D 12,
FenHands' two models run by us 22 and 22, combined 24 of 27. FenHands may have trained on some of the fresh GigaHands people.
