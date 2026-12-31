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
| `filter_vids.py`, `finger_vids.py` | Videos for the research note | |

Set `FFMPEG` to an ffmpeg binary for `finger_vids.py` if none is on the path.
