# Where ViDiHand2 struggles

Measured on EHLE, a public set of 3,600 first-person clips, using ViDiHand2's released predictions unless stated.
"Why" is our reading of the code unless the text says it was tested.

| Pain point | What we measured | Why we think it happens |
| --- | --- | --- |
| Follows a coworker's hand | In 86 overlaps it stayed on the wearer 67%, jumped to the coworker 26%, lost the hand 7% | It has one "left" and one "right" slot and no idea of who a hand belongs to |
| Draws fingers in the wrong place | Only 49% of joints on found hands are close enough | Tested: the points are already poor when first read from the picture. We think the lack of a close-up is the reason |
| Misses tiny hands | 30% found for the smallest, 95% for large ones | The video part sees the picture in 32-pixel blocks |
| Struggles with gloves and other people | 76% found with gloves, 80% with others in view | Not yet known |
| Misses more during fast motion | 90% found when slow, 81% at the fastest | Possibly the step that smooths movement over time. Not tested |
| 3D distance can be off | Our EgoDex trial put hands about 1.24 times too far away | Not yet known. The reference data may also be at fault |

## Where the finger points go wrong

300 clips, 7,783 hands, ViDiHand2 run by us. Share of finger points close enough, scored on the same hands after each step:

| Step | All points | Fingertips |
| --- | --- | --- |
| First rough guess | 41.0% | 38.7% |
| Rough guess, adjusted | 43.2% | 40.3% |
| Closer read of the picture | **50.1%** | **46.9%** |
| Same read, combined across frames | 50.1% | 46.9% |
| Final answer, after the 3D hand | 47.8% | 41.1% |

The closer read is only right half the time, so that is the main problem. Building the 3D hand afterwards then loses
a little more, mostly at the fingertips.

The overlap test is our own measure, on a small sample. The EgoDex result comes from our own ten-clip run.
