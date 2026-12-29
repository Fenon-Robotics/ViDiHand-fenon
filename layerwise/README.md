# Layer-by-layer test

Which of ViDiHand2's 16 video layers does the finger accuracy depend on? `layers.py` runs the same EHLE clips once
unchanged, then once with each layer weakened to half, and records hands found, finger points and fingertips.

From the repository root, on a GPU, with an [EHLE](https://github.com/Ropedia/EHLE) checkout and its data:

    PYTHONPATH=.:../EHLE python layerwise/layers.py ../EHLE/data results/layers.json 40 0.5

The last two numbers are how many clips to use and how much of the layer to keep (0 switches its update off).

**Status:** no results yet. The scoring part has been checked on made-up predictions with known answers. The model
run has not been tried on a GPU.

A layer that hurts when weakened is one the result depends on. That does not show the layer is faulty.
These scores are our own and cannot be compared with published EHLE numbers.
