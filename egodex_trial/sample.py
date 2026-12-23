import time, numpy as np, torch
from utils.io import load_sample, save_video
from utils.visualizer import Visualizer
from vidihand_v2.inference import load_model
t = time.time(); model = load_model(); print(f"load {time.time()-t:.0f}s", flush=True)
s = load_sample("datasets/sample/plant.mp4", "datasets/sample/plant_camera.json")
t = time.time(); p = model(s); dt = time.time() - t
n = len(s["video"])
print(f"{n} frames in {dt:.1f}s; hands valid per side {p['joint']['valid'].sum(0)}; peak GPU {torch.cuda.max_memory_allocated()/1e9:.1f} GB")
save_video("results/vidihand_v2/plant/mano.mp4", Visualizer().render_mano(p["mano"], s["video"], s["K"]), s["fps"])
