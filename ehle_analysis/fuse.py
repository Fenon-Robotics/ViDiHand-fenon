"""Keep ViDiHand2's boxes, sides and scores; borrow only 2D keypoints from other released EHLE predictions.

A donor hand is used when its box overlaps the ViDiHand2 box by IoU >= GATE; the first donor listed wins. Labels are never read.

Run from the EHLE checkout:  python fuse.py OUT_DIR hamer [wilor ...]"""
import glob, json, os, sys

GATE = 0.5

def run_dir(name):
    return os.path.dirname(glob.glob(f"runs/{name}/**/system.json", recursive=True)[0])

def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1]); i = max(w, 0) * max(h, 0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0

def main(out, donors):
    base, dirs = run_dir("vidihand2"), [run_dir(n) for n in donors]
    os.makedirs(out, exist_ok=True)
    system = json.load(open(f"{base}/system.json"))
    system["name"] = "ViDiHand2 + " + " + ".join(donors) + " keypoints"
    json.dump(system, open(f"{out}/system.json", "w"))
    for path in glob.glob(f"{base}/*.json"):
        clip = os.path.basename(path)
        if clip == "system.json":
            continue
        data = json.load(open(path))
        others = [{f["frame"]: f.get("hands") or [] for f in json.load(open(f"{d}/{clip}")).get("left", [])}
                  if os.path.exists(f"{d}/{clip}") else {} for d in dirs]
        for frame in data.get("left", []):
            used = [set() for _ in others]
            for hand in sorted(frame.get("hands") or [], key=lambda h: -(h.get("score") or 0)):
                for k, donor in enumerate(others):
                    found = donor.get(frame["frame"], [])
                    cands = [(iou(hand["box"], o["box"]), j) for j, o in enumerate(found) if o.get("kp2d") and o.get("box") and j not in used[k]]
                    if cands and max(cands)[0] >= GATE:
                        j = max(cands)[1]
                        used[k].add(j)
                        hand["kp2d"] = found[j]["kp2d"]
                        break
        json.dump(data, open(f"{out}/{clip}", "w"))

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
