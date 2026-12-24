"""Evidence 13: align secondlife-ai/anti-spoofing images like CASIA (prep_casia.py detector + OULU reference framing).
Output ext/secondlife/sl_224.npy, sl_index.csv (path, cls, attack_type, found). No labels or scores are used for alignment."""
import csv, glob, os
import numpy as np
from PIL import Image, ImageOps
import prep_casia as P
R = P.ROOT
pairs = np.load(os.path.join(R, "MM", "pairs.npy"), mmap_mode="r")
idx = list(csv.DictReader(open(os.path.join(R, "MM", "index.csv"))))
train = [i for i, r in enumerate(idx) if r["dataset"] == "oulu" and r["split"] == "train"]
sample = np.random.default_rng(0).choice(train, 300, replace=False)
ref = np.median([np.array(h) / 224 for h in (P.detect(np.asarray(pairs[i, 0, 0])) for i in sample) if h], axis=0)
files = sorted(f for ext in ("jpg", "jpeg", "png") for f in glob.glob(f"ext/secondlife/*/*.{ext}"))
rows, out = [], []
for f in files:
    cls = os.path.basename(os.path.dirname(f)); im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
    sc = min(1.0, 640 / max(im.size)); sm = np.asarray(im.resize((round(im.width * sc), round(im.height * sc)), Image.BILINEAR))
    d = P.detect(sm)
    if d is None: rows.append((f, cls, 0)); continue
    cx, cy, s = [v / sc for v in d]; side = s / ref[2]; x0, y0 = cx - ref[0] * side, cy - ref[1] * side
    out.append(np.asarray(im.crop((round(x0), round(y0), round(x0 + side), round(y0 + side))).resize((224, 224), Image.BICUBIC)))
    rows.append((f, cls, 1))
np.save("ext/secondlife/sl_224.npy", np.stack(out))
w = csv.writer(open("ext/secondlife/sl_index.csv", "w", newline="")); w.writerow(["path", "cls", "found"]); w.writerows(rows)
import collections; c = collections.Counter((r[1], r[2]) for r in rows)
for k in sorted({r[1] for r in rows}): print(k, "found", c[(k, 1)], "of", c[(k, 0)] + c[(k, 1)])
print("TOTAL", len(out), "of", len(rows))
