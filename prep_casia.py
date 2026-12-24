"""Re-crop CASIA-FASD so its face framing matches the OULU-NPU crops in MM/pairs.npy.

The CASIA 256 px crops are much looser (black borders) than our OULU crops. The same face detector
(scikit-image LBP cascade) is run on OULU crops to find where a face sits in them (median centre and
size), then every CASIA video is cropped so that its median detection lands in the same place.
No labels and no model scores are used.

Input : FAS_casia/casia_256_uint8.npy + casia_256_index.csv (from datasets_archive, extracted to FAS_casia/)
Output: FAS_casia/casia_aligned_224.npy (same row order), FAS_casia/align_check.png
"""
import collections, csv, os
import numpy as np
from PIL import Image
from skimage import data
from skimage.feature import Cascade

ROOT = os.path.dirname(os.path.abspath(__file__))
DET = Cascade(data.lbp_frontal_face_cascade_filename())


def detect(img):
    """Largest face as (cx, cy, side) in pixels, or None."""
    h = img.shape[0]
    found = DET.detect_multi_scale(img, scale_factor=1.15, step_ratio=1, min_size=(int(h * .25),) * 2,
                                   max_size=(h, h), min_neighbor_number=3)
    if not found:
        return None
    d = max(found, key=lambda d: d["width"])
    return d["c"] + d["width"] / 2, d["r"] + d["height"] / 2, (d["width"] + d["height"]) / 2


def main():
    # 1. where does a face sit inside an OULU crop?
    pairs = np.load(os.path.join(ROOT, "MM", "pairs.npy"), mmap_mode="r")
    idx = list(csv.DictReader(open(os.path.join(ROOT, "MM", "index.csv"))))
    train = [i for i, r in enumerate(idx) if r["dataset"] == "oulu" and r["split"] == "train"]
    sample = np.random.default_rng(0).choice(train, 300, replace=False)
    hits = [detect(np.asarray(pairs[i, 0, 0])) for i in sample]
    ref = np.median([np.array(h) / 224 for h in hits if h], axis=0)
    print(f"OULU: detected {sum(h is not None for h in hits)}/300 | face centre x {ref[0]:.3f} y {ref[1]:.3f} size {ref[2]:.3f}")

    # 2. align CASIA, one crop box per video
    d = os.path.join(ROOT, "FAS_casia")
    imgs = np.load(os.path.join(d, "casia_256_uint8.npy"), mmap_mode="r")
    rows = list(csv.DictReader(open(os.path.join(d, "casia_256_index.csv"))))
    vids = collections.defaultdict(list)
    for i, r in enumerate(rows):
        vids[(r["split"], r["video"])].append(i)
    boxes = {}
    for k, ids in vids.items():
        h = [b for b in (detect(np.asarray(imgs[i])) for i in ids) if b]
        if h:
            boxes[k] = np.median(np.array(h), axis=0)
    print(f"CASIA: face found in {len(boxes)}/{len(vids)} videos")
    fallback = np.median(np.array(list(boxes.values())), axis=0)
    out = np.empty((len(imgs), 224, 224, 3), np.uint8)
    for k, ids in vids.items():
        cx, cy, s = boxes.get(k, fallback)
        side = s / ref[2]
        x0, y0 = cx - ref[0] * side, cy - ref[1] * side
        for i in ids:  # PIL fills any area outside the source image with black
            im = Image.fromarray(np.asarray(imgs[i])).crop((round(x0), round(y0), round(x0 + side), round(y0 + side)))
            out[i] = np.asarray(im.resize((224, 224), Image.BICUBIC))
    np.save(os.path.join(d, "casia_aligned_224.npy"), out)

    sheet = Image.new("RGB", (224 * 8, 224 * 4))
    rng = np.random.default_rng(1)
    for k, i in enumerate(rng.choice(len(out), 16, replace=False)):
        sheet.paste(Image.fromarray(out[i]), (224 * (k % 8), 224 * (k // 8)))
    for k, i in enumerate(rng.choice(train, 16, replace=False)):
        sheet.paste(Image.fromarray(np.asarray(pairs[i, 0, 0])), (224 * (k % 8), 224 * (2 + k // 8)))
    sheet.save(os.path.join(d, "align_check.png"))


if __name__ == "__main__":
    main()
