"""Decode CelebA-Spoof test parquet shards -> ext/celebaspoof/cs_224.npy (uint8 N,224,224,3) + cs_labels.npy (1 = live)."""
import glob, io, numpy as np, pyarrow.parquet as pq
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
fs = sorted(glob.glob("ext/celebaspoof/data/*.parquet"))
N = sum(pq.ParquetFile(f).metadata.num_rows for f in fs)
X = np.lib.format.open_memmap("ext/celebaspoof/cs_224.npy", mode="w+", dtype=np.uint8, shape=(N, 224, 224, 3))
y = np.zeros(N, np.int8); o = 0; skipped = 0
def dec(b): return np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((224, 224), Image.BILINEAR))
with ThreadPoolExecutor(8) as ex:
    for f in fs:
        d = pq.read_table(f).to_pydict()
        ok = [i for i, c in enumerate(d["cropped_image"]) if c is not None and c.get("bytes")]; skipped += len(d["labels"]) - len(ok)
        n = len(ok)
        X[o:o + n] = np.stack(list(ex.map(dec, [d["cropped_image"][i]["bytes"] for i in ok])))
        y[o:o + n] = 1 - np.array([d["labels"][i] for i in ok])  # file: 0 live, 1 spoof -> here 1 = live
        o += n; print(f, o, "skipped so far", skipped, flush=True)
X.flush(); np.save("ext/celebaspoof/cs_labels.npy", y[:o]); print("DONE kept", o, "of", N, "skipped (no image bytes)", skipped, "live", int(y[:o].sum()))
