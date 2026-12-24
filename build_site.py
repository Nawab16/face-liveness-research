"""Static project website: architecture, results and an interactive threshold demo (aggregated score counts only)."""
import json, os, shutil
import numpy as np

exec(open("cal_analyze.py", encoding="utf-8").read().split("models = sorted(")[0])
os.makedirs("site/img", exist_ok=True)


def pack(z, y):
    return {"live": np.round(np.sort(z[y == 1]), 5).tolist(), "attack": np.round(np.sort(z[y == 0]), 5).tolist()}


data = {}
src = float(lg(float(Z["ms_soup|thr"])))
for key, name in (("casia", "CASIA-FASD"), ("unseen", "Replay samples"), ("nuaa", "NUAA")):
    z = lg(Z[f"ms_soup|{key}"]); y = Z[f"y_{key}"].astype(int)
    data[name] = dict(pack(z, y), source=src, gmm=float(u2(z)))
SL = np.load("sl_scores.npz", allow_pickle=True)
z = lg(SL["ms_soup"]); data["Web set (hard case)"] = dict(pack(z, SL["y"].astype(int)), source=src, gmm=float(u2(z)))
json.dump(data, open("site/scores.json", "w"), separators=(",", ":"))
for a, b in (("f1_architecture", "architecture"), ("f4_system", "system"), ("f5_sequence", "sequence")):
    shutil.copy(f"diagrams/report/{a}.png", f"site/img/{b}.png")
for n, v in data.items():
    live, att = np.array(v["live"]), np.array(v["attack"])
    for t in ("source", "gmm"):
        bp, ap = 100 * (live < v[t]).mean(), 100 * (att >= v[t]).mean()
        print(f"{n:22s} {t:6s} t={v[t]:6.2f} BPCER {bp:5.1f} APCER {ap:5.1f} ACER {(bp + ap) / 2:5.1f}")
