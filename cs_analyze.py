"""Evidence 9 analysis: AUC/EER/operating point + rules R9.1-R9.3 on CelebA-Spoof test."""
import os, numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve
R = os.path.dirname(os.path.abspath(__file__)); rng = np.random.default_rng(0)
D = {}
for f in ("clip", "other"):
    p = os.path.join(R, f"cs_scores_{f}.npz")
    if os.path.exists(p):
        z = np.load(p); D.update({k: z[k] for k in z.files}); y = z["ycs"]; ydev = z["ydev"]
names = sorted({k.split("|")[0] for k in D if "|" in k})
def eer_thr(yv, s):
    fpr, tpr, th = roc_curve(yv, s); i = np.argmin(np.abs(fpr - (1 - tpr))); return th[i]
def metrics(yv, s, thr):
    att = s[yv == 0] >= thr; bon = s[yv == 1] < thr
    return att.mean() * 100, bon.mean() * 100
def eer(yv, s):
    fpr, tpr, _ = roc_curve(yv, s); i = np.argmin(np.abs(fpr - (1 - tpr))); return (fpr[i] + 1 - tpr[i]) * 50
for sd in range(6): pass
if all(f"b16_seed{i}|cs" in D for i in range(6)):
    D["ens_all6|cs"] = np.mean([D[f"b16_seed{i}|cs"] for i in range(6)], 0); D["ens_all6|dev"] = np.mean([D[f"b16_seed{i}|dev"] for i in range(6)], 0)
    names = sorted({k.split("|")[0] for k in D if "|" in k})
rows = []; A = {}
for n in names:
    s = D[n + "|cs"]; a = roc_auc_score(y, s) * 100; A[n] = a
    thr = eer_thr(ydev, D[n + "|dev"]); ap, bp = metrics(y, s, thr)
    rows.append((n, a, eer(y, s), thr, ap, bp, (ap + bp) / 2))
def ci(n, B=500):
    s = D[n + "|cs"]; idx = np.arange(len(y)); v = []
    for _ in range(B):
        j = rng.choice(idx, len(idx)); v.append(roc_auc_score(y[j], s[j]) * 100)
    return np.percentile(v, [2.5, 97.5])
out = [f"CelebA-Spoof test: {len(y)} images, live {int(y.sum())}, spoof {int((1-y).sum())}", "",
       "| model | AUC | 95% CI (image bootstrap) | EER | dev-thr | APCER | BPCER | ACER |", "|---|---|---|---|---|---|---|---|"]
keyc = [n for n in names if n.startswith(("b16_seed", "soup", "ens"))]
for r in rows:
    c = ci(r[0]) if r[0] in keyc else None
    out.append(f"| {r[0]} | {r[1]:.2f} | {'[%.2f, %.2f]' % tuple(c) if c is not None else '-'} | {r[2]:.2f} | {r[3]:.3f} | {r[4]:.1f} | {r[5]:.1f} | {r[6]:.1f} |")
b = [A[f"b16_seed{i}"] for i in range(6)] if "b16_seed0" in A else []
if b:
    r91 = (A["soup_all6"] >= np.median(b) and A["soup_all6"] >= min(b) and A["soup_012"] >= np.median(b[:3]) and A["soup_345"] >= np.median(b[3:]))
    r92 = abs(A["soup_all6"] - A["ens_all6"]) <= 1.0
    out += ["", f"single-seed AUC B/16: {np.round(b, 2).tolist()} median {np.median(b):.2f}",
            f"R9.1 soup safety: all6 {A['soup_all6']:.2f} (>= median {np.median(b):.2f}, >= min {min(b):.2f}); 012 {A['soup_012']:.2f} vs median {np.median(b[:3]):.2f}; 345 {A['soup_345']:.2f} vs median {np.median(b[3:]):.2f} -> {r91}",
            f"R9.2 soup vs ensemble: |{A['soup_all6']:.2f} - {A['ens_all6']:.2f}| = {abs(A['soup_all6']-A['ens_all6']):.2f} <= 1.0 -> {r92}"]
    casia = {**{f"b16_seed{i}": v for i, v in enumerate([99.33, 80.59, 98.29, 96.51, 98.60, 97.56])}, "soup_012": 98.91, "soup_345": 98.73, "soup_all6": 99.12,
             "b32_seed0": 93.72, "b32_seed1": 69.93, "b32_seed2": 73.33, "ens_all6": float("nan")}
    ks = [k for k in casia if k in A and casia[k] == casia[k]]
    rho = spearmanr([casia[k] for k in ks], [A[k] for k in ks])
    out.append(f"R9.3 Spearman(CASIA AUC, CelebA-Spoof AUC) over {len(ks)} CLIP-family models: rho = {rho.statistic:.2f} (p = {rho.pvalue:.3f}); descriptive")
txt = "\n".join(out); open(os.path.join(R, "cs_results.md"), "w", encoding="utf-8").write(txt + "\n"); print(txt)
