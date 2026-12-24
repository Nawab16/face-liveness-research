"""Evidence 13: R13.1 confirmation on the secondlife target, R13.2 paired bootstrap over 71 cells, R13.3 per-attack ISO APCER, R13.4 clustered CIs."""
import csv, os, collections, numpy as np
src = open("cal_analyze.py", encoding="utf8").read().split("models = sorted(")[0]
exec(src)  # method functions, TARGETS, lg, acer, oracle, U-methods, cell(), resample()
from sklearn.metrics import roc_auc_score
import eval_cross as EC
from train_oulu import pai_of, protocol_files, read_list
SL = np.load(os.path.join(R, "sl_scores.npz"), allow_pickle=True); ysl = SL["y"].astype(int); csl = SL["cls"]
models = sorted({k.split("|")[0] for k in Z.files if "|thr" in k}); out = []
# ---- R13.1
M = list(METH); cells_sl = {}
for m in models:
    z = lg(SL[m]); t0 = float(lg(float(Z[m + "|thr"]))); cells_sl[m] = cell(z, ysl, t0)
auc_sl = {m: roc_auc_score(ysl, SL[m]) * 100 for m in models}
a = {k: np.mean([cells_sl[m][k] for m in models]) for k in M}
wr = {k: np.mean([cells_sl[m][k] < cells_sl[m]["U0"] for m in models]) for k in ("U1", "U2", "U3", "U4")}
gap = a["U0"] - a["oracle"]
def verdict(k): return "inconclusive (no failure to repair)" if gap < 5 else ("REPLICATES" if (a[k] <= a["U0"] - 5 and wr[k] >= .7) else "does NOT replicate")
out += [f"secondlife target: {len(ysl)} images (live {int(ysl.sum())}), 15 models", "",
        "| model | AUC | " + " | ".join(M) + " |", "|---|---|" + "---|" * len(M)]
for m in models: out.append(f"| {m} | {auc_sl[m]:.1f} | " + " | ".join(f"{cells_sl[m][k]:.1f}" for k in M) + " |")
out += ["| **mean** | %.1f | " % np.mean(list(auc_sl.values())) + " | ".join(f"{a[k]:.1f}" for k in M) + " |", "",
        f"R13.1: mean ACER U0 {a['U0']:.1f} vs oracle {a['oracle']:.1f} (gap {gap:.1f} pp)"] + \
       [f"  {k}: mean {a[k]:.1f}, beats U0 in {wr[k]*100:.0f}% of cells -> {verdict(k)}" for k in ("U1", "U2", "U3", "U4")]
# ---- R13.2: 56 old native cells (recomputed) + 15 new
old = []
for m in models:
    fam = m.split("_")[0]; t0 = float(lg(float(Z[m + "|thr"])))
    for tg in TARGETS[fam]: old.append(cell(lg(Z[f"{m}|{tg}"]), Z[f"y_{tg}"].astype(int), t0))
allc = old + [cells_sl[m] for m in models]; rng2 = np.random.default_rng(0)
out += ["", f"R13.2 paired bootstrap over {len(allc)} cells (2000 resamples), mean ACER difference [95% CI]:"]
for a_, b_ in (("U0", "U2"), ("U1", "U2"), ("U3", "U2"), ("U4", "U2"), ("U2", "oracle")):
    d = np.array([c[a_] - c[b_] for c in allc]); bs = [d[rng2.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5]); out.append(f"  {a_} - {b_}: {d.mean():.2f} [{lo:.2f}, {hi:.2f}] -> " + ("excludes 0" if lo > 0 or hi < 0 else "indistinguishable"))
out.append(f"  overall mean ACER on {len(allc)} cells: " + ", ".join(f"{k} {np.mean([c[k] for c in allc]):.1f}" for k in M))
# ---- R13.3 per-attack ISO APCER (pooled soup / cs soup)
def iso(z, y, types, t):
    ty = sorted(set(types[y == 0])); ap = {k: (z[(y == 0) & (types == k)] >= t).mean() * 100 for k in ty}
    bp = (z[y == 1] < t).mean() * 100; am = max(ap.values()); return ap, bp, am, (am + bp) / 2
out += ["", "R13.3 per-attack (ISO) at U0 / U1 / U2, model = pooled soup (ms_soup); CASIA and secondlife also for the OULU soup:"]
rows_ = list(csv.DictReader(open(os.path.join(R, "FAS_casia", "casia_256_index.csv")))); keep = [i for i, r in enumerate(rows_) if r["split"] == "test"]
names = list(dict.fromkeys(rows_[i]["video"] for i in keep)); ctype = np.array([EC.pai(EC.video_name(v)) for v in names]); ctype = np.where(ctype == "live", "live", ctype)
files = protocol_files(1, None); tst = read_list(files["Test"]); otype = np.array([pai_of(v) for v, _ in tst])
def report(label, m, tg, y, types):
    z = lg(Z[f"{m}|{tg}"]) if tg != "sl" else lg(SL[m]); t0 = float(lg(float(Z[m + "|thr"]))); res = []
    for nm, t in (("U0", t0), ("U1", otsu(z)), ("U2", u2(z))):
        ap, bp, am, ac = iso(z, y, types, t); res.append(nm + ": " + ", ".join(f"{k} {v:.1f}" for k, v in ap.items()) + f" | APCERmax {am:.1f} BPCER {bp:.1f} ACER_iso {ac:.1f}")
    out.append(f"- {label} [{tg}]: " + " || ".join(res))
report("ms_soup", "ms_soup", "casia", Z["y_casia"].astype(int), ctype); report("ms_soup", "ms_soup", "sl", ysl, csl)
report("oulu_soup", "oulu_soup", "casia", Z["y_casia"].astype(int), ctype); report("oulu_soup", "oulu_soup", "sl", ysl, csl)
report("cs_soup", "cs_soup", "oulu", Z["y_oulu"].astype(int), otype)
# ---- R13.4 clustered CIs, pooled soup, AUC and ACER at U0/U1/U2 (CASIA video-, FAS item-, NUAA/sl image-level; bootstrap 500)
out += ["", "R13.4 bootstrap 95% CIs (500 resamples) for ms_soup: AUC and ACER at U0 / U1 / U2 (CASIA = video-level; the others image/item-level, optimistic):", "", "| target | n | AUC | ACER U0 | ACER U1 | ACER U2 | ACER oracle |", "|---|---|---|---|---|---|---|"]
rng3 = np.random.default_rng(1)
for tg in ("casia", "unseen", "nuaa", "sl"):
    z = lg(Z[f"ms_soup|{tg}"]) if tg != "sl" else lg(SL["ms_soup"]); y = Z[f"y_{tg}"].astype(int) if tg != "sl" else ysl; t0 = float(lg(float(Z["ms_soup|thr"])))
    pe = [roc_auc_score(y, z) * 100] + [cell(z, y, t0)[k] for k in ("U0", "U1", "U2", "oracle")]; bs = []
    for _ in range(500):
        j = rng3.integers(0, len(z), len(z))
        if y[j].min() == y[j].max(): continue
        bs.append([roc_auc_score(y[j], z[j]) * 100] + [cell(z[j], y[j], t0)[k] for k in ("U0", "U1", "U2", "oracle")])
    ci = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    out.append(f"| {tg} | {len(z)} | " + " | ".join(f"{pe[i]:.1f} [{ci[0][i]:.1f}, {ci[1][i]:.1f}]" for i in range(5)) + " |")
txt = "\n".join(out); open("sl_results.md", "w", encoding="utf-8").write(txt + "\n"); print(txt)
