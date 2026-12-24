"""Evidence 12: unlabeled threshold methods U0-U4 vs oracle, native and stressed priors; rules R12.1-R12.3 (fixed in NEXT_STRATEGY_evidence.md sec 12)."""
import os, numpy as np, warnings
from scipy.optimize import minimize
from sklearn.mixture import GaussianMixture
warnings.filterwarnings("ignore")
R = os.path.dirname(os.path.abspath(__file__)); Z = np.load(os.path.join(R, "cal_scores.npz"))
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
TARGETS = {"oulu": ["casia", "unseen", "nuaa", "celeba"], "cs": ["casia", "unseen", "nuaa", "oulu"], "ms": ["casia", "unseen", "nuaa"]}
def acer(z, y, t):
    return ((z[y == 0] >= t).mean() + (z[y == 1] < t).mean()) * 50
def oracle(z, y):
    from sklearn.metrics import roc_curve
    fpr, tpr, th = roc_curve(y, z); i = int(np.argmin(np.abs(fpr - (1 - tpr)))); return th[i]
def otsu(z):
    h, e = np.histogram(z, 256); p = h / h.sum(); w = np.cumsum(p); m = np.cumsum(p * (e[:-1] + e[1:]) / 2)
    sb = (m[-1] * w - m) ** 2 / (w * (1 - w) + 1e-12); return e[1:][int(np.argmax(sb[:-1]))]
def gmm(z):
    g = GaussianMixture(2, n_init=5, random_state=0).fit(z.reshape(-1, 1)); o = np.argsort(g.means_.ravel())
    mu = g.means_.ravel()[o]; sd = np.sqrt(g.covariances_.ravel()[o]); w = g.weights_[o]; return mu, sd, w
def u2(z):
    mu, sd, w = gmm(z); return (mu[0] * sd[1] + mu[1] * sd[0]) / (sd[0] + sd[1])
def u3(z):
    mu, sd, w = gmm(z); x = np.linspace(mu[0], mu[1], 4000)
    f = w[1] * np.exp(-.5 * ((x - mu[1]) / sd[1]) ** 2) / sd[1] - w[0] * np.exp(-.5 * ((x - mu[0]) / sd[0]) ** 2) / sd[0]
    i = np.where(np.diff(np.sign(f)) > 0)[0]; return x[i[0]] if len(i) else u2(z)
def u4(z):
    lo, hi = np.quantile(z, [.25, .75]); k = (z <= lo) | (z >= hi); zz = z[k]; yy = np.where(z[k] >= hi, 1., -1.)
    f = lambda q: np.mean(np.logaddexp(0, -yy * ((zz + q[1]) / q[0])))
    r = minimize(f, [1., 0.], method="L-BFGS-B", bounds=[(1e-3, None), (None, None)], options={"maxiter": 100}); return -r.x[1]
METH = {"U0": None, "U1": otsu, "U2": u2, "U3": u3, "U4": u4, "oracle": None}
def cell(z, y, t0):
    return {m: acer(z, y, t0 if m == "U0" else oracle(z, y) if m == "oracle" else METH[m](z)) for m in METH}
def resample(z, y, pi, rng):
    il, is_ = np.where(y == 1)[0], np.where(y == 0)[0]
    if len(il) / len(y) > pi: nl = int(round(pi / (1 - pi) * len(is_))); il = rng.choice(il, max(nl, 5), replace=False)
    else: ns = int(round((1 - pi) / pi * len(il))); is_ = rng.choice(is_, max(ns, 5), replace=False)
    k = np.concatenate([il, is_]); return z[k], y[k]
models = sorted({k.split("|")[0] for k in Z.files if "|thr" in k})
rows = []; rng = np.random.default_rng(0); out = []
for m in models:
    fam = m.split("_")[0]; t0 = float(lg(float(Z[m + "|thr"])))
    for tg in TARGETS[fam]:
        z = lg(Z[f"{m}|{tg}"]); y = Z[f"y_{tg}"].astype(int)
        rows.append((m, fam, tg, 0.0, cell(z, y, t0)))
        for pi in (0.1, 0.5, 0.9):
            reps = [cell(*resample(z, y, pi, rng), t0) for _ in range(30)]
            rows.append((m, fam, tg, pi, {k: float(np.mean([r[k] for r in reps])) for k in METH}))
M = list(METH); fmt = lambda v: f"{v:.1f}"
def agg(sel):
    return {k: np.mean([r[4][k] for r in sel]) for k in M}
out.append(f"cells (model x target) at native prior: {len([r for r in rows if r[3] == 0])}\n")
out.append("| prior | " + " | ".join(M) + " | U2<U0 (cells) |"); out.append("|---|" + "---|" * (len(M) + 1))
for pi in (0.0, 0.1, 0.5, 0.9):
    sel = [r for r in rows if r[3] == pi]; a = agg(sel); wr = np.mean([r[4]["U2"] < r[4]["U0"] for r in sel]) * 100
    out.append(f"| {'native' if pi == 0 else pi} | " + " | ".join(fmt(a[k]) for k in M) + f" | {wr:.0f}% |")
out.append("\nBy source regime and target (native prior, mean ACER %):\n"); out.append("| regime | target | " + " | ".join(M) + " |"); out.append("|---|---|" + "---|" * len(M))
for fam in TARGETS:
    for tg in TARGETS[fam]:
        sel = [r for r in rows if r[1] == fam and r[2] == tg and r[3] == 0]; a = agg(sel)
        out.append(f"| {fam} | {tg} | " + " | ".join(fmt(a[k]) for k in M) + " |")
nat = [r for r in rows if r[3] == 0]; a = agg(nat); wr = np.mean([r[4]["U2"] < r[4]["U0"] for r in nat])
r1 = (a["U2"] <= a["U0"] - 10) and wr >= 0.7
r2 = all(agg([r for r in rows if r[3] == p])["U2"] <= agg([r for r in rows if r[3] == p])["U0"] for p in (0.1, 0.9))
r3 = a["U2"] - a["oracle"] <= 10
out += ["", f"R12.1 repair: mean ACER U2 {a['U2']:.1f} vs U0 {a['U0']:.1f} (needs <= {a['U0']-10:.1f}); win-rate {wr*100:.0f}% (needs >= 70%) -> {r1}",
        f"R12.2 prior robustness (pi 0.1, 0.9): U2 <= U0 on average -> {r2}",
        f"R12.3 gap to oracle: {a['U2'] - a['oracle']:.1f} pp (needs <= 10) -> {r3}",
        f"ALL RULES: {bool(r1 and r2 and r3)}"]
txt = "\n".join(out); open(os.path.join(R, "cal_results.md"), "w", encoding="utf-8").write(txt + "\n"); print(txt)
