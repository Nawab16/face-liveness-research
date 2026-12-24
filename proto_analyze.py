import os, numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
R = os.path.dirname(os.path.abspath(__file__)); L = np.load(os.path.join(R, "proto_labels.npz"))
yc, yu = L["y_casia"], L["y_unseen"]
auc = lambda y, s: roc_auc_score(y, s) * 100
head = {"casia": [], "unseen": []}; P = []
for s in (0, 1, 2):
    run = os.path.join(R, "runs", "clip_lora_idiap", f"seed{s}", "P1")
    z = np.load(os.path.join(run, "casia_audit.npz")); t = z["split"] == "test"
    assert (z["y"][t] == yc).all()
    head["casia"].append(z["score"][t]); head["unseen"].append(np.load(os.path.join(run, "unseen_scores_aligned.npy")))
    P.append(np.load(os.path.join(run, "proto_scores.npz")))
Pf = np.load(os.path.join(R, "runs", "clip_lora_idiap", "proto_scores_frozen.npz"))
Y = {"casia": yc, "unseen": yu}
rk = lambda v: rankdata(v) / len(v)
out = []
def row(name, f):
    c = [auc(yc, f("casia", s)) for s in range(3)]; u = [auc(yu, f("unseen", s)) for s in range(3)]
    out.append(f"| {name} | {np.mean(c):.2f} [{', '.join(f'{a:.1f}' for a in c)}] | {np.mean(u):.2f} [{', '.join(f'{a:.1f}' for a in u)}] |")
    return np.mean(c), c, np.mean(u)
out += ["| score | CASIA AUC mean [seeds 0,1,2] | FAS_unseen AUC mean [seeds] |", "|---|---|---|"]
hb = row("head (baseline)", lambda t, s: head[t][s])
row("E: 3-seed head ensemble (same value every seed)", lambda t, s: np.mean(head[t], 0))
for var in ("MAX", "MEAN"):
    for l in range(4, 13):
        r = row(f"LoRA seeds, {var} L{l}" + (" (PRIMARY)" if (var, l) == ("MAX", 8) else ""), lambda t, s, var=var, l=l: P[s][f"{t}|{var}|{l}"])
        if (var, l) == ("MAX", 8): prim = r
for var in ("MAX", "MEAN"):
    for l in (6, 8, 10, 12):
        row(f"frozen CLIP (no training), {var} L{l}", lambda t, s, var=var, l=l: Pf[f"{t}|{var}|{l}"])
fus = row("F: rank-mean(head, MAX L8)", lambda t, s: rk(head[t][s]) + rk(P[s][f"{t}|MAX|8"]))
tx = "\n".join(out)
c_ok = prim[0] >= hb[0] + 2.0; w_ok = prim[1][1] > hb[1][1]; u_ok = prim[2] >= hb[2] - 1.0
fc_ok = fus[0] >= hb[0] + 2.0; fw = fus[1][1] > hb[1][1]; fu = fus[2] >= hb[2] - 1.0
tx += f"\n\nRULE 7.3 primary (MAX L8): mean>={hb[0]+2:.2f}: {c_ok} ({prim[0]:.2f}); beats head on seed 1 ({hb[1][1]:.2f}): {w_ok} ({prim[1][1]:.2f}); unseen not lower by >1: {u_ok} ({prim[2]:.2f}) -> PASS={c_ok and w_ok and u_ok}"
tx += f"\nRULE 7.3 fusion F: mean: {fc_ok} ({fus[0]:.2f}); seed1: {fw} ({fus[1][1]:.2f}); unseen: {fu} ({fus[2]:.2f}) -> PASS={fc_ok and fw and fu}"
open(os.path.join(R, "proto_results.md"), "w", encoding="utf-8").write(tx + "\n"); print(tx)
