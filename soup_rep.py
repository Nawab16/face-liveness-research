"""Replication 7.9: soup of seeds 3-5 with the fixed 7.7 rule; plus per-seed heads, ensemble, six-seed soup (no rule)."""
import csv, os
import numpy as np, torch
from sklearn.metrics import roc_auc_score
import soup as S
from train_oulu import MODELS, OuluStore, protocol_files, read_list, to_input, live_prob
R, dev, ps = S.R, S.dev, S.ps
L = np.load(os.path.join(R, "proto_labels.npz"))
d = os.path.join(R, "FAS_casia")
rows = list(csv.DictReader(open(d + "/casia_256_index.csv")))
keep = [i for i, r in enumerate(rows) if r["split"] == "test"]
names = list(dict.fromkeys(rows[i]["video"] for i in keep))
owner = np.array([names.index(rows[i]["video"]) for i in keep])
casia = np.load(d + "/casia_aligned_224.npy")[keep]
urows, uvids, ucrops = ps.eval_unseen.load(); un = list(uvids)
uown = np.zeros(len(urows), int)
for j, v in enumerate(un): uown[uvids[v]] = j
nr = list(csv.DictReader(open(os.path.join(R, "NUAA", "index.csv"))))
yn = np.array([r["attack"] == "real" for r in nr]).astype(int)
nuaa = np.ascontiguousarray(np.load(os.path.join(R, "NUAA", "nuaa_224.npy"), mmap_mode="r"))
files = protocol_files(1, None); items = read_list(files["Test"]); yo = np.array([l for _, l in items])
otest = OuluStore().load(items, 8).reshape(-1, 224, 224, 3).numpy()
auc = lambda y, s: roc_auc_score(y, s) * 100
vs = lambda p, ow, n: np.array([p[ow == j].mean() for j in range(n)])
def ev(model):
    return (vs(S.frame_probs(model, casia), owner, len(names)), vs(S.frame_probs(model, ucrops["aligned"]), uown, len(un)),
            S.frame_probs(model, nuaa), S.frame_probs(model, otest).reshape(len(yo), 8).mean(1))
def row(name, sc):
    c, u, n, o = sc
    r = (auc(yo, o), auc(L["y_casia"], c), auc(L["y_unseen"], u), auc(yn, n))
    return f"| {name} | {r[0]:.2f} | {r[1]:.2f} | {r[2]:.2f} | {r[3]:.2f} |", r
out = ["| model | OULU P1 test | CASIA | FAS_unseen | NUAA |", "|---|---|---|---|---|"]
states = {s: S.load_state(s) for s in (3, 4, 5)}
# fp32 merge exactness for seed 3 (frame level, first 600 CASIA frames)
ref = MODELS["clip_lora"](n_out=1).to(dev).eval(); ref.load_state_dict(states[3], strict=False)
mg = S.build([states[3]])
def fp32(m, X):
    o = []
    with torch.no_grad():
        for k in range(0, len(X), 100):
            o.append(live_prob(m(to_input(torch.as_tensor(X[k:k + 100]), dev)).float()).cpu())
    return torch.cat(o).numpy()
md = float(np.abs(fp32(ref, casia[:600]) - fp32(mg, casia[:600])).max()); del ref, mg
heads = {}
for s in (3, 4, 5):
    m = MODELS["clip_lora"](n_out=1).to(dev).eval(); m.load_state_dict(states[s], strict=False)
    heads[s] = ev(m); del m
    out.append(row(f"seed {s} head", heads[s])[0])
ens = tuple(np.mean([heads[s][k] for s in (3, 4, 5)], 0) for k in range(4))
out.append(row("ensemble of seeds 3-5", ens)[0])
line, r = row("**soup of seeds 3-5**", ev(S.build([states[s] for s in (3, 4, 5)]))); out.append(line)
allst = [S.load_state(s) for s in (0, 1, 2)] + [states[s] for s in (3, 4, 5)]
out.append(row("soup of all six seeds (no rule)", ev(S.build(allst)))[0])
ok = r[0] >= 99.0 and r[1] >= 94.74 and r[2] >= 97.53 and r[3] >= 96.43
out += ["", f"fp32 merge check (seed 3) max |diff| = {md:.2e} (limit 1e-3: {md < 1e-3})",
        f"RULE 7.9 (soup 3-5): OULU>=99.0, CASIA>=94.74, unseen>=97.53, NUAA>=96.43 -> PASS={ok and md < 1e-3}"]
txt = "\n".join(out); open(os.path.join(R, "soup_rep_results.md"), "w", encoding="utf-8").write(txt + "\n"); print(txt)
