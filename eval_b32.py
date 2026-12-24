"""Evidence 8: CLIP ViT-B/32 (3 seeds) vs CLIP ViT-B/16 (6 seeds), head AUC on 4 targets; rule 8.3."""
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

def heads_for(mname, run, seeds):
    res = {}
    for sd in seeds:
        st = torch.load(os.path.join(R, "runs", run, f"seed{sd}", "P1", "best.pt"), weights_only=True)["state"]
        m = MODELS[mname](n_out=1).to(dev).eval(); m.load_state_dict(st, strict=False)
        res[sd] = ev(m); del m
    return res
def aucs(sc):
    c, u, n, o = sc
    return np.array([auc(yo, o), auc(L["y_casia"], c), auc(L["y_unseen"], u), auc(yn, n)])
h16 = heads_for("clip_lora", "clip_lora_idiap", range(6))
h32 = heads_for("clip32_lora", "clip32_lora_idiap", range(3))
A16 = np.array([aucs(h16[s]) for s in range(6)]); A32 = np.array([aucs(h32[s]) for s in range(3)])
ens32 = tuple(np.mean([h32[s][k] for s in range(3)], 0) for k in range(4))
ens16 = tuple(np.mean([h16[s][k] for s in range(3)], 0) for k in range(4))
mix = tuple(np.mean([h32[s][k] for s in range(3)] + [h16[s][k] for s in range(3)], 0) for k in range(4))
out = ["| model | OULU P1 test | CASIA | FAS_unseen | NUAA |", "|---|---|---|---|---|"]
for nm, A in (("B/16", A16), ("B/32", A32)):
    for i, a in enumerate(A): out.append(f"| {nm} seed {i} head | " + " | ".join(f"{x:.2f}" for x in a) + " |")
    out.append(f"| **{nm} mean** | " + " | ".join(f"{x:.2f}" for x in A.mean(0)) + " |")
for nm, sc in (("B/32 ensemble 0-2", ens32), ("B/16 ensemble 0-2", ens16), ("B/32+B/16 ensemble (exploratory)", mix)):
    out.append(f"| {nm} | " + " | ".join(f"{x:.2f}" for x in aucs(sc)) + " |")
m16 = A16.mean(0)
r1 = A32[:, 1].mean() >= m16[1] and A32[:, 1].min() >= 90
r2 = A32[:, 2].mean() >= m16[2] and A32[:, 3].mean() >= m16[3]
r3 = (A32[:, 0] >= 99.5).all()
out += ["", f"B/16 six-seed means (OULU, CASIA, unseen, NUAA): {np.round(m16, 2).tolist()}",
        f"RULE 8.3: (1) CASIA mean>={m16[1]:.2f} & worst>=90: {r1}; (2) unseen & NUAA means >= B/16: {r2}; (3) OULU>=99.5 every seed: {r3} -> PASS={r1 and r2 and r3}"]
txt = "\n".join(out); open(os.path.join(R, "b32_results.md"), "w", encoding="utf-8").write(txt + "\n"); print(txt)
