"""Evidence 12: score 15 models on every target, save probabilities + source-dev thresholds. (derived from trained CLIP-LoRA seeds 0-2, heads/soup/ensemble on 5 targets; rules R10.1-3."""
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

import sys
MODE = sys.argv[1] if len(sys.argv) > 1 else "cs"
ycs = np.load(os.path.join(R, "ext/celebaspoof/cs_labels.npy")); Xcs = np.load(os.path.join(R, "ext/celebaspoof/cs_224.npy"), mmap_mode="r")[:len(ycs)]
def cs_scores(m):
    return np.concatenate([S.frame_probs(m, np.ascontiguousarray(Xcs[k:k + 4096])) for k in range(0, len(Xcs), 4096)])
def ev2(m):
    return ev(m) + (cs_scores(m),)
def aucs(sc):
    c, u, n, o, q = sc
    return np.array([auc(ycs, q), auc(yo, o), auc(L["y_casia"], c), auc(L["y_unseen"], u), auc(yn, n)])

from sklearn.metrics import roc_curve
Xd = np.load(os.path.join(R, "ext/csTrain/dev_X.npy")); yd = np.load(os.path.join(R, "ext/csTrain/dev_y.npy"))
files_ = protocol_files(1, None); dvi = read_list(files_["Dev"]); ydev = np.array([l for _, l in dvi])
odev = OuluStore().load(dvi, 8).reshape(-1, 224, 224, 3).numpy()
def eer_thr(y_, p_):
    fpr, tpr, th = roc_curve(y_, p_); return float(th[np.argmin(np.abs(fpr - (1 - tpr)))])
def ld(run, s_): return torch.load(os.path.join(R, "runs", run, f"seed{s_}", "P1" if run == "clip_lora_idiap" else "", "best.pt"), weights_only=True)["state"]
fams = {"oulu": ("clip_lora_idiap", range(6)), "cs": ("clip_lora_cs", range(3)), "ms": ("clip_lora_ms", range(3))}
OUT = {}
def do(name, m, fam):
    c, u, n, o = ev(m); q = cs_scores(m)
    thr = eer_thr(ydev, S.frame_probs(m, odev).reshape(len(ydev), 8).mean(1)) if fam == "oulu" else eer_thr(yd, S.frame_probs(m, Xd))
    OUT[name + "|casia"] = c; OUT[name + "|unseen"] = u; OUT[name + "|nuaa"] = n; OUT[name + "|oulu"] = o; OUT[name + "|celeba"] = q; OUT[name + "|thr"] = np.array(thr)
    np.savez(os.path.join(R, "cal_scores.npz"), y_casia=L["y_casia"], y_unseen=L["y_unseen"], y_nuaa=yn, y_oulu=yo, y_celeba=ycs, **OUT); print(name, thr, flush=True)
for fam, (run, ids) in fams.items():
    st = {i: ld(run, i) for i in ids}
    for i in ids:
        m = MODELS["clip_lora"](n_out=1).to(dev).eval(); m.load_state_dict(st[i], strict=False); do(f"{fam}_seed{i}", m, fam); del m
    do(f"{fam}_soup", S.build([st[i] for i in ids]), fam)
print("DONE")
