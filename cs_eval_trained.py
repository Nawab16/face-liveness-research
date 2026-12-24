"""Evidence 10/11: trained CLIP-LoRA seeds 0-2, heads/soup/ensemble on 5 targets; rules R10.1-3."""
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
states = {s_: torch.load(os.path.join(R, "runs", "clip_lora_" + MODE, f"seed{s_}", "best.pt"), weights_only=True)["state"] for s_ in range(3)}
H = {}
for s_ in range(3):
    m = MODELS["clip_lora"](n_out=1).to(dev).eval(); m.load_state_dict(states[s_], strict=False); H[s_] = ev2(m); del m
A = np.array([aucs(H[s_]) for s_ in range(3)])
ens = tuple(np.mean([H[s_][k] for s_ in range(3)], 0) for k in range(5))
soup = ev2(S.build([states[s_] for s_ in range(3)]))
cols = "| model | CelebA-Spoof test | OULU P1 test | CASIA | FAS_unseen | NUAA |"
out = [cols, "|---|---|---|---|---|---|"]
for i in range(3): out.append(f"| CS-trained seed {i} head | " + " | ".join(f"{x:.2f}" for x in A[i]) + " |")
out.append("| **CS-trained mean** | " + " | ".join(f"{x:.2f}" for x in A.mean(0)) + " |")
out.append("| CS ensemble 0-2 | " + " | ".join(f"{x:.2f}" for x in aucs(ens)) + " |")
sa = aucs(soup); out.append("| CS soup 0-2 | " + " | ".join(f"{x:.2f}" for x in sa) + " |")
ref = dict(casia=95.15, unseen=98.47, nuaa=97.84)
m = A.mean(0)
r1 = (A[:, 0] >= 95).all()
better = sum([m[2] >= ref["casia"], m[3] >= ref["unseen"], m[4] >= ref["nuaa"]])
lower_big = any(m[i] < ref[k] - 3 for i, k in ((2, "casia"), (3, "unseen"), (4, "nuaa")))
verdict = "CS source better" if better >= 2 and not lower_big else ("OULU source better" if better <= 1 else "no clear difference")
r3 = all(sa[i] >= np.median(A[:, i]) for i in range(5) if i != 0) and sa[0] >= np.median(A[:, 0])
out += ["", f"OULU-trained B/16 reference means (CASIA, FAS_unseen, NUAA): {ref}",
        f"R10.1 intra sanity (every seed CS test AUC >= 95): {r1}",
        f"R10.2 targets >= OULU-trained: {better}/3; any lower by >3 pp: {lower_big} -> verdict: {verdict}",
        f"R10.3 soup >= median seed on all 5 columns (CS test incl.): {r3}"]
txt = "\n".join(out); open(os.path.join(R, ("cs_train_results.md" if MODE == "cs" else f"{MODE}_train_results.md")), "w", encoding="utf-8").write(txt + "\n"); print(txt)
