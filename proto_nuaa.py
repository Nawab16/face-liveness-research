"""Confirmatory NUAA test (NEXT_STRATEGY_evidence.md 7.5). Inference only; head score and prototype scores for the 3 CLIP-LoRA seeds."""
import csv, os
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from train_oulu import MODELS, OuluStore, protocol_files, read_list, to_input, live_prob
import proto_score as ps

R = ps.ROOT; dev = ps.dev
rows = list(csv.DictReader(open(os.path.join(R, "NUAA", "index.csv"))))
y = np.array([r["attack"] == "real" for r in rows]).astype(int)
X = np.load(os.path.join(R, "NUAA", "nuaa_224.npy"), mmap_mode="r")
files = protocol_files(1, None)
items = [(v, l) for v, l in read_list(files["Train"]) if l == 1]
src = OuluStore().load(items, 8).reshape(-1, 224, 224, 3).numpy()
Xa = np.ascontiguousarray(X)
res = {}
heads = []
for s in (0, 1, 2):
    model = MODELS["clip_lora"](n_out=1).to(dev).eval()
    state = torch.load(os.path.join(R, "runs", "clip_lora_idiap", f"seed{s}", "P1", "best.pt"), weights_only=True)["state"]
    m, u = model.load_state_dict(state, strict=False)
    assert not u and not [k for k in m if ".A" in k or ".B" in k or k.startswith("head")]
    pr = []
    with torch.no_grad():
        for k in range(0, len(Xa), 128):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = model(to_input(torch.from_numpy(Xa[k:k + 128]), dev))
            pr.append(live_prob(lo.float()).cpu())
    heads.append(torch.cat(pr).numpy())
    sf = ps.cls_feats(model, src); tf = ps.cls_feats(model, Xa)
    for l in ps.LAYERS:
        S = sf[l].to(dev); T = tf[l].to(dev)
        res[(s, "MEAN", l)] = (T @ F.normalize(S.mean(0), dim=-1)).cpu().numpy()
        res[(s, "MAX", l)] = torch.cat([(T[i:i + 512] @ S.t()).max(1).values for i in range(0, len(T), 512)]).cpu().numpy()
    del model; torch.cuda.empty_cache(); print("seed", s, flush=True)
auc = lambda sc: roc_auc_score(y, sc) * 100
out = ["| score | NUAA AUC mean [seeds 0,1,2] |", "|---|---|"]
hv = [auc(h) for h in heads]
out.append(f"| head (baseline) | {np.mean(hv):.2f} [{', '.join(f'{a:.1f}' for a in hv)}] |")
ev = auc(np.mean(heads, 0)); out.append(f"| E: 3-seed head ensemble | {ev:.2f} |")
tab = {}
for var in ("MEAN", "MAX"):
    for l in ps.LAYERS:
        v = [auc(res[(s, var, l)]) for s in range(3)]; tab[(var, l)] = v
        out.append(f"| {var} L{l}{' (H1)' if (var, l) == ('MEAN', 10) else ''} | {np.mean(v):.2f} [{', '.join(f'{a:.1f}' for a in v)}] |")
h1 = tab[("MEAN", 10)]
c1 = np.mean(h1) >= np.mean(hv) + 2.0; w = int(np.argmin(hv)); c2 = h1[w] >= hv[w]
out.append(f"\nRULE 7.5: mean MEAN-L10 {np.mean(h1):.2f} >= head {np.mean(hv):.2f}+2.0: {c1}; worst head seed {w} ({hv[w]:.2f}): MEAN-L10 {h1[w]:.2f} >= head: {c2} -> H1 {'HOLDS' if c1 and c2 else 'FAILS'}")
txt = "\n".join(out); open(os.path.join(R, "proto_nuaa_results.md"), "w", encoding="utf-8").write(txt + "\n"); print(txt)
