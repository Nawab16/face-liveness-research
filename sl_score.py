"""Evidence 13: score the 15 models on the aligned secondlife target. Inference only."""
import csv, os, numpy as np, torch
import soup as S
from train_oulu import MODELS
R, dev = S.R, S.dev
X = np.load("ext/secondlife/sl_224.npy")
rows = [r for r in csv.DictReader(open("ext/secondlife/sl_index.csv")) if r["found"] == "1"]
cls = np.array([r["cls"] for r in rows]); y = (cls == "realperson").astype(int)
def ld(run, s_): return torch.load(os.path.join(R, "runs", run, f"seed{s_}", "P1" if run == "clip_lora_idiap" else "", "best.pt"), weights_only=True)["state"]
fams = {"oulu": ("clip_lora_idiap", range(6)), "cs": ("clip_lora_cs", range(3)), "ms": ("clip_lora_ms", range(3))}
out = {"y": y, "cls": cls}
for fam, (run, ids) in fams.items():
    st = {i: ld(run, i) for i in ids}
    for i in ids:
        m = MODELS["clip_lora"](n_out=1).to(dev).eval(); m.load_state_dict(st[i], strict=False); out[f"{fam}_seed{i}"] = S.frame_probs(m, X); del m; print(fam, i, flush=True)
    out[f"{fam}_soup"] = S.frame_probs(S.build([st[i] for i in ids]), X)
np.savez("sl_scores.npz", **out); print("DONE")
