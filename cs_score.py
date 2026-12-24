"""Evidence 9: score OULU-P1-trained models on CelebA-Spoof test; save scores. Usage: python cs_score.py clip | other
CLIP-family models share one normalisation, so each family runs in its own process."""
import os, sys, numpy as np, torch
import soup as S
from train_oulu import MODELS, OuluStore, protocol_files, read_list
R, dev = S.R, S.dev
fam = sys.argv[1]
y = np.load(os.path.join(R, "ext/celebaspoof/cs_labels.npy"))
X = np.load(os.path.join(R, "ext/celebaspoof/cs_224.npy"), mmap_mode="r")[:len(y)]
files = protocol_files(1, None); dv = read_list(files["Dev"]); ydev = np.array([l for _, l in dv])
odev = OuluStore().load(dv, 8).reshape(-1, 224, 224, 3).numpy()
def chunks():
    for k in range(0, len(X), 4096): yield np.ascontiguousarray(X[k:k + 4096])
def score(model):
    cs = np.concatenate([S.frame_probs(model, c) for c in chunks()])
    dd = S.frame_probs(model, odev).reshape(len(ydev), 8).mean(1)
    return cs, dd
def load(mname, run, sd):
    st = torch.load(os.path.join(R, "runs", run, f"seed{sd}", "P1", "best.pt"), weights_only=True)["state"]
    m = MODELS[mname](n_out=1).to(dev).eval(); m.load_state_dict(st, strict=False); return m, st
out = {}
def save(name, r):
    out[name + "|cs"], out[name + "|dev"] = r; print(name, flush=True)
    np.savez(os.path.join(R, f"cs_scores_{fam}.npz"), ydev=ydev, ycs=y, **out)
if fam == "clip":
    states = {}
    for sd in range(6):
        m, st = load("clip_lora", "clip_lora_idiap", sd); states[sd] = st; save(f"b16_seed{sd}", score(m)); del m
    for nm, ids in (("soup_012", (0, 1, 2)), ("soup_345", (3, 4, 5)), ("soup_all6", tuple(range(6)))):
        save(nm, score(S.build([states[i] for i in ids])))
    for sd in range(3):
        m, _ = load("clip32_lora", "clip32_lora_idiap", sd); save(f"b32_seed{sd}", score(m)); del m
else:
    for sd in range(3):
        m, _ = load("dinov2_lora", "dinov2_lora_idiap", sd); save(f"dinov2r_seed{sd}", score(m)); del m
    for sd in range(3):
        m, _ = load("mbv3", "mbv3_idiap", sd); save(f"mbv3_seed{sd}", score(m)); del m
print("DONE")
