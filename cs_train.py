"""Evidence 10: CLIP-LoRA (Idiap recipe) trained on a subject-disjoint CelebA-Spoof train subset. Usage: python cs_train.py <seed>
Step 1 (once, `prep`): build ext/csTrain/{train,dev}_{X,y}.npy from the downloaded shards."""
import glob, io, math, os, re, sys, time, json
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
R = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(R, "ext", "csTrain")
def prep():
    import pyarrow.parquet as pq
    dec = lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB").resize((224, 224), Image.BILINEAR))
    ims, ys, subj = [], [], []
    with ThreadPoolExecutor(8) as ex:
        for f in sorted(glob.glob(os.path.join(D, "data", "train-*.parquet"))):
            t = pq.read_table(f, columns=["image_path", "cropped_image", "labels"]).to_pydict()
            ok = [i for i, c in enumerate(t["cropped_image"]) if c is not None and c.get("bytes")]
            ims.append(np.stack(list(ex.map(dec, [t["cropped_image"][i]["bytes"] for i in ok]))))
            ys += [1 - t["labels"][i] for i in ok]  # file: 0 live, 1 spoof -> 1 = live
            subj += [int(re.search(r"/train/(\d+)/", t["image_path"][i]).group(1)) for i in ok]
            print(f, len(ys), flush=True)
    X = np.concatenate(ims); y = np.array(ys, np.int8); s = np.array(subj)
    u = np.unique(s); rng = np.random.default_rng(12345); dev_s = set(rng.choice(u, max(1, len(u) // 10), replace=False).tolist())
    m = np.array([v in dev_s for v in s])
    for nm, k in (("train", ~m), ("dev", m)):
        np.save(os.path.join(D, f"{nm}_X.npy"), X[k]); np.save(os.path.join(D, f"{nm}_y.npy"), y[k])
    info = dict(n=len(y), subjects=len(u), dev_subjects=len(dev_s), train_n=int((~m).sum()), dev_n=int(m.sum()),
                train_live=int(y[~m].sum()), dev_live=int(y[m].sum()))
    json.dump(info, open(os.path.join(D, "info.json"), "w")); print(info)
def main(seed, mode="cs", epochs=8, bs=32, lr=1e-4, patience=5):
    from train_oulu import MODELS, to_input, live_prob
    dev = torch.device("cuda"); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    Xtr = np.load(os.path.join(D, "train_X.npy")); ytr = np.load(os.path.join(D, "train_y.npy"))
    Xdv = np.load(os.path.join(D, "dev_X.npy")); ydv = np.load(os.path.join(D, "dev_y.npy"))
    model = MODELS["clip_lora"](n_out=1).to(dev)
    out = os.path.join(R, "runs", "clip_lora_" + mode, f"seed{seed}"); os.makedirs(out, exist_ok=True)
    Xdv2 = ydv2 = None
    if mode == "ms":  # evidence 11: OULU P1 train (16 frames/video) + CS subset; dev = CS dev + OULU dev (8 frames/video)
        from train_oulu import OuluStore, protocol_files, read_list
        files = protocol_files(1, None); st = OuluStore()
        tr = read_list(files["Train"]); dv_ = read_list(files["Dev"])
        Xo = st.load(tr, 16).reshape(-1, 224, 224, 3).numpy(); yo_ = np.repeat(np.array([l for _, l in tr]), 16).astype(np.int8)
        Xtr = np.concatenate([Xtr, Xo]); ytr = np.concatenate([ytr, yo_]); del Xo
        Xdv2 = st.load(dv_, 8).reshape(-1, 224, 224, 3).numpy(); ydv2 = np.repeat(np.array([l for _, l in dv_]), 8).astype(np.int8)
    log = open(os.path.join(out, "train.log"), "a")
    def say(m): print(m, flush=True); log.write(m + "\n"); log.flush()
    steps = math.ceil(len(ytr) / bs); total = steps * epochs
    opt = torch.optim.Adam(model.param_groups(lr, head_mult=1))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    li, ai = np.where(ytr == 1)[0], np.where(ytr == 0)[0]; h = bs // 2
    say(f"cs_train seed {seed}: train {len(ytr)} (live {int(ytr.sum())}) dev {len(ydv)} (live {int(ydv.sum())}) steps/epoch {steps}")
    @torch.no_grad()
    def dev_one(Xd, yd):
        model.eval(); p = []
        for k in range(0, len(Xd), 256):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p.append(live_prob(model(to_input(torch.from_numpy(Xd[k:k + 256]), dev)).float()).cpu())
        p = torch.cat(p).numpy().clip(1e-6, 1 - 1e-6)
        loss = 0.5 * (-np.log(p[yd == 1]).mean() + -np.log(1 - p[yd == 0]).mean())
        from sklearn.metrics import roc_curve, roc_auc_score
        fpr, tpr, th = roc_curve(yd, p); i = np.argmin(np.abs(fpr - (1 - tpr)))
        return float(loss), float((fpr[i] + 1 - tpr[i]) / 2), float(th[i]), float(roc_auc_score(yd, p))
    def dev_eval():
        r = dev_one(Xdv, ydv)
        if Xdv2 is None: return r
        r2 = dev_one(Xdv2, ydv2); say(f"   (dev CS loss {r[0]:.4f} | dev OULU loss {r2[0]:.4f})")
        return ((r[0] + r2[0]) / 2, r[1], r[2], r[3])
    best, bad = 9.0, 0
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0
        L = np.concatenate([rng.permutation(li) for _ in range(math.ceil(steps * h / len(li)) + 1)])
        A = np.concatenate([rng.permutation(ai) for _ in range(math.ceil(steps * h / len(ai)) + 1)])
        for i in range(steps):
            b = np.concatenate([L[i * h:(i + 1) * h], A[i * h:(i + 1) * h]])
            x = to_input(torch.from_numpy(Xtr[b]), dev); yb = torch.from_numpy(ytr[b]).to(dev).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lo = model(x).float()
            loss = F.binary_cross_entropy_with_logits(lo[:, 0], yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        dl, eer, thr, auc = dev_eval()
        say(f"ep {ep:02d} loss {tot/steps:.4f} | dev loss {dl:.4f} EER {eer*100:.2f} AUC {auc*100:.2f} thr {thr:.3f} | {time.time()-t0:.0f}s")
        if dl < best:
            best, bad = dl, 0
            sd = {k: v for k, v in model.state_dict().items() if ".A" in k or ".B" in k or k.startswith("head")}
            torch.save({"state": sd, "epoch": ep, "dev_thr": thr}, os.path.join(out, "best.pt"))
        else:
            bad += 1
            if bad >= patience: say(f"early stop at epoch {ep}"); break
    say("DONE")
if __name__ == "__main__":
    prep() if sys.argv[1] == "prep" else main(int(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "cs")
