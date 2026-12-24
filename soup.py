"""LoRA seed-soup (NEXT_STRATEGY_evidence.md 7.7). Inference only."""
import csv, os
import numpy as np, torch
from sklearn.metrics import roc_auc_score
from train_oulu import MODELS, OuluStore, protocol_files, read_list, to_input, live_prob, LoRALinear
import proto_score as ps

R = ps.ROOT; dev = ps.dev
def load_state(s):
    return torch.load(os.path.join(R, "runs", "clip_lora_idiap", f"seed{s}", "P1", "best.pt"), weights_only=True)["state"]

def build(states):
    """Return a CLIP-LoRA model whose q/v weights contain the mean of the seeds' merged updates, LoRA B = 0, head = mean head."""
    model = MODELS["clip_lora"](n_out=1).to(dev).eval()
    m, u = model.load_state_dict(states[0], strict=False); assert not u
    with torch.no_grad():
        for name, mod in model.enc.named_modules():
            if isinstance(mod, LoRALinear):
                key = [k for k in states[0] if k.endswith(name + ".A") or k == "enc." + name + ".A"]
                assert len(key) == 1, (name, key)
                pre = key[0][:-2]
                dW = sum(mod.scale * (st[pre + ".B"].float() @ st[pre + ".A"].float()) for st in states) / len(states)
                mod.base.weight += dW.to(mod.base.weight.device, mod.base.weight.dtype)
                mod.B.zero_()
        model.head.weight.copy_(sum(st["head.weight"].float() for st in states) / len(states))
        model.head.bias.copy_(sum(st["head.bias"].float() for st in states) / len(states))
    return model

@torch.no_grad()
def frame_probs(model, arr):
    pr = []
    for k in range(0, len(arr), 128):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = model(to_input(torch.as_tensor(np.asarray(arr[k:k + 128])), dev))
        pr.append(live_prob(lo.float()).cpu())
    return torch.cat(pr).numpy()

def main():
    L = np.load(os.path.join(R, "proto_labels.npz"))
    d = os.path.join(R, "FAS_casia")
    rows = list(csv.DictReader(open(os.path.join(d, "casia_256_index.csv"))))
    keep = [i for i, r in enumerate(rows) if r["split"] == "test"]
    names = list(dict.fromkeys(rows[i]["video"] for i in keep))
    owner = np.array([names.index(rows[i]["video"]) for i in keep])
    casia = np.load(os.path.join(d, "casia_aligned_224.npy"))[keep]
    urows, uvids, ucrops = ps.eval_unseen.load(); un = list(uvids)
    uown = np.zeros(len(urows), int)
    for j, v in enumerate(un): uown[uvids[v]] = j
    nrows = list(csv.DictReader(open(os.path.join(R, "NUAA", "index.csv"))))
    yn = np.array([r["attack"] == "real" for r in nrows]).astype(int)
    nuaa = np.ascontiguousarray(np.load(os.path.join(R, "NUAA", "nuaa_224.npy"), mmap_mode="r"))
    files = protocol_files(1, None); store = OuluStore()
    test_items = read_list(files["Test"]); yo = np.array([l for _, l in test_items])
    otest = store.load(test_items, 8)
    states = [load_state(s) for s in (0, 1, 2)]

    def evaluate(model):
        vs = lambda p, ow, n: np.array([p[ow == j].mean() for j in range(n)])
        c = vs(frame_probs(model, casia), owner, len(names))
        u = vs(frame_probs(model, ucrops["aligned"]), uown, len(un))
        n = frame_probs(model, nuaa)
        o = frame_probs(model, otest.reshape(-1, 224, 224, 3).numpy()).reshape(len(yo), 8).mean(1)
        return c, u, n, o
    auc = lambda y, s: roc_auc_score(y, s) * 100
    # merge check: soup of seed 0 alone vs the original seed-0 model
    ref = MODELS["clip_lora"](n_out=1).to(dev).eval(); ref.load_state_dict(states[0], strict=False)
    c0 = np.array([frame_probs(ref, casia)[owner == j].mean() for j in range(len(names))]); del ref
    cm = evaluate(build([states[0]]))[0]
    print("merge check max |diff| (CASIA video scores):", float(np.abs(c0 - cm).max()))
    c, u, n, o = evaluate(build(states))
    out = [f"merge check max |diff| = {float(np.abs(c0 - cm).max()):.5f}",
           f"OULU P1 Test AUC (gate >= 99.0): {auc(yo, o):.2f}",
           f"soup: CASIA {auc(L['y_casia'], c):.2f} | FAS_unseen {auc(L['y_unseen'], u):.2f} | NUAA {auc(yn, n):.2f}",
           "reference heads (mean of seeds): CASIA 92.74 | FAS_unseen 97.53 | NUAA 96.43 ; ensemble E: 97.69 | 98.98 | 99.25"]
    ok = auc(yo, o) >= 99 and auc(L["y_casia"], c) >= 94.74 and auc(L["y_unseen"], u) >= 97.53 and auc(yn, n) >= 96.43
    out.append(f"RULE 7.7: PASS={ok}")
    np.savez(os.path.join(R, "soup_scores.npz"), casia=c, unseen=u, nuaa=n, oulu=o)
    txt = "\n".join(out); open(os.path.join(R, "soup_results.md"), "w", encoding="utf-8").write(txt + "\n"); print(txt)
if __name__ == "__main__":
    main()
