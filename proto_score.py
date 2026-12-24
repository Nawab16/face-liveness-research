"""ILPS: intermediate-layer live-prototype scoring (NEXT_STRATEGY_evidence.md 7.2-7.3). Inference only.
Saves per run: runs/clip_lora_idiap/seed<s>/P1/proto_scores.npz with arrays [target][variant][layer] -> video scores.
Usage: python proto_score.py            (3 LoRA seeds + frozen CLIP control)"""
import collections, csv, os, sys
import numpy as np
import torch, torch.nn.functional as F
from train_oulu import MODELS, OuluStore, protocol_files, read_list, to_input
from eval_cross import pai, video_name
import eval_unseen

ROOT = os.path.dirname(os.path.abspath(__file__))
LAYERS = list(range(4, 13))
dev = torch.device("cuda")


@torch.no_grad()
def cls_feats(model, arr, bs=128):
    out = {l: [] for l in LAYERS}
    for k in range(0, len(arr), bs):
        x = to_input(torch.as_tensor(arr[k:k + bs]), dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hs = model.enc(pixel_values=x, output_hidden_states=True).hidden_states
        for l in LAYERS:
            out[l].append(F.normalize(hs[l][:, 0].float(), dim=-1).cpu())
    return {l: torch.cat(v) for l, v in out.items()}


def scores(src, tgt, owner, nvid):
    """src/tgt: dict layer -> (n,768) unit vectors. Returns {variant: {layer: (nvid,) video scores}}."""
    res = {"MAX": {}, "MEAN": {}}
    for l in LAYERS:
        S = src[l].to(dev); T = tgt[l].to(dev)
        mx = torch.cat([(T[i:i + 512] @ S.t()).max(1).values for i in range(0, len(T), 512)]).cpu().numpy()
        proto = F.normalize(S.mean(0), dim=-1)
        mn = (T @ proto).cpu().numpy()
        for name, v in (("MAX", mx), ("MEAN", mn)):
            res[name][l] = np.array([v[owner == j].mean() for j in range(nvid)])
    return res


def main():
    # source live frames: OULU P1 Train live videos, 8 frames each
    files = protocol_files(1, None)
    items = [(v, l) for v, l in read_list(files["Train"]) if l == 1]
    src_u8 = OuluStore().load(items, 8).reshape(-1, 224, 224, 3).numpy()
    print("source live frames", len(src_u8))
    # targets
    d = os.path.join(ROOT, "FAS_casia")
    rows = list(csv.DictReader(open(os.path.join(d, "casia_256_index.csv"))))
    keep = [i for i, r in enumerate(rows) if r["split"] == "test"]
    vids = collections.OrderedDict()
    for j, i in enumerate(keep):
        vids.setdefault(rows[i]["video"], []).append(j)
    cn = list(vids)
    owner_c = np.zeros(len(keep), int)
    for j, v in enumerate(cn):
        owner_c[vids[v]] = j
    casia = np.load(os.path.join(d, "casia_aligned_224.npy"))[keep]
    y_c = np.array([pai(video_name(v)) == "live" for v in cn]).astype(int)
    urows, uvids, ucrops = eval_unseen.load()
    un = list(uvids)
    owner_u = np.zeros(len(urows), int)
    for j, v in enumerate(un):
        owner_u[uvids[v]] = j
    y_u = np.array([urows[uvids[v][0]]["attack"] == "real" for v in un]).astype(int)
    targets = {"casia": (casia, owner_c, len(cn)), "unseen": (ucrops["aligned"], owner_u, len(un))}
    np.savez(os.path.join(ROOT, "proto_labels.npz"), y_casia=y_c, y_unseen=y_u,
             kinds_casia=np.array([pai(video_name(v)) for v in cn]))

    def run_model(model, outpath):
        sf = cls_feats(model, src_u8)
        out = {}
        for t, (arr, owner, nv) in targets.items():
            tf = cls_feats(model, arr)
            r = scores(sf, tf, owner, nv)
            for var in r:
                for l in LAYERS:
                    out[f"{t}|{var}|{l}"] = r[var][l]
        np.savez(outpath, **out)

    for s in (0, 1, 2):
        model = MODELS["clip_lora"](n_out=1).to(dev).eval()
        run = os.path.join(ROOT, "runs", "clip_lora_idiap", f"seed{s}", "P1")
        state = torch.load(os.path.join(run, "best.pt"), weights_only=True)["state"]
        m, u = model.load_state_dict(state, strict=False)
        assert not u and not [k for k in m if ".A" in k or ".B" in k or k.startswith("head")]
        run_model(model, os.path.join(run, "proto_scores.npz")); print("done seed", s, flush=True)
        del model; torch.cuda.empty_cache()
    model = MODELS["clip_lora"](n_out=1).to(dev).eval()  # frozen CLIP: LoRA B is zero-initialised, so this is the pretrained model
    run_model(model, os.path.join(ROOT, "runs", "clip_lora_idiap", "proto_scores_frozen.npz")); print("done frozen")


if __name__ == "__main__":
    main()
