"""Score CASIA-FASD (aligned crops) with OULU P1 checkpoints: all train-split bona fide videos (calibration pool) and
all test-split videos. Inference only. One model type per process (CLIP changes the shared input normalisation).
Usage: python audit_score.py <model_name> <recipe>     e.g.  clip_lora idiap | mbv3 idiap_kd
Output: runs/<model>_<recipe>/seed<s>/P1/casia_audit.npz (video names, split, label, PAI kind, score, threshold)."""
import collections, csv, json, os, sys
import numpy as np
import torch
from train_oulu import MODELS, live_prob, to_input
from eval_cross import pai, video_name

ROOT = os.path.dirname(os.path.abspath(__file__))


def main(model_name, recipe, seeds=(0, 1, 2), protocol="P1"):
    d = os.path.join(ROOT, "FAS_casia")
    rows = list(csv.DictReader(open(os.path.join(d, "casia_256_index.csv"))))
    X = np.load(os.path.join(d, "casia_aligned_224.npy"), mmap_mode="r")
    vids = collections.OrderedDict()
    for i, r in enumerate(rows):
        key = (r["split"], r["video"])
        if r["split"] == "test" or (r["split"] == "train" and r["attack"] == "real"):
            vids.setdefault(key, []).append(i)
    keys = list(vids)
    split = np.array([k[0] for k in keys])
    kinds = np.array([pai(video_name(k[1])) for k in keys])
    y = (kinds == "live").astype(int)
    for k, lab in zip(keys, y):
        assert (rows[vids[k][0]]["attack"] == "real") == bool(lab), k
    print(f"{len(keys)} videos: test {int((split=='test').sum())} (live {int(((split=='test')&(y==1)).sum())}), "
          f"train bona fide {int((split=='train').sum())}")
    idx = np.concatenate([vids[k] for k in keys])
    arr = torch.from_numpy(np.stack([np.asarray(X[i]) for i in idx]))
    owner = np.concatenate([[j] * len(vids[k]) for j, k in enumerate(keys)])
    dev = torch.device("cuda")
    for s in seeds:
        run = os.path.join(ROOT, "runs", f"{model_name}_{recipe}", f"seed{s}", protocol)
        meta = json.load(open(os.path.join(run, "metrics.json")))
        model = MODELS[model_name](n_out=1).to(dev).eval()
        state = torch.load(os.path.join(run, "best.pt"), weights_only=True)["state"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected and not [k for k in missing if ".A" in k or ".B" in k or k.startswith("head")]
        pr = []
        with torch.no_grad():
            for k in range(0, len(arr), 64):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lo = model(to_input(arr[k:k + 64], dev))
                pr.append(live_prob(lo.float()).cpu())
        pr = torch.cat(pr).numpy()
        sc = np.array([pr[owner == j].mean() for j in range(len(keys))])
        np.savez(os.path.join(run, "casia_audit.npz"), names=np.array([k[1] for k in keys]), split=split, y=y,
                 kinds=kinds, score=sc, thr=meta["dev_threshold"])
        t = split == "test"
        print(f"{model_name}_{recipe} seed {s}: thr {meta['dev_threshold']:.3f} | test videos {t.sum()} | "
              f"mean score live {sc[t & (y==1)].mean():.3f} attack {sc[t & (y==0)].mean():.3f}", flush=True)
        del model; torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
