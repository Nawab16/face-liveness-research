"""Cross-dataset test, OULU-NPU -> CASIA-FASD. Inference only: nothing is trained or tuned on CASIA.

Fixed before any CASIA score was seen:
  * models    : checkpoints trained on OULU Protocol 1
  * threshold : the OULU DEV threshold stored in that run's metrics.json
  * target    : CASIA-FASD test split (360 videos), video score = mean frame probability
  * crops     : "aligned" (prep_casia.py) is the main result; "as-is" loose 256 px crops are secondary
CASIA video numbers: 1, 2, HR_1 bona fide; 3-6, HR_2, HR_3 print (warped / cut); 7, 8, HR_4 replay.
"""
import collections, csv, json, os, sys
import numpy as np
import torch
from PIL import Image
from train_oulu import MODELS, iso_metrics, eer_threshold, live_prob, to_input

ROOT = os.path.dirname(os.path.abspath(__file__))


def pai(video):
    v = video.upper()
    if v.startswith("HR_"):
        return {"1": "live", "2": "print", "3": "print", "4": "replay"}[v.split("_")[1]]
    n = int(v.split("_")[1])
    return "live" if n <= 2 else ("print" if n <= 6 else "replay")


def video_name(v):  # index rows look like "30_1" or "30_HR_1"
    return v.split("_", 1)[1] if "HR" in v.upper() else v


def main(recipe="idiap", model_name="dinov2_lora", protocol="P1", seeds=(0, 1, 2)):
    d = os.path.join(ROOT, "FAS_casia")
    rows = list(csv.DictReader(open(os.path.join(d, "casia_256_index.csv"))))
    keep = [i for i, r in enumerate(rows) if r["split"] == "test"]
    vids = collections.defaultdict(list)
    for j, i in enumerate(keep):
        vids[rows[i]["video"]].append(j)
    names = list(vids)
    kinds = np.array([pai(video_name(v)) for v in names])
    y = (kinds == "live").astype(int)
    for v, lab in zip(names, y):  # the file's own real/fake column must agree with the video number
        assert (rows[keep[vids[v][0]]]["attack"] == "real") == bool(lab), v
    print(f"CASIA test: {len(names)} videos ({y.sum()} live), {len(keep)} frames")

    aligned = np.load(os.path.join(d, "casia_aligned_224.npy"))[keep]
    loose = np.load(os.path.join(d, "casia_256_uint8.npy"), mmap_mode="r")
    loose = np.stack([np.asarray(Image.fromarray(np.asarray(loose[i])).resize((224, 224), Image.BICUBIC)) for i in keep])
    dev = torch.device("cuda")
    results = []
    for s in seeds:
        run = os.path.join(ROOT, "runs", f"{model_name}_{recipe}", f"seed{s}", protocol)
        meta = json.load(open(os.path.join(run, "metrics.json")))
        model = MODELS[model_name](n_out=1).to(dev).eval()
        state = torch.load(os.path.join(run, "best.pt"), weights_only=True)["state"]
        missing, unexpected = model.load_state_dict(state, strict=False)
        assert not unexpected and not [k for k in missing if ".A" in k or ".B" in k or k.startswith("head")]
        thr = meta["dev_threshold"]
        for crop, arr in (("aligned", aligned), ("as-is", loose)):
            X = torch.from_numpy(arr)
            with torch.no_grad():
                pr = []
                for k in range(0, len(X), 64):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lo = model(to_input(X[k:k + 64], dev))
                    pr.append(live_prob(lo.float()).cpu())
            pr = torch.cat(pr).numpy()
            sc = np.array([pr[vids[v]].mean() for v in names])
            m = iso_metrics(sc, y, kinds, thr)
            _, eer = eer_threshold(sc, y)  # threshold-free view; NOT used for any decision
            results.append({"recipe": recipe, "protocol": protocol, "seed": s, "crop": crop, "threshold": thr,
                            "target_EER": eer, **m})
            np.save(os.path.join(run, f"casia_scores_{crop}.npy"), sc)
            print(f"seed {s} {crop:8s} APCER {m['APCER']*100:6.2f} BPCER {m['BPCER']*100:6.2f} "
                  f"ACER {m['ACER']*100:6.2f} HTER {m['HTER']*100:6.2f} AUC {m['AUC']*100:6.2f} EER {eer*100:6.2f}")
    for crop in ("aligned", "as-is"):
        r = [x for x in results if x["crop"] == crop]
        print(crop, " ".join(f"{k} {np.mean([x[k] for x in r])*100:.2f}+-{np.std([x[k] for x in r])*100:.2f}"
                             for k in ("APCER", "BPCER", "ACER", "HTER", "AUC", "target_EER")))
    out = os.path.join(ROOT, f"cross_oulu_casia_{'' if model_name == 'dinov2_lora' else model_name + '_'}{recipe}_{protocol}.json")
    json.dump(results, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])
