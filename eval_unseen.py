"""Indicative cross-dataset check, OULU-NPU P1 checkpoints -> FAS_unseen (small public sample sets).

Not Replay-Mobile and not a confirmation test (see NEXT_STRATEGY_evidence.md 5.6). Inference only,
same threshold and crop rules as eval_cross.py. Usage: python eval_unseen.py [recipe ...]
"""
import collections, csv, json, os, sys, zipfile
import numpy as np
import torch
from PIL import Image
from prep_casia import detect
from train_oulu import MODELS, iso_metrics, live_prob, to_input

ROOT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ROOT, "FAS_unseen")
ZIP = os.path.join(ROOT, "..", "datasets_archive", "04_ReplayMobile_PrintAttack", "FAS_unseen.zip")
REF = (0.480, 0.493, 0.761)  # face centre x, y and size in OULU crops (prep_casia.py)


def load():
    os.makedirs(D, exist_ok=True)
    with zipfile.ZipFile(ZIP) as z:
        for n in ("unseen2_256_uint8.npy", "unseen2_256_index.csv"):
            p = os.path.join(D, n)
            if not os.path.exists(p):
                open(p, "wb").write(z.read("FAS_unseen/" + n))
    imgs = np.load(os.path.join(D, "unseen2_256_uint8.npy"))
    rows = list(csv.DictReader(open(os.path.join(D, "unseen2_256_index.csv"))))
    assert len(imgs) == len(rows) and imgs.shape[1:] == (256, 256, 3)
    vids = collections.defaultdict(list)
    for i, r in enumerate(rows):
        vids[r["video"]].append(i)
    boxes = {}
    for v, ids in vids.items():
        h = [b for b in (detect(imgs[i]) for i in ids) if b]
        if h:
            boxes[v] = np.median(np.array(h), axis=0)
    print(f"face found in {len(boxes)}/{len(vids)} items")
    fallback = np.median(np.array(list(boxes.values())), axis=0)
    aligned = np.empty((len(imgs), 224, 224, 3), np.uint8)
    loose = np.stack([np.asarray(Image.fromarray(a).resize((224, 224), Image.BICUBIC)) for a in imgs])
    for v, ids in vids.items():
        cx, cy, s = boxes.get(v, fallback)
        side = s / REF[2]
        x0, y0 = cx - REF[0] * side, cy - REF[1] * side
        for i in ids:
            im = Image.fromarray(imgs[i]).crop((round(x0), round(y0), round(x0 + side), round(y0 + side)))
            aligned[i] = np.asarray(im.resize((224, 224), Image.BICUBIC))
    sheet = Image.new("RGB", (224 * 8, 224 * 2))
    for k, i in enumerate(np.random.default_rng(1).choice(len(imgs), 8, replace=False)):
        sheet.paste(Image.fromarray(loose[i]), (224 * k, 0))
        sheet.paste(Image.fromarray(aligned[i]), (224 * k, 224))
    sheet.save(os.path.join(D, "align_check.png"))
    return rows, vids, {"aligned": aligned, "as-is": loose}


def main(recipes, model_name="dinov2_lora"):
    rows, vids, crops = load()
    names = list(vids)
    kinds = np.array([{"real": "live", "print": "print"}.get(rows[vids[v][0]]["attack"], "replay") for v in names])
    y = (kinds == "live").astype(int)
    print(f"{len(names)} items: " + str(dict(collections.Counter(kinds.tolist()))))
    dev = torch.device("cuda")
    results = []
    for recipe in recipes:
        for s in (0, 1, 2):
            run = os.path.join(ROOT, "runs", f"{model_name}_{recipe}", f"seed{s}", "P1")
            thr = json.load(open(os.path.join(run, "metrics.json")))["dev_threshold"]
            model = MODELS[model_name](n_out=1).to(dev).eval()
            state = torch.load(os.path.join(run, "best.pt"), weights_only=True)["state"]
            missing, unexpected = model.load_state_dict(state, strict=False)
            assert not unexpected and not [k for k in missing if ".A" in k or ".B" in k or k.startswith("head")]
            for crop, arr in crops.items():
                X = torch.from_numpy(arr)
                pr = []
                with torch.no_grad():
                    for k in range(0, len(X), 64):
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            lo = model(to_input(X[k:k + 64], dev))
                        pr.append(live_prob(lo.float()).cpu())
                pr = torch.cat(pr).numpy()
                sc = np.array([pr[vids[v]].mean() for v in names])
                m = iso_metrics(sc, y, kinds, thr)
                results.append({"recipe": recipe, "seed": s, "crop": crop, **m})
                np.save(os.path.join(run, f"unseen_scores_{crop}.npy"), sc)
    for recipe in recipes:
        for crop in crops:
            r = [x for x in results if x["recipe"] == recipe and x["crop"] == crop]
            print(f"{recipe:9s} {crop:8s} " + " ".join(
                f"{k} {np.mean([x[k] for x in r])*100:.2f}+-{np.std([x[k] for x in r])*100:.2f}"
                for k in ("APCER", "BPCER", "ACER", "AUC")) + " | AUC per seed " + str([round(float(x["AUC"]) * 100, 2) for x in r]))
    json.dump(results, open(os.path.join(ROOT, f"cross_oulu_unseen_{'' if model_name == 'dinov2_lora' else model_name + '_'}P1.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    if sys.argv[1:] == ["clip"]:
        main(["idiap"], "clip_lora")
    elif sys.argv[1:2] == ["mbv3"]:  # python eval_unseen.py mbv3 idiap idiap_kd
        main(sys.argv[2:], "mbv3")
    else:
        main(sys.argv[1:] or ["idiap", "idiapres"])
