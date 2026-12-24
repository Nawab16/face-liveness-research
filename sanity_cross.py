"""Sanity checks for eval_cross.py: (1) reloading a checkpoint reproduces its stored OULU scores; (2) scores by CASIA video type."""
import collections, csv, json, numpy as np, torch
from train_oulu import DinoLoRA, OuluStore, protocol_files, read_list, score_videos
from eval_cross import video_name
run = "runs/dinov2_lora_idiap/seed1/P1"
m = DinoLoRA(n_out=1).cuda().eval()
m.load_state_dict(torch.load(run + "/best.pt", weights_only=True)["state"], strict=False)
items = read_list(protocol_files(1, 0)["Test"])
s, _ = score_videos(m, OuluStore().load(items, 16), torch.device("cuda"), bs=64)
print("OULU P1 test: max |score - stored| =", float(np.abs(s - np.load(run + "/test_scores.npy")).max()))
rows = list(csv.DictReader(open("FAS_casia/casia_256_index.csv")))
names = list(dict.fromkeys(r["video"] for r in rows if r["split"] == "test"))
for seed in (0, 1, 2):
    for crop in ("aligned", "as-is"):
        d = f"runs/dinov2_lora_idiap/seed{seed}/P1"
        sc = np.load(f"{d}/casia_scores_{crop}.npy"); thr = json.load(open(d + "/metrics.json"))["dev_threshold"]
        g = collections.defaultdict(list)
        for n, x in zip(names, sc):
            v = video_name(n); g[v if "HR" in v else v.split("_")[1]].append(x)
        print(seed, crop, f"thr {thr:.2f} |", " ".join(f"{k}:{np.median(g[k]):.2f}/{np.mean(np.array(g[k])>=thr)*100:.0f}%" for k in ["1","2","HR_1","3","4","5","6","HR_2","HR_3","7","8","HR_4"]))
