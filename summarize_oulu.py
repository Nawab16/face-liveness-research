"""Collect runs/<model>/seed*/P*/metrics.json into an OULU-NPU results table (percent, video level).
P3/P4 report mean +- std over the 6 folds, as in the OULU-NPU protocol definition."""
import glob, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
rows = []
for f in glob.glob(os.path.join(ROOT, "runs", "*", "seed*", "P*", "metrics.json")):
    m = json.load(open(f))
    rows.append((m["model"], m["seed"], m["protocol"].split("_")[0], m["test"], m["best_epoch"]))

out = ["| Model | Protocol | runs | APCER | BPCER | ACER | AUC |", "|---|---|---|---|---|---|---|"]
for model in sorted({r[0] for r in rows}):
    for p in ("P1", "P2", "P3", "P4"):
        sel = [r[3] for r in rows if r[0] == model and r[2] == p]
        if not sel:
            continue
        def f(k):
            v = np.array([s[k] for s in sel]) * 100
            return f"{v.mean():.2f}" if len(v) == 1 else f"{v.mean():.2f} ± {v.std():.2f}"
        out.append(f"| {model} | {p} | {len(sel)} | {f('APCER')} | {f('BPCER')} | {f('ACER')} | {f('AUC')} |")
txt = "\n".join(out)
print(txt)
open(os.path.join(ROOT, "results_oulu.md"), "w", encoding="utf-8").write(txt + "\n")
