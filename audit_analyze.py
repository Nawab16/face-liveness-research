"""Pre-registered threshold audit (NEXT_STRATEGY_evidence.md 6.3). Inputs: runs/*/seed*/P1/casia_audit.npz.
E1: AUC, oracle EER, ACER/APCER/BPCER at the OULU dev threshold, ACER at the oracle threshold, error split.
E2: threshold from K bona fide calibration videos (CASIA train split): tau = q-quantile of their scores.
Primary q=0.10, K=20 (fixed in advance); sensitivity q=0.05, K in {5,10,60}."""
import json, os
import numpy as np
from sklearn.metrics import roc_auc_score
from train_oulu import eer_threshold

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIGS = [("clip_lora_idiap", "CLIP ViT-B/16 LoRA"), ("dinov2_lora_idiap", "DINOv2-R-base LoRA"),
           ("mbv3_idiap", "MobileNetV3 S0 labels"), ("mbv3_idiap_kd", "MobileNetV3 S1 +logit KD"),
           ("mbv3_idiap_fkd", "MobileNetV3 S2 +feature KD")]


def rates(sc, y, kinds, thr):
    acc = sc >= thr
    bp = float(np.mean(~acc[y == 1]))
    ap = max(float(np.mean(acc[kinds == k])) for k in ("print", "replay"))
    return {"APCER": ap * 100, "BPCER": bp * 100, "ACER": (ap + bp) * 50}


def load(name, s):
    z = np.load(os.path.join(ROOT, "runs", name, f"seed{s}", "P1", "casia_audit.npz"))
    t = z["split"] == "test"
    return z["score"][t], z["y"][t], z["kinds"][t], z["score"][(z["split"] == "train") & (z["y"] == 1)], float(z["thr"])


def calibrated(cal, q, K, rng, reps=1000):
    if K >= len(cal):
        return np.array([np.quantile(cal, q)])
    return np.array([np.quantile(rng.choice(cal, K, replace=False), q) for _ in range(reps)])


def main():
    out, lines = {}, []
    rng = np.random.default_rng(0)
    for name, label in CONFIGS:
        per = []
        for s in (0, 1, 2):
            sc, y, kinds, cal, thr = load(name, s)
            auc = roc_auc_score(y, sc) * 100
            othr, eer = eer_threshold(sc, y)
            # oracle ACER: best ACER over all thresholds (upper bound, uses test labels)
            cand = np.unique(sc)
            best = min(rates(sc, y, kinds, t)["ACER"] for t in cand)
            r = {"seed": s, "AUC": auc, "EER": eer * 100, "src": rates(sc, y, kinds, thr), "oracle_ACER": best, "cal": {}}
            for q in (0.10, 0.05):
                for K in (5, 10, 20, 60):
                    taus = calibrated(cal, q, K, rng)
                    rr = [rates(sc, y, kinds, t) for t in taus]
                    r["cal"][f"q{q}_K{K}"] = {k: float(np.mean([x[k] for x in rr])) for k in ("APCER", "BPCER", "ACER")} | \
                                              {"ACER_sd": float(np.std([x["ACER"] for x in rr]))}
            per.append(r)
        out[name] = per
    json.dump(out, open(os.path.join(ROOT, "audit_O2C.json"), "w"), indent=1)

    lines += ["| model | AUC | EER (oracle thr.) | ACER at OULU thr. | BPCER at OULU thr. | ACER at oracle thr. | ranking err. (EER) | operating-point err. |",
              "|---|---|---|---|---|---|---|---|"]
    m = lambda v: f"{np.mean(v):.2f} ± {np.std(v):.2f}"
    for name, label in CONFIGS:
        p = out[name]
        lines.append(f"| {label} | {m([x['AUC'] for x in p])} | {m([x['EER'] for x in p])} | {m([x['src']['ACER'] for x in p])} | "
                     f"{m([x['src']['BPCER'] for x in p])} | {m([x['oracle_ACER'] for x in p])} | {m([x['EER'] for x in p])} | "
                     f"{m([x['src']['ACER'] - x['oracle_ACER'] for x in p])} |")
    lines += ["", "ACER (%) at a threshold set from K bona fide CASIA-train videos (q = quantile rejected); mean over seeds, per-seed in brackets",
              "", "| model | OULU thr. | q=.10 K=20 (primary) | q=.10 K=5 | q=.10 K=10 | q=.10 K=60 | q=.05 K=20 |", "|---|---|---|---|---|---|---|"]
    for name, label in CONFIGS:
        p = out[name]
        def cell(key):
            v = [x["cal"][key]["ACER"] for x in p]
            return f"{np.mean(v):.2f} [{', '.join(f'{a:.1f}' for a in v)}]"
        src = [x["src"]["ACER"] for x in p]
        lines.append(f"| {label} | {np.mean(src):.2f} [{', '.join(f'{a:.1f}' for a in src)}] | {cell('q0.1_K20')} | {cell('q0.1_K5')} | "
                     f"{cell('q0.1_K10')} | {cell('q0.1_K60')} | {cell('q0.05_K20')} |")
    p = out["clip_lora_idiap"]
    d = [x["src"]["ACER"] - x["cal"]["q0.1_K20"]["ACER"] for x in p]
    lines += ["", f"RULE 6.3 (CLIP, q=.10, K=20): reduction per seed {[round(v, 2) for v in d]}; mean {np.mean(d):.2f} pp; "
              f"pass = {np.mean(d) >= 5 and all(v >= 5 for v in d)}"]
    # BPCER / APCER at the primary setting
    lines += ["", "APCER / BPCER (%) at the primary calibrated threshold vs the OULU threshold (mean over seeds)", "",
              "| model | APCER OULU | BPCER OULU | APCER calibrated | BPCER calibrated |", "|---|---|---|---|---|"]
    for name, label in CONFIGS:
        p = out[name]
        g = lambda f: np.mean([f(x) for x in p])
        lines.append(f"| {label} | {g(lambda x: x['src']['APCER']):.2f} | {g(lambda x: x['src']['BPCER']):.2f} | "
                     f"{g(lambda x: x['cal']['q0.1_K20']['APCER']):.2f} | {g(lambda x: x['cal']['q0.1_K20']['BPCER']):.2f} |")
    txt = "\n".join(lines)
    open(os.path.join(ROOT, "audit_O2C.md"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
