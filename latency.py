"""Inference cost of the deployable candidates: parameters, GMACs, ms per frame (batch 1, 224x224, 1 frame).
CPU timing uses all cores torch picks by default and also 4 threads; GPU timing uses bf16 autocast as in training."""
import platform, statistics, time, os
import torch
from torch.utils.flop_counter import FlopCounterMode
from train_oulu import MBV3, ClipLoRA


def cost(model, dev, threads=None, n=30, autocast=False):
    if threads:
        torch.set_num_threads(threads)
    model = model.to(dev).eval()
    x = torch.randn(1, 3, 224, 224, device=dev)
    ctx = lambda: torch.autocast("cuda", dtype=torch.bfloat16) if autocast else torch.no_grad()
    with torch.no_grad(), ctx():
        for _ in range(5):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ts = []
        for _ in range(n):
            t = time.perf_counter(); model(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1000)
    return statistics.median(ts)


print("CPU:", platform.processor(), "| logical cores", os.cpu_count(), "| torch threads", torch.get_num_threads())
for name, mk in (("MobileNetV3-L student", lambda: MBV3(n_out=1)), ("CLIP ViT-B/16 + LoRA", lambda: ClipLoRA(n_out=1))):
    m = mk().eval()
    params = sum(p.numel() for p in m.parameters()) / 1e6
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        m(torch.randn(1, 3, 224, 224))
    gmacs = fc.get_total_flops() / 2e9
    row = {"params_M": round(params, 2), "GMACs": round(gmacs, 2)}
    row["cpu_ms_default"] = round(cost(m, torch.device("cpu")), 1)
    row["cpu_ms_4threads"] = round(cost(m, torch.device("cpu"), threads=4), 1)
    if torch.cuda.is_available():
        row["gpu_ms_bf16"] = round(cost(m, torch.device("cuda"), autocast=True), 1)
    print(name, row, flush=True)
    del m
