"""PRISM-FAS - OULU-NPU training on the official protocols.

Models
  dinov2_lora : Teacher A  - DINOv2-with-Registers ViT-B/14, LoRA (r=8, a=16, p=0.05) on q/v + linear head
  clip_lora   : CLIP ViT-B/16 vision tower, same LoRA on q/v; post-LayerNorm CLS + linear head, CLIP normalisation
                (the backbone set-up of Lorenz, George & Marcel 2026, Tab. 3)
  mbv3        : Baseline B1 - MobileNetV3-Large (ImageNet), full fine-tune, CE only

Data   MM/pairs.npy (N, 8, 2, 224, 224, 3) uint8 face crops; frame 0 of each pair is used here
       (frame 1 is kept for the motion teacher later). Video ids follow OULU naming
       Phone_Session_User_File, File 1=real, 2/3=print, 4/5=replay.
Recipes  v1    : AdamW lr 2e-4 (head x10), wd 0.05, warmup+cosine, weighted CE, light aug, 8 frames,
                select on dev (EER, ACER), patience 5  [seed-0 baseline, Dec 2026]
         idiap : Lorenz, George & Marcel 2026 (arXiv 2608.09633) Sec 4.1 - Adam lr 1e-4 cosine decay,
                 BCE on one logit, class-balanced mini-batches, batch 32, early stopping on DEV LOSS,
                 all 16 stored frames (8 pairs x 2); no augmentation (none is stated in the paper).
         dinofas : training settings only of DINOFAS (arXiv 2611.02756) Sec IV-B, on the same DINOv2 backbone
                 (not their DINOv3, ASCD module or prototype loss): AdamW wd 0.05, LoRA lr 5e-6,
                 head lr 5e-4, batch 300, class-weighted random sampling, grad clip 1.0, <=120 epochs,
                 patience 30 on dev loss; flip, colour jitter, blur, JPEG, noise (magnitudes are ours,
                 the paper states none; no lr schedule is stated, so lr is constant). Threshold stays dev EER
                 (the paper uses Youden's index).
         idiapres : idiap plus ONE augmentation, FAS-Aug "LowResolution" (Cai et al., arXiv 2409.03501 Sec 3.1.1):
                 downscale to s in [1/6, 1] and upscale with nearest neighbour; applied with p=0.5 (p is ours).
Rules  model selection and the decision threshold use the DEV list only;
       the TEST list is scored once, with the best-dev checkpoint and the dev EER threshold.
Metrics ISO/IEC 30107-3: APCER (max over PAI species print/replay), BPCER, ACER; plus EER, HTER, AUC.
"""
import argparse, csv, json, math, os, time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score

ROOT = os.path.dirname(os.path.abspath(__file__))
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ---------------------------------------------------------------- data
def protocol_files(p, fold):
    d = os.path.join(ROOT, "Protocols", f"Protocol_{p}")
    sfx = f"_{fold}" if p in (3, 4) else ""
    return {s: os.path.join(d, f"{s}{sfx}.txt") for s in ("Train", "Dev", "Test")}


def read_list(path):
    out = []
    for line in open(path):
        line = line.strip()
        if line:
            lab, vid = line.split(",")
            out.append((vid, 1 if lab.strip() == "+1" else 0))  # 1 = live (bona fide)
    return out


def pai_of(vid):
    f = int(vid.split("_")[3])
    return "live" if f == 1 else ("print" if f in (2, 3) else "replay")


class OuluStore:
    def __init__(self):
        rows = list(csv.DictReader(open(os.path.join(ROOT, "MM", "index.csv"))))
        self.idx = {r["video"]: i for i, r in enumerate(rows) if r["dataset"] == "oulu"}
        self.pairs = np.load(os.path.join(ROOT, "MM", "pairs.npy"), mmap_mode="r")

    def load(self, items, nf=8):
        ids = [self.idx[v] for v, _ in items]
        order = np.argsort(ids)  # sorted reads from the memmap are much faster
        arr = np.empty((len(ids), nf, 224, 224, 3), np.uint8)
        for j in order:
            a = self.pairs[ids[j]]  # (8, 2, H, W, 3)
            arr[j] = a[:, 0] if nf == 8 else a.reshape(16, 224, 224, 3)
        return torch.from_numpy(arr)  # (V, nf, H, W, 3)


def to_input(x_uint8, device):  # (B,H,W,3) uint8 -> normalised float (B,3,H,W)
    x = x_uint8.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255)
    return (x - MEAN.to(device)) / STD.to(device)


def gpu_augment(x):
    """Light, label-preserving augmentation (flip, scale-crop, small rotation, colour jitter 0.15)."""
    B = x.shape[0]
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip.view(B, 1, 1, 1), x.flip(3), x)
    s = torch.empty(B, device=x.device).uniform_(0.85, 1.0)
    a = torch.empty(B, device=x.device).uniform_(-10, 10) * math.pi / 180
    tx = torch.empty(B, device=x.device).uniform_(-1, 1) * (1 - s)
    ty = torch.empty(B, device=x.device).uniform_(-1, 1) * (1 - s)
    th = torch.stack([torch.stack([s * torch.cos(a), -s * torch.sin(a), tx], 1),
                      torch.stack([s * torch.sin(a), s * torch.cos(a), ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="reflection", align_corners=False)
    # colour jitter in normalised space: brightness/contrast/saturation +-0.15
    m, sd = MEAN.to(x.device), STD.to(x.device)
    x = x * sd + m
    b = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.85, 1.15)
    c = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.85, 1.15)
    sat = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.85, 1.15)
    x = x * b
    mu = x.mean((1, 2, 3), keepdim=True)
    x = (x - mu) * c + mu
    g = x.mean(1, keepdim=True)
    x = (x - g) * sat + g
    return (x.clamp(0, 1) - m) / sd


_POOL = ThreadPoolExecutor(8)


def jpeg_augment(u8, p=0.3):
    """Random JPEG re-compression (quality 40-95) on uint8 (B,H,W,3) frames."""
    a = u8.numpy()
    todo = np.where(np.random.rand(len(a)) < p)[0]
    q = np.random.randint(40, 96, len(a))
    def one(i):
        _, buf = cv2.imencode(".jpg", a[i][:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(q[i])])
        a[i] = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
    list(_POOL.map(one, todo))
    return u8


def dinofas_augment(x):
    """Flip, colour jitter, Gaussian blur, Gaussian noise (JPEG is applied before normalisation)."""
    B = x.shape[0]
    m, sd = MEAN.to(x.device), STD.to(x.device)
    x = x * sd + m
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip.view(B, 1, 1, 1), x.flip(3), x)
    u = lambda: torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.8, 1.2)
    x = x * u()
    mu = x.mean((1, 2, 3), keepdim=True)
    x = (x - mu) * u() + mu
    g = x.mean(1, keepdim=True)
    x = (x - g) * u() + g
    # per-image gaussian blur, sigma 0.1-2.0, p=0.3
    sig = torch.empty(B, device=x.device).uniform_(0.1, 2.0)
    r = torch.arange(-3, 4, device=x.device).float()
    k = torch.exp(-r[None, :] ** 2 / (2 * sig[:, None] ** 2))
    k = k / k.sum(1, keepdim=True)
    kk = k.repeat_interleave(3, 0)
    y = x.reshape(1, B * 3, *x.shape[2:])
    y = F.conv2d(F.pad(y, (3, 3, 0, 0), "reflect"), kk[:, None, None, :], groups=B * 3)
    y = F.conv2d(F.pad(y, (0, 0, 3, 3), "reflect"), kk[:, None, :, None], groups=B * 3).reshape_as(x)
    x = torch.where((torch.rand(B, device=x.device) < 0.3).view(B, 1, 1, 1), y, x)
    noise = torch.randn_like(x) * torch.empty(B, 1, 1, 1, device=x.device).uniform_(0, 0.03)
    x = torch.where((torch.rand(B, device=x.device) < 0.3).view(B, 1, 1, 1), x + noise, x)
    return (x.clamp(0, 1) - m) / sd


def lowres_augment(u8, p=0.5):
    """FAS-Aug LowResolution on uint8 (B,H,W,3) frames: simulate a low-resolution camera."""
    a = u8.numpy()
    for i in np.where(np.random.rand(len(a)) < p)[0]:
        n = max(1, int(round(a.shape[1] * np.random.uniform(1 / 6, 1))))
        small = cv2.resize(a[i], (n, n), interpolation=cv2.INTER_LINEAR)
        a[i] = cv2.resize(small, (a.shape[2], a.shape[1]), interpolation=cv2.INTER_NEAREST)
    return u8


# ---------------------------------------------------------------- models
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r=8, alpha=16, p=0.05):
        super().__init__()
        self.base = base
        for q in self.base.parameters():
            q.requires_grad = False
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale, self.drop = alpha / r, nn.Dropout(p)

    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.A.t() @ self.B.t()) * self.scale


class DinoLoRA(nn.Module):
    def __init__(self, r=8, alpha=16, p=0.05, n_out=2):
        super().__init__()
        from transformers import AutoModel
        self.enc = AutoModel.from_pretrained("facebook/dinov2-with-registers-base", local_files_only=True)
        for q in self.enc.parameters():
            q.requires_grad = False
        targets = [(n, m) for n, m in self.enc.named_modules()
                   if isinstance(m, nn.Linear) and n.split(".")[-1] in ("query", "value", "q_proj", "v_proj")]
        assert len(targets) == 2 * self.enc.config.num_hidden_layers, f"LoRA attached to {len(targets)} layers"
        for n, m in targets:
            parent = self.enc.get_submodule(n.rsplit(".", 1)[0])
            setattr(parent, n.rsplit(".", 1)[1], LoRALinear(m, r, alpha, p))
        self.n_lora = len(targets)
        self.head = nn.Linear(self.enc.config.hidden_size, n_out)

    def forward(self, x):
        return self.head(self.enc(pixel_values=x).pooler_output)

    def param_groups(self, lr, head_mult=10):
        lora = [p for n, p in self.named_parameters() if p.requires_grad and not n.startswith("head")]
        return [{"params": lora, "lr": lr}, {"params": self.head.parameters(), "lr": lr * head_mult}]


class ClipLoRA(DinoLoRA):
    CKPT = "openai/clip-vit-base-patch16"

    def __init__(self, r=8, alpha=16, p=0.05, n_out=2):
        nn.Module.__init__(self)
        from transformers import CLIPVisionModel
        self.enc = CLIPVisionModel.from_pretrained(self.CKPT, local_files_only=True)
        for q in self.enc.parameters():
            q.requires_grad = False
        targets = [(n, m) for n, m in self.enc.named_modules()
                   if isinstance(m, nn.Linear) and n.split(".")[-1] in ("q_proj", "v_proj")]
        assert len(targets) == 2 * self.enc.config.num_hidden_layers, f"LoRA attached to {len(targets)} layers"
        for n, m in targets:
            parent = self.enc.get_submodule(n.rsplit(".", 1)[0])
            setattr(parent, n.rsplit(".", 1)[1], LoRALinear(m, r, alpha, p))
        self.n_lora = len(targets)
        self.head = nn.Linear(self.enc.config.hidden_size, n_out)
        # one model type per process: switch the shared input normalisation to CLIP's
        MEAN.copy_(torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1))
        STD.copy_(torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1))


class Clip32LoRA(ClipLoRA):
    """Same recipe, CLIP ViT-B/32 tower (Idiap 2608.09633: CD ACER 21.8 vs 22.3 for B/16). Pre-registered in evidence 8."""
    CKPT = "openai/clip-vit-base-patch32"


class MBV3(nn.Module):
    def __init__(self, n_out=2):
        super().__init__()
        import torchvision
        self.net = torchvision.models.mobilenet_v3_large(weights=torchvision.models.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
        self.net.classifier[3] = nn.Linear(self.net.classifier[3].in_features, n_out)

    def forward(self, x):
        return self.net(x)

    def forward_feat(self, x):  # logits and the last feature map (B,960,7,7), used only for feature distillation
        f = self.net.features(x)
        return self.net.classifier(torch.flatten(self.net.avgpool(f), 1)), f

    def param_groups(self, lr, head_mult=1):
        return [{"params": self.parameters(), "lr": lr}]


class FeatProj(nn.Module):
    """Training-only projector (ScaleKD 'Conv' style): student map (960,7,7) -> teacher token grid (768,14,14)."""

    def __init__(self, c_in=960, c_out=768):
        super().__init__()
        self.net = nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                 nn.Conv2d(c_in, c_out, 3, padding=1), nn.GELU(), nn.Conv2d(c_out, c_out, 3, padding=1))

    def forward(self, f):  # -> (B,196,768)
        return self.net(f).flatten(2).transpose(1, 2)


# ---------------------------------------------------------------- metrics
def eer_threshold(scores, y):
    """Threshold on live-probability where FAR (attacks accepted) ~= FRR (lives rejected)."""
    best, thr_best, eer = 9, 0.5, 1
    for t in np.unique(scores):
        far = np.mean(scores[y == 0] >= t)
        frr = np.mean(scores[y == 1] < t)
        if abs(far - frr) < best:
            best, thr_best, eer = abs(far - frr), float(t), (far + frr) / 2
    return thr_best, float(eer)


def iso_metrics(scores, y, pai, thr):
    acc = scores >= thr
    bpcer = float(np.mean(~acc[y == 1]))
    ap = {k: float(np.mean(acc[pai == k])) for k in ("print", "replay") if np.any(pai == k)}
    apcer = max(ap.values())
    far = float(np.mean(acc[y == 0]))
    return {"APCER": apcer, "APCER_print": ap.get("print"), "APCER_replay": ap.get("replay"),
            "BPCER": bpcer, "ACER": (apcer + bpcer) / 2, "HTER": (far + bpcer) / 2,
            "AUC": float(roc_auc_score(y, scores))}


def live_prob(lo):
    return torch.sigmoid(lo[:, 0]) if lo.shape[1] == 1 else lo.softmax(1)[:, 1]


@torch.no_grad()
def score_videos(model, X, device, bs=256, y=None):
    """Video score = mean live-probability over the frames. If y is given, also returns the
    class-balanced BCE of the frame probabilities (mean of live-loss and attack-loss)."""
    model.eval()
    V, nf = X.shape[0], X.shape[1]
    flat = X.reshape(-1, 224, 224, 3)
    out = []
    for i in range(0, flat.shape[0], bs):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo = model(to_input(flat[i:i + bs], device))
        out.append(live_prob(lo.float()).cpu())
    pr = torch.cat(out)
    fr = pr.numpy().reshape(V, nf)
    if y is None:
        return fr.mean(1), fr
    yf = torch.from_numpy(np.repeat(y, nf)).float()
    l = F.binary_cross_entropy(pr.clamp(1e-7, 1 - 1e-7).double(), yf.double(), reduction="none")
    bal = 0.5 * (l[yf == 1].mean() + l[yf == 0].mean())
    return fr.mean(1), fr, float(bal)


MODELS = {"dinov2_lora": DinoLoRA, "clip_lora": ClipLoRA, "clip32_lora": Clip32LoRA, "mbv3": MBV3}


class KDTeacher:
    """Frozen CLIP ViT-B/16 + LoRA teacher (a finished clip_lora_idiap run). It sees the same uint8 frames as the
    student but normalises them with CLIP's mean/std; the shared ImageNet MEAN/STD used by the student are restored."""

    def __init__(self, run_dir, device):
        m0, s0 = MEAN.clone(), STD.clone()
        self.net = ClipLoRA(n_out=1)
        self.mean, self.std = MEAN.clone().to(device), STD.clone().to(device)
        MEAN.copy_(m0); STD.copy_(s0)
        state = torch.load(os.path.join(run_dir, "best.pt"), weights_only=True)["state"]
        missing, unexpected = self.net.load_state_dict(state, strict=False)
        assert not unexpected and not [k for k in missing if ".A" in k or ".B" in k or k.startswith("head")]
        self.net.to(device).eval()
        for q in self.net.parameters():
            q.requires_grad = False
        self.device = device

    @torch.no_grad()
    def logits(self, u8, tokens=False):  # (B,H,W,3) uint8 -> (B,) live logit [, (B,196,768) standardised patch tokens]
        x = u8.to(self.device).permute(0, 3, 1, 2).float().div_(255)
        x = (x - self.mean) / self.std
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.net.enc(pixel_values=x)
            lo = self.net.head(out.pooler_output).float()[:, 0]
        if not tokens:
            return lo
        t = out.last_hidden_state[:, 1:].float()  # drop CLS
        return lo, F.layer_norm(t, t.shape[-1:])


# ---------------------------------------------------------------- train one run
def run(args, p, fold, store, cache):
    tag = f"P{p}" + (f"_{fold}" if fold else "")
    name = args.model if args.recipe == "v1" else f"{args.model}_{args.recipe}"
    if args.teacher:
        assert args.recipe in ("idiap", "idiapres"), "distillation uses the single-logit recipes"
        name += ("_kd" if args.kd_alpha > 0 else "") + ("_fkd" if args.feat_kd > 0 else "")
    out = os.path.join(ROOT, "runs_smoke" if args.limit else "runs", name, f"seed{args.seed}", tag)
    if os.path.exists(os.path.join(out, "metrics.json")):
        print(f"[skip] {tag} already done"); return json.load(open(os.path.join(out, "metrics.json")))
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "log.txt"), "a")
    def say(s):
        print(s, flush=True); log.write(s + "\n"); log.flush()

    idiap = args.recipe in ("idiap", "idiapres")
    dinofas = args.recipe == "dinofas"
    single = idiap or dinofas  # one logit + BCE, 16 frames, dev-loss selection
    nf = 16 if single else 8
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    files = protocol_files(p, fold)
    lists = {s: read_list(f) for s, f in files.items()}
    data = {}
    for s, items in lists.items():
        key = (files[s], nf)
        if key not in cache:
            cache[key] = store.load(items, nf)
        y = np.array([l for _, l in items]); pai = np.array([pai_of(v) for v, _ in items])
        data[s] = (cache[key], y, pai)
    Xtr, ytr, _ = data["Train"]
    say(f"== {name} {tag} | recipe {args.recipe} | frames/video {nf} | train {len(ytr)} videos ({ytr.sum()} live) "
        f"| dev {len(data['Dev'][1])} | test {len(data['Test'][1])}")

    dev = torch.device("cuda")
    n_out = 1 if single else 2
    model = MODELS[args.model](n_out=n_out).to(dev)
    if args.model == "mbv3":
        model = model.to(memory_format=torch.channels_last)
    teacher = None
    if args.teacher:
        teacher = KDTeacher(os.path.join(ROOT, "runs", args.teacher, f"seed{args.seed}", tag), dev)
        say(f"teacher {args.teacher} seed{args.seed} {tag} | KD alpha {args.kd_alpha} T {args.kd_T}")
    proj = FeatProj().to(dev) if args.feat_kd > 0 else None
    if proj is not None:
        assert teacher is not None and args.model == "mbv3", "feature distillation needs a teacher and the MobileNet student"
    ntrain = sum(q.numel() for q in model.parameters() if q.requires_grad)
    say(f"trainable params {ntrain/1e6:.3f} M / total {sum(q.numel() for q in model.parameters())/1e6:.2f} M")
    frames_y = np.repeat(ytr, nf)
    flat = Xtr.reshape(-1, 224, 224, 3)
    steps_ep = math.ceil(len(frames_y) / args.bs)
    total = steps_ep * args.epochs
    if idiap:
        # Adam, one lr for adapters and head, cosine decay, no warmup / weight decay (none stated)
        groups = model.param_groups(args.lr, head_mult=1) + ([{"params": proj.parameters(), "lr": args.lr}] if proj is not None else [])
        opt = torch.optim.Adam(groups)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
        live_idx = np.where(frames_y == 1)[0]; att_idx = np.where(frames_y == 0)[0]
    elif dinofas:
        opt = torch.optim.AdamW(model.param_groups(args.lr, head_mult=100), weight_decay=args.wd)
        sched = None
    else:
        opt = torch.optim.AdamW(model.param_groups(args.lr), weight_decay=args.wd)
        warm = max(1, int(0.1 * total))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
        w = torch.tensor([1.0 / (frames_y == 0).mean(), 1.0 / (frames_y == 1).mean()], dtype=torch.float32, device=dev)
        crit = nn.CrossEntropyLoss(weight=w / w.sum() * 2)
    yt = torch.from_numpy(frames_y)
    rng = np.random.default_rng(args.seed)

    def balanced_batches():
        """Each batch: bs/2 live + bs/2 attack frames, cycling through shuffled class lists."""
        h = args.bs // 2
        L = np.concatenate([rng.permutation(live_idx) for _ in range(math.ceil(steps_ep * h / len(live_idx)) + 1)])
        A = np.concatenate([rng.permutation(att_idx) for _ in range(math.ceil(steps_ep * h / len(att_idx)) + 1)])
        for i in range(steps_ep):
            yield torch.from_numpy(np.concatenate([L[i * h:(i + 1) * h], A[i * h:(i + 1) * h]]))

    best, bad, hist = (9, 9), 0, []
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); tot = 0; tstat = [0.0, 0]; fstat = [0.0, 0]
        if idiap:
            batches = balanced_batches()
        elif dinofas:  # weighted random sampling with replacement (inverse class frequency)
            pw = torch.from_numpy(np.where(frames_y == 1, 1 / (frames_y == 1).sum(), 1 / (frames_y == 0).sum()))
            batches = torch.multinomial(pw, len(frames_y), replacement=True).split(args.bs)
        else:
            perm = torch.randperm(len(frames_y))
            batches = (perm[i * args.bs:(i + 1) * args.bs] for i in range(steps_ep))
        for b in batches:
            u8 = flat[b]  # indexing with a tensor copies, so augmenting in place is safe
            if args.recipe == "idiapres":
                u8 = lowres_augment(u8)
            if dinofas:
                u8 = jpeg_augment(u8)
            x = to_input(u8, dev)
            if dinofas:
                x = dinofas_augment(x)
            elif not idiap:
                x = gpu_augment(x)
            if args.model == "mbv3":
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if proj is not None:
                    lo, fmap = model.forward_feat(x)
                    lo = lo.float()
                else:
                    lo = model(x).float()
            if single:
                yb = yt[b].to(dev).float()
                loss = F.binary_cross_entropy_with_logits(lo[:, 0], yb)
                if teacher is not None:
                    if proj is not None:
                        tl, ttok = teacher.logits(u8, tokens=True)
                    else:
                        tl = teacher.logits(u8)
                    if args.kd_alpha > 0:  # Jabbar et al. 2026: (1-a) CE + a T^2 KL; for two classes the softmax is sigmoid(z/T)
                        T = args.kd_T
                        soft = F.binary_cross_entropy_with_logits(lo[:, 0] / T, torch.sigmoid(tl / T)) * T * T
                        loss = (1 - args.kd_alpha) * loss + args.kd_alpha * soft
                    if proj is not None:  # ScaleKD-style feature mimicking on standardised teacher tokens, weight args.feat_kd
                        with torch.autocast("cuda", dtype=torch.bfloat16):
                            pt = proj(fmap)
                        fl = F.mse_loss(pt.float(), ttok)
                        loss = loss + args.feat_kd * fl
                        fstat[0] += fl.item(); fstat[1] += 1
                    tstat[0] += ((tl > 0).float() == yb).float().sum().item(); tstat[1] += len(yb)
            else:
                loss = crit(lo, yt[b].to(dev))
            opt.zero_grad(set_to_none=True); loss.backward()
            if dinofas:
                torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
            opt.step()
            if sched is not None:
                sched.step()
            tot += loss.item()
        Xd, yd, paid = data["Dev"]
        sd, _, dloss = score_videos(model, Xd, dev, y=yd)
        thr, eer = eer_threshold(sd, yd)
        m = iso_metrics(sd, yd, paid, thr)
        hist.append({"epoch": ep, "loss": tot / steps_ep, "dev_loss": dloss, "dev_EER": eer, "dev_ACER": m["ACER"], "dev_AUC": m["AUC"]})
        say(f"ep {ep:02d} loss {tot/steps_ep:.4f} | dev loss {dloss:.4f} EER {eer*100:.2f} ACER {m['ACER']*100:.2f} "
            f"AUC {m['AUC']*100:.2f} | {time.time()-t0:.0f}s" + (f" | teacher acc on train frames {tstat[0]/max(1,tstat[1])*100:.2f}" if teacher else "")
            + (f" | feat mse {fstat[0]/max(1,fstat[1]):.4f}" if proj is not None else ""))
        key = (dloss,) if single else (eer, m["ACER"])
        if key < best:
            best, bad = key, 0
            sd_state = {k: v for k, v in model.state_dict().items()} if args.model == "mbv3" else \
                {k: v for k, v in model.state_dict().items() if ".A" in k or ".B" in k or k.startswith("head")}
            torch.save({"state": sd_state, "epoch": ep, "dev_thr": thr}, os.path.join(out, "best.pt"))
        else:
            bad += 1
            if bad >= args.patience:
                say(f"early stop at epoch {ep}"); break

    ck = torch.load(os.path.join(out, "best.pt"))
    model.load_state_dict(ck["state"], strict=False)
    Xd, yd, paid = data["Dev"]
    sd, _ = score_videos(model, Xd, dev)
    thr, dev_eer = eer_threshold(sd, yd)
    Xt, yt_, pait = data["Test"]
    st, fr = score_videos(model, Xt, dev)
    res = {"model": name, "recipe": args.recipe, "protocol": tag, "seed": args.seed, "best_epoch": ck["epoch"],
           "dev_EER": dev_eer, "dev_threshold": thr, "test": iso_metrics(st, yt_, pait, thr),
           "test_frame_level": iso_metrics(fr.reshape(-1), np.repeat(yt_, nf), np.repeat(pait, nf), thr),
           "trainable_params_M": ntrain / 1e6, "history": hist, "args": vars(args)}
    t = res["test"]
    say(f"TEST {tag}: APCER {t['APCER']*100:.2f} BPCER {t['BPCER']*100:.2f} ACER {t['ACER']*100:.2f} "
        f"HTER {t['HTER']*100:.2f} AUC {t['AUC']*100:.2f} (best ep {ck['epoch']})")
    np.save(os.path.join(out, "dev_scores.npy"), sd)
    np.save(os.path.join(out, "test_scores.npy"), st)
    json.dump(res, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    del model; torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--protocols", default="1,2,3,4")
    ap.add_argument("--folds", default="1,2,3,4,5,6")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--recipe", choices=["v1", "idiap", "idiapres", "dinofas"], default="v1")
    ap.add_argument("--teacher", default="", help="finished run folder under runs/, e.g. clip_lora_idiap: logit distillation")
    ap.add_argument("--kd_alpha", type=float, default=0.7)
    ap.add_argument("--kd_T", type=float, default=3.0)
    ap.add_argument("--feat_kd", type=float, default=0.0, help="weight of the feature-mimicking loss (needs --teacher, mbv3)")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: cap videos per list")
    args = ap.parse_args()
    if args.recipe in ("idiap", "idiapres"):  # paper values; flags given explicitly still win
        defaults = {"epochs": 15, "patience": 5, "bs": 64}
        for k, v in {"bs": 32, "epochs": 30, "patience": 5}.items():
            if getattr(args, k) == defaults[k]:
                setattr(args, k, v)
        if args.lr is None:
            args.lr = 1e-4
    if args.recipe == "dinofas":
        defaults = {"epochs": 15, "patience": 5, "bs": 64}
        for k, v in {"bs": 300, "epochs": 120, "patience": 30}.items():
            if getattr(args, k) == defaults[k]:
                setattr(args, k, v)
        if args.lr is None:
            args.lr = 5e-6
    if args.lr is None:
        args.lr = 2e-4 if args.model == "dinov2_lora" else 3e-4
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.benchmark = True
    store, cache = OuluStore(), {}
    if args.limit:  # smoke test: tiny lists, separate output folder
        global read_list
        _orig = read_list
        def read_list(path, _o=_orig):
            it = _o(path); live = [x for x in it if x[1]][:args.limit // 2]; att = [x for x in it if not x[1]][:args.limit // 2]
            return live + att
    results = []
    for p in [int(x) for x in args.protocols.split(",")]:
        folds = [int(f) for f in args.folds.split(",")] if p in (3, 4) else [0]
        for f in folds:
            results.append(run(args, p, f, store, cache))
    print("ALL DONE")


if __name__ == "__main__":
    main()
