"""Train the ultrasound model (Normal / Fatty Liver / Hepatitis / Cirrhosis) on data/dataset/ultrasound.

Targeted at a local NVIDIA GPU (developed for an RTX 4050 laptop GPU, 6 GB VRAM): CUDA, mixed precision
(AMP) and batch size 32 fit comfortably. Falls back to Apple MPS or CPU automatically.

Model: ResNet18, INITIALISED FROM IMAGENET weights, fully fine-tuned on our images
       (state this in the report: it is fine-tuned, not trained from scratch).
Data:  grayscale 224x224 PNGs, splits from manifest.csv (group-aware; Byra patients = external_test).
Hepatitis: 23 original web images + augmented copies (253 images, data/prep/06_add_hepatitis_ultrasound.py); an
original and its copies share one split. One source only: treat Hepatitis scores as exploratory.

Usage (from the project root, after installing the CUDA build of PyTorch - see docs/SETUP.md):
    python training/train_ultrasound.py
Useful flags:  --epochs 15  --batch-size 32  --lr 3e-4  --no-amp  --freeze-backbone (CPU-only fallback)

Outputs (models/ultrasound/): ultrasound_model.pt, ultrasound_metrics.json, model_card.json (read by inference),
                               and, if matplotlib is installed, ultrasound_curves.png / ultrasound_confusion_test.png
Existing artifacts are never replaced unless --overwrite is given.
"""
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms as T
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support, accuracy_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))                 # so `liverguard` imports without `pip install -e .`
from liverguard.inference import artifacts           # noqa: E402
CLASSES = ["Normal", "Fatty Liver", "Hepatitis", "Cirrhosis"]
K = len(CLASSES)


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=ROOT / "data" / "dataset" / "ultrasound")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "models" / "ultrasound")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing model in --out-dir")
    ap.add_argument("--card-only", action="store_true",
                    help="no training: write model_card.json for the existing checkpoint + metrics in --out-dir "
                         "(e.g. a model trained on another machine)")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=5, help="early stop after N epochs without val improvement")
    ap.add_argument("--freeze-backbone", action="store_true", help="train only the final layer (CPU fallback)")
    ap.add_argument("--no-pretrained", action="store_true", help="random init instead of ImageNet init")
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision (CUDA only)")
    ap.add_argument("--workers", type=int, default=4, help="DataLoader workers when using CUDA")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def to3(x):                       # 1 -> 3 channels (module-level so DataLoader workers can pickle it)
    return x.repeat(3, 1, 1)


class US(Dataset):
    def __init__(self, df, root, tf):
        self.tf = tf
        self.items = [(Image.open(root / p).convert("L"), CLASSES.index(l))     # all in RAM: ~2.7k small images
                      for p, l in zip(df.path, df.label)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img, y = self.items[i]
        return self.tf(img), y


def make_tf(mean, std, train):
    aug = [T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
           T.RandomHorizontalFlip(),
           T.ColorJitter(brightness=0.2, contrast=0.2)] if train else []
    return T.Compose(aug + [T.ToTensor(), T.Normalize([mean], [std]), T.Lambda(to3)])


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    logits, ys = [], []
    for x, y in loader:
        logits.append(model(x.to(dev)).cpu())
        ys.append(y)
    return torch.cat(logits), torch.cat(ys)


def summarize(y, p):
    prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=list(range(K)), zero_division=0)
    present = [i for i in range(K) if sup[i] > 0]
    return dict(n=int(len(y)), accuracy=float(accuracy_score(y, p)),
                balanced_accuracy=float(np.mean([rec[i] for i in present])),   # over classes present in this split
                per_class={CLASSES[i]: dict(precision=float(prec[i]), recall=float(rec[i]),
                                            f1=float(f1[i]), support=int(sup[i])) for i in present},
                confusion_matrix=dict(labels=CLASSES, matrix=confusion_matrix(y, p, labels=list(range(K))).tolist()))


def fit_temperature(logits, y):
    """Temperature scaling on VALIDATION logits so that reported confidence is better calibrated."""
    # bounded 1-D search (0.25 .. 10): cannot diverge, unlike a gradient optimiser on a small validation set
    grid = np.exp(np.linspace(np.log(0.25), np.log(10.0), 400))
    return float(min(grid, key=lambda t: float(nn.functional.cross_entropy(logits / t, y))))


def write_card(a, results, man, temp, epochs, classes=CLASSES):
    """model_card.json next to the checkpoint: provenance, evaluation summary and limitations (read by inference)."""
    r = lambda x: round(float(x), 3)
    summ = {s: dict(n=results[s]["n"], balanced_accuracy=r(results[s]["balanced_accuracy"]),
                    recall={c: r(v["recall"]) for c, v in results[s]["per_class"].items()}) for s in results}
    summ["test_per_source_balanced_accuracy"] = {k: r(v["balanced_accuracy"])
                                                 for k, v in results["test"]["per_source"].items()}
    summ["note"] = ("external_test = Byra patients (another scanner; Normal vs Fatty only, no Cirrhosis). Internal "
                    "val/test share sources with training and are optimistic (see docs/AUDIT.md).")
    name = "us-resnet18-" + ("frozen" if a.freeze_backbone else "finetuned")
    artifacts.write_model_card(a.out_dir / "ultrasound_model.pt", dict(
        model_id=name, modality="ultrasound", classes=list(classes),
        description=f"ResNet18 ({'ImageNet-initialised' if not a.no_pretrained else 'random init'}; "
                    f"{'backbone frozen, only the final layer trained' if a.freeze_backbone else 'fully fine-tuned'}), "
                    f"{epochs} epochs, temperature {temp:.2f} fitted on the internal validation split.",
        intended_use="Academic research prototype only. Not for diagnosis or any clinical decision.",
        training_data=dict(source="data/dataset/ultrasound (fibrosis set F0/F4, BEHSOF, Byra as external test"
                                  + (", Hepatitis web images + augmented copies" if "Hepatitis" in classes else "") + ")",
                           train_counts={k: int(v) for k, v in man[man.split == "train"].label.value_counts().items()},
                           fingerprint_sha256=artifacts.fingerprint_files([a.data_dir / "manifest.csv",
                                                                           a.data_dir / "preprocessing.json"])),
        evaluation_summary=summ,
        limitations=[
            "Every Fatty Liver training image comes from one source (BEHSOF); the model can separate sources rather "
            "than disease. Internal test scores do not show that it recognises fatty liver.",
            "134 of 287 Cirrhosis images come from a scanner with no other class (source B).",
            "Residual scanner overlay text correlates with class within BEHSOF.",
            "BEHSOF has ~113 patients for ~1,570 images and no patient IDs: patient overlap between splits is likely.",
            "Performance on images from other scanners is unknown or poor: see external_test in evaluation_summary.",
            *(["Hepatitis: only 23 original images from one web/teaching source (300x225, provenance not documented), plus 10 augmented copies of each. The model can learn that source instead of hepatitis, the test split holds only a few originals, and hepatitis is not reliably visible on ultrasound: treat Hepatitis scores as exploratory."]
              if "Hepatitis" in classes else ["No Hepatitis class."]),
            "Labels were taken from the dataset providers and were not clinically re-verified.",
        ],
        code=artifacts.git_info(ROOT), libraries=artifacts.library_versions("torch", "torchvision", "numpy"),
        metrics_file="ultrasound_metrics.json"))


def main():
    a = get_args()
    if a.card_only:
        m = json.load(open(a.out_dir / "ultrasound_metrics.json"))
        a.freeze_backbone, a.no_pretrained = m["frozen_backbone"], not m["imagenet_init"]
        man = pd.read_csv(a.data_dir / "manifest.csv")
        classes = m.get("classes", CLASSES)                  # an older checkpoint keeps its own (3) classes
        write_card(a, m["results"], man[man.label.isin(classes)], m["temperature"], m["epochs_run"], classes)
        print("model card written ->", a.out_dir / artifacts.CARD_NAME)
        return
    if (a.out_dir / "ultrasound_model.pt").exists() and not a.overwrite:
        sys.exit(f"{a.out_dir / 'ultrasound_model.pt'} already exists. Use --overwrite to replace it, or --out-dir.")
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available()
                       else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    print("device:", dev, "|", torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True            # fixed 224x224 input -> faster convolutions
    use_amp = dev.type == "cuda" and not a.no_amp
    a.out_dir.mkdir(parents=True, exist_ok=True)

    pre = json.load(open(a.data_dir / "preprocessing.json"))
    mean, std = pre["pixel_mean"], pre["pixel_std"]
    man = pd.read_csv(a.data_dir / "manifest.csv")
    man = man[man.label.isin(CLASSES)]
    parts = {s: man[man.split == s].reset_index(drop=True) for s in ("train", "val", "test", "external_test")}
    missing = [c for c in CLASSES if not (parts["train"].label == c).any()]
    if missing:
        sys.exit(f"No training images for {missing} in {a.data_dir / 'manifest.csv'}. For Hepatitis, run "
                 "python data/prep/06_add_hepatitis_ultrasound.py first.")
    print({s: len(d) for s, d in parts.items()}, "| train classes:", parts["train"].label.value_counts().to_dict())

    nw = a.workers if dev.type == "cuda" else 0
    mk = lambda s, train: DataLoader(US(parts[s], a.data_dir, make_tf(mean, std, train)),
                                     batch_size=a.batch_size, shuffle=train, num_workers=nw,
                                     persistent_workers=nw > 0, pin_memory=dev.type == "cuda")
    loaders = {"train": mk("train", True), **{s: mk(s, False) for s in ("val", "test", "external_test")}}

    weights = models.ResNet18_Weights.DEFAULT if not a.no_pretrained else None
    model = models.resnet18(weights=weights)
    if a.freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
    model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, K))
    model.to(dev)

    cnt = parts["train"].label.value_counts()
    w = torch.tensor([len(parts["train"]) / (K * cnt[c]) for c in CLASSES], dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=w)                      # inverse-frequency class weights
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best, best_state, bad, hist = (-1.0, 1e9), None, 0, []
    for ep in range(1, a.epochs + 1):
        model.train(); t0 = time.time(); tot = 0.0
        for x, y in loaders["train"]:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tot += loss.item() * len(y)
        sched.step()
        vl, vy = predict(model, loaders["val"], dev)
        vloss = float(nn.functional.cross_entropy(vl, vy, weight=w.cpu()))
        vbal = balanced_accuracy_score(vy, vl.argmax(1))
        hist.append(dict(epoch=ep, train_loss=tot / len(parts["train"]), val_loss=vloss, val_bal_acc=float(vbal)))
        print(f"epoch {ep:02d} train_loss {tot / len(parts['train']):.4f} val_loss {vloss:.4f} "
              f"val_bal_acc {vbal:.3f} ({time.time() - t0:.0f}s)")
        if (vbal, -vloss) > (best[0], -best[1]):
            best, bad = (vbal, vloss), 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                print("early stop"); break

    model.load_state_dict(best_state)
    vl, vy = predict(model, loaders["val"], dev)
    temp = fit_temperature(vl, vy)
    print(f"best val balanced acc {best[0]:.3f} | temperature {temp:.2f}")

    results = {}
    for s in ("val", "test", "external_test"):                 # test sets used once, after model selection
        lg, y = predict(model, loaders[s], dev)
        pred = lg.argmax(1).numpy()
        r = summarize(y.numpy(), pred)
        src = parts[s].source.values
        r["per_source"] = {k: summarize(y.numpy()[src == k], pred[src == k]) for k in sorted(set(src))}
        results[s] = r
        print(f"{s:14s} n={r['n']:4d} acc {r['accuracy']:.3f} balanced_acc {r['balanced_accuracy']:.3f}")

    torch.save(dict(state_dict=model.state_dict(), classes=CLASSES, arch="resnet18", image_size=pre["image_size"],
                    pixel_mean=mean, pixel_std=std, temperature=temp,
                    imagenet_init=not a.no_pretrained, frozen_backbone=a.freeze_backbone),
               a.out_dir / "ultrasound_model.pt")
    json.dump(dict(classes=CLASSES, imagenet_init=not a.no_pretrained, frozen_backbone=a.freeze_backbone,
                   epochs_run=len(hist), history=hist, temperature=temp, results=results,
                   notes="Hepatitis = 23 web originals + augmented copies (one source; copies share a split). "
                         "Source B (Cirrhosis only) and source E (Hepatitis only) are shortcut risks: check per_source. "
                         "external_test (Byra) has no Cirrhosis or Hepatitis."),
              open(a.out_dir / "ultrasound_metrics.json", "w"), indent=2)
    write_card(a, results, man, temp, len(hist))
    print("saved ->", a.out_dir)

    try:                                                         # optional figures for the report
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
        e = [h["epoch"] for h in hist]
        ax[0].plot(e, [h["train_loss"] for h in hist], label="train"); ax[0].plot(e, [h["val_loss"] for h in hist], label="val")
        ax[0].set(title="Loss", xlabel="epoch"); ax[0].legend()
        ax[1].plot(e, [h["val_bal_acc"] for h in hist]); ax[1].set(title="Validation balanced accuracy", xlabel="epoch", ylim=(0, 1))
        fig.tight_layout(); fig.savefig(a.out_dir / "ultrasound_curves.png", dpi=150); plt.close(fig)
        cm = np.array(results["test"]["confusion_matrix"]["matrix"])
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.imshow(cm, cmap="Blues"); ax.set(xticks=range(K), yticks=range(K), xticklabels=CLASSES, yticklabels=CLASSES,
                                           xlabel="predicted", ylabel="true", title="Ultrasound - test confusion matrix")
        for i in range(K):
            for j in range(K):
                ax.text(j, i, cm[i, j], ha="center", va="center")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        fig.tight_layout(); fig.savefig(a.out_dir / "ultrasound_confusion_test.png", dpi=150); plt.close(fig)
    except ImportError:
        print("matplotlib not installed: skipped figures")


if __name__ == "__main__":
    main()
