"""Quick CPU screen of fixes for the ultrasound model's failure on a new scanner.

Features come from a FROZEN ImageNet ResNet18 and only a logistic regression is trained on them. This is a screen to
compare fixes, not the project model: train_ultrasound.py fine-tunes the whole network on a GPU.

Byra patients are split once into two halves. "dev" is used to choose the preprocessing. "hold" is only looked at
with --final, after the choice is made.

    python training/experiments/ultrasound_fixes.py                       # compare on the dev half
    python training/experiments/ultrasound_fixes.py --final window_smooth # then check the chosen one on hold
"""
import argparse, tempfile
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage
from torchvision import models
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "data" / "dataset" / "ultrasound"
WINDOW = (52, 35, 172, 155)          # left, top, right, bottom: lies inside the scan area for every source
CLASSES = ["Normal", "Fatty Liver", "Cirrhosis"]


def window(im):
    return im.crop(WINDOW).resize((224, 224), Image.BILINEAR)


def smooth(im):                      # remove thin overlays and make sharpness similar across sources
    return (im.crop(WINDOW).filter(ImageFilter.MedianFilter(3)).resize((80, 80), Image.LANCZOS)
            .resize((224, 224), Image.BILINEAR))


def scan_only(im):                   # blank everything detached from the scan itself (text, traces, markers)
    a = np.asarray(im)
    lab, _ = ndimage.label(ndimage.binary_opening(a > 8, np.ones((3, 3))))
    keep = lab == 1 + np.argmax(np.bincount(lab.ravel())[1:])
    keep = ndimage.binary_fill_holes(ndimage.binary_dilation(keep, iterations=2))
    return Image.fromarray(np.where(keep, a, 0).astype(np.uint8))


VARIANTS = {"baseline": lambda im: im, "scan_only": scan_only, "window": window, "window_smooth": smooth,
            "window_smooth_equalise": lambda im: ImageOps.equalize(smooth(im))}


def byra_dev_patients(m):
    b = m[m.source == "D_byra_patientlevel"].drop_duplicates("patient_id")
    rng, dev = np.random.default_rng(0), set()
    for _, g in b.groupby("label"):
        ids = rng.permutation(sorted(g.patient_id))
        dev |= set(ids[: len(ids) // 2])
    return dev


def features(name, m, cache):
    f = cache / f"{name}.npy"
    if f.exists():
        return np.load(f)
    X = np.stack([np.asarray(VARIANTS[name](Image.open(D / p).convert("L")), np.float32) / 255 for p in m.path])
    tr = (m.split == "train").values
    X = (X - X[tr].mean()) / X[tr].std()
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    net.fc = torch.nn.Identity()
    net.eval()
    with torch.no_grad():
        Z = np.concatenate([net(torch.from_numpy(X[i:i + 64]).unsqueeze(1).repeat(1, 3, 1, 1)).numpy()
                            for i in range(0, len(X), 64)])
    np.save(f, Z)
    return Z


def evaluate(Z, m, train, groups):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000, class_weight="balanced"))
    clf.fit(Z[train], m.label[train])
    P = pd.DataFrame(clf.predict_proba(Z), columns=clf.classes_)
    pred, out = P.idxmax(axis=1).values, {}
    for name, mask in groups.items():
        y = m.label.values[mask]
        rec = {c: float((pred[mask][y == c] == c).mean()) for c in CLASSES if (y == c).any()}
        out[f"{name}_balanced"] = np.mean(list(rec.values()))
        if name.startswith("byra"):
            out[f"{name}_rec_normal"], out[f"{name}_rec_fatty"] = rec["Normal"], rec["Fatty Liver"]
            s = (P["Fatty Liver"] / (P["Fatty Liver"] + P["Normal"]))[mask].values
            pt = pd.DataFrame(dict(p=m.patient_id.values[mask], s=s, y=y == "Fatty Liver")).groupby("p").mean()
            out[f"{name}_patient_auc"] = roc_auc_score(pt.y, pt.s)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", choices=list(VARIANTS), help="report the held-back Byra half for this variant")
    ap.add_argument("--cache", type=Path, default=Path(tempfile.gettempdir()) / "liverguard_features")
    a = ap.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    m = pd.read_csv(D / "manifest.csv")
    dev = m.patient_id.isin(byra_dev_patients(m)).values
    byra = (m.source == "D_byra_patientlevel").values
    train, val, test = ((m.split == s).values for s in ("train", "val", "test"))
    no_b = (m.source != "B_fib_449x464").values

    rows = []
    if a.final:
        groups = {"val": val, "test": test, "byra_hold": byra & ~dev}
        runs = [(v, t) for v in dict.fromkeys(["baseline", a.final]) for t in ("original", "plus half of Byra")]
    else:
        groups = {"val": val, "test": test, "byra_dev": dev}
        runs = [(v, t) for v in VARIANTS for t in ("original", "without source B")]
    for variant, training in runs:
        mask = {"original": train, "without source B": train & no_b, "plus half of Byra": train | dev}[training]
        rows.append(dict(preprocessing=variant, training_data=training,
                         **evaluate(features(variant, m, a.cache), m, mask, groups)))
        print(variant, "|", training, "done", flush=True)
    out = pd.DataFrame(rows).round(3)
    name = "ultrasound_fixes_final.csv" if a.final else "ultrasound_fixes_dev.csv"
    out.to_csv(HERE / name, index=False)
    print(out.set_index(["preprocessing", "training_data"]).T.to_string())


if __name__ == "__main__":
    main()
