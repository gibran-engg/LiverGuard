"""Can the ultrasound classes be guessed from WHERE an image came from, without looking at anatomy?

1. Prints simple image statistics per source (brightness, contrast, black area, sharpness, black border position).
2. Trains a logistic regression on only those 8 numbers (no anatomy at all) and tests it like the real model.
3. Saves ultrasound_sources.png: random processed images per source and class.
"""
from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
D = HERE.parents[1] / "data" / "dataset" / "ultrasound"


def stats(a):
    fg = a > 10
    rows, cols = np.where(fg.mean(1) > .03)[0], np.where(fg.mean(0) > .03)[0]
    return dict(mean=a.mean(), std=a.std(), black=1 - fg.mean(),
                sharp=np.abs(np.diff(a, axis=1)).mean() + np.abs(np.diff(a, axis=0)).mean(),
                top=rows[0], bottom=rows[-1], left=cols[0], right=cols[-1])


def main():
    m = pd.read_csv(D / "manifest.csv")
    A = [np.asarray(Image.open(D / p).convert("L"), np.float32) for p in m.path]
    S = pd.DataFrame([stats(a) for a in A])
    print(pd.concat([m[["source", "label"]], S], axis=1).groupby(["source", "label"]).median().round(1).to_string())

    tr = (m.split == "train").values
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced"))
    clf.fit(S[tr], m.label[tr])
    for split in ("test", "external_test"):
        mask = (m.split == split).values
        p, y = clf.predict(S[mask]), m.label[mask].values
        rec = {str(c): round(float((p[y == c] == c).mean()), 3) for c in np.unique(y)}
        print(f"8 statistics only, {split}: balanced_acc {np.mean(list(rec.values())):.3f} recall {rec}")

    rng = np.random.default_rng(1)
    groups = sorted(set(zip(m.source, m.label)))
    sheet = Image.new("L", (6 * 224, len(groups) * 244), 255)
    draw = ImageDraw.Draw(sheet)
    for r, (source, label) in enumerate(groups):
        draw.text((4, r * 244 + 4), f"{source}  |  {label}", fill=0)
        pick = rng.choice(np.where((m.source == source) & (m.label == label))[0], 6, replace=False)
        for c, i in enumerate(pick):
            sheet.paste(Image.fromarray(A[i].astype(np.uint8)), (c * 224, r * 244 + 20))
    sheet.save(HERE / "ultrasound_sources.png")


if __name__ == "__main__":
    main()
