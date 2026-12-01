"""Build curated ultrasound dataset into clean/ultrasound with manifest.csv and excluded.csv."""
import os, csv, hashlib, shutil, collections, sys
import numpy as np
from PIL import Image
import scipy.io as sio
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

RAW = str(ROOT / "data" / "raw")
OUT = str(ROOT / "data" / "interim" / "ultrasound")
# Safety guard (added 2026-12-01): this script DELETES data/interim/ultrasound before rebuilding it.
for need in ("fibrosis_us/Dataset/Dataset", "fatty_us/BEHSOF", "byra_mat"):
    if not os.path.isdir(f"{RAW}/{need}"):
        sys.exit(f"input missing: {RAW}/{need} - run 00_extract_zips.py first. Nothing was deleted.")
if os.path.isdir(OUT) and "--force" not in sys.argv:
    sys.exit(f"{OUT} exists and would be deleted and rebuilt. Re-run with --force to do that. Nothing was deleted.")
shutil.rmtree(OUT, ignore_errors=True)
for l in ("Normal", "Fatty", "Cirrhosis"):
    os.makedirs(f"{OUT}/{l}")
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()

rows, excluded = [], []

# ---- A/B: fibrosis set. F0 -> Normal, F4 -> Cirrhosis, F1-F3 excluded ----
root = f"{RAW}/fibrosis_us/Dataset/Dataset"
for stage in sorted(os.listdir(root)):
    for f in sorted(os.listdir(f"{root}/{stage}")):
        p = f"{root}/{stage}/{f}"
        if stage in ("F1", "F2", "F3"):
            excluded.append((p, "intermediate_fibrosis_out_of_scope"))
            continue
        im = Image.open(p)
        src = "A_fib_640x480" if im.size == (640, 480) else "B_fib_449x464"
        rows.append(dict(path=p, label="Normal" if stage == "F0" else "Cirrhosis",
                         source=src, patient="", name=f))

# ---- C: BEHSOF. NAFLD -> Fatty, Non-NAFLD -> Normal ----
root = f"{RAW}/fatty_us/BEHSOF"
for c, lab in (("NAFLD", "Fatty"), ("Non-NAFLD", "Normal")):
    for f in sorted(os.listdir(f"{root}/{c}")):
        p = f"{root}/{c}/{f}"
        im = Image.open(p)
        if im.size != (1024, 768):
            excluded.append((p, "odd_size_only_in_one_class_source_shortcut"))
            continue
        rows.append(dict(path=p, label=lab, source="C_behsof_1024x768", patient="", name=f))

# ---- exact duplicate / label-conflict removal (file bytes) ----
by = collections.defaultdict(list)
for r in rows:
    r["md5"] = md5(r["path"])
    by[r["md5"]].append(r)
keep = []
for h, g in by.items():
    if len({r["label"] for r in g}) > 1:
        for r in g:
            excluded.append((r["path"], "same_image_in_two_classes_label_conflict"))
    else:
        keep.append(g[0])
        for r in g[1:]:
            excluded.append((r["path"], "exact_duplicate"))
rows = keep

# ---- D: Byra (patient-level ids). class0 fat<5% -> Normal, class1 -> Fatty ----
m = sio.loadmat(f"{RAW}/byra_mat/dataset_liver_bmodes_steatosis_assessment_IJCARS.mat",
                squeeze_me=True, struct_as_record=False)["data"]
bdir = f"{OUT}/_byra_tmp"
os.makedirs(bdir)
for x in m:
    lab = "Fatty" if int(getattr(x, "class")) == 1 else "Normal"
    for i, img in enumerate(x.images):
        p = f"{bdir}/P{int(x.id):02d}_{i}.png"
        Image.fromarray(img.astype(np.uint8)).save(p)
        rows.append(dict(path=p, label=lab, source="D_byra_patientlevel",
                         patient=f"P{int(x.id):02d}", name=os.path.basename(p), md5=md5(p)))

# ---- near-duplicate grouping (dHash + union-find) ----
def dhash(p):
    a = np.asarray(Image.open(p).convert("L").resize((17, 16), Image.BILINEAR), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()

H = np.stack([dhash(r["path"]) for r in rows]).astype(np.int32)
matches = H @ H.T + (1 - H) @ (1 - H).T
ham = H.shape[1] - matches
par = list(range(len(rows)))
def find(i):
    while par[i] != i:
        par[i] = par[par[i]]
        i = par[i]
    return i
ii, jj = np.where(np.triu(ham <= 12, 1))
for i, j in zip(ii, jj):
    par[find(i)] = find(j)
pat = {}
for i, r in enumerate(rows):          # all frames of one patient share a group
    if r["patient"]:
        par[find(i)] = find(pat.setdefault(r["patient"], i))
grp = collections.defaultdict(list)
for i in range(len(rows)):
    grp[find(i)].append(i)
drop = {i for g in grp.values() if len({rows[k]["label"] for k in g}) > 1 for i in g}

# ---- write ----
man = []
for i, r in enumerate(rows):
    if i in drop:
        excluded.append((r["path"], "near_duplicate_group_spans_two_classes"))
        continue
    ext = os.path.splitext(r["path"])[1]
    dst = f"{OUT}/{r['label']}/{r['source'].split('_')[0]}_{os.path.splitext(r['name'])[0]}{ext}"
    shutil.copy2(r["path"], dst)
    w, h = Image.open(dst).size
    man.append([os.path.relpath(dst, OUT).replace(os.sep, "/"), r["label"], r["source"],
                r["patient"], f"G{find(i)}", r["md5"], w, h])
shutil.rmtree(bdir)
with open(f"{OUT}/manifest.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow("path label source patient_id group_id md5 width height".split())
    w.writerows(man)
with open(f"{OUT}/excluded.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["path", "reason"])
    w.writerows(excluded)

c = collections.Counter((r[1], r[2]) for r in man)
print("kept", len(man), "excluded", len(excluded))
for k, v in sorted(c.items()):
    print(k, v)
print("groups per label", {l: len({r[4] for r in man if r[1] == l}) for l in ("Normal", "Fatty", "Cirrhosis")})
print("exclusion reasons", dict(collections.Counter(r for _, r in excluded)))
