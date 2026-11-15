"""Step 1: load raw blood CSVs into SQLite and clean them with data/sql/clean_blood.sql."""
import csv, sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT, SQL = ROOT / "data" / "raw", ROOT / "data" / "interim", ROOT / "data" / "sql" / "clean_blood.sql"
OUT.mkdir(parents=True, exist_ok=True)
con = sqlite3.connect(OUT / "blood.db")

def load(table, path, cols=None, header=True):
    rows = list(csv.reader(open(path, newline="", encoding="utf-8-sig")))
    if header:
        cols, rows = rows[0], rows[1:]
    cols = [c if c else "id" for c in cols]
    con.execute(f"DROP TABLE IF EXISTS {table}")
    con.execute(f"CREATE TABLE {table} ({','.join(c + ' TEXT' for c in cols)})")
    con.executemany(f"INSERT INTO {table} VALUES ({','.join('?' * len(cols))})", rows)

def find(folder, pattern):
    return next((RAW / folder).rglob(pattern))      # the zips nest the CSV inside a same-named folder

hcv = find("hcv_a", "hcvdat0.csv")
hcv = hcv if hcv.is_file() else next(hcv.rglob("*.csv"))
ilpd = next(p for p in (RAW / "ilpd").rglob("*.csv") if p.is_file())
load("hcv_raw", hcv)
load("ilpd_raw", ilpd, cols="age gender tb db alkphos sgpt sgot tp alb ag label".split(), header=False)
con.executescript(SQL.read_text(encoding="utf-8"))
for q in ["SELECT label,COUNT(*) FROM blood_clean GROUP BY 1",
          "SELECT reason,COUNT(*) FROM blood_excluded GROUP BY 1",
          "SELECT COUNT(*) FROM blood_dupes",
          "SELECT label,COUNT(*) FROM ilpd_clean GROUP BY 1"]:
    print(q, "->", con.execute(q).fetchall())
for t in ["blood_clean", "ilpd_clean"]:
    cur = con.execute(f"SELECT * FROM {t}")
    with open(OUT / f"{t}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([d[0] for d in cur.description])
        w.writerows(cur)
con.commit()
