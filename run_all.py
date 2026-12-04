"""Run the whole LiverGuard pipeline in order, skipping work that is already done.

    python run_all.py                         # check, train what is missing, evaluate, start the app
    python run_all.py --test                  # ... and run the test suite (about 6 minutes) before serving
    python run_all.py --retrain               # retrain models even if they exist (overwrites them)
    python run_all.py --rebuild-data          # rebuild data/dataset from data/zips first (asks before deleting)
    python run_all.py --train-ultrasound-cpu  # train the ultrasound model without a GPU (slow: up to ~2 hours)
    python run_all.py --no-serve              # do everything except starting the web app

Steps, in order:
  1. Environment   use .venv's Python if it exists; check the required libraries are installed
  2. Data          only with --rebuild-data: data/prep/00 -> 01 -> 02 -> 03 -> 04_synthesize -> 05 -> 04_build -> 06
  3. Blood model   skipped when models/blood/blood_model.joblib and model_card.json exist
  4. Ultrasound    skipped when the checkpoint and its model card exist; writes only the card when the checkpoint
                   exists without one; trains only on an NVIDIA GPU unless --train-ultrasound-cpu is given
  5. Evaluation    research/evaluation/evaluate_artifacts.py (rewrites research/evaluation/results/artifact_check.json)
  6. Tests         only with --test
  7. Web app       uvicorn on http://127.0.0.1:<port>, opens the browser; press Ctrl+C to stop

The runner stops at the first step that fails and prints a summary of what ran and what was skipped.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PY = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

BLOOD_DIR = ROOT / "models" / "blood"
US_DIR = ROOT / "models" / "ultrasound"
DATASET = ROOT / "data" / "dataset"
ZIPS = ROOT / "data" / "zips"

# import name -> pip package, for a clear message when something is missing
REQUIRED = {"numpy": "numpy", "pandas": "pandas", "sklearn": "scikit-learn", "joblib": "joblib", "PIL": "pillow",
            "pydantic": "pydantic", "fastapi": "fastapi", "uvicorn": "uvicorn", "multipart": "python-multipart",
            "liverguard": "-e . (the project package)"}

DATA_STEPS = [  # order matters: 03 rewrites the bloodwork files that 04_synthesize and 05 add to
    ["data/prep/00_extract_zips.py"],
    ["data/prep/01_clean_blood.py"],
    ["data/prep/02_build_ultrasound_interim.py", "--force"],
    ["data/prep/03_build_bloodwork.py"],
    ["data/prep/04_synthesize_fatty_liver.py"],
    ["data/prep/05_augment_bloodwork.py"],
    ["data/prep/04_build_ultrasound_final.py", "--force"],
    ["data/prep/06_add_hepatitis_ultrasound.py"],   # reads data/external/, which a rebuild never deletes
]
DATA_ZIPS = ["cirrorhsis and normal.zip", "cirrorhsis blood.zip", "fatty liver.zip",
             "dataset_liver_bmodes_steatosis_assessment_IJCARS.zip", "ilpd+indian+liver+patient+dataset.zip"]

summary: list[tuple[str, str, str]] = []  # (step, outcome, detail)
REBUILD_CONFIRMED = False  # set by --yes


# ---- output helpers ------------------------------------------------------------------------------------------------
def color(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if sys.stdout.isatty() else text


def header(n: int, title: str) -> None:
    print("\n" + color(f"[{n}/7] {title}", "1;36"), flush=True)


def note(step: str, outcome: str, detail: str = "") -> None:
    summary.append((step, outcome, detail))
    tint = {"done": "32", "skipped": "33", "failed": "31", "ran": "32"}.get(outcome, "0")
    print(f"  {color(outcome.upper(), tint)}  {detail}", flush=True)


def print_summary() -> None:
    print("\n" + color("Summary", "1"))
    width = max(len(s) for s, _, _ in summary) if summary else 10
    for step, outcome, detail in summary:
        tint = {"done": "32", "ran": "32", "skipped": "33", "failed": "31"}.get(outcome, "0")
        print(f"  {step.ljust(width)}  {color(outcome.ljust(7), tint)}  {detail}")


def fail(step: str, detail: str) -> None:
    note(step, "failed", detail)
    print_summary()
    sys.exit(1)


def run(step: str, args: list[str]) -> None:
    """Run a project script with this Python from the project root; stop the pipeline if it fails."""
    cmd = [sys.executable, *args]
    print(color("  $ " + " ".join(f'"{a}"' if " " in a else a for a in ["python", *args]), "2"), flush=True)
    started = time.time()
    code = subprocess.call(cmd, cwd=ROOT)
    took = time.time() - started
    if code != 0:
        fail(step, f"{' '.join(args)} exited with code {code}")
    note(step, "ran", f"{' '.join(args)} ({took:.0f}s)")


# ---- steps ---------------------------------------------------------------------------------------------------------
def use_venv_python() -> None:
    """Re-run this script with the project's .venv Python when it was started with another interpreter."""
    if os.environ.get("LIVERGUARD_RUN_ALL_CHILD") or not VENV_PY.exists():
        return
    if Path(sys.executable).resolve() == VENV_PY.resolve():
        return
    print(f"Switching to the project environment: {VENV_PY.relative_to(ROOT)}", flush=True)
    env = dict(os.environ, LIVERGUARD_RUN_ALL_CHILD="1")
    sys.exit(subprocess.call([str(VENV_PY), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=ROOT, env=env))


def check_environment() -> bool:
    header(1, "Environment")
    print(f"  Python {sys.version.split()[0]} at {sys.executable}")
    if sys.version_info < (3, 11):
        fail("environment", "Python 3.11 or newer is required.")
    missing = [pkg for mod, pkg in REQUIRED.items() if importlib.util.find_spec(mod) is None]
    if missing:
        fail("environment", "missing libraries: " + ", ".join(missing) +
             ". Run: pip install -r requirements.txt  (see HOW_TO_RUN.md, step 4)")
    has_torch = importlib.util.find_spec("torch") is not None
    note("environment", "done", "all required libraries found" +
         ("" if has_torch else "; PyTorch is not installed, so the ultrasound model cannot run"))
    return has_torch


def uncommitted_dataset_files() -> list[str]:
    """Files under data/dataset that git does not have (new or changed). A rebuild would delete or overwrite them."""
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", "data/dataset"],
                             cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return ["(git is not available, so uncommitted files could not be checked)"]
    return [line[3:].strip('"') for line in out.splitlines() if line.strip()]


def confirm_rebuild() -> None:
    """--rebuild-data deletes data/interim/ultrasound and data/dataset/ultrasound: never do that without consent."""
    if not REBUILD_CONFIRMED:
        at_risk = uncommitted_dataset_files()
        print(color("  WARNING: rebuilding DELETES data/interim/ultrasound and data/dataset/ultrasound, and rewrites "
                    "data/dataset/bloodwork.", "1;31"))
        if at_risk:
            print(color(f"  {len(at_risk)} file(s) under data/dataset are not committed to git and would be lost "
                        "or overwritten, e.g.:", "31"))
            for f in at_risk[:8]:
                print(f"    {f}")
            if len(at_risk) > 8:
                print(f"    ... and {len(at_risk) - 8} more")
        if not sys.stdin.isatty():
            fail("data", "rebuild needs confirmation: re-run with --yes to allow it. Nothing was deleted.")
        try:
            answer = input("  Type 'rebuild' to continue: ")
        except EOFError:
            answer = ""
        if answer.strip().lower() != "rebuild":
            fail("data", "rebuild cancelled. Nothing was deleted.")


def build_data(rebuild: bool) -> None:
    header(2, "Data")
    if not rebuild:
        have = (DATASET / "bloodwork").is_dir() and (DATASET / "ultrasound" / "manifest.csv").exists()
        if not have:
            fail("data", "data/dataset is incomplete. Restore it from git, or put the zips in data/zips and run "
                         "with --rebuild-data.")
        note("data", "skipped", "data/dataset already exists (use --rebuild-data to rebuild it)")
        return
    absent = [z for z in DATA_ZIPS if not (ZIPS / z).exists()]
    if absent:
        fail("data", "cannot rebuild, missing in data/zips: " + ", ".join(absent) + ". Nothing was deleted.")
    confirm_rebuild()
    for args in DATA_STEPS:
        run("data", args)
    print(color("  Note: existing models were trained on the previous data. Use --retrain to train on the new data.",
                "33"))


def train_blood(retrain: bool) -> None:
    header(3, "Blood model")
    model, card = BLOOD_DIR / "blood_model.joblib", BLOOD_DIR / "model_card.json"
    if model.exists() and card.exists() and not retrain:
        note("blood model", "skipped", "already trained (use --retrain to train again)")
        return
    if model.exists() and not card.exists() and not retrain:
        fail("blood model", f"{model.relative_to(ROOT)} exists without model_card.json. "
                            "Run with --retrain to train it again.")
    run("blood model", ["training/train_blood.py", *(["--overwrite"] if retrain else [])])


def train_ultrasound(retrain: bool, cpu_ok: bool, has_torch: bool) -> None:
    header(4, "Ultrasound model")
    ckpt, card, metrics = US_DIR / "ultrasound_model.pt", US_DIR / "model_card.json", US_DIR / "ultrasound_metrics.json"
    if ckpt.exists() and card.exists() and not retrain:
        note("ultrasound model", "skipped", "already trained (use --retrain to train again)")
        return
    if not has_torch:
        note("ultrasound model", "skipped", "PyTorch is not installed (HOW_TO_RUN.md, step 4)")
        return
    if ckpt.exists() and not card.exists() and not retrain:
        if not metrics.exists():
            fail("ultrasound model", "checkpoint found without ultrasound_metrics.json, so its model card cannot be "
                                     "written. Copy the metrics file next to it, or use --retrain.")
        run("ultrasound model", ["training/train_ultrasound.py", "--card-only"])
        return

    import torch  # only imported when it is actually needed: it is slow to load
    extra = ["--overwrite"] if retrain else []
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        run("ultrasound model", ["training/train_ultrasound.py", *extra])
    elif cpu_ok:
        print(color("  No GPU: training only the last layer on the CPU. This can take up to about 2 hours.", "33"))
        run("ultrasound model", ["training/train_ultrasound.py", "--freeze-backbone", "--workers", "0", *extra])
    else:
        note("ultrasound model", "skipped", "no NVIDIA GPU found. Use --train-ultrasound-cpu to train on the CPU "
                                            "(slow), or copy a trained model into models/ultrasound/.")


def evaluate(enabled: bool) -> None:
    header(5, "Evaluation")
    if not enabled:
        note("evaluation", "skipped", "--no-eval")
        return
    if not (BLOOD_DIR / "blood_model.joblib").exists() and not (US_DIR / "ultrasound_model.pt").exists():
        note("evaluation", "skipped", "no trained model to evaluate")
        return
    run("evaluation", ["research/evaluation/evaluate_artifacts.py"])


def tests(enabled: bool) -> None:
    header(6, "Tests")
    if not enabled:
        note("tests", "skipped", "add --test to run them (about 6 minutes)")
        return
    if importlib.util.find_spec("pytest") is None:
        fail("tests", "pytest is not installed. Run: pip install -r requirements.txt")
    run("tests", ["-m", "pytest", "-q"])


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def serve(enabled: bool, port: int, open_browser: bool) -> None:
    header(7, "Web app")
    url = f"http://127.0.0.1:{port}"
    if not enabled:
        note("web app", "skipped", "--no-serve")
        print_summary()
        return
    if port_in_use(port):
        note("web app", "skipped", f"port {port} is already in use (is LiverGuard already running? try {url}, "
                                   "or pick another port with --port)")
        print_summary()
        return
    note("web app", "done", f"starting on {url} (Ctrl+C to stop)")
    print_summary()
    print(color(f"\nLiverGuard is starting at {url}  (API docs: {url}/docs)\n", "1;32"), flush=True)
    if open_browser:
        def wait_and_open() -> None:
            for _ in range(60):  # wait up to 30 s for the server to accept connections
                if port_in_use(port):
                    webbrowser.open(url)
                    return
                time.sleep(0.5)
        threading.Thread(target=wait_and_open, daemon=True).start()
    try:
        subprocess.call([sys.executable, "-m", "uvicorn", "backend.app.main:app", "--port", str(port)], cwd=ROOT)
    except KeyboardInterrupt:
        pass
    print("\nLiverGuard stopped.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--rebuild-data", action="store_true", help="rebuild data/dataset from data/zips (deletes it first)")
    ap.add_argument("--yes", action="store_true",
                    help="with --rebuild-data: skip the confirmation prompt (uncommitted dataset files are lost)")
    ap.add_argument("--retrain", action="store_true", help="retrain models even if they exist (overwrites them)")
    ap.add_argument("--train-ultrasound-cpu", action="store_true",
                    help="train the ultrasound model even without a GPU (last layer only, slow)")
    ap.add_argument("--no-eval", action="store_true", help="skip research/evaluation/evaluate_artifacts.py")
    ap.add_argument("--test", action="store_true", help="run the test suite before starting the app")
    ap.add_argument("--no-serve", action="store_true", help="do not start the web app at the end")
    ap.add_argument("--no-browser", action="store_true", help="start the web app without opening a browser")
    ap.add_argument("--port", type=int, default=8000, help="web app port (default 8000)")
    a = ap.parse_args()
    global REBUILD_CONFIRMED
    REBUILD_CONFIRMED = a.yes

    use_venv_python()
    os.chdir(ROOT)
    print(color("LiverGuard: full pipeline", "1"))
    has_torch = check_environment()
    build_data(a.rebuild_data)
    train_blood(a.retrain)
    train_ultrasound(a.retrain, a.train_ultrasound_cpu, has_torch)
    evaluate(not a.no_eval)
    tests(a.test)
    serve(not a.no_serve, a.port, not a.no_browser)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted.")
        print_summary()
        sys.exit(130)
