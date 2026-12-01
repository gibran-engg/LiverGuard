"""Model cards: the metadata file stored next to every model artifact.

A card ties an artifact (by sha256) to the code commit, data fingerprint, library versions, classes, preprocessing,
saved metrics and known limitations. Training scripts write it; inference reads it and checks the sha256.

    python -m liverguard.inference.artifacts <artifact>   # print the sha256 / version of an artifact
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

CARD_NAME = "model_card.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_files(paths) -> str:
    """sha256 over the sorted (relative name, content hash) pairs of the given files."""
    h = hashlib.sha256()
    for p in sorted(Path(x) for x in paths):
        h.update(p.name.encode())
        h.update(sha256_file(p).encode())
    return h.hexdigest()


def git_info(root: Path) -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    commit = run("rev-parse", "HEAD")
    return dict(commit=commit or None, uncommitted_changes=bool(run("status", "--porcelain")) if commit else None)


def library_versions(*names: str) -> dict:
    out = {"python": sys.version.split()[0]}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            out[n] = None
    return out


def version_string(name: str, sha: str) -> str:
    return f"{name}@{sha[:12]}"


def write_model_card(artifact: Path, card: dict) -> Path:
    sha = sha256_file(artifact)
    card = dict(card)
    card.update(artifact_file=artifact.name, artifact_sha256=sha,
                model_version=version_string(card["model_id"], sha),
                created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    out = artifact.parent / CARD_NAME
    out.write_text(json.dumps(card, indent=2), encoding="utf-8")
    return out


def load_model_card(artifact: Path) -> tuple[dict | None, list[str]]:
    """Return (card or None, warnings). Warns when the card is missing or describes a different file."""
    p = artifact.parent / CARD_NAME
    if not p.exists():
        return None, [f"No {CARD_NAME} next to {artifact.name}: model provenance and evaluation are unknown."]
    try:
        card = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return None, [f"{CARD_NAME} could not be read ({type(e).__name__})."]
    warns = []
    sha = sha256_file(artifact)
    if card.get("artifact_sha256") != sha:
        warns.append(f"{CARD_NAME} describes a different file (sha256 mismatch): its metadata and metrics may not "
                     f"apply to the loaded model.")
    return card, warns


if __name__ == "__main__":
    for a in sys.argv[1:]:
        s = sha256_file(Path(a))
        print(a, s, version_string(Path(a).stem, s))
