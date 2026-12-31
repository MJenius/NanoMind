"""Read-only, offline Phase 0 audit. No model loading, downloads, or teacher execution."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("torch", "numpy", "scikit-learn", "chess", "zstandard", "psutil", "pytest", "ruff")
UCI = re.compile(r"^[a-h][1-8][a-h][1-8][qrbn]?$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def resolve_local(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes project: {relative}")
    return path


def inspect_assets(root: Path, registry: dict) -> list[dict]:
    result = []
    for asset in registry["assets"]:
        path = resolve_local(root, asset["path"])
        item = {"id": asset["id"], "path": asset["path"], "required": asset["required_for_setup"]}
        if not path.is_file():
            item["status"] = "missing"
        else:
            item.update(bytes=path.stat().st_size, sha256=sha256_file(path))
            if asset.get("git_blob_sha1"):
                item["status"] = (
                    "hash_verified"
                    if git_blob_sha1(path) == asset["git_blob_sha1"]
                    else "hash_mismatch"
                )
            elif asset.get("sha256"):
                item["status"] = (
                    "hash_verified" if item["sha256"] == asset["sha256"] else "hash_mismatch"
                )
            else:
                item["status"] = "unverified_hash"
            if item["status"] == "hash_verified" and not asset.get("revision"):
                item["status"] = "unpinned_revision"
        result.append(item)
    return result


def inspect_smoke(path: Path) -> dict:
    """Validate the upstream ChessBench fixture structure; optional chess legality."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != {
            "PuzzleId",
            "Rating",
            "PGN",
            "Solution",
            "FEN",
            "Moves",
        }:
            raise ValueError("Unexpected ChessBench schema")
        rows = list(reader)
    seen = set()
    for row in rows:
        if not row["PuzzleId"] or row["PuzzleId"] in seen:
            raise ValueError("Empty or duplicate puzzle ID")
        seen.add(row["PuzzleId"])
        int(row["Rating"])
        if len(row["FEN"].split()) != 6:
            raise ValueError("Expected six-field FEN")
        moves = row["Moves"].split()
        if not moves or not all(UCI.fullmatch(move) for move in moves):
            raise ValueError("Invalid UCI syntax")
    if not rows:
        raise ValueError("Empty fixture")
    result = {"rows": len(rows), "structure": "passed", "legality": "not_run"}
    try:
        import chess
    except ImportError:
        result["legality"] = "blocked_missing_chess"
        return result
    for row in rows:
        board = chess.Board(row["FEN"])
        if not board.is_valid():
            raise ValueError(f"Invalid board: {row['PuzzleId']}")
        for uci in row["Moves"].split():
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                raise ValueError(f"Illegal move in solution: {row['PuzzleId']} {uci}")
            board.push(move)
    result["legality"] = "passed"
    return result


def audit(root: Path) -> dict:
    registry = json.loads((root / "configs/sources.json").read_text(encoding="utf-8"))
    packages = {}
    for package in PACKAGES:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    cpu = {"status": "blocked_missing_torch"}
    if packages["torch"]:
        try:
            import torch

            torch.set_num_threads(2)
            ok = torch.equal(torch.ones(2, 2) @ torch.ones(2, 2), torch.full((2, 2), 2.0))
            cpu = {
                "status": "passed" if ok and torch.version.cuda is None else "failed",
                "torch_version": torch.__version__,
                "cuda_build": torch.version.cuda,
                "cuda_available": torch.cuda.is_available(),
                "matrix_check": bool(ok),
            }
        except Exception as exc:
            cpu = {"status": "failed", "error": str(exc)}
    memory = None
    if packages["psutil"]:
        import psutil

        memory = psutil.virtual_memory().total
    assets = inspect_assets(root, registry)
    fixture = inspect_smoke(root / "tests/fixtures/chessbench-smoke.csv")
    cargo_bin = str(Path.home() / ".cargo" / "bin")  # rustup default, before shell PATH refresh
    search = os.pathsep.join([os.environ.get("PATH", ""), cargo_bin])
    tools = {
        name: bool(shutil.which(name, path=search))
        for name in ("uv", "git", "cargo", "rustc", "node")
    }
    gaps = [
        f"asset:{item['id']}:{item['status']}"
        for item in assets
        if item["required"] and item["status"] != "hash_verified"
    ]
    gaps += [f"dependency:{name}" for name, value in packages.items() if value is None]
    if sys.version_info[:2] != (3, 13):
        gaps.append("native_python_3.13_not_active")
    if not tools["cargo"] or not tools["rustc"]:
        gaps.append("native_rust_toolchain_missing")
    if not (root / "uv.lock").is_file():
        gaps.append("dependency_lock_missing")
    if not registry["upstream"].get("model_hub_revision"):
        gaps.append("model_hub_revision_unpinned")
    if not (root / registry["upstream"]["local_clone"] / ".git").exists():
        gaps.append("upstream_clone_missing")
    if fixture["legality"] != "passed":
        gaps.append("fixture_legality_not_verified")
    if cpu["status"] != "passed":
        gaps.append("cpu_runtime_check_failed")
    return {
        "kind": "phase0_setup_audit_not_research_result",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "physical_memory_bytes": memory,
            "free_disk_bytes": shutil.disk_usage(root).free,
            "packages": packages,
            "tools_on_path": tools,
            "cpu_smoke": cpu,
        },
        "smoke": fixture,
        "assets": assets,
        "setup_gaps": gaps,
        "asset_and_environment_ready": not gaps,
        "note": "Presence/hash audit only. Teacher handshake, Syzygy probe and data legality: "
        "scripts/phase0_gates.py. Native parity: tests/test_adapter_parity.py (upstream env).",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-ready", action="store_true", help="Exit 1 if setup gaps remain.")
    parser.add_argument(
        "--report", help="Optional project-relative JSON output (e.g. artifacts/setup.json)"
    )
    args = parser.parse_args()
    result = audit(ROOT)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.report:
        path = resolve_local(ROOT, args.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return int(args.require_ready and not result["asset_and_environment_ready"])


if __name__ == "__main__":
    raise SystemExit(main())
