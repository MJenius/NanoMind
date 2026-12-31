import hashlib
import json
from pathlib import Path

import pytest

from scripts.phase0_check import git_blob_sha1, inspect_assets, inspect_smoke, resolve_local

ROOT = Path(__file__).resolve().parents[1]


def test_source_registry_fixture_hash():
    registry = json.loads((ROOT / "configs/sources.json").read_text())
    assets = inspect_assets(ROOT, registry)
    fixture = next(item for item in assets if item["id"] == "smoke-chessbench")
    assert fixture["status"] == "hash_verified"


def test_smoke_fixture_structure():
    result = inspect_smoke(ROOT / "tests/fixtures/chessbench-smoke.csv")
    assert result["rows"] == 12
    assert result["structure"] == "passed"
    assert result["legality"] in {"passed", "blocked_missing_chess"}


def test_smoke_fixture_legality():
    pytest.importorskip("chess")
    assert inspect_smoke(ROOT / "tests/fixtures/chessbench-smoke.csv")["legality"] == "passed"


def test_asset_status_missing_unverified_and_verified(tmp_path):
    (tmp_path / "present").write_bytes(b"test")
    assets = [
        {"id": "missing", "path": "missing", "required_for_setup": True},
        {"id": "unverified", "path": "present", "required_for_setup": True},
        {
            "id": "verified",
            "path": "present",
            "required_for_setup": True,
            "revision": "pinned",
            "sha256": hashlib.sha256(b"test").hexdigest(),
        },
        {
            "id": "mismatch",
            "path": "present",
            "required_for_setup": True,
            "revision": "pinned",
            "sha256": "0" * 64,
        },
    ]
    assert [item["status"] for item in inspect_assets(tmp_path, {"assets": assets})] == [
        "missing",
        "unverified_hash",
        "hash_verified",
        "hash_mismatch",
    ]


def test_git_blob_digest(tmp_path):
    path = tmp_path / "file"
    path.write_bytes(b"abc")
    assert git_blob_sha1(path) == hashlib.sha1(b"blob 3\x00abc").hexdigest()


def test_path_escape_rejected(tmp_path):
    with pytest.raises(ValueError, match="escapes"):
        resolve_local(tmp_path, "../other")
