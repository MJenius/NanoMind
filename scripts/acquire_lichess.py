"""Stream bounded, attributed subsets of Lichess open databases (CC0) without full downloads.

Reads the zstd stream incrementally over HTTPS and stops after the requested number of records,
so only a few MB are transferred. Records a manifest with URL, HTTP Last-Modified/ETag, byte
count and SHA-256 of the written subset.

    python scripts/acquire_lichess.py --puzzles 20000 --games 2000 --month 2026-11
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import urllib.request
from pathlib import Path

import zstandard

ROOT = Path(__file__).resolve().parents[1]
PUZZLE_URL = "https://database.lichess.org/lichess_db_puzzle.csv.zst"
GAMES_URL = "https://database.lichess.org/standard/lichess_db_standard_rated_{month}.pgn.zst"


def _stream_lines(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "NanoMind-research/0.1"})
    resp = urllib.request.urlopen(req, timeout=60)
    meta = {
        "url": url,
        "last_modified": resp.headers.get("Last-Modified"),
        "etag": resp.headers.get("ETag"),
        "content_length": resp.headers.get("Content-Length"),
    }
    reader = zstandard.ZstdDecompressor().stream_reader(resp)
    return meta, resp, io.TextIOWrapper(reader, encoding="utf-8", newline="")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def puzzles(n: int, out: Path) -> dict:
    meta, resp, text = _stream_lines(PUZZLE_URL)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with out.open("w", encoding="utf-8", newline="") as f:
        for line in text:
            f.write(line)
            if not line.startswith("PuzzleId"):
                rows += 1
            if rows >= n:
                break
    resp.close()
    return meta | {"path": out.relative_to(ROOT).as_posix(), "records": rows, "sha256": _sha(out)}


def games(n: int, month: str, out: Path) -> dict:
    meta, resp, text = _stream_lines(GAMES_URL.format(month=month))
    out.parent.mkdir(parents=True, exist_ok=True)
    count, buf = 0, []
    with out.open("w", encoding="utf-8", newline="\n") as f:
        for line in text:
            if line.startswith("[Event ") and buf:
                f.write("".join(buf))
                buf = []
                count += 1
                if count >= n:
                    break
            buf.append(line)
    resp.close()
    return meta | {
        "path": out.relative_to(ROOT).as_posix(),
        "records": count,
        "month": month,
        "sha256": _sha(out),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--puzzles", type=int, default=20000)
    p.add_argument("--games", type=int, default=2000)
    p.add_argument("--month", default="2026-11")
    a = p.parse_args()
    manifest = {
        "license": "CC0-1.0 (Lichess open database)",
        "selection": "first N records of the stream (prefix sample, not random)",
        "puzzles": puzzles(a.puzzles, ROOT / "data/raw/puzzles/lichess-puzzles.csv"),
        "games": games(a.games, a.month, ROOT / "data/raw/games/sample.pgn"),
    }
    path = ROOT / "configs/lichess-subset-manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
