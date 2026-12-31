"""Restore the small offline reference subset from pinned Git blobs."""

import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "chess/__init__.py": "128609e2b8895ceb19877d856866dc80b830dfb2",
    "chess/engine.py": "270e31e716b5506b50a35d67c138cfd7b321a27d",
    "chess/syzygy.py": "77a6eeded5f10a4acd9e828fb9c4f554c3835b14",
    "LICENSE.txt": "94a9ed024d3859793618152ea559a168bbcbb5e2",
    "data/syzygy/regular/KQvK.rtbw": "0f4b29211eddd62f33b88471420f2674b35a5164",
    "data/syzygy/regular/KQvK.rtbz": "507469523978f81d52701a12cddb47545865f242",
    "data/syzygy/regular/KRvK.rtbw": "2a2855ae9521d28365f91fd611c55e828dbd0267",
    "data/syzygy/regular/KRvK.rtbz": "6cd8607aacddaca6285ca5ec3904e71f2012411b",
}
if __name__ == "__main__":
    for name, expected in FILES.items():
        path = (
            ROOT / "data/raw/syzygy" / Path(name).name
            if name.startswith("data/")
            else ROOT / "vendor/python-chess" / name
        )
        if path.exists():
            data = path.read_bytes()
        else:
            with urllib.request.urlopen(
                "https://raw.githubusercontent.com/niklasf/python-chess/v1.11.2/" + name, timeout=30
            ) as response:
                data = response.read(500000)
        if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != expected:
            raise ValueError(name)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        print("Verified", name)
