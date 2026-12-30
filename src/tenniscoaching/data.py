"""The match files, read only when their sha256 matches `inputs.json`.

Rebuild the pins with
`python -m tenniscoaching.data pin data/raw`.
"""

import hashlib
import json
import sys
from pathlib import Path

PINS = Path(__file__).with_name("inputs.json")
KINDS = {"tour": "atp_matches_{}.csv", "qual_chall": "atp_matches_qual_chall_{}.csv", "futures": "atp_matches_futures_{}.csv"}
YEARS = range(1999, 2027)


class DataError(ValueError):
    """An input that does not match its pin."""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(raw: Path, names: list[str]) -> None:
    pins = json.loads(PINS.read_text(encoding="utf-8"))
    bad = [n for n in names if n not in pins or not (raw / n).exists() or sha256(raw / n) != pins[n]]
    if bad:
        raise DataError(f"files missing or changed: {', '.join(bad)}")


def pin(raw: Path) -> int:
    names = [p.format(y) for p in KINDS.values() for y in YEARS]
    PINS.write_text(json.dumps({n: sha256(raw / n) for n in names}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return len(names)


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "pin":
        raise SystemExit("usage: python -m tenniscoaching.data pin <raw_dir>")
    print(pin(Path(sys.argv[2])), "files pinned")
