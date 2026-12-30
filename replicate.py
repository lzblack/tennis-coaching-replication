"""Run every step in order, from the match files in data/raw/ to the tables and figures in results/.

Usage: uv run python replicate.py [--exhibits]
--exhibits builds the sample and makes the tables and figures from the saved results/estimates/, without estimating again.
"""

import sys
import time
from pathlib import Path

from tenniscoaching import checks, exhibits, local, reform, sample, support, tables, wikipedia

DATA, RESULTS = Path("data"), Path("results")
ESTIMATES = RESULTS / "estimates"


def main(argv: list[str]) -> None:
    if set(argv) - {"--exhibits"}:
        raise SystemExit(__doc__)

    def step(name: str, do) -> None:  # noqa: ANN001
        t0 = time.time()
        do()
        print(f"--- {name}: {time.time() - t0:.0f} s", flush=True)

    errors, estimates = str(ESTIMATES / "tennis_coaching_errors.json"), str(ESTIMATES / "tennis_coaching_estimates.json")
    step("sample", lambda: sample.main([str(DATA)]))
    if "--exhibits" not in argv:
        step("earlier calendars", lambda: tables.main(["false", str(DATA), errors]))
        step("estimates", lambda: tables.main(["real", str(DATA), errors, estimates]))
        step("checks", lambda: checks.main([str(DATA), str(ESTIMATES)]))
        step("local players", lambda: local.main([str(DATA), str(ESTIMATES)]))
        step("reform", lambda: reform.main([str(DATA), str(ESTIMATES)]))
        step("support", lambda: support.main([str(DATA), str(ESTIMATES)]))
        step("comparison with Wikipedia", lambda: wikipedia.main([str(DATA), str(ESTIMATES)]))
    step("exhibits", lambda: exhibits.main([str(DATA), str(ESTIMATES), str(RESULTS)]))


if __name__ == "__main__":
    main(sys.argv[1:])
