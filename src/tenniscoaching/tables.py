"""Run every design on false calendars that end by 2019, then on the real one.

    python -m tenniscoaching.data pin data/raw      (once)
    python -m tenniscoaching.sample data
    python -m tenniscoaching.tables false data results/estimates/tennis_coaching_errors.json
    python -m tenniscoaching.tables real data results/estimates/tennis_coaching_errors.json results/estimates/tennis_coaching_estimates.json

`real` needs the errors file. The error of an estimate is the larger of its clustered standard error and the root mean
square of its false estimates; for the main design the version without Challenger qualifying counts too.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from tenniscoaching import designs

OUTCOMES = ("comeback", "set2", "margin", "favourite")
LATE = ("pooled", "futures")  # designs that reach four years after the Tour's change
THREE = ("main", "pooled", "futures")
BREAKS = ("main", "pooled", "tour_futures", "chall_futures")  # designs whose period before the change reaches back past the break limit
LONG = ("main", "pooled", "tour_futures", "chall_futures")  # also run with the period before the change from July of y-4
BASES = (*THREE, "tour_futures", "chall_futures")
FALSE_YEARS = range(2001, 2018)


def _flat(d: pl.DataFrame, y: int, late: bool, long: bool) -> dict[str, dict[str, float]]:
    """Every estimate for calendar y; `late` adds designs that need data to June of y+4, `long` those that start in July of y-4."""
    out: dict[str, dict[str, float]] = {}
    for name in designs.DESIGNS:
        if name in LATE and not late:
            continue
        for o, r in designs.run(d, name, y, outcomes=OUTCOMES).items():
            out[f"{name}|base|{o}"] = r
        if name in BREAKS:
            out[f"{name}|after_breaks|comeback"] = designs.run(d, name, y, variant="after_breaks")["comeback"]
        if name in LONG and long:
            out[f"{name}|long_before|comeback"] = designs.run(d, name, y, variant="long_before")["comeback"]
            out[f"{name}|trend|comeback"] = designs.run(d, name, y, variant="trend")["comeback"]
        if name in THREE:
            for v in ("controls", "with_special"):
                out[f"{name}|{v}|comeback"] = designs.run(d, name, y, variant=v)["comeback"]
            for part, r in designs.run(d, name, y, variant="split").items():
                out[f"{name}|split|{part}"] = r
    out["clean|base|comeback"] = designs.clean(d, y)
    for name in ("tour_futures", "chall_futures", "futures"):
        if (name == "futures" and late) or (name != "futures" and long):
            r = designs.event(d, name, y)
            out |= {f"{name}|event|{k:+d}": b for k, b in r["bins"].items()}
            out[f"{name}|event|slope"] = r["slope"]
            out[f"{name}|event|wald"] = {"est": r["wald"], "df": r["leads"]}
    return out


def _false(args: tuple[str, int]) -> tuple[int, dict[str, dict[str, float]]]:
    path, y = args
    d = pl.scan_parquet(path).filter(pl.col("date") < date(2020, 1, 1)).collect()
    return y, _flat(d, y, late=y + 4 <= 2019, long=y - 4 >= 1999)


def summary(years: list[int], estimates: list[float], ses: list[float]) -> dict[str, float]:
    """Spread of the estimates on false calendars; `rms_2010` uses the calendars from 2010 on only."""
    e, s, late = np.array(estimates), np.array(ses), np.array(years) >= 2010
    return {"calendars": len(years), "rms": float(np.sqrt(np.mean(e**2))), "rms_2010": float(np.sqrt(np.mean(e[late] ** 2))), "mean": float(e.mean()),
            "min": float(e.min()), "max": float(e.max()), "mean_se": float(s.mean()), "beyond_1.96_se": float(np.mean(np.abs(e) > 1.96 * s))}


def errors(sample: Path, workers: int = 2) -> dict[str, Any]:
    with ProcessPoolExecutor(workers) as pool:
        runs = dict(pool.map(_false, [(str(sample), y) for y in FALSE_YEARS]))
    out: dict[str, Any] = {}
    for key in sorted({k for r in runs.values() for k in r}):
        ys = [y for y in sorted(runs) if key in runs[y]]
        e = np.array([runs[y][key]["est"] for y in ys])
        if "se" not in runs[ys[0]][key]:
            out[key] = {"calendars": len(ys), "mean": float(e.mean()), "min": float(e.min()), "max": float(e.max())}
            continue
        out[key] = summary(ys, [runs[y][key]["est"] for y in ys], [runs[y][key]["se"] for y in ys])
    return out


def real(sample: Path, err: dict[str, Any], y: int = 2022) -> dict[str, Any]:
    d = pl.read_parquet(sample)
    rows = _flat(d, y, late=True, long=True)
    for key, r in rows.items():
        if key.endswith("wald"):
            continue
        false = [err[key]["rms"]]
        if key.startswith("main|base|"):
            false.append(err[key.replace("main|", "main_no_chall_qual|")]["rms"])
        w = max(r["se"], *false)
        r |= {"false_date_error": max(false), "error": w, "low": r["est"] - 1.96 * w, "high": r["est"] + 1.96 * w,
              "low_clustered": r["est"] - 1.96 * r["se"], "high_clustered": r["est"] + 1.96 * r["se"], "detectable": 2.8 * w}
    return rows | {f"{k}|exposure": {"est": designs.exposure(d, k, y)} for k in BASES}


def main(argv: list[str]) -> None:
    mode, sample, errfile = argv[0], Path(argv[1]) / "sample.parquet", Path(argv[2])
    out, target = (errors(sample), errfile) if mode == "false" else (real(sample, json.loads(errfile.read_text())), Path(argv[3]))
    target.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(len(out), "rows written to", target)


if __name__ == "__main__":
    main(sys.argv[1:])
