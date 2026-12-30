"""The coaching rule apart from the reform of the Challenger Tour in January 2023.

    python -m tenniscoaching.reform data results/estimates

The reform lasts, while the gap in coaching between Challengers and futures closes in April 2024. A step for Challengers from January 2023
takes up the reform and anything else that starts there and stays, so the effect of the rule rests on the Tour in 2022 and on futures in 2024.
Without any Challenger match, no change on that tour can enter directly. Writes results/estimates/tennis_coaching_reform.json. The error is the larger
of the clustered standard error and the root mean square on earlier calendars, in which the step moves with the dates of the rule.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from tenniscoaching import designs

OUTCOMES = ("comeback", "set2", "margin")
FALSE_YEARS = range(2001, 2016)  # the period reaches June of y+4 and has to end by 2019


@dataclass(frozen=True)
class Spec:
    levels: tuple[str, ...] = designs.ALL
    step: bool = False
    trend: bool = False
    long: bool = False


SPECS = {
    "pooled": Spec(),
    "step": Spec(step=True),
    "step_long": Spec(step=True, long=True),
    "step_trend": Spec(step=True, trend=True),
    "step_trend_long": Spec(step=True, trend=True, long=True),
    "no_chall": Spec(("tour", "futures")),
    "no_chall_long": Spec(("tour", "futures"), long=True),
    "no_chall_trend": Spec(("tour", "futures"), trend=True),
}


def run(d: pl.DataFrame, y: int) -> dict[str, dict[str, dict[str, float]]]:
    """Every spec for calendar y: the effect on each outcome, the step on comebacks, and the exposure to the ITF trial (designs.exposure)."""
    design = designs.DESIGNS["pooled"]
    d = d.with_columns(pl.col("player", "tourney_id").rank("dense"))  # integers sort much faster than strings when clustering
    out: dict[str, dict[str, dict[str, float]]] = {}
    for name, s in SPECS.items():
        if s.long and y - 4 < 1999:
            continue
        window = (date(y - 4, 7, 1), design.window(y)[1]) if s.long else None
        e = designs.select(d, design, y, window).filter(pl.col("group").is_in(list(s.levels)))
        group, day = e["group"].to_numpy(), e["date"].to_numpy()
        t = designs.treated(e, design, y)
        new = np.datetime64(designs.starts(y)["chall"])
        after = (group == "chall") & (day >= new)
        trends = [c for c in designs.trends(e, y) if c.any()] if s.trend else []
        X = np.column_stack([t * 1.0, *([after * 1.0] if s.step else []), *trends, designs.nuisance(e)])
        k = 2 if s.step else 1
        first, second = [1.0, 0.0][:k], [0.0, 1.0]
        row = {}
        for o in OUTCOMES:
            f = designs._fit(X, designs.SCALE[o] * e[o].to_numpy().astype(float), e, k)
            row[o] = designs._row(f, first, len(e), int(t.sum()))
            if s.step and o == "comeback":
                row["step"] = designs._row(f, second, len(e), int(after.sum()))
        trial = (group == "futures") & (day >= new) & (day < np.datetime64(designs.starts(y)["futures"]))
        row["exposure"] = {"est": designs._fit(X, trial * 1.0, e, k).contrast(first)[0]}
        out[name] = row
    return out


def _false(args: tuple[str, int]) -> dict[str, dict[str, dict[str, float]]]:
    path, y = args
    return run(pl.scan_parquet(path).filter(pl.col("date") < date(2020, 1, 1)).collect(), y)


def main(argv: list[str]) -> None:
    sample, analysis = Path(argv[0]) / "sample.parquet", Path(argv[1])
    with ProcessPoolExecutor(2) as pool:
        false = list(pool.map(_false, [(str(sample), y) for y in FALSE_YEARS]))
    out: dict[str, Any] = {}
    for name, rows in run(pl.read_parquet(sample), 2022).items():
        for k, r in rows.items():
            out[f"{name}|{k}"] = r
            if k == "exposure":
                continue
            e = np.array([f[name][k]["est"] for f in false if name in f])
            rms = float(np.sqrt(np.mean(e**2)))
            w = max(r["se"], rms)
            r |= {"false_date_error": rms, "calendars": len(e), "mean": float(e.mean()), "error": w, "low": r["est"] - 1.96 * w,
                  "high": r["est"] + 1.96 * w, "detectable": 2.8 * w}
    (analysis / "tennis_coaching_reform.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for k, r in out.items():
        print(k, {a: round(b, 3) for a, b in r.items()})


if __name__ == "__main__":
    main(sys.argv[1:])
