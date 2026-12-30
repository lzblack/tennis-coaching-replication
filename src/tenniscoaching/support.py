"""Numbers that the text quotes and the tables of the other modules do not hold.

    python -m tenniscoaching.support data results/estimates

Writes results/estimates/tennis_coaching_support.json: the estimates with the extra first round of Challenger draws in 2019 and 2020 left in the main
draw, how each estimate weights the three levels, how much of an effect that builds up it keeps, the trend of each level, and
two checks of the ranking controls.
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
from tenniscoaching.tables import FALSE_YEARS, LATE

ONE_DRAW = {"main": ("base", "long_before", "trend"), "main_no_chall_qual": ("base",), "chall_futures": ("base", "long_before", "trend"),
            "pooled": ("base", "long_before", "trend"), "futures": ("base",)}
Row = dict[str, Any]
T5 = 2.571  # two-sided 5% critical value of a t distribution with five degrees of freedom


def one_draw(d: pl.DataFrame) -> pl.DataFrame:
    """The extra first round of Challenger draws of 48 players counted with the rest of the main draw."""
    return d.with_columns(g=pl.col("g").str.replace("_r64", "", literal=True))


def merged(d: pl.DataFrame, y: int) -> dict[str, Row]:
    d = one_draw(d)
    out = {}
    for name, variants in ONE_DRAW.items():
        for v in variants:
            if (name in LATE and y != 2022 and y + 4 > 2019) or (v != "base" and y - 4 < 1999):
                continue
            out[f"{name}|{v}"] = designs.run(d, name, y, variant=v)["comeback"]
    if y - 4 >= 1999:
        r = designs.event(d, "chall_futures", y)
        out |= {"chall_futures|slope": r["slope"], "chall_futures|wald": {"est": r["wald"], "df": r["leads"]}}
    return out


def _false(args: tuple[str, int]) -> dict[str, float]:
    path, y = args
    d = pl.scan_parquet(path).filter(pl.col("date") < date(2020, 1, 1)).collect()
    return {k: r["est"] for k, r in merged(d, y).items()}


def with_errors(real: dict[str, Row], false: list[dict[str, float]]) -> dict[str, Row]:
    """The error rule of the tables: the larger of the clustered error and the root mean square on earlier calendars."""
    e = {k: np.array([f[k] for f in false if k in f]) for k in real}
    rms = {k: float(np.sqrt(np.mean(v**2))) for k, v in e.items()}
    rms["main|base"] = max(rms["main|base"], rms["main_no_chall_qual|base"])
    out = {}
    for k, r in real.items():
        w = max(r.get("se", 0.0), rms[k])
        out[k] = r | {"calendars": len(e[k]), "min": float(e[k].min()), "max": float(e[k].max())}
        if "se" in r:
            out[k] |= {"false_date_error": rms[k], "error": w, "low": r["est"] - 1.96 * w, "high": r["est"] + 1.96 * w, "detectable": 2.8 * w}
    return out


def weights(d: pl.DataFrame, name: str, step: bool = False, trend: bool = False, y: int = 2022, chall: bool = True) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
    """The matches of a comparison and the weight of each one's outcome in the estimate."""
    design = designs.DESIGNS[name]
    e = designs.select(d, design, y).filter(pl.lit(chall) | (pl.col("group") != "chall"))
    t = designs.treated(e, design, y) * 1.0
    after = ((e["group"].to_numpy() == "chall") & (e["date"].to_numpy() >= np.datetime64(designs.starts(y)["chall"]))) * 1.0
    N = np.column_stack([*([after] if step else []), *(designs.trends(e, y) if trend else []), designs.nuisance(e)])
    r = t - N @ (np.linalg.pinv(N.T @ N, rcond=1e-12, hermitian=True) @ (N.T @ t))
    return e, r / (r @ r), t


def _since(e: pl.DataFrame, level: str, y: int) -> np.ndarray:
    days = (e["date"].to_numpy() - np.datetime64(designs.starts(y)[level])).astype("timedelta64[D]").astype(float)
    return np.where(e["group"].to_numpy() == level, days / 365.25, -1.0)


def by_level(e: pl.DataFrame, w: np.ndarray, levels: tuple[str, ...], y: int = 2022) -> dict[str, float]:
    """The weight of the change at each level: what the estimate would be if the rule had an effect of one there and nowhere else."""
    return {g: float(w[_since(e, g, y) >= 0].sum()) for g in levels}


def kept(e: pl.DataFrame, w: np.ndarray, years: float, y: int = 2022) -> float:
    """The estimate as a share of the lasting effect when, at every level, the effect grows evenly for some years and then stays."""
    return float(sum(w @ np.clip(_since(e, g, y) / years, 0, 1) for g in designs.ALL))


def _inside(d: pl.DataFrame, lo: date, hi: date) -> pl.DataFrame:
    return d.filter(~pl.col("special"), pl.col("date").is_between(lo, hi), pl.col("group").is_not_null())


def drift(e: pl.DataFrame, w: np.ndarray, per_year: dict[str, float]) -> float:
    """What the estimate would be without any effect if levels moved apart from futures at a steady rate (percentage points a year)."""
    years = (e["date"].to_numpy() - np.datetime64(date(2022, 7, 1))).astype("timedelta64[D]").astype(float) / 365.25
    return float(w @ sum(years * (e["group"].to_numpy() == g) * b for g, b in per_year.items()))


def own_slopes(d: pl.DataFrame, y: int = 2022) -> dict[str, Row]:
    """Yearly change in comebacks at each level from July of y-4 to December of y, with the ranking controls and without quarter effects."""
    e = _inside(d, date(y - 4, 7, 1), date(y, 12, 31))
    years = (e["date"].to_numpy() - np.datetime64(date(y, 7, 1))).astype("timedelta64[D]").astype(float) / 365.25
    x, miss = designs._filled(e["x"])
    per = [i * p for i in designs.dummies(e["g"].to_numpy()) for p in (np.ones(len(e)), x, miss)]
    X = np.column_stack([*(years * (e["group"].to_numpy() == g) for g in designs.ALL), *per])
    f = designs._fit(X, 100.0 * e["comeback"].to_numpy().astype(float), e, 3)
    return {g: designs._row(f, [float(i == j) for j in range(3)], len(e), 0) for i, g in enumerate(designs.ALL)}


def unranked_apart(d: pl.DataFrame, name: str, y: int = 2022) -> Row:
    """A comparison of Table 2 with one more indicator in each group, for a missing ranking of the player who lost the first set."""
    design = designs.DESIGNS[name]
    e = designs.select(d, design, y)
    t, own = designs.treated(e, design, y), e["own_unranked"].to_numpy() * 1.0
    X = np.column_stack([t * 1.0, designs.nuisance(e), *(own * i for i in designs.dummies(e["g"].to_numpy()))])
    return designs._row(designs._fit(X, 100.0 * e["comeback"].to_numpy().astype(float), e, 1), [1], len(e), int(t.sum()))


def main(argv: list[str]) -> None:
    path, analysis = Path(argv[0]) / "sample.parquet", Path(argv[1])
    est = json.loads((analysis / "tennis_coaching_estimates.json").read_text(encoding="utf-8"))
    d = pl.read_parquet(path)
    with ProcessPoolExecutor(2) as pool:
        false = list(pool.map(_false, [(str(path), y) for y in FALSE_YEARS]))
    out: dict[str, Any] = {f"merged|{k}": r for k, r in with_errors(merged(d, 2022), false).items()}
    specs: dict[str, dict[str, Any]] = {"main": {"name": "main"}, "pooled": {"name": "pooled"}, "futures": {"name": "futures"}, "step": {"name": "pooled", "step": True},
                                        "step_trend": {"name": "pooled", "step": True, "trend": True}, "no_chall": {"name": "pooled", "chall": False}}
    for k, a in specs.items():
        e, w, _ = weights(d, **a)
        out[f"weights|{k}"] = by_level(e, w, designs.DESIGNS[a["name"]].treated)
        out[f"kept|{k}"] = {"one_year": kept(e, w, 1.0), "two_years": kept(e, w, 2.0)}
        out[f"drift|{k}"] = {"est": drift(e, w, {g: est[f"{g}_futures|event|slope"]["est"] for g in ("tour", "chall")})}
        if k in ("main", "pooled", "futures"):
            b = est[f"{k}|base|comeback"]
            out[f"t5|{k}"] = {"high": b["est"] + T5 * b["error"]}
            out[f"kept|{k}"]["upper_end_one_year"] = est[f"{k}|base|comeback"]["high"] / out[f"kept|{k}"]["one_year"]
    out |= {f"own_slope|{g}": r for g, r in own_slopes(d).items()}
    out |= {f"unranked_apart|{n}": unranked_apart(d, n) for n in ("main", "pooled", "futures")}
    early = pl.col("date").is_between(date(2019, 1, 1), date(2019, 6, 30))
    out["unranked_early_2019"] = {"share": 100 * float(d.filter(early, pl.col("group") == "futures", ~pl.col("special"))["x"].is_null().mean())}  # type: ignore[arg-type]
    out |= {f"without_early_2019|main|{v}": designs.run(d.filter(~early), "main", 2022, variant=v)["comeback"] for v in ("long_before", "trend")}
    (analysis / "tennis_coaching_support.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for k, r in out.items():
        print(k, {a: round(b, 3) for a, b in r.items()})


if __name__ == "__main__":
    main(sys.argv[1:])
