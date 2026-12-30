"""Further checks: the two categories of futures apart, matches that ended early, and other samples, among them the same players over time.

    python -m tenniscoaching.checks data results/estimates

Writes results/estimates/tennis_coaching_checks.json. The error is the larger of the clustered standard error and the root mean square on earlier
calendars. The categories M15 and M25 exist only since 2019, so their rows use the root mean square of the same comparison with all futures.
"""

import json
import sys
from datetime import date
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from tenniscoaching import designs, sample
from tenniscoaching.tables import FALSE_YEARS, LATE, THREE

TIERS = ("M15", "M25")


def started(score: str | None) -> bool:
    """False without a score and for a walkover."""
    return bool(score and score.strip()) and not score.strip().upper().startswith("W")  # type: ignore[union-attr]


def first_set(score: str | None) -> bool | None:
    """Whether the winner of the match had lost the first set; None unless the first set was finished."""
    m = sample.SET.match(score.split()[0]) if started(score) else None  # type: ignore[union-attr]
    if m is None or not sample.finished(int(m[1]), int(m[2])):
        return None
    return int(m[1]) < int(m[2])


def build(raw: Path) -> pl.DataFrame:
    """One row per match that started: whether it was completed, and whether the player who lost a finished first set won."""
    d = sample.load(raw)
    d = d.filter(pl.Series([started(s) for s in d["score"]]), pl.col("group").is_not_null())
    d = sample.once(d).with_columns(sample.special(), completed=pl.col("comeback").is_not_null().cast(pl.Int64))
    d = d.with_columns(up=pl.Series([first_set(s) for s in d["score"]], dtype=pl.Boolean))
    ratio = (pl.col("winner_rank") / pl.col("loser_rank")).log()
    return d.select("date", "group", "g", "special", "tourney_id", "tourney_name", "completed", "loser_id", "up", ratio=ratio,
                    x=pl.when("up").then(ratio).otherwise(-ratio), player=pl.when("up").then("winner_id").otherwise("loser_id"))


def estimate_one(e: pl.DataFrame, design: designs.Design, y: int, outcome: str, absolute: bool = False) -> dict[str, float]:
    t = designs.treated(e, design, y)
    X = np.column_stack([t * 1.0, designs.nuisance(e, absolute=absolute)])
    est, se = designs._fit(X, 100.0 * e[outcome].to_numpy().astype(float), e, 1).contrast([1])
    return {"est": est, "se": se, "n": len(e), "treated": int(t.sum())}


def early(d: pl.DataFrame, name: str, y: int) -> dict[str, dict[str, float]]:
    """The effect on completing a match that started, and on comebacks when matches that ended after the first set count."""
    e = designs.select(d, designs.DESIGNS[name], y)
    whole = e.with_columns(x=pl.col("ratio"), player=pl.col("loser_id"))
    return {"completed": estimate_one(whole, designs.DESIGNS[name], y, "completed", absolute=True),
            "with_early": estimate_one(e.filter(pl.col("up").is_not_null()), designs.DESIGNS[name], y, "up")}


def tier(d: pl.DataFrame, name: str, y: int, keep: str) -> dict[str, float]:
    """One design with the futures matches of one category only."""
    futures = pl.col("group") == "futures"
    e = designs.select(d, designs.DESIGNS[name], y).filter(~futures | pl.col("tourney_name").str.contains(rf"\b{keep}\b"))
    return estimate_one(e, designs.DESIGNS[name], y, "comeback")


def demean(v: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Each column minus its mean within ids."""
    i = np.unique(ids, return_inverse=True)[1]
    n = np.bincount(i)
    m = v.reshape(len(v), -1)
    return (m - np.column_stack([np.bincount(i, c) / n for c in m.T])[i]).reshape(v.shape)


def others(d: pl.DataFrame, y: int) -> dict[str, dict[str, float]]:
    """The first comparison on other samples, and with an effect for each player who lost the first set."""
    design = designs.DESIGNS["main"]
    e = designs.select(d, design, y)
    futures = pl.col("group") == "futures"
    movers = e.filter(pl.col("group").n_unique().over("player") >= 2)
    out = {name: estimate_one(s, design, y, "comeback") for name, s in {
        "to_first_year": e.filter(pl.col("date") <= date(y, 12, 31)),
        "futures_first_year": e.filter(~futures | (pl.col("date") < date(y + 1, 1, 1))),
        "main_draws": e.filter(~pl.col("qual")),
        "no_futures": e.filter(~futures, pl.col("date") <= date(y + 1, 12, 31)),
        "movers": movers}.items()}
    return out | {"player_effects": within(movers, design, y, ["player"]), "player_level": within(movers, design, y, ["player", "group"]),
                  "player_level_all": within(e, design, y, ["player", "group"])}


def within(e: pl.DataFrame, design: designs.Design, y: int, by: list[str]) -> dict[str, float]:
    """The first comparison with an effect for each combination of `by`; `both` counts the combinations with matches before and after the rule."""
    t = designs.treated(e, design, y)
    ids = e.select(pl.struct(by).rank("dense"))[by[0]].to_numpy()
    X = demean(np.column_stack([t * 1.0, designs.nuisance(e)]), ids)
    est, se = designs._fit(X, demean(100.0 * e["comeback"].to_numpy(), ids), e, 1).contrast([1])
    share = np.bincount(np.unique(ids, return_inverse=True)[1], t) / np.bincount(np.unique(ids, return_inverse=True)[1])
    return {"est": est, "se": se, "n": len(e), "treated": int(t.sum()), "both": int(((share > 0) & (share < 1)).sum())}


def _false(args: tuple[str, str, int]) -> dict[str, float]:
    started_path, sample_path, y = args
    before = pl.col("date") < date(2020, 1, 1)
    d = pl.scan_parquet(started_path).filter(before).collect()
    out = {f"{n}|{k}": r["est"] for n in THREE if n not in LATE or y + 4 <= 2019 for k, r in early(d, n, y).items()}
    return out | {f"main|{k}": r["est"] for k, r in others(pl.scan_parquet(sample_path).filter(before).collect(), y).items()}


def rates(d: pl.DataFrame) -> dict[str, dict[str, float]]:
    """Share of started matches that were completed, by level, before and after its date, January 2021 to June 2026."""
    out = {}
    for level, start in designs.starts(2022).items():
        e = d.filter(pl.col("group") == level, ~pl.col("special"), pl.col("date") >= date(2021, 1, 1), pl.col("date") <= date(2026, 6, 30))
        for label, part in (("before", e.filter(pl.col("date") < start)), ("after", e.filter(pl.col("date") >= start))):
            out[f"{level}|{label}"] = {"n": len(part), "completed": 100 * float(part["completed"].mean())}  # type: ignore[arg-type]
    return out


def main(argv: list[str]) -> None:
    work, analysis = Path(argv[0]), Path(argv[1])
    path = work / "started.parquet"
    d = build(work / "raw")
    d.write_parquet(path)
    base = pl.read_parquet(work / "sample.parquet")
    errors = json.loads((analysis / "tennis_coaching_errors.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor(2) as pool:
        false = list(pool.map(_false, [(str(path), str(work / "sample.parquet"), y) for y in FALSE_YEARS]))
    out: dict[str, Any] = {}
    for n in THREE:
        for k, r in (early(d, n, 2022) | (others(base, 2022) if n == "main" else {})).items():
            e = [f[f"{n}|{k}"] for f in false if f"{n}|{k}" in f]
            out[f"{n}|{k}"] = r | {"false_date_error": float(np.sqrt(np.mean(np.square(e)))), "calendars": len(e), "mean": float(np.mean(e)), "min": min(e), "max": max(e)}
        for t in TIERS:
            rms = max(errors[f"{m}|base|comeback"]["rms"] for m in ((n, "main_no_chall_qual") if n == "main" else (n,)))
            out[f"{n}|{t}"] = tier(base, n, 2022, t) | {"false_date_error": rms}
    gap = [f["main|player_effects"] - f["main|movers"] for f in false]
    out["main|player_effects"] |= {"below_movers_min": -max(gap), "below_movers_max": -min(gap)}
    for r in out.values():
        w = max(r["se"], r["false_date_error"])
        r |= {"error": w, "low": r["est"] - 1.96 * w, "high": r["est"] + 1.96 * w, "detectable": 2.8 * w}
    out["rates"] = rates(d)
    (analysis / "tennis_coaching_checks.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for k, r in out.items():
        print(k, {a: round(b, 2) for a, b in r.items()} if k != "rates" else r)


if __name__ == "__main__":
    main(sys.argv[1:])
