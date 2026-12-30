"""The comparisons of the paper: who is treated when, the controls, and the checks.

Every design takes the calendar year Y of the Tour's change (2022). A false calendar is the same design with an earlier Y.
Effects on shares are in percentage points; the set-2 margin is in games.
"""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import polars as pl

from tenniscoaching import estimate

SCALE = {"comeback": 100.0, "set2": 100.0, "margin": 1.0, "favourite": 100.0}
HALF = 6  # months in an event-time bin
VARIANTS = ("base", "controls", "with_special", "after_breaks", "long_before", "trend", "split")


@dataclass(frozen=True)
class Design:
    levels: tuple[str, ...]
    treated: tuple[str, ...]
    window: Callable[[int], tuple[date, date]]
    chall_qual: bool = True


def _until_futures(y: int) -> tuple[date, date]:
    """To the last day on which futures, the comparison, did not allow coaching at all tournaments."""
    return date(y - 1, 1, 1), date(y + 2, 3, 31)


ALL = ("tour", "chall", "futures")
DESIGNS = {
    "main": Design(ALL, ("tour", "chall"), _until_futures),
    "main_no_chall_qual": Design(ALL, ("tour", "chall"), _until_futures, chall_qual=False),
    "tour_futures": Design(("tour", "futures"), ("tour",), _until_futures),
    "chall_futures": Design(("chall", "futures"), ("chall",), _until_futures),
    "pooled": Design(ALL, ALL, lambda y: (date(y - 1, 1, 1), date(y + 4, 6, 30))),
    "futures": Design(ALL, ("futures",), lambda y: (date(y + 1, 1, 1), date(y + 4, 6, 30))),
}


def starts(y: int) -> dict[str, date]:
    return {"tour": date(y, 7, 11), "chall": date(y + 1, 1, 1), "futures": date(y + 2, 4, 1)}


def treated(d: pl.DataFrame, design: Design, y: int) -> np.ndarray:
    s = starts(y)
    group, day = d["group"].to_numpy(), d["date"].to_numpy()
    out = np.zeros(len(d), bool)
    for level in design.treated:
        out |= (group == level) & (day >= np.datetime64(s[level]))
    return out


def select(d: pl.DataFrame, design: Design, y: int, window: tuple[date, date] | None = None, with_special: bool = False) -> pl.DataFrame:
    lo, hi = window or design.window(y)
    e = d.filter(pl.col("date").is_between(lo, hi), pl.col("group").is_in(list(design.levels)), pl.lit(with_special) | ~pl.col("special"))
    return e if design.chall_qual else e.filter(pl.col("g") != "chall_q")


def dummies(v: np.ndarray) -> list[np.ndarray]:
    return [(v == k) * 1.0 for k in np.unique(v)]


def _filled(s: pl.Series) -> tuple[np.ndarray, np.ndarray]:
    v = s.cast(pl.Float64).to_numpy()
    miss = ~np.isfinite(v)
    return np.where(miss, 0.0, v), miss * 1.0


def nuisance(e: pl.DataFrame, extra: bool = False, absolute: bool = False) -> np.ndarray:
    """Quarters, and by level and draw: a constant, the log ranking ratio and its missing indicator (extra: surface, round, ages)."""
    cols = dummies((e["date"].dt.year() * 4 + (e["date"].dt.month() - 1) // 3).to_numpy())
    x, miss = _filled(e["x"])
    per = [np.ones(len(e)), np.abs(x) if absolute else x, miss]
    if extra:
        for c in ("surface", "round"):
            per += dummies(e[c].fill_null("").to_numpy().astype(str))
        for c in ("own_age", "opp_age"):
            v, m = _filled(e[c])
            per += [v / 10, m]
    for i in dummies(e["g"].to_numpy()):
        cols += [i * p for p in per]
    out = np.column_stack(cols)
    return out[:, np.abs(out).sum(axis=0) > 0]


def outcome(e: pl.DataFrame, name: str) -> tuple[pl.DataFrame, np.ndarray]:
    if name != "favourite":
        return e, SCALE[name] * e[name].to_numpy().astype(float)
    f = ranked(e)
    return f, SCALE[name] * (f["x"].to_numpy() > 0)


def ranked(e: pl.DataFrame) -> pl.DataFrame:
    """Both players ranked, and not equally."""
    return e.filter(pl.col("x").is_not_null() & pl.col("x").is_finite() & (pl.col("x") != 0))


def _fit(X: np.ndarray, y: np.ndarray, e: pl.DataFrame, k: int) -> estimate.Fit:
    return estimate.fit(X, y, e["player"].to_numpy(), e["tourney_id"].to_numpy(), k)


def _row(f: estimate.Fit, w: list[float], n: int, t: int) -> dict[str, float]:
    est, se = f.contrast(w)
    return {"est": est, "se": se, "n": n, "treated": t}


def run(d: pl.DataFrame, name: str, y: int, variant: str = "base", outcomes: tuple[str, ...] = ("comeback",)) -> dict[str, Any]:
    """One design. Variants: base, controls (surface, round, ages), with_special (with team events, Olympics and finals),
    after_breaks (from the year of the change only, once the Tour's limit on toilet breaks applied), long_before (from July four years
    before), trend (the same period, with a linear trend for each ATP level), split (by who trails)."""
    design = DESIGNS[name]
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}")
    since = {"after_breaks": date(y, 1, 1), "long_before": date(y - 4, 7, 1), "trend": date(y - 4, 7, 1)}.get(variant)
    e = select(d, design, y, (since, design.window(y)[1]) if since else None, variant == "with_special")
    if variant == "split":
        return _split(ranked(e), design, y)
    out = {}
    for o in outcomes:
        f, v = outcome(e, o)
        t = treated(f, design, y)
        X = np.column_stack([t * 1.0, nuisance(f, extra=variant == "controls", absolute=o == "favourite"),
                             *(trends(f, y) if variant == "trend" else [])])
        out[o] = _row(_fit(X, v, f, 1), [1], len(f), int(t.sum()))
    return out


def trends(e: pl.DataFrame, y: int) -> list[np.ndarray]:
    """Years since the Tour's change for each level but futures."""
    years = (e["date"].to_numpy() - np.datetime64(starts(y)["tour"])).astype("timedelta64[D]").astype(float) / 365.25
    return [years * (e["group"].to_numpy() == level) for level in ("tour", "chall")]


def exposure(d: pl.DataFrame, name: str, y: int) -> float:
    """g: with an effect D everywhere coaching is allowed, and a share c of the futures matches between January of y+1 and the futures date
    already allowed, the estimate has expectation D(1 + c g)."""
    design = DESIGNS[name]
    e = select(d, design, y)
    early = (e["group"].to_numpy() == "futures") & (e["date"].to_numpy() >= np.datetime64(date(y + 1, 1, 1))) & (e["date"].to_numpy() < np.datetime64(starts(y)["futures"]))
    X = np.column_stack([treated(e, design, y) * 1.0, nuisance(e)])
    return float(_fit(X, early * 1.0, e, 1).coef[0])


def months(day: np.ndarray, start: date) -> np.ndarray:
    """Whole calendar months from start to day, rounded down."""
    d = day.astype("datetime64[D]")
    m = d.astype("datetime64[M]")
    whole = (m - np.datetime64(start, "M")).astype(int)
    return whole - ((d - m).astype(int) + 1 < start.day)


def _split(e: pl.DataFrame, design: Design, y: int) -> dict[str, Any]:
    t, high = treated(e, design, y), e["x"].to_numpy() < 0
    N = nuisance(e)
    X = np.column_stack([t & high, t & ~high, N * high[:, None], N * ~high[:, None]]).astype(float)
    f = _fit(X, SCALE["comeback"] * e["comeback"].to_numpy(), e, 2)
    n = {True: int(high.sum()), False: int((~high).sum())}
    k = {True: int((t & high).sum()), False: int((t & ~high).sum())}
    return {"higher": _row(f, [1, 0], n[True], k[True]), "lower": _row(f, [0, 1], n[False], k[False]),
            "difference": _row(f, [1, -1], len(e), int(t.sum()))}


def clean(d: pl.DataFrame, y: int) -> dict[str, float]:
    """The Tour and Challengers, each against futures only, averaged with weights equal to their matches under the rule."""
    parts = [(select(d, DESIGNS[k], y), DESIGNS[k]) for k in ("tour_futures", "chall_futures")]
    T = [treated(e, g, y) for e, g in parts]
    N = [nuisance(e) for e, _ in parts]
    rows, width = [len(e) for e, _ in parts], [m.shape[1] for m in N]
    X = np.zeros((sum(rows), 2 + sum(width)))
    X[:rows[0], 0], X[rows[0]:, 1] = T[0], T[1]
    X[:rows[0], 2:2 + width[0]], X[rows[0]:, 2 + width[0]:] = N
    e = pl.concat([p for p, _ in parts])
    n = [int(t.sum()) for t in T]
    f = _fit(X, SCALE["comeback"] * e["comeback"].to_numpy(), e, 2)
    return _row(f, [n[0] / sum(n), n[1] / sum(n)], e["comeback"].len(), sum(n))


def event(d: pl.DataFrame, name: str, y: int) -> dict[str, Any]:
    """Effect by half-year around one level's change (base: the last half-year before), and the trend before it per year.

    The Tour and Challengers are followed from July four years before; futures from the year both other levels allow coaching.
    """
    design = DESIGNS[name]
    level = design.treated[0]
    start = starts(y)[level]
    window = design.window(y) if name == "futures" else (date(y - 4, 7, 1), design.window(y)[1])
    e = select(d, design, y, window)
    mine = e["group"].to_numpy() == level
    days = (e["date"].to_numpy() - np.datetime64(start)).astype("timedelta64[D]").astype(float)
    ends = [(w - start).days / 365.25 * 12 / HALF for w in window]
    first, last = int(np.floor(ends[0] + 0.5)), int(np.floor(ends[1] - 0.5))  # less than half a bin at either end joins its neighbor
    h = np.clip(months(e["date"].to_numpy(), start) // HALF, first, last)
    bins = [k for k in range(first, last + 1) if k != -1]
    v = SCALE["comeback"] * e["comeback"].to_numpy()
    N = nuisance(e)
    f = _fit(np.column_stack([*((mine & (h == k)) * 1.0 for k in bins), N]), v, e, len(bins))
    rows = {k: _row(f, [float(j == i) for j in range(len(bins))], int((mine & (h == k)).sum()), 0) for i, k in enumerate(bins)}
    lead = [i for i, k in enumerate(bins) if k < 0]
    wald = min(float(f.coef[lead] @ np.linalg.solve(c[np.ix_(lead, lead)], f.coef[lead])) for c in (f.cov_player, f.cov_tourney))
    before = days < 0
    p = e.filter(pl.Series(before))
    trend = _fit(np.column_stack([mine[before] * days[before] / 365.25, nuisance(p)]), v[before], p, 1)
    return {"bins": rows, "wald": wald, "leads": len(lead), "slope": _row(trend, [1], len(p), 0)}
