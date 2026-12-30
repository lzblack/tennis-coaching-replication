"""The effect of the rule in matches with one local player, who may have a coach at the match more often.

    python -m tenniscoaching.local data results/estimates

A player is local when the player's country is the tournament's. The host country of futures is in the tournament's identifier. For the two
higher levels it comes from hosts.csv, a table of tournament names checked against the countries of the wild cards of every edition; MOVED
holds the editions of a name that were played in another country. Writes results/estimates/tennis_coaching_local.json. The error is the larger of the
clustered standard error and the root mean square on earlier calendars.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from tenniscoaching import designs, sample
from tenniscoaching.tables import FALSE_YEARS, LATE, THREE

HOSTS = Path(__file__).with_name("hosts.csv")
FUTURES = r"-(?:FU|ITF|SA|S)-([A-Z]{3})-"
SAME = {"YUG": "SRB", "SCG": "SRB", "BHR": "BRN", "COG": "CGO", "ANG": "AGO", "PRY": "PAR", "SIN": "SGP", "TTO": "TRI", "CHL": "CHI", "DEU": "GER", "GRC": "GRE",
        "GTM": "GUA", "KWT": "KUW", "MDG": "MAD", "NGA": "NGR", "NPL": "NEP", "TGO": "TOG", "TWN": "TPE", "ZWE": "ZIM", "BWA": "BOT", "LIB": "LBN",
        "REU": "FRA", "GUD": "FRA"}  # two codes of one country, and overseas departments of France
MOVED = {("Birmingham CH", 2025): "GBR", ("Birmingham CH", 2026): "GBR", ("Cordoba CH", 2014): "ARG", ("Cordoba CH", 2025): "ARG", ("Cordoba CH", 2026): "ARG",
         ("Naples CH", 2006): "USA", ("Naples CH", 2007): "USA", ("Rome CH", 2022): "USA", ("Valencia CH", 2006): "USA", ("Valencia CH", 2007): "USA"}
GROUPS = ("own", "opponent", "neither")  # the only local player is the first-set loser, the opponent; both or neither are local
ROME_IN_GEORGIA = date(2022, 7, 11)


def country(s: pl.Series) -> pl.Series:
    return s.replace(SAME)


def host(d: pl.DataFrame) -> pl.Series:
    """The country of each row's tournament."""
    table = dict(pl.read_csv(HOSTS).iter_rows())
    out = []
    for code, name, day in zip(d["tourney_id"].str.extract(FUTURES), d["tourney_name"].str.strip_chars(), d["date"], strict=True):
        moved = MOVED.get((name, day.year))
        if name == "Rome CH" and day != ROME_IN_GEORGIA:  # other editions of 2022 were in Italy
            moved = None
        c = code or moved or table.get(name)
        if c is None:
            raise ValueError(f"no country for tournament {name!r}")
        out.append(c)
    return country(pl.Series("host", out))


def build(raw: Path) -> pl.DataFrame:
    """The sample, with whether each of the two players is local."""
    d = sample.build(raw, keep=("own_ioc", "opp_ioc")).filter(~pl.col("special"))
    h = host(d)
    return d.with_columns(host=h, own_local=(country(d["own_ioc"]) == h).fill_null(False), opp_local=(country(d["opp_ioc"]) == h).fill_null(False))


def kind(e: pl.DataFrame) -> np.ndarray:
    own, opp = e["own_local"].to_numpy(), e["opp_local"].to_numpy()
    return np.where(own & ~opp, "own", np.where(opp & ~own, "opponent", "neither"))


def _fit(blocks: list[np.ndarray], N: np.ndarray, v: np.ndarray, e: pl.DataFrame) -> Any:
    return designs._fit(np.column_stack([*blocks, N]).astype(float), v, e, len(blocks))


def run(d: pl.DataFrame, name: str, y: int) -> dict[str, dict[str, float]]:
    """The effect by group with all coefficients free in each, their difference, whether the local player wins the first set and the match, and the control for home advantage."""
    design = designs.DESIGNS[name]
    e = designs.select(d, design, y)
    k, v = kind(e), 100.0 * e["comeback"].to_numpy()
    t = designs.treated(e, design, y)
    out = {}
    fits = {}
    for g in GROUPS:
        part = e.filter(pl.Series(k == g))
        tg = designs.treated(part, design, y)
        fits[g] = (part, tg)
        out[g] = designs._row(_fit([tg * 1.0], designs.nuisance(part), v[k == g], part), [1], len(part), int(tg.sum()))
    pair = pl.concat([fits["own"][0], fits["opponent"][0]])
    n = len(fits["own"][0])
    first = np.arange(len(pair)) < n
    tp = designs.treated(pair, design, y)
    N = designs.nuisance(pair)
    f = _fit([tp & first, tp & ~first], np.column_stack([N * first[:, None], N * ~first[:, None]]), 100.0 * pair["comeback"].to_numpy(), pair)
    out["difference"] = designs._row(f, [1, -1], len(pair), int(tp.sum()))
    seen = pair.with_columns(x=pl.when("own_local").then(pl.col("x")).otherwise(-pl.col("x")))
    out["first_set"] = designs._row(_fit([tp * 1.0], designs.nuisance(seen), 100.0 * pair["opp_local"].to_numpy(), pair), [1], len(pair), int(tp.sum()))
    won = np.where(pair["own_local"].to_numpy(), pair["comeback"].to_numpy(), 1 - pair["comeback"].to_numpy())
    out["match"] = designs._row(_fit([tp * 1.0], designs.nuisance(seen), 100.0 * won, pair), [1], len(pair), int(tp.sum()))
    home = [(k == g) * i for i in designs.dummies(e["g"].to_numpy()) for g in GROUPS[:2]]
    out["control"] = designs._row(_fit([t * 1.0], np.column_stack([designs.nuisance(e), *home]), v, e), [1], len(e), int(t.sum()))
    return out


def shares(d: pl.DataFrame) -> dict[str, dict[str, float]]:
    """By level before and after its date, January 2021 to June 2026: the share of matches in each group and its comeback rate."""
    out = {}
    e = d.filter(pl.col("date").is_between(date(2021, 1, 1), date(2026, 6, 30)))
    e = e.with_columns(kind=pl.Series(kind(e)))
    for level, start in designs.starts(2022).items():
        for label, keep in (("before", pl.col("date") < start), ("after", pl.col("date") >= start)):
            p = e.filter(pl.col("group") == level, keep)
            for g in GROUPS:
                q = p.filter(pl.col("kind") == g)
                out[f"{level}|{label}|{g}"] = {"n": len(q), "share": 100 * len(q) / len(p), "comeback": 100 * float(q["comeback"].mean())}  # type: ignore[arg-type]
    return out


def _false(args: tuple[str, int]) -> dict[str, float]:
    path, y = args
    d = pl.scan_parquet(path).filter(pl.col("date") < date(2020, 1, 1)).collect()
    return {f"{n}|{k}": r["est"] for n in THREE if n not in LATE or y + 4 <= 2019 for k, r in run(d, n, y).items()}


def main(argv: list[str]) -> None:
    work, analysis = Path(argv[0]), Path(argv[1])
    path = work / "local.parquet"
    d = build(work / "raw")
    d.write_parquet(path)
    with ProcessPoolExecutor(2) as pool:
        false = list(pool.map(_false, [(str(path), y) for y in FALSE_YEARS]))
    out: dict[str, Any] = {}
    for n in THREE:
        for k, r in run(d, n, 2022).items():
            e = np.array([f[f"{n}|{k}"] for f in false if f"{n}|{k}" in f])
            rms = float(np.sqrt(np.mean(e**2)))
            w = max(r["se"], rms)
            out[f"{n}|{k}"] = r | {"false_date_error": rms, "calendars": len(e), "mean": float(e.mean()), "min": float(e.min()), "max": float(e.max()), "error": w,
                                   "low": r["est"] - 1.96 * w, "high": r["est"] + 1.96 * w, "detectable": 2.8 * w}
    out["shares"] = shares(d)
    (analysis / "tennis_coaching_local.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for k, r in out.items():
        print(k, {a: round(b, 2) for a, b in r.items()} if k != "shares" else json.dumps(r))


if __name__ == "__main__":
    main(sys.argv[1:])
