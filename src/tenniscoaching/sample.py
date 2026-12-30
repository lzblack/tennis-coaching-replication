"""One row per completed best-of-three singles match, seen from the player who lost the first set.

`python -m tenniscoaching.sample data` reads data/raw and writes data/sample.parquet.
"""

import re
import sys
from pathlib import Path

import polars as pl

from tenniscoaching import data

SET = re.compile(r"^(\d+)-(\d+)(?:\(\d+\))?$")
TIEBREAK = re.compile(r"^\[(\d+)-(\d+)\]$")
SPECIAL = r"(?i)^(atp cup|united cup|laver cup|grand slam cup|masters cup|tour finals|nextgen finals)$|olympics"  # other coaching rules or formats
COLS = ["tourney_id", "tourney_name", "tourney_level", "tourney_date", "surface", "round", "score", "best_of",
        "winner_id", "loser_id", "winner_rank", "loser_rank", "winner_age", "loser_age", "winner_ioc", "loser_ioc"]


def finished(a: int, b: int) -> bool:
    """A set won 6-0 to 6-4, 7-5 or 7-6."""
    hi, lo = max(a, b), min(a, b)
    return (hi == 6 and lo <= 4) or (hi == 7 and lo in (5, 6))


def match_tiebreak(a: int, b: int) -> bool:
    """To 10, won by two."""
    hi, lo = max(a, b), min(a, b)
    return (hi == 10 and lo <= 8) or (hi > 10 and hi - lo == 2)


def third(a: int, b: int) -> bool:
    """A finished third set: an ordinary set, an advantage set from 8-6, or a match tiebreak written without brackets."""
    return finished(a, b) or (max(a, b) >= 8 and abs(a - b) == 2) or match_tiebreak(a, b)


def special() -> pl.Expr:
    """Team events, the Olympics and season finals. The World Team Cup is Dusseldorf until 2012."""
    name = pl.col("tourney_name").str.strip_chars()
    return (name.str.contains(SPECIAL) | ((name == "Dusseldorf") & (pl.col("date").dt.year() <= 2012))).alias("special")


def draw() -> pl.Expr:
    """Level, with qualifying apart, and apart too the first round that Challenger main draws of 48 players had, almost all in 2019 and early 2020."""
    extra = (pl.col("group") == "chall") & (pl.col("round") == "R64")
    return pl.col("group") + pl.when("qual").then(pl.lit("_q")).when(extra).then(pl.lit("_r64")).otherwise(pl.lit(""))


def once(d: pl.DataFrame) -> pl.DataFrame:
    """Each match one time, also when it is entered under two numbers or tournaments."""
    return d.unique(["date", "winner_id", "loser_id", "round", "score"], keep="first", maintain_order=True)


def parse(score: str | None) -> tuple[int, int, int] | None:
    """(comeback, own set-2 games, opponent's set-2 games) of the first-set loser; None unless a completed best-of-three match."""
    if not score or re.search(r"[A-Za-z]", score):
        return None
    parts = score.split()
    last = TIEBREAK.match(parts[2]) if len(parts) == 3 else None
    sets = [SET.match(s) for s in parts[:2] + ([] if last else parts[2:])]
    if len(parts) not in (2, 3) or any(m is None for m in sets):
        return None
    games = [(int(m[1]), int(m[2])) for m in (*sets, last) if m]
    if not all(finished(*g) for g in games[:2]):
        return None
    if len(games) == 3 and not (match_tiebreak if last else third)(*games[2]):
        return None
    won = [a > b for a, b in games]
    if sum(won) != 2 or not won[-1]:
        return None
    comeback = not won[0]
    own, opp = games[1] if comeback else games[1][::-1]
    return int(comeback), own, opp


def load(raw: Path) -> pl.DataFrame:
    """Every best-of-three row of the files, with its level, draw and date, and the parsed outcomes where the match was completed."""
    names = {(k, y): p.format(y) for k, p in data.KINDS.items() for y in data.YEARS}
    data.check(raw, list(names.values()))
    d = pl.concat([pl.read_csv(raw / n, infer_schema_length=0).select(COLS).with_columns(file=pl.lit(k)) for (k, _), n in names.items()])
    d = d.filter(pl.col("best_of") == "3")
    parsed = [parse(s) for s in d["score"]]
    d = d.with_columns(pl.Series(n, [None if p is None else p[j] for p in parsed], dtype=pl.Int64) for j, n in enumerate(("comeback", "own2", "opp2")))
    level = pl.col("tourney_level")
    return d.with_columns(
        date=pl.col("tourney_date").str.to_date("%Y%m%d"),
        group=pl.when(pl.col("file") == "futures").then(pl.lit("futures")).when(level.is_in(["A", "M", "F", "O"])).then(pl.lit("tour")).when(level == "C").then(pl.lit("chall")),
        qual=pl.col("round").str.contains(r"^Q\d").fill_null(False),
        *(pl.col(c).cast(pl.Float64, strict=False) for c in ("winner_rank", "loser_rank", "winner_age", "loser_age"))).with_columns(
        g=draw())


def build(raw: Path, keep: tuple[str, ...] = ()) -> pl.DataFrame:
    """The sample; `keep` adds columns to it, own_ioc and opp_ioc, the countries of the first-set loser and the opponent."""
    d = once(load(raw).filter(pl.col("comeback").is_not_null())).with_columns(special())
    up = pl.col("comeback") == 1
    side = lambda w, o: pl.when(up).then(pl.col(w)).otherwise(pl.col(o))  # noqa: E731
    return d.filter(pl.col("group").is_not_null()).select(
        "date", "group", "qual", "special", "tourney_id", "tourney_name", "surface", "round", "comeback",
        set2=(pl.col("own2") > pl.col("opp2")).cast(pl.Int64), margin=pl.col("own2") - pl.col("opp2"),
        player=side("winner_id", "loser_id"), x=(side("winner_rank", "loser_rank") / side("loser_rank", "winner_rank")).log(),
        own_age=side("winner_age", "loser_age"), opp_age=side("loser_age", "winner_age"), own_unranked=side("winner_rank", "loser_rank").is_null(), g="g",
        **{c: v for c, v in {"own_ioc": side("winner_ioc", "loser_ioc"), "opp_ioc": side("loser_ioc", "winner_ioc")}.items() if c in keep})


def main(argv: list[str]) -> None:
    work = Path(argv[0])
    out = build(work / "raw")
    out.write_parquet(work / "sample.parquet")
    print(out.height, "matches,", out["date"].min(), "to", out["date"].max())


if __name__ == "__main__":
    main(sys.argv[1:])
