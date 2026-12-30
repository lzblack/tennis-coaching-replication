"""The paper's exhibits from the committed estimates and the sample: Markdown tables, and figures as PDF and PNG.

    python -m tenniscoaching.exhibits data results/estimates results

Stars and intervals use the larger of the clustered standard error and the error on calendars without a rule change.
"""

import json
import math
import re
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from tenniscoaching.designs import starts

Row = dict[str, Any]
SOURCE = "Source: Sackmann (2026)."
LEVELS = {"tour": "ATP Tour", "chall": "Challenger Tour", "futures": "Futures"}
TESTS = {"main": "Tour and Challenger comparison, 2021 to March 2024", "pooled": "Three-date comparison, 2021 to June 2026", "futures": "Futures comparison, 2023 to June 2026"}
SINGLE = {"tour_futures": "ATP Tour against Futures, 2021 to March 2024", "chall_futures": "Challenger Tour against Futures, 2021 to March 2024"}
REFORM = {"step": "Indicator for Challenger matches from January 2023", "step_trend": "Indicator and a trend for each of the two higher levels",
          "no_chall": "Without Challenger matches"}
OUTCOMES = {"comeback": "Won the match", "set2": "Won the second set", "margin": "Game margin in the second set"}
FIRST, LAST = date(2021, 1, 1), date(2026, 6, 30)
START = starts(2022)
STAR_NOTE = "\\* p < 0.10, \\*\\* p < 0.05, \\*\\*\\* p < 0.01."
ERROR_NOTE = ("Below each estimate are its standard error in parentheses and its 95% confidence interval in brackets. The standard error is the larger of the clustered standard error (by player or by tournament) and the root mean "
              "square of the placebo estimates (Section 3.3). " + STAR_NOTE)
AS_TABLE_2 = "Standard errors, 95% confidence intervals and stars are as in Table 2."
INK, MUTED, BLUE, PALE = "#191919", "#666666", "#257de0", "#9fc3ee"


def num(x: float, d: int = 2) -> str:
    s = f"{x:.{d}f}"
    return s[1:] if s.startswith("-") and float(s) == 0 else s


def stars(r: Row) -> str:
    p = math.erfc(abs(r["est"] / r["error"]) / math.sqrt(2))
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def cell(r: Row) -> list[str]:
    """Estimate with stars, standard error, and 95% interval."""
    return [num(r["est"]) + stars(r), f"({num(r['error'])})", f"[{num(r['low'])}, {num(r['high'])}]"]


def md(title: str, headers: list[str], rows: list[list[str]], notes: str) -> str:
    line = lambda r: "| " + " | ".join(c.replace("*", "\\*") for c in r) + " |"  # noqa: E731
    return "\n".join([f"**{title}**", "", line(headers), "|" + " --- |" * len(headers), *map(line, rows), "", "Notes: " + notes])


def levels(d: pl.DataFrame) -> pl.DataFrame:
    """Matches and mean outcomes of each level before and after coaching was allowed there, January 2021 to June 2026."""
    after = pl.any_horizontal((pl.col("group") == g) & (pl.col("date") >= s) for g, s in START.items())
    return d.filter(pl.col("date").is_between(FIRST, LAST), ~pl.col("special")).group_by("group", after.alias("after")).agg(
        pl.len().alias("n"), pl.col("comeback", "set2", "margin").mean()).sort("group", "after")


def table1(d: pl.DataFrame) -> str:
    when = {"tour": "July 11, 2022", "chall": "January 1, 2023", "futures": "April 1, 2024"}
    got = {(r["group"], r["after"]): r for r in levels(d).iter_rows(named=True)}
    rows = []
    for g, name in LEVELS.items():
        for a in (False, True):
            r = got[g, a]
            rows.append(["" if a else name, "" if a else when[g], "After" if a else "Before", f"{r['n']:,}", num(100 * r["comeback"], 1),
                         num(100 * r["set2"], 1), num(r["margin"])])
    return md("Table 1. Outcomes of the trailing player before and after coaching was allowed",
              ["Level", "Coaching allowed from", "Period", "Matches", "Won the match (%)", "Won the second set (%)", "Game margin in the second set"], rows,
              "The trailing player is the player who lost the first set. The sample is all completed men's singles matches over the best of three sets, January 2021 to June 1, 2026, with one observation per match. "
              "The game margin is the number of games won minus the number of games lost by the trailing player in the second set. The ATP Tour excludes the Grand Slam "
              "tournaments, team events, the Olympics and the season finals. The two higher levels include qualifying rounds. Selected Futures "
              "tournaments allowed coaching on trial in 2023. We found no list of these tournaments, and their matches count as before the change. The sample includes 233 Futures matches with a tie-break to ten points instead of a third set. " + SOURCE)


def table2(est: dict[str, Row]) -> str:
    rows = []
    for o, name in OUTCOMES.items():
        cells = [cell(est[f"{t}|base|{o}"]) for t in TESTS]
        rows += [[label, *(c[i] for c in cells)] for i, label in enumerate((name + (" (games)" if o == "margin" else " (percentage points)"), "", ""))]
        rows.append(["Minimum detectable effect", *(num(est[f"{t}|base|{o}"]["detectable"]) for t in TESTS)])
    base = [est[f"{t}|base|comeback"] for t in TESTS]
    rows += [["Matches", *(f"{r['n']:,}" for r in base)], ["Matches with coaching newly allowed", *(f"{r['treated']:,}" for r in base)]]
    return md("Table 2. Effect of allowing coaching on the trailing player", ["", *(f"({i}) {t}" for i, t in enumerate(TESTS.values(), 1))], rows,
              "Each estimate is the coefficient on the indicator for newly allowed coaching from a separate linear regression (Equation 1). The controls are calendar-quarter "
              "effects and, for each level and draw, a constant, the log ratio of the two players' rankings (zero if a ranking is missing) and an indicator for a missing ranking. "
              "Column (1) uses the dates of the ATP Tour (July 2022) and the Challenger Tour (January 2023), with Futures as the main comparison. Column (2) adds the "
              "date of Futures (April 2024). Column (3) uses the date of Futures alone and compares Futures with the two higher levels, where coaching was already allowed. "
              "The minimum detectable effect is 2.8 standard errors. A test at the 5% level detects an effect of this size 80% of the time. In column (1), the root mean square is the larger of the values with "
              "and without Challenger qualifying, because the files hold little Challenger qualifying before 2016. " + ERROR_NOTE + " " + SOURCE)


def _rows(est: dict[str, Row], spec: list[tuple[str, tuple[str | None, ...]]]) -> list[list[str]]:
    out = []
    for name, keys in spec:
        cells = [cell(est[k]) if k else ["", "", ""] for k in keys]
        out += [[name if i == 0 else "", *(c[i] for c in cells)] for i in range(3)]
    return out


def table3(est: dict[str, Row]) -> str:
    rows = [(name, tuple(f"{t}|{v}|comeback" for t in ("main", "tour_futures", "chall_futures", "pooled"))) for name, v in (
        ("From January 2021 (Table 2)", "base"), ("From July 2018", "long_before"), ("From January 2022", "after_breaks"),
        ("From July 2018, with a trend for each of the two higher levels", "trend"))]
    return md("Table 3. Effect on winning the match, by level and start of the period",
              ["Period", "(1) Tour and Challenger comparison", "(2) ATP Tour against Futures", "(3) Challenger Tour against Futures", "(4) Three-date comparison"], _rows(est, rows),
              "Estimates are in percentage points. The outcome is winning the match after losing the first set. The regressions are those of Table 2 unless the row says otherwise. "
              "Columns (1) to (3) end in March 2024, before Futures allowed coaching at all tournaments, and column (4) ends in June 2026. The ATP limited toilet breaks from January 2022, so in the third row "
              "the limit is in force throughout. The fourth row adds a linear trend for each of the two higher levels relative to Futures. In the first half of 2019, 83% of Futures matches lack a ranking for "
              "at least one player. Below each estimate are its standard error in parentheses and its 95% confidence interval in brackets, both computed as in Table 2. Stars are as in Table 2."  + " " + SOURCE)


def table4(ref: dict[str, Row], sup: dict[str, Row]) -> str:
    """The rule apart from the Challenger reform: estimate, detectable effect, and the weight of the two dates that remain."""
    rows = []
    for k, name in REFORM.items():
        r = ref[f"{k}|comeback"]
        w = sup[f"weights|{k}"]
        rows.append([name, *cell(r), num(r["detectable"]), *(f"{num(100 * w[g], 0)}%" for g in ("tour", "futures"))])
    return md("Table 4. Effect on winning the match, allowing for the reform of the Challenger Tour",
              ["", "Estimate", "Standard error", "95% interval", "Minimum detectable effect", "Weight of the ATP Tour in 2022", "Weight of Futures in 2024"], rows,
              "Estimates are in percentage points. The outcome is winning the match after losing the first set. Each row changes the three-date comparison (Table 2, column 2). "
              "The first row adds an indicator for Challenger matches from January 2023 on, the month of the reform. The second row also adds a linear trend for each of the two higher levels. "
              "The third row leaves out all Challenger matches. The weights are the shares of the two remaining changes in the rule in each estimate. The minimum detectable effect is 2.8 standard errors. " + AS_TABLE_2 + " " + SOURCE)


def table_a1(est: dict[str, Row], err: dict[str, Row]) -> str:
    rows = []
    for t in (*TESTS, "tour_futures", "chall_futures"):
        k = f"{t}|base|comeback"
        r, e = est[k], err[k]
        name = (TESTS | SINGLE)[t]
        rows.append([name, num(r["est"]), num(r["se"]), f"[{num(r['low_clustered'])}, {num(r['high_clustered'])}]", str(e["calendars"]), num(e["mean"]),
                     num(r["false_date_error"]), f"{num(e['min'])} to {num(e['max'])}", cell(r)[2]])
    late = [max(err[f"{d}|base|comeback"]["rms_2010"] for d in ds) for ds in (("main", "main_no_chall_qual"), ("pooled",), ("futures",))]
    return md("Table A.1. Estimates on placebo dates",
              ["Comparison", "Estimate", "Clustered standard error", "95% interval, clustered", "Placebo estimates (number)", "Mean of placebo estimates", "Root mean square of placebo estimates", "Range of placebo estimates",
               "95% interval, larger error"], rows,
              "Estimates are in percentage points. The outcome is winning the match after losing the first set. For each placebo estimate, we move the dates of the rule and the period back by the same number of years, with the period ending by 2019, and repeat the regression. The placebo dates of the ATP Tour run from 2001 to 2017, or from 2001 to 2015 for comparisons that end in June 2026. For the first row, the root mean square is "
              "the larger of the values with and without Challenger qualifying. The files hold ATP Tour qualifying from 2007, little Challenger qualifying before 2016, and some Futures qualifying from 2010 to 2013, "
              "so the draws in the placebo samples differ from those in our sample. "
              f"With the placebo dates from 2010 on only, the root mean squares of the first three rows are {num(late[0])}, {num(late[1])} and {num(late[2])}. The 95% intervals are then slightly narrower and still include zero. " + SOURCE)


def table_a6(est: dict[str, Row]) -> str:
    spec: list[tuple[str, tuple[str | None, ...]]] = [
        ("With the ATP Cup, the United Cup, the Laver Cup, the Olympics and the season finals", tuple(f"{t}|with_special|comeback" for t in TESTS)),
        ("With controls for surface, round and ages", tuple(f"{t}|controls|comeback" for t in TESTS)),
        ("Without Challenger qualifying", ("main_no_chall_qual|base|comeback", None, None)),
        ("Higher-ranked player lost the first set", tuple(f"{t}|split|higher" for t in TESTS)),
        ("Lower-ranked player lost the first set", tuple(f"{t}|split|lower" for t in TESTS)),
        ("Difference", tuple(f"{t}|split|difference" for t in TESTS)),
        ("ATP Tour and Challenger Tour, each against Futures only, averaged", ("clean|base|comeback", None, None)),
        ("Higher-ranked player won the first set", tuple(f"{t}|base|favourite" for t in TESTS))]
    return md("Table A.6. Further checks", ["", *(f"({i}) {t}" for i, t in enumerate(TESTS.values(), 1))], _rows(est, spec),
              "Estimates are in percentage points. The outcome is winning the match after losing the first set, except in the last row. That row uses all matches between two "
              "differently ranked players and tests for a change in the share of first sets won by the higher-ranked player. The average in the seventh row weights each level by its matches with coaching "
              "newly allowed. Davis Cup matches are excluded in every row. " + AS_TABLE_2 + " " + SOURCE)


def table_a2(est: dict[str, Row], ref: dict[str, Row], sup: dict[str, Row]) -> str:
    """Upper ends of the intervals if part of the Futures matches before April 2024 were already in the ITF trial."""
    bounds = [(n, est[f"{t}|base|comeback"], est[f"{t}|exposure"]) for t, n in (TESTS | SINGLE).items()]
    bounds += [("Three-date comparison: " + n[0].lower() + n[1:], ref[f"{k}|comeback"], ref[f"{k}|exposure"]) for k, n in REFORM.items()]
    rows = [[n, *(num(r["high"] / (1 + c * g["est"])) for c in (0, 0.25, 0.5))] for n, r, g in bounds]
    one, two = ({t: num(est[f"{t}|base|comeback"]["high"] / sup[f"kept|{t}"][k]) for t in TESTS} for k in ("one_year", "two_years"))
    return md("Table A.2. Upper end of the 95% interval if some Futures matches already allowed coaching in 2023",
              ["Comparison", "None", "One in four", "One in two"], rows,
              "Limits are in percentage points. The outcome is winning the match after losing the first set. The ITF allowed coaching on trial at selected Futures tournaments in 2023, and we "
              "found no list of them. The columns differ in the share of Futures matches from January 2023 to March 2024 with coaching already allowed. We assume that this share is the same at every date and in every kind of match and that the effect is the same everywhere. Each limit is the upper end of the interval divided by 1 + cg, where c is the share and g is the coefficient on $A_i$ when we repeat the "
              "regression of the row with an indicator for Futures matches in these months as the outcome. "
              f"A gradual effect also raises the limits. If the effect grew evenly for one year and then stayed constant, the limits on the lasting effect in the first three rows would be {one['main']}, {one['pooled']} and {one['futures']}, "
              f"without coaching at Futures in 2023. If it grew for two years, the limit in the first row would be {two['main']}, and the comparisons in the second and third rows could not exclude even a large gain. " + SOURCE)


def table_a7(loc: dict[str, Row]) -> str:
    spec: list[tuple[str, tuple[str | None, ...]]] = [
        ("Only the player who lost the first set is a home player", tuple(f"{t}|own" for t in TESTS)),
        ("Only the opponent is a home player", tuple(f"{t}|opponent" for t in TESTS)),
        ("First row minus second row", tuple(f"{t}|difference" for t in TESTS)),
        ("Both or neither are home players", tuple(f"{t}|neither" for t in TESTS)),
        ("Home player won the first set", tuple(f"{t}|first_set" for t in TESTS)),
        ("Home player won the match", tuple(f"{t}|match" for t in TESTS)),
        ("All matches, with controls for home players", tuple(f"{t}|control" for t in TESTS))]
    n, w = ([f"{loc[f'{t}|difference'][k]:{f}}" for t in TESTS] for k, f in (("n", ","), ("detectable", ".1f")))
    return md("Table A.7. Effect by which player competes at home", ["", *(f"({i}) {t}" for i, t in enumerate(TESTS.values(), 1))], _rows(loc, spec),
              "Estimates are in percentage points. The outcome is winning the match after losing the first set, except in the fifth and sixth rows. A home player represents the country in which the tournament takes place. "
              "The identifier of each Futures tournament in the files includes its country. We assign countries to the other tournaments from their names and check them against the countries of the players with wild cards. "
              f"The numbers of matches with exactly one home player are {n[0]}, {n[1]} and {n[2]} in the three comparisons. The first, second and fourth rows come from separate regressions for each group. The minimum detectable effects for the difference between the first two rows are {w[0]}, {w[1]} and {w[2]} percentage points. "
              "The fifth and sixth rows use matches with exactly one home player, with the ranking ratio of this player to the opponent. The last row adds two indicators for each level and draw, one for matches in which only the player who lost the first set is a home player and one for matches in which only the opponent is. "
              + AS_TABLE_2 + " " + SOURCE)


def table_a8(chk: dict[str, Row]) -> str:
    spec: list[tuple[str, tuple[str | None, ...]]] = [
        ("Futures of category M15 only", tuple(f"{t}|M15" for t in TESTS)),
        ("Futures of category M25 only", tuple(f"{t}|M25" for t in TESTS)),
        ("With matches that ended early after the first set", tuple(f"{t}|with_early" for t in TESTS)),
        ("Match was completed", tuple(f"{t}|completed" for t in TESTS))]
    return md("Table A.8. Futures categories and matches that ended early", ["", *(f"({i}) {t}" for i, t in enumerate(TESTS.values(), 1))], _rows(chk, spec),
              "Estimates are in percentage points. The outcome is winning the match after losing the first set, except in the last row. That row uses all matches that started "
              "and tests for a change in the share of completed matches. For this row, standard errors are clustered by the player who lost the match or by tournament. M15 and M25 are the two categories of Futures tournaments, with prize money of $15,000 and $25,000 ($30,000 for M25 since 2025). The files distinguish them only from 2019, so the first two rows use the root mean square of the placebo estimates from the same comparison with all Futures. The third row adds matches "
              "that ended because a player withdrew or was disqualified, or without a recorded finish, after a finished first set. " + AS_TABLE_2 + " " + SOURCE)


def table_a9(est: dict[str, Row], chk: dict[str, Row], err: dict[str, Row]) -> str:
    rows = []
    for name, k in (("Players at two or more levels", "movers"), ("The same, with an effect for each player", "player_effects"), ("The same, with an effect for each player at each level", "player_level"),
                    ("All players, with an effect for each player at each level", "player_level_all"),
                    ("Main draws only", "main_draws"), ("Until December 2022", "to_first_year"), ("Without Futures from January 2023", "futures_first_year"),
                    ("Without Futures, until December 2023", "no_futures")):
        r = chk[f"main|{k}"]
        rows.append([name, *cell(r), num(r["mean"]), f"{num(r['min'])} to {num(r['max'])}", f"{r['n']:,}", f"{r['treated']:,}"])
    b, e, p = est["main|base|comeback"], err["main|base|comeback"], chk["main|player_effects"]
    rows.insert(0, ["Table 2, column (1)", *cell(b), num(e["mean"]), f"{num(e['min'])} to {num(e['max'])}", f"{b['n']:,}", f"{b['treated']:,}"])
    return md("Table A.9. The Tour and Challenger comparison in other samples, and the same players over time",
              ["", "Estimate", "Standard error", "95% interval", "Mean of placebo estimates", "Range of placebo estimates", "Matches", "Matches with coaching newly allowed"], rows,
              "Estimates are in percentage points. The outcome is winning the match after losing the first set. The first row repeats Table 2, column (1), and the other rows change its sample or its controls. The second "
              "to fourth rows use players who lost a first set at two or more of the three levels in the period. The third row adds an effect for each player, and the fourth and fifth rows add an effect for each player at each level instead. Until December 2022, only the ATP Tour allowed "
              "coaching. The last row compares the ATP Tour and the Challenger Tour with each other only. The mean of the 17 placebo estimates should be near zero, because the "
              "coaching rule did not change on the placebo dates. "
              f"On every placebo date, the estimate in the third row is lower than the estimate in the second row, by {num(p['below_movers_min'])} to {num(p['below_movers_max'])} percentage points. " + AS_TABLE_2 + " " + SOURCE)


def table_a5(ref: dict[str, Row]) -> str:
    names = {"step": "Indicator, from January 2021", "step_long": "Indicator, from July 2018",
             "step_trend": "Indicator and trends, from January 2021", "step_trend_long": "Indicator and trends, from July 2018",
             "no_chall": "Without Challenger matches, from January 2021", "no_chall_long": "Without Challenger matches, from July 2018",
             "no_chall_trend": "Without Challenger matches and with a trend for the ATP Tour, from January 2021"}
    rows = []
    for k, name in names.items():
        cells = [cell(ref[f"{k}|{o}"]) if f"{k}|{o}" in ref else ["", "", ""] for o in (*OUTCOMES, "step")]
        rows += [[name if i == 0 else "", *(c[i] for c in cells), f"{ref[f'{k}|comeback']['n']:,}" if i == 0 else ""] for i in range(3)]
    return md("Table A.5. The coaching rule and the reform of the Challenger Tour",
              ["Regression and start of the period", *(f"({i}) Effect of allowing coaching: {n[0].lower() + n[1:]}" for i, n in enumerate(OUTCOMES.values(), 1)),
               "(4) Shift on the Challenger Tour from January 2023: won the match", "Matches"], rows,
              "Estimates are in percentage points, and in games in column (3). The regressions are those of Table 4 and end in June 2026. Rows without Challenger matches use the dates of the ATP Tour and Futures only. "
              "Column (4) is the coefficient on the indicator for Challenger matches from January 2023 on, in the regression of column (1). It measures the lasting "
              "change on the Challenger Tour from that month beyond the effect of the rule at the other levels. For the placebo dates, the indicator moves with the dates of the rule. " + AS_TABLE_2 + " " + SOURCE)


def table_a3(est: dict[str, Row], err: dict[str, Row], sup: dict[str, Row]) -> str:
    """Comebacks at the two higher levels relative to Futures before the change: yearly change and joint test of the half-years."""
    rows = []
    for name, slope, wald, false in (("ATP Tour", est["tour_futures|event|slope"], est["tour_futures|event|wald"], err["tour_futures|event|wald"]),
                                     ("Challenger Tour", est["chall_futures|event|slope"], est["chall_futures|event|wald"], err["chall_futures|event|wald"]),
                                     ("Challenger Tour, extra first round counted with the main draw", *(sup[f"merged|chall_futures|{k}"] for k in ("slope", "wald", "wald")))):
        rows.append([name, *cell(slope), num(wald["est"], 1), str(wald["df"]), f"{num(false['min'], 1)} to {num(false['max'], 1)}"])
    return md("Table A.3. Comebacks relative to Futures before coaching was allowed",
              ["Level", "Change per year", "Standard error", "95% interval", "Joint test statistic", "Half-years tested", "Range of the statistic on placebo dates"], rows,
              "The table covers matches from July 2018 to the date on which the level allowed coaching. The change per year is the coefficient on a linear trend for the level, in percentage points, with the controls of Table 2. "
              "The joint test statistic is the smaller of the Wald statistics with clusters by player and by tournament for the half-years before the change in Figure 2. A larger value is a larger departure from equal movement. "
              "The placebo dates are 15 earlier dates (Section 3.3). The comeback rate at Futures itself fell by 0.34 percentage points a year between July 2018 and December 2022. The last row counts the extra first round of Challenger tournaments in 2019 and 2020 with the rest of the main draw. " + AS_TABLE_2 + " " + SOURCE)


def table_a4(sup: dict[str, Row]) -> str:
    """The estimates when the extra first round of Challenger draws is not a group of its own."""
    rows = [(name, tuple(f"merged|{t}|{v}" if f"merged|{t}|{v}" in sup else None for t in ("main", "chall_futures", "pooled", "futures"))) for name, v in (
        ("From January 2021", "base"), ("From July 2018", "long_before"), ("From July 2018, with a trend for each of the two higher levels", "trend"))]
    return md("Table A.4. Effect on winning the match when the extra first round of Challenger tournaments is counted with the main draw",
              ["Period", "(1) Tour and Challenger comparison", "(2) Challenger Tour against Futures", "(3) Three-date comparison", "(4) Futures comparison"], _rows(sup, rows),
              "Estimates are in percentage points. The outcome is winning the match after losing the first set. In 2019 and early 2020, most Challenger main draws had 48 players and one more round than in other years. Table 2 and Table 3 "
              "treat this round as a group of its own, with its own constant and ranking controls. This table counts it with the other main draw matches. The Futures comparison starts in January 2023. " + AS_TABLE_2 + " " + SOURCE)


def insert(text: str, parts: list[str]) -> str:
    """Put each exhibit between its two markers, <!-- Table 1 --> and <!-- /Table 1 -->; a marker without an exhibit is an error."""
    for part in parts:
        key = part[2:part.index(". ", part.index(" ") + (3 if part.startswith("**Table A.") else 0))]
        pattern = re.compile(rf"(<!-- {re.escape(key)} -->\n).*?(<!-- /{re.escape(key)} -->)", re.S)
        text, n = pattern.subn(lambda m, p=part: f"{m[1]}\n{p}\n\n{m[2]}", text)
        if n != 1:
            raise ValueError(f"{key}: {n} places in the text")
    return text


def _style() -> Any:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 9, "axes.titlecolor": INK, "pdf.fonttype": 42})
    return plt


def _save(fig: Any, path: Path) -> None:
    for ext in ("pdf", "png"):
        meta = {"Author": "Zhi Li"} | ({"CreationDate": None} if ext == "pdf" else {})
        fig.savefig(path.with_suffix("." + ext), dpi=200, bbox_inches="tight", metadata=meta)


def figure1(d: pl.DataFrame, path: Path) -> None:
    """Share of first-set losers who won the match, by level and half-year, with 95% intervals."""
    plt = _style()
    h = d.filter(pl.col("date").is_between(date(2018, 7, 1), LAST), ~pl.col("special")).with_columns(
        t=pl.col("date").dt.year() + (pl.col("date").dt.month() > 6) * 0.5 + 0.25).group_by("group", "t").agg(
        pl.len().alias("n"), p=pl.col("comeback").mean()).sort("t")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    for ax, (g, name) in zip(axes, LEVELS.items(), strict=True):
        r = h.filter(pl.col("group") == g)
        t, p, n = (r[c].to_numpy() for c in ("t", "p", "n"))
        s = START[g]
        x = s.year + (s - date(s.year, 1, 1)).days / 365.25
        mixed = (t - 0.25 < x - 0.05) & (x + 0.05 < t + 0.25)
        for keep, face, edge in ((~mixed, BLUE, "white"), (mixed, "white", BLUE)):
            if keep.any():
                ax.errorbar(t[keep], 100 * p[keep], yerr=196 * np.sqrt(p[keep] * (1 - p[keep]) / n[keep]), fmt="o", ms=4, lw=1, color=BLUE, mfc=face, mec=edge, mew=0.5 if face == BLUE else 1)
        if g == "futures":
            ax.axvspan(2023, x, color="#e8e8e8", lw=0, zorder=0)
            ax.text((2023 + x) / 2, 10.4, "trial", ha="center", va="bottom", fontsize=8, color=INK)
        ax.axvline(x, color=INK, lw=1, ls="--")
        ax.text(x - 0.12, 29.6, "coaching\nallowed", ha="right", va="top", fontsize=8, color=INK)
        ax.set(title=name, xlim=(2018.3, 2026.7), ylim=(10, 30), xticks=[2019, 2021, 2023, 2025], yticks=[10, 15, 20, 25, 30])
    axes[0].set_ylabel("Comeback rate (%)")
    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)


def figure2(est: dict[str, Row], path: Path) -> None:
    """Effects by half-year around the change of each level."""
    plt = _style()
    panels = {"tour_futures": "ATP Tour\n(against Futures)", "chall_futures": "Challenger Tour\n(against Futures)",
              "futures": "Futures\n(against the two higher levels)"}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
    for ax, (k, name) in zip(axes, panels.items(), strict=True):
        b = {int(q.rsplit("|", 1)[1]): r for q, r in est.items() if q.startswith(f"{k}|event|") and q.rsplit("|", 1)[1][0] in "+-"}
        x = np.array(sorted(b))
        y, e = (np.array([b[i][c] for i in x]) for c in ("est", "error"))
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.axvline(0, color=INK, lw=1, ls="--")
        start = START[k.split("_")[0]]
        used = (x + 0.75) / 2 > (FIRST - start).days / 365.25  # the period of Table 2 starts in January 2021
        for keep, color in ((used, BLUE), (~used, PALE)):
            if keep.any():
                ax.errorbar((x[keep] + 0.5) / 2, y[keep], yerr=1.96 * e[keep], fmt="o", ms=4, lw=1, color=color, mec="white", mew=0.5)
        ax.plot(-0.25, 0, "o", ms=4, mfc="white", mec=BLUE)
        ax.set(title=name, xlim=(-4.7, 2.7), xticks=[-4, -2, 0, 2], ylim=(-8, 8), yticks=[-8, -4, 0, 4, 8])
    axes[0].set_ylabel("Difference from the comparison levels\n(percentage points)")
    axes[0].text(-0.15, 7.8, "before", ha="right", va="top", fontsize=8, color=INK)
    axes[0].text(0.15, 7.8, "after", ha="left", va="top", fontsize=8, color=INK)
    axes[1].set_xlabel("Years from the date on which the level allowed coaching")
    fig.tight_layout()
    _save(fig, path)
    plt.close(fig)


def main(argv: list[str]) -> None:
    work, analysis, dest = map(Path, argv)
    est, err = (json.loads((analysis / f"tennis_coaching_{f}.json").read_text()) for f in ("estimates", "errors"))
    chk, ref, sup, loc = (json.loads((analysis / f"tennis_coaching_{f}.json").read_text()) for f in ("checks", "reform", "support", "local"))
    d = pl.read_parquet(work / "sample.parquet")
    (dest / "fig").mkdir(parents=True, exist_ok=True)
    figure1(d, dest / "fig/figure1_rates")
    figure2(est, dest / "fig/figure2_event_time")
    f1 = ("**Figure 1. Comeback rate by level and half-year**\n\n![](fig/figure1_rates.png)\n\nNotes: "
          "The comeback rate is the share of players who won the match after losing the first set. The figure shows raw rates from July 2018, with 95% confidence intervals that treat matches as independent. The vertical axis starts at 10%. The dashed line marks the date of the rule change at the level. An open marker denotes a half-year with matches from before and after this date. "
          "The shaded area marks January 2023 to March 2024, from the start of the trial at selected Futures tournaments to the last month before all Futures tournaments allowed coaching. Few matches were played in 2020. The last tournaments in the sample are dated June 1, 2026, and May 17 for the ATP Tour. " + SOURCE)
    f2 = ("**Figure 2. Comeback rate relative to the comparison levels, by half-year around each rule change**\n\n![](fig/figure2_event_time.png)\n\nNotes: The figure shows differences in the comeback rate between the level "
          "and its comparison levels, relative to the last six months before the change. The open marker denotes this baseline, set to zero. The bars are 95% confidence intervals for each point on its own, with the larger of the two standard errors as in Table 2. The controls are those of Table 2. "
          "Where fewer than three months remain at the start or end of the period, we add them to the nearest half-year. The first two panels run from July 2018 to March 2024, and the third runs from January 2023 to June 2026. Points in a lighter color lie mostly before January 2021 and are not used in Table 2. " + SOURCE)
    parts = [table1(d), f1, table2(est), f2, table3(est), table4(ref, sup), table_a1(est, err), table_a2(est, ref, sup), table_a3(est, err, sup), table_a4(sup), table_a5(ref),
             table_a6(est), table_a7(loc), table_a8(chk), table_a9(est, chk, err)]
    (dest / "exhibits.md").write_text("# Exhibits: Coaching and Comebacks\n\nGenerated by `tenniscoaching.exhibits`; do not edit by hand.\n\n"
                                      + "\n\n".join(parts) + "\n", encoding="utf-8")
    draft = dest / "manuscript.md"
    if draft.exists():
        draft.write_text(insert(draft.read_text(encoding="utf-8"), parts), encoding="utf-8")
    print("exhibits written to", dest)


if __name__ == "__main__":
    main(sys.argv[1:])
