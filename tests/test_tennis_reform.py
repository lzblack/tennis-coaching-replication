"""Tests of the designs that separate the coaching rule from the Challenger reform of January 2023."""
from datetime import date

import numpy as np
import polars as pl
import pytest
from test_tennis_coaching import frame

from tenniscoaching import designs, reform

STEP = [k for k, s in reform.SPECS.items() if s.step]
NO_CHALL = [k for k, s in reform.SPECS.items() if "chall" not in s.levels]


def exact(rule=0.04, jump=-0.10, trial=0.0, slope=0.0):
    """Comebacks without noise: the rule everywhere, a lasting change for Challengers from January 2023, and a share of futures in the trial."""
    d = frame(5000, lo=date(2018, 7, 1), days=2900)
    t = designs.treated(d, designs.DESIGNS["pooled"], 2022)
    chall = (d["group"] == "chall").to_numpy()
    day = d["date"].to_numpy()
    early = (d["group"] == "futures").to_numpy() & (day >= np.datetime64("2023-01-01")) & (day < np.datetime64("2024-04-01"))
    years = (day - np.datetime64("2022-07-11")).astype("timedelta64[D]").astype(float) / 365.25
    v = rule * t + jump * (chall & (day >= np.datetime64("2023-01-01"))) + rule * trial * early + slope * years * chall
    return d.with_columns(comeback=pl.Series(v), set2=pl.Series(v), margin=pl.Series(v))


def test_the_first_spec_is_the_pooled_design_of_table_2():
    d = frame(8000, days=2000)
    got = reform.run(d, 2022)["pooled"]
    want = designs.run(d, "pooled", 2022, outcomes=("comeback", "set2", "margin"))
    for o in reform.OUTCOMES:
        assert got[o] == pytest.approx(want[o])


def test_a_step_takes_up_a_lasting_reform_and_leaves_the_rule():
    r = reform.run(exact(), 2022)
    assert r["pooled"]["comeback"]["est"] < 3
    for k in STEP + NO_CHALL:
        assert r[k]["comeback"]["est"] == pytest.approx(4, abs=1e-6)
    for k in STEP:
        assert r[k]["step"]["est"] == pytest.approx(-10, abs=1e-6)


def test_trends_take_up_a_steady_rise_of_challengers():
    r = reform.run(exact(slope=0.01), 2022)
    for k in STEP:
        off = abs(r[k]["comeback"]["est"] - 4)
        assert off < 1e-6 if reform.SPECS[k].trend else off > 1e-3


def test_without_challengers_no_challenger_outcome_matters():
    d = exact()
    e = d.with_columns(comeback=pl.when(pl.col("group") == "chall").then(1.0).otherwise(pl.col("comeback")))
    a, b = reform.run(d, 2022), reform.run(e, 2022)
    for k in NO_CHALL:
        assert a[k]["comeback"] == b[k]["comeback"]


def test_the_step_moves_with_the_calendar():
    d = frame(8000, days=2000)
    back = d.with_columns(pl.col("date").dt.offset_by("-4y"))
    a, b = reform.run(d, 2022)["step"], reform.run(back, 2018)["step"]
    assert a["comeback"]["treated"] == b["comeback"]["treated"]
    assert a["step"]["treated"] == b["step"]["treated"] == d.filter(pl.col("group") == "chall", pl.col("date") >= date(2023, 1, 1), pl.col("date") <= date(2026, 6, 30), ~pl.col("special")).height


def test_exposure_gives_the_share_of_an_effect_an_estimate_keeps():
    r = reform.run(exact(trial=0.5), 2022)
    for k in ("pooled", *STEP, *NO_CHALL):
        g = r[k]["exposure"]["est"]
        if k != "pooled":
            assert r[k]["comeback"]["est"] == pytest.approx(4 * (1 + 0.5 * g), abs=1e-6)
        assert -1 < g < 0


def test_long_periods_need_data_from_four_years_before():
    assert {k for k in reform.run(frame(4000, lo=date(1999, 6, 1), days=3000), 2001)} == {k for k, s in reform.SPECS.items() if not s.long}
