"""Tests of the numbers that the text quotes and no design of the tables gives."""
from datetime import date

import numpy as np
import polars as pl
import pytest
from test_tennis_coaching import frame

from tenniscoaching import designs, reform, support


def test_one_draw_puts_the_extra_round_back_with_the_main_draw():
    d = pl.DataFrame({"g": ["chall_r64", "chall", "chall_q", "tour"]})
    assert support.one_draw(d)["g"].to_list() == ["chall", "chall", "chall_q", "tour"]


@pytest.mark.parametrize("name", ["main", "pooled", "futures"])
def test_weights_reproduce_the_estimate_and_sum_to_one_over_treated_matches(name):
    d = frame(6000, days=2000)
    e, w, _ = support.weights(d, name)
    assert w @ (100 * e["comeback"].to_numpy()) == pytest.approx(designs.run(d, name, 2022)["comeback"]["est"], abs=1e-6)
    assert sum(support.by_level(e, w, designs.DESIGNS[name].treated).values()) == pytest.approx(1)


def test_weights_with_the_reform_indicator_leave_no_weight_on_challengers():
    e, w, _ = support.weights(frame(6000, days=2000), "pooled", step=True)
    got = support.by_level(e, w, designs.ALL)
    assert got["chall"] == pytest.approx(0, abs=1e-8) and got["tour"] + got["futures"] == pytest.approx(1)


def test_gradual_effects_keep_only_part_of_the_lasting_effect():
    d = frame(9000, days=2000)
    e, w, _ = support.weights(d, "futures")
    kept = support.kept(e, w, 1.0)
    years = {g: (e["date"].to_numpy() - np.datetime64(s)).astype("timedelta64[D]").astype(float) / 365.25 for g, s in designs.starts(2022).items()}
    v = sum(np.where((e["group"].to_numpy() == g) & (y >= 0), np.clip(y, 0, 1), 0) for g, y in years.items())
    planted = e.with_columns(comeback=pl.Series(v))
    assert designs.run(planted, "futures", 2022)["comeback"]["est"] == pytest.approx(100 * kept, abs=1e-6)
    assert kept < 1


def test_own_slopes_recover_a_planted_drift_of_one_level():
    d = frame(20000, lo=date(2018, 7, 1), days=1600)
    years = (d["date"].to_numpy() - np.datetime64("2018-07-01")).astype("timedelta64[D]").astype(float) / 365.25
    d = d.with_columns(comeback=pl.Series(np.where(d["group"].to_numpy() == "futures", -0.02 * years, 0.0)))
    got = support.own_slopes(d)
    assert got["futures"]["est"] == pytest.approx(-2, abs=1e-6) and got["chall"]["est"] == pytest.approx(0, abs=1e-6)


def test_separate_indicators_for_the_two_players_absorb_opposite_levels():
    d = frame(8000).with_columns(own_unranked=pl.col("x").is_null() & (pl.int_range(pl.len()) % 2 == 0))
    d = d.with_columns(comeback=pl.when("own_unranked").then(0.05).when(pl.col("x").is_null()).then(0.30).otherwise(0.2))
    assert support.unranked_apart(d, "main")["est"] == pytest.approx(0, abs=1e-6)


def test_weights_without_challengers_match_the_reform_estimate():
    d = frame(6000, days=2000)
    e, w, _ = support.weights(d, "pooled", chall=False)
    assert set(e["group"]) == {"tour", "futures"}
    assert w @ (100 * e["comeback"].to_numpy()) == pytest.approx(reform.run(d, 2022)["no_chall"]["comeback"]["est"], abs=1e-6)


def test_drift_is_the_estimate_on_a_planted_trend():
    d = frame(6000, days=2000)
    e, w, _ = support.weights(d, "futures")
    years = (e["date"].to_numpy() - np.datetime64("2022-07-01")).astype("timedelta64[D]").astype(float) / 365.25
    planted = e.with_columns(comeback=pl.Series(0.004 * years * (e["group"].to_numpy() == "chall")))
    assert support.drift(e, w, {"chall": 0.4}) == pytest.approx(designs.run(planted, "futures", 2022)["comeback"]["est"], abs=1e-6)
