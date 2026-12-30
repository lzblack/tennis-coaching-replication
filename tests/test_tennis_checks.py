"""Tests of the checks on futures categories and on matches that ended early."""
from datetime import date

import numpy as np
import polars as pl
import pytest
from test_tennis_coaching import frame

from tenniscoaching import checks, designs


@pytest.mark.parametrize(("score", "want"), [("6-4 2-1 RET", True), ("RET", True), ("W/O", False), ("Walkover", False), (None, False), (" ", False), ("6-4 6-4", True)])
def test_started_leaves_out_walkovers(score, want):
    assert checks.started(score) is want


@pytest.mark.parametrize(("score", "want"), [("6-4 2-1 RET", False), ("4-6 5-2 RET", True), ("3-2 RET", None), ("RET", None), ("W/O", None), ("6-7(4) 7-6(4) 3-2", True), (None, None)])
def test_first_set_is_read_only_when_finished(score, want):
    assert checks.first_set(score) is want


def test_tier_keeps_every_match_of_the_other_levels():
    d = frame(days=1900)
    d = d.with_columns(tourney_name=pl.when(pl.int_range(pl.len()) % 2 == 0).then(pl.lit("M15 Cairo")).otherwise(pl.lit("M25 Pretoria")))
    e = designs.select(d, designs.DESIGNS["futures"], 2022)
    a, b = (checks.tier(d, "futures", 2022, t) for t in checks.TIERS)
    assert a["treated"] + b["treated"] == designs.treated(e, designs.DESIGNS["futures"], 2022).sum()
    assert a["n"] + b["n"] == len(e) + (e["group"] != "futures").sum()


def test_early_with_only_completed_matches_repeats_the_main_estimate():
    d = frame()
    s = d.with_columns(completed=pl.lit(1), up=pl.col("comeback") == 1, ratio=pl.col("x"), loser_id=pl.col("player"))
    r = checks.early(s, "main", 2022)
    want = designs.run(d, "main", 2022)["comeback"]
    assert r["with_early"]["est"] == pytest.approx(want["est"])
    assert r["with_early"]["se"] == pytest.approx(want["se"])
    assert r["completed"]["est"] == pytest.approx(0, abs=1e-8)


def test_rates_split_at_each_levels_own_date():
    d = pl.DataFrame({"group": ["futures"] * 3 + ["tour", "tour", "chall", "chall"], "special": [False] * 7, "completed": [1, 0, 1, 1, 1, 0, 1],
                      "date": [date(2024, 3, 31), date(2024, 3, 31), date(2024, 4, 1), date(2022, 7, 10), date(2022, 7, 11), date(2022, 12, 31), date(2023, 1, 1)]})
    r = checks.rates(d)
    assert r["futures|before"] == {"n": 2, "completed": 50.0}
    assert r["futures|after"]["completed"] == 100.0
    assert r["chall|before"]["completed"] == 0.0


def test_demean_within_players_equals_player_indicators():
    r = np.random.default_rng(3)
    ids, x = r.integers(0, 12, 300), r.normal(size=(300, 2))
    y = x @ [1.5, -0.5] + ids + r.normal(size=300)
    full = np.linalg.lstsq(np.column_stack([x, *((ids == k) * 1.0 for k in range(12))]), y, rcond=None)[0][:2]
    assert np.linalg.lstsq(checks.demean(x, ids), checks.demean(y, ids), rcond=None)[0] == pytest.approx(full)


def test_an_effect_for_each_player_and_level_equals_their_indicators():
    d = frame(n=1500)
    design = designs.DESIGNS["main"]
    e = designs.select(d, design, 2022).with_columns(player=pl.col("player").str.slice(0, 2))
    cell = (e["player"] + e["group"]).to_numpy()
    t = designs.treated(e, design, 2022)
    X = np.column_stack([t * 1.0, designs.nuisance(e), *((cell == c) * 1.0 for c in np.unique(cell))])
    r = checks.within(e, design, 2022, ["player", "group"])
    assert r["est"] == pytest.approx(np.linalg.lstsq(X, 100.0 * e["comeback"].to_numpy(), rcond=None)[0][0], abs=1e-6)
    assert r["both"] == sum(0 < t[cell == c].mean() < 1 for c in np.unique(cell))


def test_other_samples_hold_the_matches_they_name():
    d = frame()
    r = checks.others(d, 2022)
    e = designs.select(d, designs.DESIGNS["main"], 2022)
    assert r["main_draws"]["n"] == e.filter(~pl.col("qual")).height
    assert r["no_futures"]["n"] == e.filter(pl.col("group") != "futures", pl.col("date") <= date(2023, 12, 31)).height
    assert r["to_first_year"]["treated"] == e.filter(pl.col("group") == "tour", pl.col("date").is_between(date(2022, 7, 11), date(2022, 12, 31))).height
    assert r["movers"]["n"] == r["player_effects"]["n"] <= len(e)
