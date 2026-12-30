"""Tests of the tennis coaching pipeline: score parsing, dates of the rule, the regression and its clustered errors."""
from datetime import date

import numpy as np
import polars as pl
import pytest
import statsmodels.api as sm

from tenniscoaching import data, designs, estimate, sample


@pytest.mark.parametrize(("score", "want"), [
    ("3-6 6-4 7-5", (1, 6, 4)), ("6-4 7-6(3)", (0, 6, 7)), ("6-4 3-6 6-2", (0, 6, 3)), ("4-6 7-6(5) 6-0", (1, 7, 6)), ("6-4 6-4", (0, 4, 6)),
    ("3-6 6-4 [10-8]", (1, 6, 4)), ("3-6 6-4 10-8", (1, 6, 4)), ("6-4 3-6 [12-10]", (0, 6, 3)), ("6-4 5-7 9-7", (0, 7, 5)),
])
def test_parse_reads_the_first_set_losers_second_set(score, want):
    assert sample.parse(score) == want


@pytest.mark.parametrize("score", [None, "", "6-4 RET", "W/O", "6-4 3-6", "6-4", "6-4 2-1", "6-4 6-4 6-4", "3-6 6-4 4-6",
                                   "6-7(4) 7-6(4) 3-2", "6-2 0-7 6-2", "6-4 1-6 10-9", "3-6 6-4 [11-8]", "7-4 6-4", "6-4 6-5", "3-6 6-4 [1-0]"])
def test_parse_refuses_unfinished_or_impossible_scores(score):
    assert sample.parse(score) is None


def test_the_extra_first_round_of_large_challenger_draws_is_its_own_group():
    d = pl.DataFrame({"group": ["chall", "chall", "chall", "tour", "futures"], "round": ["R64", "R32", "Q1", "R64", "R64"], "qual": [False, False, True, False, False]})
    assert d.select(g=sample.draw())["g"].to_list() == ["chall_r64", "chall", "chall_q", "tour", "futures"]


def test_rule_dates_of_2022():
    s = designs.starts(2022)
    assert s["tour"] == date(2022, 7, 11)
    assert s["chall"] == date(2023, 1, 1)
    assert s["futures"] == date(2024, 4, 1)
    assert designs.starts(2010) == {"tour": date(2010, 7, 11), "chall": date(2011, 1, 1), "futures": date(2012, 4, 1)}
    assert designs.DESIGNS["main"].window(2022)[1] == date(2024, 3, 31)


def frame(n=3000, seed=0, lo=date(2021, 1, 1), days=1450, effect=0.0):
    r = np.random.default_rng(seed)
    d = pl.DataFrame({
        "date": [date.fromordinal(lo.toordinal() + int(k)) for k in r.integers(0, days, n)],
        "group": r.choice(["tour", "chall", "futures"], n), "qual": r.random(n) < 0.3,
        "tourney_id": [f"t{k}" for k in r.integers(0, 150, n)], "special": r.random(n) < 0.05,
        "player": [f"p{k}" for k in r.integers(0, 400, n)], "x": r.normal(size=n), "surface": r.choice(["Hard", "Clay"], n),
        "round": r.choice(["R32", "R16", "Q1"], n), "own_age": r.normal(25, 3, n), "opp_age": r.normal(25, 3, n),
        "set2": r.integers(0, 2, n), "margin": r.integers(-6, 7, n)})
    d = d.with_columns(x=pl.when(pl.int_range(pl.len()) % 17 == 0).then(None).otherwise(pl.col("x")), g=pl.col("group") + pl.when("qual").then(pl.lit("_q")).otherwise(pl.lit("")))
    t = designs.treated(d, designs.DESIGNS["main"], 2022)
    return d.with_columns(comeback=pl.Series((r.random(n) < 0.2 + effect * t).astype(int)))


def test_treated_only_after_each_levels_own_date():
    d = pl.DataFrame({"group": ["tour", "tour", "chall", "chall", "futures", "futures"],
                      "date": [date(2022, 7, 10), date(2022, 7, 11), date(2022, 12, 31), date(2023, 1, 1), date(2024, 3, 31), date(2024, 4, 1)]})
    assert designs.treated(d, designs.DESIGNS["pooled"], 2022).tolist() == [False, True, False, True, False, True]
    assert designs.treated(d, designs.DESIGNS["main"], 2022).tolist() == [False, True, False, True, False, False]
    assert designs.treated(d, designs.DESIGNS["futures"], 2022).tolist() == [False, False, False, False, False, True]


def test_clustered_errors_match_statsmodels():
    r = np.random.default_rng(1)
    n = 800
    X = np.column_stack([r.random(n) < 0.4, np.ones(n), r.normal(size=n)]).astype(float)
    y = X @ [0.5, 1.0, -0.2] + r.normal(size=n)
    a, b = r.integers(0, 60, n), r.integers(0, 45, n)
    f = estimate.fit(X, y, a, b, k=2)
    k = X.shape[1]
    for ids, V in ((a, f.cov_player), (b, f.cov_tourney)):
        s = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": ids})
        np.testing.assert_allclose(f.coef, s.params[:2], rtol=1e-9)
        np.testing.assert_allclose(V * (n - 1) / (n - k), s.cov_params()[:2, :2], rtol=1e-9)
    est, se = f.contrast([1, -1])
    assert est == pytest.approx(f.coef[0] - f.coef[1])
    assert se == pytest.approx(max(np.sqrt([1, -1] @ V @ [1, -1]) for V in (f.cov_player, f.cov_tourney)))


def test_fit_is_unchanged_by_a_redundant_column():
    r = np.random.default_rng(2)
    X = np.column_stack([r.normal(size=300), np.ones(300)])
    y = r.normal(size=300)
    ids = r.integers(0, 30, 300)
    a, b = estimate.fit(X, y, ids, ids), estimate.fit(np.column_stack([X, X[:, 1]]), y, ids, ids)
    np.testing.assert_allclose(a.coef[0], b.coef[0], rtol=1e-8)
    np.testing.assert_allclose(a.cov_player[0, 0], b.cov_player[0, 0], rtol=1e-8)


def test_main_design_recovers_a_planted_effect():
    r = designs.run(frame(60000, effect=0.10), "main", 2022)["comeback"]
    assert r["est"] == pytest.approx(10, abs=4 * r["se"]) and r["est"] > 5


def test_split_equals_two_separate_regressions():
    d = frame(6000)
    r = designs.run(d, "main", 2022, variant="split")
    ranked = d.filter(pl.col("x").is_not_null() & (pl.col("x") != 0))
    hi = designs.run(ranked.filter(pl.col("x") < 0), "main", 2022)["comeback"]
    lo = designs.run(ranked.filter(pl.col("x") > 0), "main", 2022)["comeback"]
    assert r["higher"]["est"] == pytest.approx(hi["est"], abs=1e-6)
    assert r["lower"]["est"] == pytest.approx(lo["est"], abs=1e-6)
    assert r["difference"]["est"] == pytest.approx(hi["est"] - lo["est"], abs=1e-6)


def test_clean_average_weights_the_two_comparisons_by_treated_matches():
    d = frame(6000)
    r = designs.clean(d, 2022)
    a, b = (designs.run(d, k, 2022)["comeback"] for k in ("tour_futures", "chall_futures"))
    w = a["treated"] / (a["treated"] + b["treated"])
    assert r["est"] == pytest.approx(w * a["est"] + (1 - w) * b["est"], abs=1e-6)


def test_special_events_enter_only_with_their_variant():
    d = frame(3000)
    a, b = (designs.run(d, "main", 2022, variant=v)["comeback"]["n"] for v in ("with_special", "base"))
    inside = d.filter(pl.col("date") <= date(2024, 3, 31))
    assert a == inside.height and a - b == inside.filter("special").height


def test_special_events_are_named():
    names = pl.DataFrame({"tourney_name": ["Atp Cup", "Tokyo Olympics", "Tour Finals", "NextGen Finals", "Dusseldorf", "Dusseldorf", "Tokyo", "Indian Wells Masters"],
                          "date": [date(2012, 5, 1)] * 5 + [date(2013, 5, 1)] * 3})
    assert names.select(sample.special())["special"].to_list() == [True, True, True, True, True, False, False, False]


def test_a_match_entered_twice_counts_once():
    d = pl.DataFrame({"date": [date(2024, 1, 1)] * 3, "winner_id": ["1", "1", "1"], "loser_id": ["2", "2", "3"], "round": ["F"] * 3, "score": ["6-4 6-4"] * 3,
                      "tourney_id": ["a", "b", "a"]})
    assert sample.once(d).height == 2


def test_trend_removes_a_drift_of_one_level():
    d = frame(60000, lo=date(2018, 7, 1), days=2900)
    years = (d["date"].to_numpy() - np.datetime64("2018-07-01")).astype("timedelta64[D]").astype(float) / 365.25
    d = d.with_columns(comeback=pl.Series(np.where(d["group"].to_numpy() == "chall", 0.1 * years, 0.0)))
    assert designs.run(d, "chall_futures", 2022, variant="trend")["comeback"]["est"] == pytest.approx(0, abs=1e-6)
    assert designs.run(d, "chall_futures", 2022, variant="long_before")["comeback"]["est"] > 5


def test_exposure_gives_the_share_of_an_effect_an_estimate_keeps():
    d = frame(40000)
    g = designs.exposure(d, "main", 2022)
    e = d.filter(pl.col("date") <= date(2024, 3, 31))
    early = (e["group"] == "futures") & (e["date"] >= date(2023, 1, 1))
    t = pl.Series(designs.treated(e, designs.DESIGNS["main"], 2022))
    y = e.with_columns(comeback=t.cast(pl.Float64) + 0.25 * early.cast(pl.Float64))
    assert -1 < g < 0
    assert designs.run(y, "main", 2022)["comeback"]["est"] == pytest.approx(100 * (1 + 0.25 * g), abs=1e-6)


def test_after_breaks_starts_the_window_in_the_year_of_the_change():
    d = frame(6000)
    r = designs.run(d, "main", 2022, variant="after_breaks")["comeback"]
    want = designs.run(d.filter(pl.col("date") >= date(2022, 1, 1)), "main", 2022)["comeback"]
    assert r == pytest.approx(want)
    assert r["n"] < designs.run(d, "main", 2022)["comeback"]["n"]


def test_long_before_starts_in_july_four_years_earlier():
    d = frame(8000, lo=date(2018, 1, 1), days=2500)
    a = designs.run(d, "main", 2022, variant="long_before")["comeback"]
    inside = d.filter(pl.col("date").is_between(date(2018, 7, 1), date(2024, 3, 31)), ~pl.col("special"))
    assert a["n"] == inside.height


def test_event_time_uses_the_last_half_year_before_as_base():
    r = designs.event(frame(20000, lo=date(2018, 7, 1), days=2370), "tour_futures", 2022)
    assert -1 not in r["bins"] and min(r["bins"]) == -8 and max(r["bins"]) == 2
    assert set(r["slope"]) >= {"est", "se"}


def test_a_changed_input_is_refused(tmp_path):
    f = tmp_path / "atp_matches_2021.csv"
    f.write_text("changed")
    with pytest.raises(data.DataError):
        data.check(tmp_path, ["atp_matches_2021.csv"])


def test_summary_of_the_placebo_estimates_also_reports_the_error_from_2010_on():
    import pytest
    from tenniscoaching.tables import summary
    s = summary([2008, 2009, 2010, 2011], [3.0, -3.0, 1.0, -1.0], [0.5, 0.5, 0.5, 0.6])
    assert s["calendars"] == 4 and s["rms"] == pytest.approx(5**0.5) and s["rms_2010"] == pytest.approx(1.0)
    assert (s["min"], s["max"], s["mean"], s["beyond_1.96_se"]) == (-3.0, 3.0, 0.0, 0.75)
