"""Tests of the tennis coaching exhibits: stars from the unrounded estimate, cells, and tables that match the estimates file."""
import json
from datetime import date
from pathlib import Path

import polars as pl
import pytest

from tenniscoaching import exhibits

ROW = {"est": -0.9585, "se": 0.4716, "error": 0.5678, "low": -2.0715, "high": 0.1544, "detectable": 1.59, "n": 106045, "treated": 25889}


@pytest.mark.parametrize(("est", "error", "want"), [(1.96, 1, "**"), (-1.959, 1, "*"), (1.644, 1, ""), (1.645, 1, "*"), (2.58, 1, "***"), (0.0, 1, "")])
def test_stars_follow_the_normal_p_value(est, error, want):
    assert exhibits.stars({"est": est, "error": error}) == want


def test_cells_show_estimate_error_and_interval():
    assert exhibits.cell(ROW) == ["-0.96*", "(0.57)", "[-2.07, 0.15]"]


def test_a_rounded_zero_has_no_sign():
    assert exhibits.num(-0.0004) == "0.00"


def frame() -> pl.DataFrame:
    rows = [("tour", date(2022, 7, 10), 1, 1, 2), ("tour", date(2022, 7, 11), 0, 0, -4), ("tour", date(2020, 12, 31), 1, 1, 2),
            ("chall", date(2022, 12, 31), 0, 1, 1), ("chall", date(2023, 1, 1), 0, 0, -2), ("futures", date(2024, 3, 31), 0, 0, -6),
            ("futures", date(2024, 4, 1), 1, 1, 6), ("futures", date(2026, 7, 1), 1, 1, 6)]
    return pl.DataFrame(rows, schema=["group", "date", "comeback", "set2", "margin"], orient="row").with_columns(special=pl.lit(False))


def test_levels_split_at_their_own_date_inside_the_window():
    out = {(r["group"], r["after"]): r["n"] for r in exhibits.levels(frame()).iter_rows(named=True)}
    assert out == {("tour", False): 1, ("tour", True): 1, ("chall", False): 1, ("chall", True): 1, ("futures", False): 1, ("futures", True): 1}


def test_tables_carry_the_committed_estimates():
    est = json.loads(Path("results/estimates/tennis_coaching_estimates.json").read_text())
    ref = json.loads(Path("results/estimates/tennis_coaching_reform.json").read_text())
    sup = json.loads(Path("results/estimates/tennis_coaching_support.json").read_text())
    t2, t3, t4 = (t.replace("\\*", "*") for t in (exhibits.table2(est), exhibits.table3(est), exhibits.table4(ref, sup)))
    for k in ("step", "step_trend", "no_chall"):
        assert exhibits.cell(ref[f"{k}|comeback"])[2] in t4 and exhibits.num(ref[f"{k}|comeback"]["detectable"]) in t4
    for key in ("main", "pooled", "futures"):
        for o in ("comeback", "set2", "margin"):
            assert exhibits.cell(est[f"{key}|base|{o}"])[2] in t2
    for key in ("main|long_before|comeback", "tour_futures|trend|comeback", "chall_futures|after_breaks|comeback"):
        assert exhibits.cell(est[key])[0] in t3 and exhibits.cell(est[key])[2] in t3


def test_every_check_is_in_an_exhibit():
    est = json.loads(Path("results/estimates/tennis_coaching_estimates.json").read_text())
    err = json.loads(Path("results/estimates/tennis_coaching_errors.json").read_text())
    ref = json.loads(Path("results/estimates/tennis_coaching_reform.json").read_text())
    sup = json.loads(Path("results/estimates/tennis_coaching_support.json").read_text())
    text = "\n".join([exhibits.table2(est), exhibits.table3(est), exhibits.table_a1(est, err), exhibits.table_a6(est)])
    assert exhibits.num(est["futures|base|comeback"]["high"]) in exhibits.table_a2(est, ref, sup)
    a5 = exhibits.table_a5(ref)
    assert [k for k, r in ref.items() if "error" in r and not k.startswith("pooled|") and exhibits.cell(r)[2] not in a5] == []
    missing = [k for k, r in est.items() if "|event|" not in k and "error" in r and not (
        k.startswith(("main_no_chall_qual|base|", "tour_futures|base|", "chall_futures|base|")) and not k.endswith("comeback"))
        and exhibits.cell(r)[2] not in text]
    assert missing == []


def test_exhibits_replace_what_stands_between_their_markers():
    text = "a\n<!-- Table 1 -->\nold\n<!-- /Table 1 -->\nb\n<!-- Table A.1 -->\n<!-- /Table A.1 -->\n"
    parts = ["**Table 1. One**\n\nx", "**Table A.1. Two**\n\ny"]
    out = exhibits.insert(text, parts)
    assert "old" not in out and "**Table 1. One**\n\nx" in out and "**Table A.1. Two**" in out
    assert exhibits.insert(out, parts) == out


def test_an_exhibit_without_a_place_is_refused():
    with pytest.raises(ValueError, match="Figure 1"):
        exhibits.insert("text", ["**Figure 1. One**"])


def test_the_trial_bound_grows_with_the_share_already_allowed():
    est, ref, sup = (json.loads(Path(f"results/estimates/tennis_coaching_{f}.json").read_text()) for f in ("estimates", "reform", "support"))
    row = next(r for r in exhibits.table_a2(est, ref, sup).splitlines() if "indicator for Challenger matches" in r)
    none, quarter, half = (float(c) for c in row.split("|")[2:5])
    g = ref["step|exposure"]["est"]
    assert none == pytest.approx(ref["step|comeback"]["high"], abs=0.005)
    assert quarter == pytest.approx(ref["step|comeback"]["high"] / (1 + g / 4), abs=0.005)
    assert none < quarter < half


def test_the_pooled_design_is_the_same_in_both_files():
    est, ref = (json.loads(Path(f"results/estimates/tennis_coaching_{f}.json").read_text()) for f in ("estimates", "reform"))
    for o in ("comeback", "set2", "margin"):
        for c in ("est", "error", "low", "high", "n", "treated"):
            assert ref[f"pooled|{o}"][c] == pytest.approx(est[f"pooled|base|{o}"][c])


def test_the_version_with_one_challenger_draw_and_the_slopes_are_in_the_appendix():
    est, err, sup = (json.loads(Path(f"results/estimates/tennis_coaching_{f}.json").read_text()) for f in ("estimates", "errors", "support"))
    a3, a4 = exhibits.table_a3(est, err, sup), exhibits.table_a4(sup)
    for level in ("tour", "chall"):
        assert exhibits.cell(est[f"{level}_futures|event|slope"])[2] in a3
    assert exhibits.cell(sup["merged|chall_futures|slope"])[2] in a3
    for key in ("main|long_before", "chall_futures|trend", "pooled|base", "futures|base"):
        assert exhibits.cell(sup[f"merged|{key}"])[2] in a4


def test_checks_show_the_range_of_the_placebo_estimates():
    est, err, chk = (json.loads(Path(f"results/estimates/tennis_coaching_{f}.json").read_text()) for f in ("estimates", "errors", "checks"))
    row = next(r for r in exhibits.table_a9(est, chk, err).splitlines() if "effect for each player" in r)
    assert f"{exhibits.num(chk['main|player_effects']['min'])} to {exhibits.num(chk['main|player_effects']['max'])}" in row


def test_notes_carry_the_checks_that_left_the_text():
    est, ref, sup, chk, err = (json.loads(Path(f"results/estimates/tennis_coaching_{f}.json").read_text()) for f in ("estimates", "reform", "support", "checks", "errors"))
    a2, a9 = exhibits.table_a2(est, ref, sup), exhibits.table_a9(est, chk, err)
    for k in ("main", "pooled", "futures"):
        assert exhibits.num(est[f"{k}|base|comeback"]["high"] / sup[f"kept|{k}"]["one_year"]) in a2.split("Notes:")[1]
    assert exhibits.num(est["main|base|comeback"]["high"] / sup["kept|main"]["two_years"]) in a2.split("Notes:")[1]
    r = chk["main|player_effects"]
    assert f"{exhibits.num(r['below_movers_min'])} to {exhibits.num(r['below_movers_max'])} percentage points" in a9


def test_every_row_of_the_split_by_local_players_is_in_its_table():
    loc = json.loads(Path("results/estimates/tennis_coaching_local.json").read_text())
    a7 = exhibits.table_a7(loc)
    assert [k for k, r in loc.items() if "error" in r and (exhibits.cell(r)[0].replace("*", "\\*") not in a7 or exhibits.cell(r)[2] not in a7)] == []


def test_every_version_with_player_effects_is_in_its_table():
    est, err, chk = (json.loads(Path(f"results/estimates/tennis_coaching_{f}.json").read_text()) for f in ("estimates", "errors", "checks"))
    a9 = exhibits.table_a9(est, chk, err)
    for k in ("player_effects", "player_level", "player_level_all"):
        assert exhibits.cell(chk[f"main|{k}"])[2] in a9


def test_the_three_outcomes_after_a_lost_first_set_in_the_text_follow_from_table_1():
    """Section 4.2: lost the second set, won it and lost the third, won both."""
    paper = Path("paper/tennis_coaching/manuscript.md")
    sample = Path("data/sample.parquet")
    if not (paper.exists() and sample.exists()):
        pytest.skip("needs the draft and the sample")
    g = exhibits.levels(pl.read_parquet(sample)).filter(~pl.col("after"))
    for part, end in ((g.filter(pl.col("group") != "futures"), "won the match."), (g.filter(pl.col("group") == "futures"), "")):
        n, set2, back = (part[c].to_numpy() for c in ("n", "set2", "comeback"))
        s, c = 100 * (n @ set2) / n.sum(), 100 * (n @ back) / n.sum()
        a, b, d = (f"{x:.1f}%" for x in (100 - s, s - c, c))
        want = f"{a} of trailing players at the two higher levels lost the second set and the match, {b} won the second set but lost the match, and {d} {end}" if end else f"At Futures, these shares were {a}, {b} and {d}."
        assert want in paper.read_text(encoding="utf-8")
