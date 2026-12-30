"""Tests of the split by local players: host countries, country codes, the three groups and their effects."""
import numpy as np
import polars as pl
import pytest
from test_tennis_coaching import frame

from tenniscoaching import designs, local


def test_host_reads_the_code_of_futures_and_the_table_of_the_other_levels():
    d = pl.DataFrame({"tourney_id": ["2023-M-ITF-POR-18A-2023", "2005-M-FU-USA-05A-2005", "2024-M-ITF-HKG-2024-003", "2022-9000", "2025-9001", "2022-9002", "2021-9003", "2010-M-FU-SCG-01A-2010"],
                      "tourney_name": ["M25 Porto", "USA F5", "M15 Hong Kong", "Birmingham CH", " Birmingham CH", "Rome CH", "Rome CH", "Serbia F1"],
                      "date": ["2023-05-01", "2005-02-01", "2024-01-08", "2010-05-01", "2025-06-02", "2022-07-11", "2021-06-01", "2010-05-01"]}).with_columns(pl.col("date").str.to_date())
    assert local.host(d).to_list() == ["POR", "USA", "HKG", "USA", "GBR", "USA", "ITA", "SRB"]


def test_host_refuses_an_unknown_tournament():
    d = pl.DataFrame({"tourney_id": ["2022-1"], "tourney_name": ["Atlantis CH"], "date": ["2022-01-03"]}).with_columns(pl.col("date").str.to_date())
    with pytest.raises(ValueError, match="Atlantis"):
        local.host(d)


def test_two_codes_of_one_country_are_the_same_country():
    assert local.country(pl.Series(["BHR", "BRN", "SCG", "YUG", "SRB", "PRY", "FRA", None])).to_list() == ["BRN", "BRN", "SRB", "SRB", "SRB", "PAR", "FRA", None]


def placed(**kw):
    d = frame(**kw)
    r = np.random.default_rng(7)
    return d.with_columns(own_local=pl.Series(r.random(len(d)) < 0.5), opp_local=pl.Series(r.random(len(d)) < 0.5))


def test_groups_hold_every_match_once():
    d = placed()
    k = local.kind(d)
    one = d["own_local"] != d["opp_local"]
    assert set(k) == {"own", "opponent", "neither"}
    assert ((k != "neither") == one.to_numpy()).all()
    assert (k == "own").sum() == (d["own_local"] & ~d["opp_local"]).sum()


def test_each_group_has_the_effect_of_its_own_regression():
    d = placed(n=6000)
    design = designs.DESIGNS["main"]
    r = local.run(d, "main", 2022)
    e = designs.select(d, design, 2022)
    k = local.kind(e)
    for g in ("own", "opponent", "neither"):
        part = e.filter(pl.Series(k == g))
        want = designs.run(part, "main", 2022)["comeback"]
        assert r[g]["est"] == pytest.approx(want["est"], abs=1e-6)
        assert (r[g]["n"], r[g]["treated"]) == (want["n"], want["treated"])
    assert r["difference"]["est"] == pytest.approx(r["own"]["est"] - r["opponent"]["est"])
    assert r["difference"]["n"] == r["own"]["n"] + r["opponent"]["n"]


def test_opposite_effects_are_found_and_cancel_on_average():
    d = placed(n=60000, seed=5)
    k = local.kind(d)
    t = designs.treated(d, designs.DESIGNS["main"], 2022)
    p = 0.3 + 0.2 * t * ((k == "own") * 1.0 - (k == "opponent"))
    d = d.with_columns(comeback=pl.Series((np.random.default_rng(9).random(len(d)) < p).astype(int)))
    r = local.run(d, "main", 2022)
    assert r["own"]["est"] == pytest.approx(20, abs=6)
    assert r["opponent"]["est"] == pytest.approx(-20, abs=6)
    assert r["control"]["est"] == pytest.approx(0, abs=4)


def test_first_set_row_uses_matches_with_one_local_player_seen_from_that_player():
    d = placed(n=6000)
    r = local.run(d, "main", 2022)["first_set"]
    e = designs.select(d, designs.DESIGNS["main"], 2022).filter(pl.col("own_local") != pl.col("opp_local"))
    seen = e.with_columns(x=pl.when("own_local").then(pl.col("x")).otherwise(-pl.col("x")), comeback=pl.col("opp_local").cast(pl.Int64))
    want = designs.run(seen, "main", 2022)["comeback"]
    assert r["est"] == pytest.approx(want["est"])
    assert r["n"] == want["n"]
    won = seen.with_columns(comeback=pl.Series(np.where(e["own_local"].to_numpy(), e["comeback"].to_numpy(), 1 - e["comeback"].to_numpy())))
    assert local.run(d, "main", 2022)["match"]["est"] == pytest.approx(designs.run(won, "main", 2022)["comeback"]["est"])
