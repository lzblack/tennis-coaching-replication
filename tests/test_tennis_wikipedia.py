"""Tests of the comparison with Wikipedia: reading a bracket and a list of finals, names, scores and the verdict on each match."""
import json
from collections import Counter
from pathlib import Path

import pytest

from tenniscoaching import data
from tenniscoaching import wikipedia as w

BRACKET = """
{{16TeamBracket-Compact-Tennis3
| RD1-team01={{flagicon|FRA}} [[Ugo Humbert|U Humbert]]
| RD1-score01-1=4
| RD1-score01-2='''7<sup>7</sup>'''
| RD1-score01-3='''6'''
| RD1-team02={{flagicon|NOR}} [[Holger Rune]]
| RD1-score02-1='''6'''
| RD1-score02-2=6<sup>3</sup>
| RD1-score02-3=2
| RD1-team03=[[A Player]]
| RD1-score03-1=3
| RD1-score03-2=1<sup>r</sup>
| RD1-team04=[[B Player]]
| RD1-score04-1='''6'''
| RD1-score04-2=2
| RD2-team1=[[C Player]]
| RD2-score1-1=1
| RD2-score1-2=2
| RD2-team2=[[D Player]]
| RD2-score2-1='''6'''
| RD2-score2-2='''6'''
}}
"""
FINALS = """
| '''{{flagicon|ESP}} [[Oriol Roca Batalla]]''' <br> 6–3, 6–7<sup>(4–7)</sup>, 6–4
| {{flagicon|ITA}} [[Marco Cecchinato]]
| x
| {{flagicon|ESP}} Someone <br> 6–3, 2–1 ret.
| {{flagicon|ITA}} Other
"""


def test_a_bracket_gives_completed_matches_from_the_winners_side():
    assert w.draw(BRACKET) == [("Ugo Humbert", "Holger Rune", [(4, 6), (7, 6), (6, 2)]), ("D Player", "C Player", [(6, 1), (6, 2)])]
    assert len(w.draw(BRACKET * 2)) == 2


def test_a_list_of_futures_gives_the_completed_finals():
    assert w.finals(FINALS) == [("Oriol Roca Batalla", "Marco Cecchinato", [(6, 3), (6, 7), (6, 4)])]


def test_names_are_compared_without_accents_hyphens_or_notes():
    assert w.words("Félix Auger-Aliassime") == {"felix", "auger", "aliassime"}
    assert w.words("Holger Nødskov Rune (tennis)") == {"holger", "nodskov", "rune"}


@pytest.mark.parametrize(("listed", "score", "want"), [
    (("Ann Bee", "Cat Dog", [(6, 7), (6, 4), (6, 3)]), "6-7(5) 6-4 6-3", w.AGREE), (("Ann Bee", "Cat Dog", [(6, 7), (6, 4), (6, 3)]), "6-7(5) 6-4 6-2", w.GAMES),
    (("Ann Bee", "Cat Dog", [(6, 4), (6, 3)]), "4-6 6-4 6-3", w.SETS), (("Ann Bee", "Cat Dog", [(6, 4), (6, 3)]), "6-4 6-3 0-0 RET", w.SETS),
    (("Cat Dog", "Ann Bee", [(6, 4), (6, 3)]), "6-4 6-3", w.WINNER), (("Ann Bee", "Eel Fox", [(6, 4), (6, 3)]), "6-4 6-3", w.MISSING)])
def test_the_verdict_on_a_match(listed, score, want):
    assert w.judge(listed, [({"ann", "bee"}, {"cat", "dog"}, score, "20230101")]) == want


def test_a_tournament_needs_half_of_its_results_in_the_files():
    m = ({"ann", "bee"}, {"cat", "dog"}, "6-4 6-3", "20230101")
    one, other = ("Ann Bee", "Cat Dog", [(6, 4), (6, 3)]), ("Eel Fox", "Gnu Hen", [(6, 4), (6, 3)])
    files = {"t": [("F", m)]}
    out = w.draws({"2023 A Singles": [one, other], "2023 B Singles": [one, other, other], "2025 C Singles": [one]}, files)
    assert (out["tournaments"], out["tournaments_found"], out["listed"], out["in_both"], out["agree_percent"]) == (3, 1, 2, 1, 100)


def test_a_final_is_looked_up_near_its_quarter():
    m = ({"ann", "bee"}, {"cat", "dog"}, "6-4 6-3", "20230201")
    one = ("Ann Bee", "Cat Dog", [(6, 4), (6, 3)])
    files = {"t": [("SF", m), ("F", m)]}
    assert w.futures({"2023 X (January–March)": [one]}, files)["counts"] == {w.AGREE: 1}
    assert w.futures({"2023 X (January–March)": [one], "2023 X (October–December)": [one], "2026 X (July–September)": [one]}, files)["counts"] == {w.AGREE: 1, w.MISSING: 1}


def test_a_revision_that_did_not_arrive_is_an_error(tmp_path: Path):
    (tmp_path / "1_2_2.json").write_text(json.dumps({"query": {"pages": [{"revisions": [{"revid": 1, "slots": {"main": {"content": "a"}}}]}]}}))
    with pytest.raises(data.DataError, match="2"):
        w.read(tmp_path, ["1", "2"])


def test_the_share_counts_the_matches_found_in_both_sources():
    assert w.summary(Counter({w.AGREE: 98, w.SETS: 2, w.MISSING: 50})) | {"counts": 0} == {"listed": 150, "in_both": 100, "counts": 0, "agree_percent": 98.0}


def test_the_text_says_about_99_percent_at_every_level():
    out = json.loads(Path("results/estimates/tennis_coaching_wikipedia.json").read_text(encoding="utf-8"))
    assert [round(out[k]["agree_percent"]) for k in ("tour", "chall", "futures")] == [99, 99, 100] and out["tour"]["tournaments"] == out["chall"]["tournaments"] == 60
