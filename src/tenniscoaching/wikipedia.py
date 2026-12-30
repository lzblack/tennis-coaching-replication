"""The results in the match files compared with a second source, the English Wikipedia.

    python -m tenniscoaching.wikipedia data results/estimates

wikipedia_pages.csv lists the pages with the revision that is read: the singles draws of random samples of 60 tournaments at each of the two
higher levels, 2021 to 2026, and the quarterly lists of Futures tournaments. The pages are downloaded once, to data/wikipedia/revisions/.
A match agrees when the winner and the games of every set are the same. Writes results/estimates/tennis_coaching_wikipedia.json.
"""

import csv
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import polars as pl

from tenniscoaching import data

PAGES = Path(__file__).with_name("wikipedia_pages.csv")
API = "https://en.wikipedia.org/w/api.php"
BATCH = 20
YEARS = range(2020, 2027)  # a tournament of January may start in the last days of the year before
QUARTERS = {"January–March": (1, 3), "April–June": (4, 6), "July–September": (7, 9), "October–December": (10, 12)}
LAST = (2026, 4)  # the match files end in the second quarter of 2026
AGREE, GAMES, SETS, WINNER, MISSING = "agree", "other games", "other sets", "other winner", "pair not found"

Sets = list[tuple[int, int]]
Listed = tuple[str, str, Sets]  # winner, loser, sets from the winner's side
Match = tuple[set[str], set[str], str, str]  # words of the winner's name, of the loser's, score, date


def pages() -> list[dict[str, str]]:
    with PAGES.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _get(params: dict[str, str]) -> bytes:
    req = urllib.request.Request(f"{API}?{urllib.parse.urlencode(params)}", headers={"User-Agent": "research-result-check/1.0"})
    for wait in (5, 15, 30, 60):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                body: bytes = r.read()
            if "query" in json.loads(body):
                return body
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503):
                raise
        time.sleep(wait)
    raise ConnectionError("Wikipedia did not answer")


def read(folder: Path, revisions: list[str]) -> dict[str, str]:
    """The text of each revision. Responses are saved as received and read again on the next run."""
    folder.mkdir(parents=True, exist_ok=True)
    out: dict[str, str] = {}
    for i in range(0, len(revisions), BATCH):
        some = revisions[i:i + BATCH]
        path = folder / f"{some[0]}_{some[-1]}_{len(some)}.json"
        if not path.exists():
            path.write_bytes(_get({"action": "query", "prop": "revisions", "rvprop": "content|ids", "rvslots": "main", "format": "json", "formatversion": "2", "maxlag": "5", "revids": "|".join(some)}))
            time.sleep(2)
        for p in json.loads(path.read_text(encoding="utf-8"))["query"].get("pages", []):
            for r in p.get("revisions", []):
                out[str(r["revid"])] = r["slots"]["main"]["content"]
    if missing := [r for r in revisions if r not in out]:
        raise data.DataError(f"revisions not received: {', '.join(missing)}")
    return out


def words(name: str) -> set[str]:
    """The words of a name longer than two letters, without accents or a note in parentheses."""
    s = re.sub(r"\(.*?\)", "", name).translate(str.maketrans({"ø": "o", "Ø": "O", "ł": "l", "đ": "d", "ı": "i"}))
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).lower().replace("-", " ")
    return {w for w in re.sub(r"[^a-z ]", "", s).split() if len(w) > 2}


def completed(sets: Sets) -> bool:
    """The first player won two sets, each with at least six games: a match that ended early does not count."""
    return sum(x > y and x >= 6 for x, y in sets) == 2 and len(sets) <= 3


def linked(text: str) -> str:
    """The page a cell links to, or its text."""
    m = re.search(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]", text) or re.search(r"\{\{(?:ill|interlanguage link)[^|]*\|([^|}]+)", text, re.I)
    return m.group(1) if m else re.sub(r"\{\{.*?\}\}|'|&nbsp;|<.*?>", "", text).strip()


def draw(text: str) -> list[Listed]:
    """Each completed match in the brackets of a tournament's page, once."""
    got: dict[tuple[str, str, tuple[tuple[int, int], ...]], None] = {}
    for block in re.split(r"\{\{(?=\d+TeamBracket)", text)[1:]:
        f = {m.group(1): m.group(2).strip() for m in re.finditer(r"\|\s*(RD\d+-(?:team|score)\d+(?:-\d)?)\s*=([^\n]*)", block)}
        for rd, a in sorted({(k.split("-")[0], int(k.split("team")[1])) for k in f if "-team" in k}):
            if a % 2 == 0:
                continue
            sets: Sets = []
            for s in "123":
                v = [f.get(f"{rd}-score{t:02d}-{s}") or f.get(f"{rd}-score{t}-{s}") or "" for t in (a, a + 1)]
                g = [re.match(r"\d+", re.sub(r"<sup>.*?</sup>|'|&nbsp;|\{\{.*?\}\}", "", x)) for x in v]
                if g[0] and g[1]:
                    sets.append((int(g[0].group()), int(g[1].group())))
            team = [linked(f.get(f"{rd}-team{t:02d}") or f.get(f"{rd}-team{t}") or "") for t in (a, a + 1)]
            won = (sum(x > y for x, y in sets), sum(y > x for x, y in sets))
            w = won[1] > won[0]
            sets = [(y, x) if w else (x, y) for x, y in sets]
            if completed(sets) and all(team):
                got[team[w], team[not w], tuple(sets)] = None
    return [(w, l, list(s)) for w, l, s in got]


FINAL = re.compile(r"\{\{flagicon\|[^}]*\}\}\s*([^<\n]+?)\s*(?:''')?\s*<br\s*/?>\s*(?:''')?\s*(\d[^\n]*)\n\|(?:[^|\n{\[]*\|)?\s*\{\{flagicon\|[^}]*\}\}\s*([^\n<]+?)\s*\n")


def finals(text: str) -> list[Listed]:
    """The singles finals in a quarter's list of Futures: a cell with the champion and the score, then a cell with one player."""
    got: list[Listed] = []
    for w, score, l in FINAL.findall(text):
        sets = [(int(x), int(y)) for x, y in re.findall(r"(\d+)[–-](\d+)", re.sub(r"<sup>.*?</sup>|\([^)]*\)|\{\{.*?\}\}|\[.*?\]", "", score))]
        if completed(sets):
            got.append((linked(w), linked(l), sets))
    return got


def games(score: str) -> Sets:
    return [(int(a), int(b)) for a, b in re.findall(r"(\d+)-(\d+)", re.sub(r"\(\d+\)|\[.*?\]", "", score))]


def judge(listed: Listed, matches: Iterable[Match]) -> str:
    """How the match files record a match listed on Wikipedia."""
    a, b, sets = words(listed[0]), words(listed[1]), listed[2]
    for winner, loser, score, _ in matches:
        if a & winner and b & loser:
            g = games(score)
            if g == sets:
                return AGREE
            return GAMES if len(g) == len(sets) and (g[0][0] < g[0][1]) == (sets[0][0] < sets[0][1]) else SETS
        if a & loser and b & winner:
            return WINNER
    return MISSING


def load(raw: Path, kind: str) -> dict[str, list[tuple[str, Match]]]:
    """Main-draw matches by tournament, each with its round."""
    names = [data.KINDS[kind].format(y) for y in YEARS]
    data.check(raw, names)
    out: dict[str, list[tuple[str, Match]]] = {}
    for n in names:
        d = pl.read_csv(raw / n, infer_schema=False).select("tourney_id", "round", "winner_name", "loser_name", "score", "tourney_date")
        for i, r, w, l, s, day in d.iter_rows():
            if w and l and s and ((r or "") == "QF" or not (r or "").startswith("Q")):
                out.setdefault(i, []).append((r or "", (words(w), words(l), s, day)))
    return out


def draws(listed: dict[str, list[Listed]], files: dict[str, list[tuple[str, Match]]]) -> dict[str, Any]:
    """Each tournament on Wikipedia is matched with the one in the files that shares the most results, at least half of them."""
    c: Counter[str] = Counter()
    found = 0
    for title, wiki in listed.items():
        year = int(title[:4])
        near = [[m for _, m in ms] for ms in files.values() if int(ms[0][1][3][:4]) in (year, year - 1)]
        verdicts = max(([judge(x, ms) for x in wiki] for ms in near), key=lambda v: v.count(AGREE), default=[])
        if wiki and verdicts.count(AGREE) >= 0.5 * len(wiki):
            found += 1
            c.update(verdicts)
    return {"tournaments": len(listed), "tournaments_found": found} | summary(c)


def futures(listed: dict[str, list[Listed]], files: dict[str, list[tuple[str, Match]]]) -> dict[str, Any]:
    """Each final on Wikipedia is matched with a final of the same two players within two months of the middle of the quarter."""
    last = [m for ms in files.values() if (m := next((m for r, m in ms if r == "F"), None))]
    order = (AGREE, GAMES, SETS, WINNER, MISSING)
    c: Counter[str] = Counter()
    for title, wiki in listed.items():
        year, (lo, hi) = int(title[:4]), next(v for k, v in QUARTERS.items() if k in title)
        if (year, lo) > LAST:
            continue
        near = [m for m in last if abs((int(m[3][:4]) - year) * 12 + int(m[3][4:6]) - (lo + hi) / 2) <= 2]
        c.update(min((judge(x, [m]) for m in near), key=order.index, default=MISSING) for x in wiki)
    return summary(c)


def summary(c: Counter[str]) -> dict[str, Any]:
    both = c.total() - c[MISSING]
    return {"listed": c.total(), "in_both": both, "counts": dict(sorted(c.items())), "agree_percent": 100 * c[AGREE] / both}


def main(argv: list[str]) -> None:
    if len(argv) != 2:
        raise SystemExit(__doc__)
    work, analysis = (Path(a) for a in argv)
    listed = pages()
    text = read(work / "wikipedia" / "revisions", [p["revision"] for p in listed])
    out: dict[str, Any] = {}
    for level, kind in (("tour", "tour"), ("chall", "qual_chall")):
        out[level] = draws({p["title"]: draw(re.split(r"==\s*Qualifying", text[p["revision"]])[0]) for p in listed if p["level"] == level}, load(work / "raw", kind))
    out["futures"] = futures({p["title"]: finals(text[p["revision"]]) for p in listed if p["level"] == "futures"}, load(work / "raw", "futures"))
    (analysis / "tennis_coaching_wikipedia.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for k, r in out.items():
        print(k, json.dumps(r))


if __name__ == "__main__":
    main(sys.argv[1:])
