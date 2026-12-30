# Replication package: Coaching and Comebacks: Evidence from a Rule Change in Men's Professional Tennis

## Overview

The package builds the sample and every table and figure of the paper from public match files. The match files are not included. The estimates behind the tables are in `results/estimates/`. The author used Claude Opus 5.6 (Anthropic) to assist with the analysis code.

## Data availability and provenance

The match files were compiled by Jeff Sackmann (Tennis Abstract) and are published under the license [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Put them in `data/raw/`. Each file is read only if its sha256 equals the one in `src/tenniscoaching/inputs.json`.

| Files | Content | Where to get them |
| --- | --- | --- |
| `atp_matches_1999.csv` to `atp_matches_2026.csv` | ATP Tour, main draws | [archived copy](https://github.com/Aneeshers/tennis-sackmann-archive), commit 83733587, folder `atp/` |
| `atp_matches_qual_chall_1999.csv` to `_2026.csv` | ATP Tour qualifying and ATP Challenger Tour | the same commit |
| `atp_matches_futures_1999.csv` to `_2026.csv` | ITF Futures | the same commit |

The dates of the rule changes are taken from the rule books of the ATP and the ITF, cited in the paper. They are set in `src/tenniscoaching/designs.py`.

Section 3.1 of the paper compares the match files with the English Wikipedia (text under CC BY-SA 4.0). `src/tenniscoaching/wikipedia_pages.csv` lists the 144 pages and the revision of each. The program downloads these revisions to `data/wikipedia/`, so this step needs an internet connection. The 60 tournaments at each of the two higher levels are a random sample.

## Computational requirements

Python 3.15 and [uv](https://docs.astral.sh/uv/); `uv.lock` fixes every package version, and `uv sync` installs them. Memory: 1.5 GB. Run times are from a two-core ARM server (Linux). No step uses random numbers.

## Description of programs

| Program | What it does | Output | Time |
| --- | --- | --- | --- |
| `replicate.py` | runs all steps below in order | | about 10 min |
| `tenniscoaching.sample` | from the match files to one row per completed match | `data/sample.parquet` | 6 s |
| `tenniscoaching.tables false` | the main regressions on earlier calendars | `results/estimates/tennis_coaching_errors.json` | about 4 min |
| `tenniscoaching.tables real` | the main regressions | `results/estimates/tennis_coaching_estimates.json` | 26 s |
| `tenniscoaching.checks` | Futures categories, early endings, other samples, the same players over time | `results/estimates/tennis_coaching_checks.json` | about 1 min |
| `tenniscoaching.local` | matches with one local player, with the host countries in `hosts.csv` | `results/estimates/tennis_coaching_local.json` | about 1.5 min |
| `tenniscoaching.reform` | the rule apart from the reform of the Challenger Tour | `results/estimates/tennis_coaching_reform.json` | about 2 min |
| `tenniscoaching.support` | weights, trends and the version with one Challenger draw | `results/estimates/tennis_coaching_support.json` | about 1.5 min |
| `tenniscoaching.wikipedia` | the results in the match files compared with Wikipedia | `results/estimates/tennis_coaching_wikipedia.json` | about 1 min |
| `tenniscoaching.exhibits` | tables and figures | `results/exhibits.md`, `results/fig/` | 4 s |

`data` checks the input files, `designs` holds the comparisons and dates, and `estimate` holds the regression with clustered standard errors.

## Instructions to replicators

1. Put the 84 match files in `data/raw/`.
2. Run the tests: `uv run pytest`
3. Run everything: `uv run python replicate.py`
4. To make the tables and figures from the saved estimates: `uv run python replicate.py --exhibits`

## List of tables and figures

All are written by `tenniscoaching.exhibits` to `results/exhibits.md` and `results/fig/`.

| Exhibit | Estimates from |
| --- | --- |
| Table 1, Figure 1 | the sample |
| Section 3.1, comparison with Wikipedia | `wikipedia` |
| Tables 2, 3, A.1, A.6, Figure 2 | `tables` |
| Table 4 | `reform`, `support` |
| Table A.2 | `tables`, `reform` |
| Table A.3 | `tables`, `support` |
| Table A.4 | `support` |
| Table A.5 | `reform` |
| Table A.7 | `local` |
| Table A.8 | `checks` |
| Table A.9 | `tables`, `checks` |

## License

MIT (`LICENSE`) for the code. The match files, and the estimates and figures derived from them, are under CC BY-NC-SA 4.0 with attribution to Jeff Sackmann / Tennis Abstract.
