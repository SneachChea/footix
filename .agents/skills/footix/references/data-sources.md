# footix data providers

## Competition keys

Providers are configured by human-readable keys defined in
`footix.data_io.utils_scrapper.MAPPING_COMPETITIONS` — for example
`"FRA Ligue 1"`, `"FRA Ligue 2"`, `"ENG Premier League"`,
`"ENG Championship"`, `"DEU Bundesliga 1"`, `"DEU Bundesliga 2"`,
`"ITA Serie A"`, `"ITA Serie B"`. The dict is the source of truth (it carries
each provider's slugs and codes); never hard-code a provider slug.

## football-data.co.uk — historical results

```python
from footix.data_io.footballdata import ScrapFootballData

dataset = ScrapFootballData(
    competition="FRA Ligue 1",
    season="2024-2025",        # "2024/2025" or the compact "2425" also work;
                               # a bare year like "2025" raises ValueError
    path="./data",             # CSV cached as "{competition}_{processed_season}.csv",
                               # e.g. "FRA Ligue 1_2425.csv"
    force_reload=False,        # True re-downloads even if the file exists
    mapping_teams=None,        # applied only at download time on the RAW site
                               # columns: a non-None value breaks a fresh
                               # download (KeyError) and cached loads skip it.
                               # Normalize names AFTER loading instead.
).get_fixtures()
```

- First call for a season downloads from football-data.co.uk (network needed);
  later calls load the cached CSV.
- Output columns are snake_case: `date`, `home_team`, `away_team`, `fthg`,
  `ftag`, `ftr`, a stable `match_id`, plus the site's odds columns.

## Understat — results, xG, forecasts and shots

```python
from footix.data_io.understat import ScrapUnderstat

scraper = ScrapUnderstat(competition="FRA Ligue 1", season="2024-2025", path="./data")
fixtures = scraper.get_fixtures()          # results, xG, forecasts
shots = scraper.get_shots(understat_id="17298")   # per-match shot data
```

Raises `FixtureDataNotFound` / `ShotDataNotFound` (subclasses of `RuntimeError`)
when the requested data is absent.

## Upcoming fixtures (network + credentials)

```python
import os

from footix.data_io.apifootball_com import ScrapAPIFootballCom
from footix.data_io.football_data_org import ScrapFootballDataOrg

fixtures_org = ScrapFootballDataOrg(
    competition="FRA Ligue 1",
    season="2024",
    api_token=os.environ["FOOTBALL_DATA_ORG_TOKEN"],   # from the environment
    path="./data",
    ttl=21600,                # cache lifetime in seconds
).get_fixtures()

fixtures_api = ScrapAPIFootballCom(
    competition="FRA Ligue 2",
    api_key=os.environ["APIFOOTBALL_KEY"],
    path="./data",
).get_fixtures()
```

- Both cache responses under `path` for `ttl` seconds; `force_reload=True`
  bypasses the cache.
- Responses add timezone-aware `kickoff`, `status`, `gameweek` and
  `source_fixture_id` columns.
- Credentials must come from the environment or configuration — never
  hard-code them, never print them.

## TeamNameResolver — calendar names to training names

Fixture calendars and historical datasets disagree on team names
(`"Paris Saint Germain"` vs `"PSG"`). Resolve before predicting. Below,
`train` is the quickstart's training frame and `fixtures` is any calendar
frame with `home_team`/`away_team` columns (e.g. the
`fixtures_org.get_fixtures()` output above):

```python
from pathlib import Path

from footix.utils.team_name_resolver import TeamNameResolver

resolver = TeamNameResolver(
    league="FRA Ligue 1",       # also accepts keys like "ligue_1"
    mapping_dir=Path("team_name_mappings"),   # directory with "<league>.yaml" files
    interactive=False,          # automation: raise instead of prompting
)
calendar_names = fixtures["home_team"].tolist() + fixtures["away_team"].tolist()
mapping = resolver.resolve(
    calendar_names=calendar_names,
    training_names=sorted(set(train["home_team"]) | set(train["away_team"])),
)   # -> dict calendar name -> training name
for column in ("home_team", "away_team"):
    fixtures[column] = fixtures[column].map(mapping)
```

- `mapping_dir` must be a `pathlib.Path` — a plain string raises `TypeError`.
  `mapping_dir=None` falls back to the package-relative default, which only
  exists in a checkout of the footix repo.

- Resolution order: static YAML map (case-insensitive) → exact
  case-insensitive match in training names → rapidfuzz `WRatio >= 90`
  auto-accept → `WRatio >= 70` interactive confirm (or
  `UnresolvedTeamNameError` when `interactive=False`).
- Confirmed mappings persist into `<mapping_dir>/<league>.yaml`, so the next
  run resolves silently. Put updated mapping files under version control
  only with the user's approval.
- Mapping YAMLs live in the footix repository under
  `data/team_name_mappings/` (`ligue_1`, `ligue_2`, `bundesliga_1`). They are
  **not shipped inside the pyfootix wheel**: when working in a project that
  installed pyfootix from PyPI, download the YAML(s) from the repo and pass
  `mapping_dir=`. Without them the resolver starts from an empty static map
  and relies on fuzzy matching.
