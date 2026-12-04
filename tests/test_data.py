from pathlib import Path

import pandas as pd
import pytest

from footix.data_io.footballdata import ScrapFootballData, _process_season


def test_football_data_normalizes_xg_from_cache(tmp_path: Path) -> None:
    (tmp_path / "FRA Ligue 1_2627.csv").write_text(
        "Date,HomeTeam,AwayTeam,HxG,AxG\n"
        "27/11/2026,Brest,Paris FC,0,1.96\n"
        "28/11/2026,Angers,Lens,,1.69\n",
        encoding="utf-8",
    )
    scraper = ScrapFootballData("FRA Ligue 1", "2026/2027", str(tmp_path))

    fixtures = scraper.get_fixtures()
    assert fixtures.loc[0, "fthxg"] == 0
    assert fixtures.loc[0, "ftaxg"] == 1.96
    assert pd.isna(fixtures.loc[1, "fthxg"])
    assert scraper.has_xg()


@pytest.mark.parametrize(
    ("header", "values"),
    [("", ""), (",HxG,AxG", ",,"), (",HxG,AxG", ",1.2,\n28/11/2026,Lens,Brest,,0.8")],
)
def test_football_data_without_complete_xg_pair(tmp_path: Path, header: str, values: str) -> None:
    (tmp_path / "FRA Ligue 1_2526.csv").write_text(
        f"Date,HomeTeam,AwayTeam{header}\n27/11/2025,Brest,Paris FC{values}\n",
        encoding="utf-8",
    )
    scraper = ScrapFootballData("FRA Ligue 1", "2025/2026", str(tmp_path))

    assert not scraper.has_xg()
    if not header:
        assert {"fthxg", "ftaxg"}.isdisjoint(scraper.get_fixtures().columns)


def test_process_season():
    assert _process_season("2020/2021") == "2021"
    assert _process_season("2020-2021") == "2021"
    assert _process_season("2024/2025") == "2425"
    assert _process_season("2024-2025") == "2425"
    assert _process_season("2021") == "2021"  # Already in correct format

    try:
        _process_season("2020/2022")
    except ValueError as e:
        assert str(e) == "Years must be consecutive"

    try:
        _process_season("2020-2022")
    except ValueError as e:
        assert str(e) == "Years must be consecutive"
