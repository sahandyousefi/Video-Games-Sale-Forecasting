import numpy as np
import pandas as pd
import pytest

from vgsales.data.grouping import franchise_key, title_key


def test_case_punctuation_and_whitespace_are_ignored() -> None:
    keys = title_key(pd.Series(["Halo: Reach", "HALO   Reach", "halo_reach "]))
    assert keys.nunique() == 1
    assert keys[0] == "halo reach"


def test_diacritics_are_removed() -> None:
    keys = title_key(pd.Series(["Pokémon Red", "Pokemon Red"]))
    assert keys[0] == keys[1] == "pokemon red"


def test_edition_suffixes_are_kept() -> None:
    keys = title_key(pd.Series(["The Last of Us", "The Last of Us Remastered"]))
    assert keys[0] != keys[1]


def test_missing_and_symbol_only_titles_are_missing() -> None:
    keys = title_key(pd.Series([np.nan, "!!!", "Tetris"]))
    assert keys.isna().tolist() == [True, True, False]
    assert keys.name == "title_key"


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("Halo 2", "halo"),
        ("Halo 3: ODST", "halo"),
        ("Halo: Reach", "halo"),
        ("Grand Theft Auto V", "grand theft auto"),
        ("Final Fantasy X-2", "final fantasy"),
        ("FIFA 14", "fifa"),
        ("Madden NFL 2005", "madden nfl"),
        ("NBA 2K14", "nba"),
        ("Mario Kart 8 Deluxe", "mario kart"),
        ("Fallout 3 Game of the Year Edition", "fallout"),
        ("Skyrim (Special Edition)", "skyrim"),
        ("Star Wars - Battlefront", "star wars"),
        ("Left 4 Dead 2", "left 4 dead"),
        ("Pokémon: Let's Go, Pikachu!", "pokemon"),
    ],
)
def test_franchise_key_strips_subtitles_editions_and_numbering(
    title: str, expected: str
) -> None:
    assert franchise_key(pd.Series([title]))[0] == expected


@pytest.mark.parametrize(
    "title",
    ["Battlefield 1942", "Title 0001", "Tetris", "1942", "X"],
)
def test_franchise_key_keeps_titles_without_numbering(title: str) -> None:
    assert franchise_key(pd.Series([title]))[0] == title_key(pd.Series([title]))[0]


def test_franchise_key_handles_missing_titles() -> None:
    keys = franchise_key(pd.Series([np.nan, "!!!", "Halo 2"], index=[3, 5, 7]))
    assert keys.isna().tolist() == [True, True, False]
    assert keys.index.tolist() == [3, 5, 7]
    assert keys.name == "franchise_key"
