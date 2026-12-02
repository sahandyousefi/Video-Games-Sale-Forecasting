import pandas as pd
import pytest

from vgsales.data.platforms import (
    OTHER,
    PLATFORM_FAMILIES,
    PLATFORM_GENERATIONS,
    platform_family,
    platform_generation,
    with_platform_columns,
)
from vgsales.data.series import platform_family as series_platform_family
from vgsales.data.synthetic import PLATFORM_WINDOWS


def test_generations_follow_the_hardware_periods() -> None:
    consoles = pd.Series(
        ["PS2", " ps4 ", "X360", "NS", "PS5", "GBA", "PSN", "PC", None]
    )
    expected = ["gen6", "gen8", "gen7", "gen8", "gen9", "gen6", "gen7", OTHER, OTHER]
    result = platform_generation(consoles)
    assert result.tolist() == expected
    assert result.name == "platform_generation"


def test_every_console_has_one_generation_and_one_family() -> None:
    generations = [c for consoles in PLATFORM_GENERATIONS.values() for c in consoles]
    families = [c for consoles in PLATFORM_FAMILIES.values() for c in consoles]
    assert len(generations) == len(set(generations))
    assert len(families) == len(set(families))
    synthetic = pd.Series(sorted(PLATFORM_WINDOWS))
    labelled = platform_generation(synthetic)
    assert set(synthetic[labelled == OTHER]) == {"PC"}


def test_series_module_reuses_the_family_mapping() -> None:
    assert series_platform_family is platform_family
    families = platform_family(pd.Series(["PS3", "XOne", "3DS", "PC", "Mob"]))
    assert families.tolist() == ["playstation", "xbox", "nintendo", "pc", OTHER]


def test_derived_columns_are_added_only_when_absent() -> None:
    frame = pd.DataFrame({"console": ["PS4", "Wii"], "genre": ["Action", "Sports"]})
    assert with_platform_columns(frame, ["genre"]) is frame
    derived = with_platform_columns(frame, ["genre", "platform_generation"])
    assert derived["platform_generation"].tolist() == ["gen8", "gen7"]
    assert "platform_generation" not in frame.columns
    given = frame.assign(platform_family="custom")
    kept = with_platform_columns(given, ["platform_family"])
    assert kept["platform_family"].tolist() == ["custom", "custom"]
    with pytest.raises(ValueError, match="console"):
        with_platform_columns(frame.drop(columns="console"), ["platform_family"])
