"""Platform taxonomies derived from VGChartz console codes.

Two groupings of consoles are used. Manufacturer families
(:data:`PLATFORM_FAMILIES`) span console generations, so that a monthly
series of PlayStation releases continues from the PS2 to the PS5
(:mod:`vgsales.data.series`). Console generations
(:data:`PLATFORM_GENERATIONS`) follow the usual industry periodisation of
home and handheld hardware, from the second generation (Atari 2600) to the
ninth (PS5, Xbox Series); digital storefronts tied to one console, such as
PSN, Xbox Live Arcade and WiiWare, take the generation of that console. A
generation groups titles released into comparable installed bases and
distribution channels, and serves as a taxonomy for group-wise interval
calibration (:mod:`vgsales.models.mondrian`). PC and other open platforms
belong to no generation.

Matching ignores case and surrounding whitespace. Unlisted or missing
consoles map to :data:`OTHER`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Final

import pandas as pd

PLATFORM_FAMILY: Final = "platform_family"
PLATFORM_GENERATION: Final = "platform_generation"
OTHER: Final = "other"
OTHER_FAMILY: Final = OTHER

PLATFORM_FAMILIES: Final[dict[str, tuple[str, ...]]] = {
    "playstation": ("PS", "PS2", "PS3", "PS4", "PS5", "PSP", "PSV", "PSN"),
    "xbox": ("XB", "X360", "XOne", "XS", "XBL"),
    "nintendo": (
        "NES",
        "SNES",
        "N64",
        "GC",
        "Wii",
        "WiiU",
        "NS",
        "GB",
        "GBC",
        "GBA",
        "DS",
        "DSi",
        "DSiW",
        "3DS",
        "VB",
    ),
    "sega": ("SG", "MS", "GEN", "SCD", "32X", "SAT", "DC", "GG"),
    "pc": ("PC", "OSX", "Linux"),
}

PLATFORM_GENERATIONS: Final[dict[str, tuple[str, ...]]] = {
    "gen2": ("2600",),
    "gen3": ("NES", "MS", "7800"),
    "gen4": ("SNES", "GEN", "SCD", "32X", "TG16", "NG", "GB", "GG"),
    "gen5": ("PS", "N64", "SAT", "3DO", "GBC", "VB", "WS"),
    "gen6": ("PS2", "XB", "GC", "DC", "GBA"),
    "gen7": ("PS3", "X360", "Wii", "DS", "DSi", "DSiW", "PSP", "PSN", "XBL", "WW"),
    "gen8": ("PS4", "XOne", "WiiU", "NS", "3DS", "PSV"),
    "gen9": ("PS5", "XS"),
}

DERIVED_COLUMNS: Final = (PLATFORM_FAMILY, PLATFORM_GENERATION)


def _lookup(groups: dict[str, tuple[str, ...]]) -> dict[str, str]:
    return {
        console.lower(): name
        for name, consoles in groups.items()
        for console in consoles
    }


_FAMILY_OF: Final = _lookup(PLATFORM_FAMILIES)
_GENERATION_OF: Final = _lookup(PLATFORM_GENERATIONS)


def _map(console: pd.Series, lookup: dict[str, str], name: str) -> pd.Series:
    keys = console.astype(object).where(console.notna(), "").astype(str)
    mapped = keys.str.strip().str.lower().map(lookup)
    return mapped.fillna(OTHER).astype(object).rename(name)


def platform_family(console: pd.Series) -> pd.Series:
    """Map console codes to manufacturer families.

    Parameters
    ----------
    console : pandas.Series
        VGChartz console codes such as ``"PS4"`` or ``"X360"``.

    Returns
    -------
    pandas.Series
        Family names from :data:`PLATFORM_FAMILIES`, and :data:`OTHER` for
        unlisted or missing consoles.
    """
    return _map(console, _FAMILY_OF, PLATFORM_FAMILY)


def platform_generation(console: pd.Series) -> pd.Series:
    """Map console codes to console generations.

    Parameters
    ----------
    console : pandas.Series
        VGChartz console codes such as ``"PS4"`` or ``"X360"``.

    Returns
    -------
    pandas.Series
        Generation labels from :data:`PLATFORM_GENERATIONS` (``"gen2"`` to
        ``"gen9"``), and :data:`OTHER` for PC, unlisted or missing consoles.
    """
    return _map(console, _GENERATION_OF, PLATFORM_GENERATION)


_DERIVATIONS: Final = {
    PLATFORM_FAMILY: platform_family,
    PLATFORM_GENERATION: platform_generation,
}


def with_platform_columns(frame: pd.DataFrame, columns: Iterable[str]) -> pd.DataFrame:
    """Add the derived platform columns among ``columns`` that ``frame`` lacks.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows with a ``console`` column when a derived column is requested.
    columns : iterable of str
        Requested columns; names in :data:`DERIVED_COLUMNS` are derived from
        ``console``, other names are left to the caller.

    Returns
    -------
    pandas.DataFrame
        ``frame`` itself when nothing is added, otherwise a copy with the
        added columns.

    Raises
    ------
    ValueError
        If a derived column is requested and ``frame`` has no ``console``.
    """
    missing = [c for c in columns if c in _DERIVATIONS and c not in frame.columns]
    if not missing:
        return frame
    if "console" not in frame.columns:
        raise ValueError(f"deriving {missing} needs a 'console' column")
    return frame.assign(**{c: _DERIVATIONS[c](frame["console"]) for c in missing})
