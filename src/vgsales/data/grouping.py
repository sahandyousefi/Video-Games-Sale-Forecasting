"""Grouping keys that identify a title across platforms and its franchise.

The extract has one row per (title, console) pair, so a title released on
several platforms yields several rows with correlated targets. Splits use the
key returned by :func:`title_key` as a group label to keep these rows on one
side of every split.

:func:`franchise_key` maps the entries of a series, such as ``"Halo 2"``,
``"Halo 3: ODST"`` and ``"Halo: Reach"``, to one key. The extract has no
franchise column, so the key is derived from the title by rules: text in
brackets and everything after a subtitle separator (a colon, or a dash with
spaces on both sides) are removed, the rest is normalised as by
:func:`title_key`, and trailing edition suffixes (``"Remastered"``,
``"Deluxe"``, ``"Game of the Year Edition"``) and sequel numbering are
stripped. Numbering is an arabic number from 1 to 99 without a leading zero,
a release year from 1970 to 2039, a roman numeral up to 39, or a 2K year tag
such as ``"2K14"``, so ``"Final Fantasy X-2"`` and ``"FIFA 14"`` lose their
numbering while ``"Battlefield 1942"`` keeps it. The first word is never
removed.

The rules recover franchises whose entries share a main title. They miss
entries whose subtitle follows the main title without a separator
(``"Assassin's Creed IV Black Flag"``), and they merge unrelated titles
that share a main title.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np
import pandas as pd

_NON_ALNUM = re.compile(r"[\W_]+")
_BRACKETS = re.compile(r"\([^)]*\)|\[[^\]]*\]")
_SUBTITLE = re.compile(r"\s*(?::|\s[-\u2013\u2014]\s).*$", re.DOTALL)
_EDITION = re.compile(
    r"\s(?:(?:game of the year|[a-z0-9]+(?: s)?)\s)?edition$"
    r"|\s(?:remastered|remaster|hd|deluxe|goty|director s cut|directors cut)$"
)
_ROMAN = re.compile(r"(?=[ivx])x{0,3}(?:ix|iv|v?i{0,3})")
_YEAR_TAG = re.compile(r"2k\d{1,2}")


def _key(title: str) -> str:
    decomposed = unicodedata.normalize("NFKD", title)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return _NON_ALNUM.sub(" ", stripped.casefold()).strip()


def title_key(titles: pd.Series) -> pd.Series:
    """Return a normalised grouping key for each title.

    The key is case-folded, has diacritics removed and has every run of
    punctuation, underscores and whitespace replaced by a single space. Thus
    ``"Halo: Reach"`` and ``"HALO Reach"`` share a key, while edition
    suffixes such as ``"Remastered"`` are kept, because they usually denote a
    separate release.

    Parameters
    ----------
    titles : pandas.Series
        Title strings with ``NaN`` for missing values.

    Returns
    -------
    pandas.Series
        Object-dtype keys, ``NaN`` where the title is missing or has no
        alphanumeric characters.
    """
    out = titles.astype(object)
    present = out.notna()
    out[present] = [_key(str(t)) for t in out[present]]
    return out.where(present & out.ne(""), np.nan).rename("title_key")


def _is_numbering(token: str) -> bool:
    if _ROMAN.fullmatch(token) or _YEAR_TAG.fullmatch(token):
        return True
    if token.isdigit() and not token.startswith("0"):
        value = int(token)
        return value <= 99 or 1970 <= value <= 2039
    return False


def _franchise(title: str) -> str:
    fallback = _key(title)
    key = _key(_SUBTITLE.sub("", _BRACKETS.sub(" ", title))) or fallback
    previous = None
    while key != previous:
        previous = key
        tokens = _EDITION.sub("", key).split()
        while len(tokens) > 1 and _is_numbering(tokens[-1]):
            tokens.pop()
        key = " ".join(tokens)
    return key or fallback


def franchise_key(titles: pd.Series) -> pd.Series:
    """Return a key shared by the entries of a franchise.

    Parameters
    ----------
    titles : pandas.Series
        Title strings with ``NaN`` for missing values.

    Returns
    -------
    pandas.Series
        Object-dtype keys named ``franchise_key``, ``NaN`` where
        :func:`title_key` is missing. A title without subtitle, edition
        suffix or numbering keeps its title key.
    """
    out = titles.astype(object)
    present = out.notna()
    out[present] = [_franchise(str(t)) for t in out[present]]
    return out.where(present & out.ne(""), np.nan).rename("franchise_key")
