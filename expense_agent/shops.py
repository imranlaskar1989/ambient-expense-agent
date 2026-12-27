"""Compares shop names the way a person would, in any language.

Capitals, spaces, commas and full stops are ignored. Hindi, Bengali and other
Indian-language names work too (an English-only comparison turns them into
empty text, so they could never match).
"""

from __future__ import annotations

import unicodedata

# Words that say nothing about WHICH shop it is.
_COMMON_WORDS: frozenset[str] = frozenset(
    {"the", "pvt", "ltd", "llp", "india", "inc", "store", "shop", "co"}
)
# One or two letters found inside a longer name prove nothing ("a" is inside "Taj").
_MIN_LETTERS_FOR_PARTIAL_MATCH = 3


def shop_words(name: str | None) -> list[str]:
    """Splits a shop name into simple lower-case words, dropping punctuation."""
    decomposed = unicodedata.normalize("NFKD", name or "")
    # Drop Latin accents only (Café -> Cafe). Indian vowel signs are kept.
    no_accents = "".join(ch for ch in decomposed if not "\u0300" <= ch <= "\u036f")
    folded = unicodedata.normalize("NFKC", no_accents).casefold()
    # Keep letters (L), vowel signs (M) and numbers (N); the rest becomes a space.
    return "".join(
        ch if unicodedata.category(ch)[0] in "LMN" else " " for ch in folded
    ).split()


def shops_match(claimed_shop: str, receipt_shop: str) -> bool:
    """Does the shop on the claim look like the shop printed on the receipt?"""
    claimed, printed = shop_words(claimed_shop), shop_words(receipt_shop)
    if not claimed or not printed:
        return False

    shorter, longer = sorted(("".join(claimed), "".join(printed)), key=len)
    if shorter == longer:
        return True
    if len(shorter) >= _MIN_LETTERS_FOR_PARTIAL_MATCH and shorter in longer:
        return True

    claimed_key = {w for w in claimed if len(w) >= 2 and w not in _COMMON_WORDS}
    printed_key = {w for w in printed if len(w) >= 2 and w not in _COMMON_WORDS}
    if not claimed_key or not printed_key:
        return False
    shared = claimed_key & printed_key
    return len(shared) / min(len(claimed_key), len(printed_key)) >= 0.5


def could_be_same_shop(first_shop: str | None, second_shop: str | None) -> bool:
    """For the "same bill sent twice" check, where a manager gets the last word.

    A blank name, added punctuation or a shortened name ("Cafe Coffee Day" and
    "Cafe Coffee Day, Agartala") must not hide a second copy of the same bill.
    """
    first, second = shop_words(first_shop), shop_words(second_shop)
    if not first or not second:
        return True
    if "".join(first) == "".join(second):
        return True
    return set(first) <= set(second) or set(second) <= set(first)
