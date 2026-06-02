from __future__ import annotations

RANKS = "23456789TJQKA"
SUITS = "cdhs"


def normalize_card(card: str) -> str:
    value = card.strip()
    if len(value) != 2:
        raise ValueError(f"Invalid card {card!r}; expected format like Ah or Td")

    rank = value[0].upper()
    suit = value[1].lower()
    if rank not in RANKS or suit not in SUITS:
        raise ValueError(f"Invalid card {card!r}; expected rank 2-A and suit c/d/h/s")
    return f"{rank}{suit}"


def normalize_cards(cards: list[str], expected_min: int, expected_max: int) -> list[str]:
    normalized = [normalize_card(card) for card in cards]
    if not expected_min <= len(normalized) <= expected_max:
        raise ValueError(
            f"Expected between {expected_min} and {expected_max} cards, got {len(normalized)}"
        )
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"Duplicate cards are not allowed: {cards!r}")
    return normalized


def combo_keys(cards: list[str]) -> set[str]:
    normalized = [normalize_card(card) for card in cards]
    if len(normalized) != 2:
        raise ValueError("A combo key requires exactly two cards")

    first, second = normalized
    variants = {
        f"{first}{second}",
        f"{second}{first}",
        f"{first.lower()}{second.lower()}",
        f"{second.lower()}{first.lower()}",
    }
    return variants
