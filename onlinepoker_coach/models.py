from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from .cards import normalize_cards

Role = Literal["oop", "ip"]


@dataclass(frozen=True)
class Ranges:
    oop: str
    ip: str

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Ranges":
        try:
            oop = data["oop"]
            ip = data["ip"]
        except KeyError as exc:
            raise ValueError("ranges.oop and ranges.ip are required") from exc
        return cls(oop=str(oop), ip=str(ip))


@dataclass(frozen=True)
class BetSizes:
    flop_bet: list[int] = field(default_factory=lambda: [50])
    flop_raise: list[int] = field(default_factory=lambda: [75])
    turn_bet: list[int] = field(default_factory=lambda: [75])
    turn_raise: list[int] = field(default_factory=lambda: [75])
    river_bet: list[int] = field(default_factory=lambda: [75])
    river_raise: list[int] = field(default_factory=lambda: [75])
    allin_threshold: float = 0.67

    @classmethod
    def from_json(cls, data: dict[str, Any] | None) -> "BetSizes":
        if not data:
            return cls()
        return cls(
            flop_bet=_int_list(data.get("flop_bet", [50])),
            flop_raise=_int_list(data.get("flop_raise", [75])),
            turn_bet=_int_list(data.get("turn_bet", [75])),
            turn_raise=_int_list(data.get("turn_raise", [75])),
            river_bet=_int_list(data.get("river_bet", [75])),
            river_raise=_int_list(data.get("river_raise", [75])),
            allin_threshold=float(data.get("allin_threshold", 0.67)),
        )


@dataclass(frozen=True)
class SolverSettings:
    threads: int = 4
    accuracy: float = 0.5
    max_iteration: int = 200
    print_interval: int = 25
    dump_rounds: int = 2
    use_isomorphism: bool = True

    @classmethod
    def from_json(cls, data: dict[str, Any] | None) -> "SolverSettings":
        if not data:
            return cls()
        return cls(
            threads=int(data.get("threads", 4)),
            accuracy=float(data.get("accuracy", 0.5)),
            max_iteration=int(data.get("max_iteration", 200)),
            print_interval=int(data.get("print_interval", 25)),
            dump_rounds=int(data.get("dump_rounds", 2)),
            use_isomorphism=bool(data.get("use_isomorphism", True)),
        )


@dataclass(frozen=True)
class GameState:
    hand_id: str
    street: Literal["flop", "turn", "river"]
    hero_role: Role
    hero_cards: list[str]
    board: list[str]
    pot: float
    effective_stack: float
    ranges: Ranges
    bet_sizes: BetSizes = field(default_factory=BetSizes)
    solver: SolverSettings = field(default_factory=SolverSettings)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "GameState":
        hero_role = str(data.get("hero_role", "")).lower()
        if hero_role not in {"oop", "ip"}:
            raise ValueError("hero_role must be either 'oop' or 'ip'")

        street = str(data.get("street", "")).lower()
        if street not in {"flop", "turn", "river"}:
            raise ValueError("street must be flop, turn, or river")

        return cls(
            hand_id=str(data.get("hand_id", "local")),
            street=street,  # type: ignore[arg-type]
            hero_role=hero_role,  # type: ignore[arg-type]
            hero_cards=normalize_cards(list(data["hero_cards"]), 2, 2),
            board=normalize_cards(list(data["board"]), 3, 5),
            pot=float(data["pot"]),
            effective_stack=float(data["effective_stack"]),
            ranges=Ranges.from_json(dict(data["ranges"])),
            bet_sizes=BetSizes.from_json(data.get("bet_sizes")),
            solver=SolverSettings.from_json(data.get("solver")),
        )


def _int_list(value: Any) -> list[int]:
    if isinstance(value, (int, float, str)):
        value = [value]
    return [int(item) for item in value]
