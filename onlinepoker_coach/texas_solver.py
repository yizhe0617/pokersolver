from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .cards import combo_keys
from .models import BetSizes, GameState, SolverSettings


@dataclass(frozen=True)
class SolverRunResult:
    command_file: Path
    output_file: Path
    stdout: str
    stderr: str
    parsed: dict[str, Any] | None


class TexasSolverAdapter:
    def __init__(self, solver_path: Path, workdir: Path) -> None:
        self.solver_path = solver_path.resolve()
        self.workdir = workdir.resolve()

    def build_command_file(self, state: GameState) -> Path:
        self.workdir.mkdir(parents=True, exist_ok=True)
        command_file = self.workdir / f"{state.hand_id}_texassolver_input.txt"
        output_file = self.output_path(state)
        command_file.write_text(
            "\n".join(build_solver_commands(state, output_file)) + "\n",
            encoding="utf-8",
        )
        return command_file

    def output_path(self, state: GameState) -> Path:
        return self.workdir / f"{state.hand_id}_strategy.json"

    def solve(
        self,
        state: GameState,
        timeout_seconds: int = 3600,
        stream_logs: bool = False,
    ) -> SolverRunResult:
        if not self.solver_path.exists():
            raise FileNotFoundError(f"TexasSolver executable not found: {self.solver_path}")

        command_file = self.build_command_file(state)
        output_file = self.output_path(state)
        if stream_logs:
            completed = subprocess.run(
                [str(self.solver_path), "-i", str(command_file)],
                cwd=str(self.solver_path.parent),
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            stdout = ""
            stderr = ""
        else:
            completed = subprocess.run(
                [str(self.solver_path), "-i", str(command_file)],
                cwd=str(self.solver_path.parent),
                text=True,
                capture_output=True,
                timeout=timeout_seconds,
                check=False,
            )
            stdout = completed.stdout
            stderr = completed.stderr

        parsed = parse_solver_output(output_file, state.hero_cards) if output_file.exists() else None
        if completed.returncode != 0:
            raise RuntimeError(
                "TexasSolver failed with exit code "
                f"{completed.returncode}\nSTDOUT:\n{stdout}\nSTDERR:\n{stderr}"
            )

        return SolverRunResult(
            command_file=command_file,
            output_file=output_file,
            stdout=stdout,
            stderr=stderr,
            parsed=parsed,
        )


def build_solver_commands(state: GameState, output_file: Path) -> list[str]:
    settings = state.solver
    bet_sizes = state.bet_sizes
    commands = [
        f"set_pot {_fmt_num(state.pot)}",
        f"set_effective_stack {_fmt_num(state.effective_stack)}",
        f"set_board {','.join(state.board)}",
        f"set_range_ip {state.ranges.ip}",
        f"set_range_oop {state.ranges.oop}",
    ]
    commands.extend(_bet_size_commands(bet_sizes))
    commands.extend(
        [
            f"set_allin_threshold {_fmt_num(bet_sizes.allin_threshold)}",
            "build_tree",
            f"set_thread_num {settings.threads}",
            f"set_accuracy {_fmt_num(settings.accuracy)}",
            f"set_max_iteration {settings.max_iteration}",
            f"set_print_interval {settings.print_interval}",
            f"set_use_isomorphism {1 if settings.use_isomorphism else 0}",
            "start_solve",
            f"set_dump_rounds {settings.dump_rounds}",
            f"dump_result {output_file}",
        ]
    )
    return commands


def parse_solver_output(output_file: Path, hero_cards: list[str]) -> dict[str, Any]:
    raw = json.loads(output_file.read_text(encoding="utf-8"))
    root = _first_strategy_node(raw)
    if root is None:
        return {"raw_type": type(raw).__name__, "actions": [], "hero_strategy": None}

    actions = _extract_actions(root)
    strategy = _extract_strategy(root, hero_cards)
    recommendation = None
    if strategy and actions:
        best_index, best_frequency = max(enumerate(strategy), key=lambda item: item[1])
        recommendation = {
            "action": actions[best_index] if best_index < len(actions) else str(best_index),
            "frequency": best_frequency,
        }

    return {
        "actions": actions,
        "hero_strategy": strategy,
        "recommended_action": recommendation,
    }


def _bet_size_commands(bet_sizes: BetSizes) -> list[str]:
    commands: list[str] = []
    street_config = [
        ("flop", bet_sizes.flop_bet, bet_sizes.flop_raise),
        ("turn", bet_sizes.turn_bet, bet_sizes.turn_raise),
        ("river", bet_sizes.river_bet, bet_sizes.river_raise),
    ]
    for street, bets, raises in street_config:
        for role in ("oop", "ip"):
            commands.append(f"set_bet_sizes {role},{street},bet,{_join_ints(bets)}")
            commands.append(f"set_bet_sizes {role},{street},raise,{_join_ints(raises)}")
            commands.append(f"set_bet_sizes {role},{street},allin")
        if street == "river":
            commands.append(f"set_bet_sizes oop,river,donk,{_join_ints(bets)}")
    return commands


def _first_strategy_node(value: Any) -> dict[str, Any] | None:
    if isinstance(value, dict):
        if "actions" in value and "strategy" in value:
            return value
        for child in value.values():
            found = _first_strategy_node(child)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _first_strategy_node(child)
            if found is not None:
                return found
    return None


def _extract_actions(node: dict[str, Any]) -> list[str]:
    actions = node.get("actions", [])
    if isinstance(actions, dict):
        return [str(actions[key]) for key in sorted(actions, key=lambda item: int(item))]
    if isinstance(actions, list):
        return [str(action) for action in actions]
    return []


def _extract_strategy(node: dict[str, Any], hero_cards: list[str]) -> list[float] | None:
    strategy = node.get("strategy")
    if isinstance(strategy, dict) and isinstance(strategy.get("strategy"), dict):
        strategy = strategy["strategy"]
    if not isinstance(strategy, dict):
        return None

    for key in combo_keys(hero_cards):
        value = strategy.get(key)
        if isinstance(value, list):
            return [float(item) for item in value]
    return None


def _fmt_num(value: float) -> str:
    return f"{value:g}"


def _join_ints(values: list[int]) -> str:
    return ",".join(str(value) for value in values)
