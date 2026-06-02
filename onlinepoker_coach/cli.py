from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .models import GameState
from .texas_solver import TexasSolverAdapter, build_solver_commands


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a local TexasSolver-backed poker coach spot.")
    parser.add_argument("game_state", type=Path, help="Path to GameState JSON")
    parser.add_argument("--solver", type=Path, help="Path to console_solver.exe")
    parser.add_argument("--workdir", type=Path, default=Path("solver_runs"))
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Capture TexasSolver logs instead of streaming them to the terminal",
    )
    parser.add_argument("--dry-run", action="store_true", help="Only print generated commands")
    args = parser.parse_args(argv)

    state = GameState.from_json(json.loads(args.game_state.read_text(encoding="utf-8")))

    if args.dry_run:
        output_file = args.workdir.resolve() / f"{state.hand_id}_strategy.json"
        payload: dict[str, Any] = {
            "hand_id": state.hand_id,
            "commands": build_solver_commands(state, output_file),
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if not args.solver:
        parser.error("--solver is required unless --dry-run is used")

    adapter = TexasSolverAdapter(args.solver, args.workdir)
    result = adapter.solve(
        state,
        timeout_seconds=args.timeout,
        stream_logs=not args.quiet,
    )
    payload = {
        "hand_id": state.hand_id,
        "command_file": str(result.command_file),
        "output_file": str(result.output_file),
        "advice": result.parsed,
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0
