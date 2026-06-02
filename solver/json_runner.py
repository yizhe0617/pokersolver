"""
solver/json_runner.py
GameState JSON(onlinepoker_coach 格式)→ 當前街道快速指令 → 求解。

與 onlinepoker_coach.texas_solver.build_solver_commands 不同:這裡只配置
「當前街道」的下注尺寸 → 樹只到當前街道(實測快很多;完整多街會慢到逾時)。
預設 thread_num=1(避開 TexasSolver 多執行緒在 Windows 的崩潰)。
"""

import os
import tempfile
from typing import Dict, Sequence

from solver.texas_solver import SolverResult


def build_current_street_commands(state: Dict,
                                  output_file: str,
                                  *,
                                  threads: int = 1,
                                  max_iteration: int = 30,
                                  accuracy: float = 0.5,
                                  bet_sizes: Sequence[int] = (50, 75),
                                  raise_sizes: Sequence[int] = (60,),
                                  use_isomorphism: int = 1) -> str:
    """由 GameState dict 產生「當前街道」求解指令字串。"""
    board = state["board"]
    street = state["street"]
    pot = max(1, round(float(state["pot"])))
    stack = max(1, round(float(state["effective_stack"])))
    oop = state["ranges"]["oop"]
    ip = state["ranges"]["ip"]

    bs = ",".join(str(x) for x in bet_sizes)
    rs = ",".join(str(x) for x in raise_sizes)

    lines = [
        f"set_pot {pot}",
        f"set_effective_stack {stack}",
        f"set_board {','.join(board)}",
        f"set_range_oop {oop}",
        f"set_range_ip {ip}",
    ]
    for role in ("oop", "ip"):
        lines.append(f"set_bet_sizes {role},{street},bet,{bs}")
        lines.append(f"set_bet_sizes {role},{street},raise,{rs}")
        if street == "river":
            lines.append(f"set_bet_sizes {role},{street},allin")
    lines += [
        "set_allin_threshold 1.0",
        "build_tree",
        f"set_thread_num {threads}",
        f"set_accuracy {accuracy}",
        f"set_max_iteration {max_iteration}",
        f"set_use_isomorphism {use_isomorphism}",
        "start_solve",
        "set_dump_rounds 2",
        f"dump_result {str(output_file).replace(chr(92), '/')}",
    ]
    return "\n".join(lines)


def solve_state(state: Dict, runner, *, workdir: str = None, **kwargs) -> SolverResult:
    """
    用給定的 runner(TexasSolverRunner 或 PersistentSolverRunner)求解一個
    GameState dict,回傳 SolverResult。
    """
    workdir = workdir or tempfile.gettempdir()
    os.makedirs(workdir, exist_ok=True)
    out = os.path.join(workdir, f"strat_{state.get('hand_id', 'auto')}.json").replace("\\", "/")
    commands = build_current_street_commands(state, out, **kwargs)
    return runner.solve_sync(commands, output_file=out, hero_cards=state.get("hero_cards"))
