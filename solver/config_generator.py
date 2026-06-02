"""
solver/config_generator.py
根據牌局狀態產生 TexasSolver 的輸入設定

TexasSolver v0.2.0 console 模式命令格式（參考 commandline_sample_input.txt）：
  set_pot <pot_size>
  set_effective_stack <stack>
  set_board <c1,c2,c3[,c4,c5]>      # 逗號分隔，無空格
  set_range_ip <range_string>
  set_range_oop <range_string>
  set_bet_sizes oop,flop,bet,50      # 50 = 50% pot
  set_bet_sizes oop,flop,raise,60
  ...（各街道各行動分別設定）
  set_allin_threshold 1.0
  build_tree
  set_thread_num 4
  set_accuracy 0.5
  set_max_iteration 200
  set_print_interval 10
  set_use_isomorphism 1
  start_solve
  set_dump_rounds 2
  dump_result <output_file>.json

參考：https://github.com/bupticybee/TexasSolver
"""

from typing import List, Optional, Tuple
from pathlib import Path
import tempfile

from game_state.state_manager import GameState, Street
from utils.poker_utils import is_in_position, hand_notation
from utils.logger import logger

# ──────────────────────────────
# GTO 預設 Range（簡化版）
# ──────────────────────────────

DEFAULT_RANGES = {
    "BTN": "AA,KK,QQ,JJ,TT,99,88,77,66,55,44,33,22,AKs,AQs,AJs,ATs,A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,KQs,KJs,KTs,K9s,K8s,QJs,QTs,Q9s,JTs,J9s,T9s,98s,87s,76s,65s,54s,AKo,AQo,AJo,ATo,KQo,KJo,QJo",
    "CO":  "AA,KK,QQ,JJ,TT,99,88,77,66,55,44,AKs,AQs,AJs,ATs,A9s,A8s,A7s,A6s,A5s,A4s,A3s,KQs,KJs,KTs,K9s,QJs,QTs,Q9s,JTs,J9s,T9s,98s,87s,76s,AKo,AQo,AJo,ATo,KQo,KJo,QJo",
    "HJ":  "AA,KK,QQ,JJ,TT,99,88,77,66,55,AKs,AQs,AJs,ATs,A9s,A8s,A5s,KQs,KJs,KTs,QJs,QTs,JTs,T9s,98s,AKo,AQo,AJo,KQo",
    "UTG": "AA,KK,QQ,JJ,TT,99,88,77,AKs,AQs,AJs,ATs,A9s,KQs,KJs,QJs,JTs,AKo,AQo,KQo",
    "SB":  "AA,KK,QQ,JJ,TT,99,88,77,66,55,AKs,AQs,AJs,ATs,A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,KQs,KJs,KTs,QJs,QTs,JTs,T9s,98s,87s,AKo,AQo,AJo,KQo,KJo",
    "BB":  "AA,KK,QQ,JJ,TT,99,88,77,66,55,44,33,22,AKs,AQs,AJs,ATs,A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,KQs,KJs,KTs,K9s,K8s,QJs,QTs,Q9s,JTs,J9s,T9s,98s,87s,76s,65s,54s,AKo,AQo,AJo,ATo,KQo,KJo,QJo",
    "random": "random",
}

# 預設下注尺寸（相對底池的 %）
DEFAULT_BET_SIZES   = [50, 75, 100]   # 50% / 75% / 100% pot
DEFAULT_RAISE_SIZES = [60, 100, 200]  # 60% / 100% / 200% pot


class SolverConfigGenerator:
    """
    根據 GameState 產生正確的 TexasSolver v0.2.0 命令序列
    """

    def __init__(self,
                 bet_sizes: List[int] = None,
                 raise_sizes: List[int] = None,
                 accuracy: float = 0.5,
                 max_iterations: int = 200,
                 thread_num: int = 1,
                 allin_threshold: float = 1.0,
                 current_street_only: bool = True):
        self.bet_sizes    = bet_sizes    or DEFAULT_BET_SIZES
        self.raise_sizes  = raise_sizes  or DEFAULT_RAISE_SIZES
        self.accuracy     = accuracy
        self.max_iterations = max_iterations
        self.thread_num   = thread_num
        self.allin_threshold = allin_threshold
        self.current_street_only = current_street_only

    def generate_commands(self, state: GameState,
                          output_path: str = None) -> Optional[Tuple[str, str]]:
        """
        產生完整的 solver 命令字串（完全對齊 toy_parameters.txt 格式）
        回傳: (命令字串, 輸出JSON路徑) tuple，或 None（資訊不足）
        """
        if not state.is_ready_for_solver():
            logger.warning("GameState 資訊不足，無法產生 solver 設定")
            return None

        hero_cards = state.get_hero_cards()
        board = state.board
        pot_bb   = max(1, round(state.pot / state.big_blind))
        eff_bb   = max(1, round(state.get_effective_stack() / state.big_blind))

        # 判斷 OOP/IP
        villain_positions = state.get_villain_positions()
        if not villain_positions:
            logger.warning("無對手資訊，無法求解")
            return None

        villain_pos  = villain_positions[0]
        hero_is_ip   = is_in_position(state.hero_position, villain_pos)
        oop_pos      = villain_pos if hero_is_ip else state.hero_position
        ip_pos       = state.hero_position if hero_is_ip else villain_pos

        oop_range = self._get_range(oop_pos, hero_cards if not hero_is_ip else None)
        ip_range  = self._get_range(ip_pos,  hero_cards if hero_is_ip  else None)

        # 決定街道
        street = state.street.value
        if self.current_street_only:
            streets_to_configure = [street] if street in ("flop", "turn", "river") else ["flop", "turn", "river"]
        else:
            streets_to_configure = self._get_streets_to_configure(street)

        # 輸出路徑
        if output_path is None:
            tmp = tempfile.NamedTemporaryFile(suffix='.json', delete=False)
            output_path = tmp.name.replace("\\", "/")
            tmp.close()

        lines = []

        # ── 基本設定（整數格式）──
        lines.append(f"set_pot {pot_bb}")
        lines.append(f"set_effective_stack {eff_bb}")

        # ── 公牌（逗號分隔）──
        if board:
            board_str = ",".join(board)
            lines.append(f"set_board {board_str}")

        # ── Range ──
        lines.append(f"set_range_oop {oop_range}")
        lines.append(f"set_range_ip {ip_range}")

        # ── 下注尺寸（對當前街道使用完整尺寸，未來街道使用單一尺寸簡化樹）──
        for s in streets_to_configure:
            if s == street:
                s_bet   = ",".join(str(x) for x in self.bet_sizes[:2])    # e.g. "50,75"
                s_raise = ",".join(str(x) for x in self.raise_sizes[:2])  # e.g. "60,100"
            else:
                s_bet   = str(self.bet_sizes[0]) if self.bet_sizes else "50"
                s_raise = str(self.raise_sizes[0]) if self.raise_sizes else "60"

            # OOP bet / raise / allin
            lines.append(f"set_bet_sizes oop,{s},bet,{s_bet}")
            lines.append(f"set_bet_sizes oop,{s},raise,{s_raise}")
            if s == "river":
                lines.append(f"set_bet_sizes oop,{s},allin")
            # IP bet / raise / allin
            lines.append(f"set_bet_sizes ip,{s},bet,{s_bet}")
            lines.append(f"set_bet_sizes ip,{s},raise,{s_raise}")
            if s == "river":
                lines.append(f"set_bet_sizes ip,{s},allin")
            # donk：只有 turn 和 river 的 OOP
            if s in ("turn", "river"):
                lines.append(f"set_bet_sizes oop,{s},donk,50")

        lines.append(f"set_allin_threshold {self.allin_threshold}")
        lines.append("build_tree")
        lines.append(f"set_thread_num {self.thread_num}")
        lines.append(f"set_accuracy {self.accuracy}")
        lines.append(f"set_max_iteration {self.max_iterations}")
        lines.append("set_use_isomorphism 1")
        lines.append("start_solve")
        lines.append("set_dump_rounds 2")
        lines.append(f"dump_result {output_path}")

        commands = "\n".join(lines)
        logger.debug(f"產生 solver 命令:\n{commands}")
        return commands, output_path


    @staticmethod
    def _get_streets_to_configure(current_street: str) -> List[str]:
        all_streets = ["flop", "turn", "river"]
        if current_street == "preflop":
            return all_streets
        idx = all_streets.index(current_street) if current_street in all_streets else 0
        return all_streets[idx:]

    def _get_range(self, position: str, hero_cards: Optional[List[str]]) -> str:
        """
        取得位置的 range 字串。
        TexasSolver 只接受標準手牌符號（AA, AKs, AKo），
        不接受具體 combo（AsKh）。
        當英雄手牌已知時，將其轉為手牌符號並在 range 中標記 weight=1，
        其餘手牌也使用位置預設 range（確保 solver 能正常建樹）。
        """
        base_pos = self._normalize_position(position)
        base_range = DEFAULT_RANGES.get(base_pos, DEFAULT_RANGES["random"])

        if hero_cards and len(hero_cards) == 2:
            try:
                # 轉換具體牌為手牌符號: ['As','Kh'] -> 'AKo'
                notation = hand_notation(hero_cards[0], hero_cards[1])
                logger.debug(f"英雄手牌 {hero_cards} -> range 符號: {notation}")
                # 在 base_range 中找到對應符號並設 weight=1
                # （若不在 range 中則附加）
                tokens = base_range.split(",")
                new_tokens = []
                found = False
                for tok in tokens:
                    hand = tok.split(":")[0]
                    if hand == notation:
                        new_tokens.append(f"{notation}:1")
                        found = True
                    else:
                        new_tokens.append(tok)
                if not found:
                    new_tokens.append(f"{notation}:1")
                return ",".join(new_tokens)
            except Exception as e:
                logger.warning(f"手牌符號轉換失敗 {hero_cards}: {e}，使用預設 range")

        return base_range

    @staticmethod
    def _normalize_position(pos: str) -> str:
        """將位置名稱標準化"""
        mapping = {
            "UTG+1": "UTG", "UTG+2": "HJ",
            "LJ": "HJ", "MP": "HJ",
            "EP": "UTG",
        }
        return mapping.get(pos, pos)

    @staticmethod
    def _format_bet_sizes(sizes: List[float]) -> str:
        """將下注尺寸列表轉為 solver 格式: [0.33,0.75,1.0]"""
        return "[" + ",".join(str(s) for s in sizes) + "]"

    def save_commands_to_file(self, commands: str) -> str:
        """將命令儲存到臨時檔案，回傳檔案路徑"""
        tmp = tempfile.NamedTemporaryFile(
            mode='w', suffix='.txt', delete=False, encoding='utf-8'
        )
        tmp.write(commands)
        tmp.close()
        return tmp.name
