"""
game_state/state_manager.py
牌局狀態機 — 追蹤整手牌的完整狀態

狀態包含：
- 玩家手牌、位置
- 公牌
- 底池、籌碼
- 各街道的行動序列
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict
from enum import Enum
import time

from utils.poker_utils import get_street, get_position_name, STREETS
from utils.logger import logger


class Street(Enum):
    PREFLOP = "preflop"
    FLOP    = "flop"
    TURN    = "turn"
    RIVER   = "river"
    SHOWDOWN = "showdown"


class ActionType(Enum):
    FOLD  = "fold"
    CHECK = "check"
    CALL  = "call"
    BET   = "bet"
    RAISE = "raise"


@dataclass
class Action:
    player: str          # 'hero' or position name
    action: ActionType
    amount: float = 0.0
    timestamp: float = field(default_factory=time.time)

    def to_solver_str(self) -> str:
        """轉換為 TexasSolver 格式的行動字串"""
        if self.action in (ActionType.FOLD, ActionType.CHECK):
            return self.action.value
        elif self.action == ActionType.CALL:
            return f"call:{self.amount:.0f}"
        elif self.action in (ActionType.BET, ActionType.RAISE):
            return f"raise:{self.amount:.0f}"
        return self.action.value


@dataclass
class PlayerState:
    position: str        # 'BTN', 'BB', etc.
    stack: float         # 目前籌碼
    is_hero: bool = False
    is_active: bool = True   # 未棄牌
    hole_cards: List[str] = field(default_factory=list)  # 只有 hero 有

    def __repr__(self):
        cards = f" {self.hole_cards}" if self.hole_cards else ""
        return f"Player({self.position}{cards}, stack={self.stack:.0f})"


class GameState:
    """
    整手牌的狀態機
    由外部模組（screen_capture / 手動輸入）更新狀態
    """

    def __init__(self, big_blind: float = 1.0, total_players: int = 6):
        self.big_blind = big_blind
        self.total_players = total_players
        self.reset()

    def reset(self):
        """開始新的一手牌"""
        self.hand_id = int(time.time())
        self.street = Street.PREFLOP
        self.board: List[str] = []             # 公牌
        self.pot: float = 0.0                  # 底池
        self.current_bet: float = 0.0          # 當前最大下注
        self.players: Dict[str, PlayerState] = {}
        self.hero_position: str = ""
        self.dealer_position: str = ""
        self.actions: Dict[str, List[Action]] = {s: [] for s in STREETS}
        self.is_complete: bool = False
        logger.info(f"新手牌開始 (ID: {self.hand_id})")

    # ──────────────────────────────
    # 狀態更新方法
    # ──────────────────────────────

    def set_hero_cards(self, cards: List[str]):
        """設定英雄手牌"""
        if len(cards) != 2:
            logger.warning(f"手牌數量錯誤: {cards}")
            return
        if self.hero_position and self.hero_position in self.players:
            self.players[self.hero_position].hole_cards = cards
        self._hero_cards = cards
        logger.info(f"英雄手牌: {cards}")

    def set_board(self, cards: List[str]):
        """更新公牌"""
        valid = [c for c in cards if c is not None]
        if valid != self.board:
            self.board = valid
            new_street = Street(get_street(valid))
            if new_street != self.street:
                logger.info(f"街道更新: {self.street.value} → {new_street.value}，公牌: {valid}")
                self.street = new_street

    def set_pot(self, amount: float):
        if amount > 0:
            self.pot = amount

    def set_stacks(self, stacks: Dict[str, float]):
        """更新玩家籌碼 {'BTN': 150.0, 'BB': 98.0, ...}"""
        for pos, stack in stacks.items():
            if pos in self.players:
                self.players[pos].stack = stack

    def add_player(self, position: str, stack: float, is_hero: bool = False):
        """加入玩家"""
        self.players[position] = PlayerState(
            position=position, stack=stack, is_hero=is_hero
        )
        if is_hero:
            self.hero_position = position

    def add_action(self, player: str, action: ActionType, amount: float = 0.0):
        """記錄一個行動"""
        act = Action(player=player, action=action, amount=amount)
        street_key = self.street.value
        self.actions[street_key].append(act)
        logger.info(f"行動記錄 [{street_key}] {player}: {action.value} {amount or ''}")

        # 更新底池
        if action in (ActionType.BET, ActionType.RAISE, ActionType.CALL):
            self.pot += amount
        if action == ActionType.FOLD:
            if player in self.players:
                self.players[player].is_active = False

    # ──────────────────────────────
    # 查詢方法
    # ──────────────────────────────

    def get_hero_cards(self) -> List[str]:
        if hasattr(self, '_hero_cards'):
            return self._hero_cards
        if self.hero_position in self.players:
            return self.players[self.hero_position].hole_cards
        return []

    def get_hero_stack(self) -> float:
        if self.hero_position in self.players:
            return self.players[self.hero_position].stack
        return 0.0

    def get_active_players(self) -> List[PlayerState]:
        return [p for p in self.players.values() if p.is_active]

    def get_villain_positions(self) -> List[str]:
        return [
            pos for pos, p in self.players.items()
            if p.is_active and pos != self.hero_position
        ]

    def get_effective_stack(self) -> float:
        """有效籌碼（英雄 vs 最短的對手）"""
        hero_stack = self.get_hero_stack()
        villain_stacks = [
            p.stack for p in self.players.values()
            if p.is_active and not p.is_hero
        ]
        if not villain_stacks:
            return hero_stack
        return min(hero_stack, min(villain_stacks))

    def get_street_actions(self, street: str = None) -> List[Action]:
        """取得指定街道的行動（預設當前街道）"""
        s = street or self.street.value
        return self.actions.get(s, [])

    def to_summary_dict(self) -> dict:
        """轉為摘要字典（用於顯示和日誌）"""
        hero_cards = self.get_hero_cards()
        return {
            "hand_id": self.hand_id,
            "street": self.street.value,
            "hero_position": self.hero_position,
            "hero_cards": hero_cards,
            "board": self.board,
            "pot": self.pot,
            "effective_stack": self.get_effective_stack(),
            "big_blind": self.big_blind,
            "active_players": len(self.get_active_players()),
        }

    def is_ready_for_solver(self) -> bool:
        """
        判斷是否有足夠資訊呼叫 solver
        需要：手牌（2張）、位置、有效籌碼、公牌（至少3張，翻牌後）
        """
        cards = self.get_hero_cards()
        if len(cards) != 2 or any(c is None for c in cards):
            return False
        if not self.hero_position:
            return False
        if self.get_effective_stack() <= 0:
            return False
        if len(self.board) < 3:
            return False
        return True
