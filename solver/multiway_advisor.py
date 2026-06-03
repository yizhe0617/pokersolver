"""
solver/multiway_advisor.py
多人底池(3+ 人)啟發式建議 —— **非 GTO、低信心**。

為何需要:TexasSolver 寫死 2 人(heads-up),3+ 人給不了真解(見
docs/codemap/solver.md)。多人時改用「勝率(vs N 家) + 底池賠率」給參考決策。

誠實邊界(務必標低信心):
  - 勝率以「隨機對手」估 → 高估(真實續注範圍更強)。
  - 純賠率忽略後續街道下注(隱含/反向隱含賠率),易算太鬆。
  - 勝率 ≠ 實現 EV → 多人/不利位置邊緣牌難實現,故再乘「實現折扣」當決策依據,
    但顯示的勝率仍是原始事實值。
僅在「數學決定性」(全下、勝率遠高/遠低於賠率)給明確 fold/call;其餘標「接近·參考」。

回傳格式與 advise_preflop 對齊(HUD 只讀 actions[].display):
  {"actions":[{"action","frequency","display"}], "ev":None,
   "confidence":"low", "multiway":True, "equity":float|None, "pot_odds":float|None}
"""
from typing import List, Optional, Dict

from utils.poker_utils import estimate_equity_multiway, get_pot_odds

# 決策邊界帶:|實現勝率 - 賠率| < 此值 → 視為「接近」,不給明確 fold/call
_MARGIN = 0.08


def _realization_factor(n_opponents: int, hero_role: str) -> float:
    """勝率實現折扣:人數越多、位置越差,邊緣牌越難實現勝率。"""
    if n_opponents <= 1:
        base = 0.90
    elif n_opponents == 2:
        base = 0.82
    else:
        base = 0.74
    if (hero_role or "").lower() == "oop":
        base -= 0.05
    return base


def advise_multiway(hero: List[str], board: List[str], n_opponents: int,
                    pot: Optional[float] = None, to_call: Optional[float] = None,
                    hero_role: str = "ip", iters: int = 10000) -> Dict:
    """多人底池參考建議。n_opponents = 對手數(不含 hero);總人數 = n_opponents+1。"""
    n_total = max(2, n_opponents + 1)
    note = f"多人{n_total}人·低信心"

    eq = estimate_equity_multiway(hero, board, n_opponents, iters)
    if eq < 0:                                    # eval7 未裝或抽牌失敗
        return {"actions": [{"action": "na", "frequency": 0.0,
                             "display": f"[{note}] 勝率引擎不可用(需 eval7)"}],
                "ev": None, "confidence": "low", "multiway": True,
                "equity": None, "pot_odds": None}

    rf = _realization_factor(n_opponents, hero_role)
    adj_eq = eq * rf

    # 有下注額 → 可比賠率給 fold/call
    if to_call and to_call > 0 and pot and pot > 0:
        po = get_pot_odds(to_call, pot)
        margin = adj_eq - po
        if margin > _MARGIN:
            act, disp = "call", f"跟注 call｜勝率{eq*100:.0f}% > 賠率{po*100:.0f}%"
        elif margin < -_MARGIN:
            act, disp = "fold", f"棄牌 fold｜勝率{eq*100:.0f}% < 賠率{po*100:.0f}%"
        else:
            act, disp = "marginal", f"接近·參考｜勝率{eq*100:.0f}% ≈ 賠率{po*100:.0f}%"
        return {"actions": [{"action": act, "frequency": 1.0,
                             "display": f"[{note}] {disp}"}],
                "ev": None, "confidence": "low", "multiway": True,
                "equity": round(eq, 3), "pot_odds": round(po, 3),
                "realized_equity": round(adj_eq, 3)}

    # 沒有下注額 → 只給勝率事實(無法算 fold/call)
    return {"actions": [{"action": "info", "frequency": 1.0,
                         "display": f"[{note}] 勝率約 {eq*100:.0f}%(無下注額,僅參考)"}],
            "ev": None, "confidence": "low", "multiway": True,
            "equity": round(eq, 3), "pot_odds": None}
