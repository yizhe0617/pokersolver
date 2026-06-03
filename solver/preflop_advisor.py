"""
solver/preflop_advisor.py
翻前開牌建議模組 — 查標準 RFI(Raise First In)範圍圖表,不呼叫 solver。

核心流程:
1. 將 hero 兩張底牌正規化為手牌符號 ('6c','4c' → '64s')。
2. 依 position 查 STANDARD_RFI(標準 6-max GTO 開牌範圍,支援 '+' 記號自動展開)。
3. 判斷是否在 range 內 → 回傳「開牌/棄牌」strategy dict;BB 無人加注→過牌。

RFI = 第一個進池就加注的範圍(前面都棄牌、輪到你)。各位置一套:UTG 緊(~15%)→ BTN 寬(~48%)。
範圍以 '+' 緊湊記號定義,expand_range() 自動展開(如 'ATs+'→ATs,AJs,AQs,AKs)。
range% 以 combo 加權(對子6/同花4/異花12,共1326)計算,較準確。

輸出格式對接 MultiHudManager._do_update 的 strategy dict:
{
  "actions":  [{"action": "raise"/"fold"/"check", "frequency": 1.0, "display": "開牌 (raise)"}],
  "ev": None, "position": "BTN", "range_pct": 47.5, "in_range": True,
}
"""
from __future__ import annotations

from typing import List, Optional

from utils.logger import logger
from utils.poker_utils import hand_notation

# 標準 6-max GTO RFI 開牌範圍(約 100bb;'+' 記號自動展開)
STANDARD_RFI = {
    "UTG": "66+,A8s+,A4s,A5s,KTs+,QTs+,JTs,T9s,98s,AJo+,KQo",
    "HJ":  "55+,A7s+,A4s,A5s,K9s+,Q9s+,J9s+,T9s,98s,87s,ATo+,KJo+",
    "CO":  "44+,A2s+,K8s+,Q8s+,J8s+,T8s+,97s+,87s,76s,65s,A9o+,KTo+,QJo,JTo",
    "BTN": "22+,A2s+,K4s+,Q6s+,J7s+,T7s+,96s+,86s+,75s+,65s,54s,A5o+,K9o+,Q9o+,J9o+,T9o",
    "SB":  "22+,A2s+,K6s+,Q8s+,J8s+,T8s+,97s+,86s+,76s,65s,54s,A7o+,A5o,K9o+,Q9o+,JTo",
    # BB:無人加注時為大盲,直接過牌看免費翻牌(無 RFI)
}

_RANKS = "23456789TJQKA"            # 低→高
_RVAL = {r: i for i, r in enumerate(_RANKS)}
_PREFLOP_COMBOS_TOTAL = 1326        # C(52,2)


def _expand_token(tok: str) -> List[str]:
    """展開單一 range token(支援 '+' 記號)。"""
    tok = tok.strip()
    if not tok:
        return []
    plus = tok.endswith("+")
    base = tok.rstrip("+")
    # 對子,如 '66' / '66+'
    if len(base) == 2 and base[0] == base[1]:
        r = base[0]
        if plus:
            return [_RANKS[i] * 2 for i in range(_RVAL[r], len(_RANKS))]
        return [base]
    # 同花/異花,如 'ATs','AJo','KQo'(高牌在前)
    if len(base) >= 3:
        hi, lo, suit = base[0], base[1], base[2]
        if hi not in _RVAL or lo not in _RVAL:
            return [base]
        if plus:
            return [f"{hi}{_RANKS[i]}{suit}" for i in range(_RVAL[lo], _RVAL[hi])]
        return [base]
    return [base]


def expand_range(range_str: str) -> List[str]:
    """把含 '+' 的緊湊 range 字串展開成完整 token 清單。"""
    out: List[str] = []
    for tok in range_str.split(","):
        out.extend(_expand_token(tok))
    return out


def _combos(notation: str) -> int:
    """該手牌符號的組合數:對子6、同花4、異花12。"""
    if len(notation) == 2 and notation[0] == notation[1]:
        return 6
    if notation.endswith("s"):
        return 4
    return 12


def is_hand_in_range(notation: str, range_str: str) -> bool:
    return notation in set(expand_range(range_str))


def range_pct(range_str: str) -> float:
    """以 combo 加權估算 range 佔比(%)。"""
    return round(sum(_combos(t) for t in set(expand_range(range_str))) / _PREFLOP_COMBOS_TOTAL * 100.0, 1)


def _wait(position, display):
    return {"actions": [{"action": "wait", "frequency": 0.0, "display": display}],
            "ev": None, "position": position or "", "range_pct": 0.0, "in_range": False}


def advise_preflop(hero_cards: List[str], position: Optional[str], stack_bb: float = 100.0) -> dict:
    """翻前開牌建議(查標準 RFI 圖表,不呼叫 solver)。"""
    if not position or len(hero_cards) != 2:
        return _wait(position, "位置偵測中")

    pos = position.upper()
    try:
        notation = hand_notation(hero_cards[0], hero_cards[1])
    except Exception as e:
        logger.warning("preflop_advisor: 手牌轉換失敗 %s: %s", hero_cards, e)
        return _wait(position, "手牌讀取中")

    # BB:無人加注 → 過牌看免費翻牌
    if pos == "BB":
        return {"actions": [{"action": "check", "frequency": 1.0, "display": f"過牌 (check) [{notation}]"}],
                "ev": None, "position": "BB", "range_pct": 100.0, "in_range": True}

    rfi = STANDARD_RFI.get(pos)
    if rfi is None:
        return _wait(position, f"{pos}:範圍未定義")

    in_range = is_hand_in_range(notation, rfi)
    pct = range_pct(rfi)
    if in_range:
        strat = {"actions": [{"action": "raise", "frequency": 1.0, "display": f"開牌 raise [{notation}]"}]}
    else:
        strat = {"actions": [{"action": "fold", "frequency": 1.0, "display": f"棄牌 fold [{notation}]"}]}
    strat.update({"ev": None, "position": pos, "range_pct": pct, "in_range": in_range})
    logger.debug("preflop: pos=%s %s in_range=%s pct=%.1f", pos, notation, in_range, pct)
    return strat
