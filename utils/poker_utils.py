"""
utils/poker_utils.py
撲克工具函式：牌型轉換、位置計算、勝率估算
"""

from typing import List, Tuple, Optional
import itertools

# ──────────────────────────────
# 常數定義
# ──────────────────────────────

RANKS = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A']
SUITS = ['c', 'd', 'h', 's']  # clubs / diamonds / hearts / spades
SUIT_SYMBOLS = {'c': '♣', 'd': '♦', 'h': '♥', 's': '♠'}
SUIT_COLORS  = {'c': '#1a9e3f', 'd': '#e03030', 'h': '#e03030', 's': '#1a1a2e'}

# 6-max 位置名稱（按行動順序）
POSITIONS_6MAX = {
    0: 'UTG',   # Under The Gun
    1: 'HJ',    # Hijack
    2: 'CO',    # Cutoff
    3: 'BTN',   # Button
    4: 'SB',    # Small Blind
    5: 'BB',    # Big Blind
}

POSITIONS_HEADSUP = {0: 'BTN/SB', 1: 'BB'}

STREETS = ['preflop', 'flop', 'turn', 'river']

# ──────────────────────────────
# 牌的表示與轉換
# ──────────────────────────────

def card_to_str(rank: str, suit: str) -> str:
    """將 rank+suit 轉為標準字串，例如 'Ah', 'Ks', '2c'"""
    return f"{rank}{suit}"

def str_to_card(card_str: str) -> Tuple[str, str]:
    """'Ah' -> ('A', 'h')"""
    if len(card_str) != 2:
        raise ValueError(f"無效牌型字串: {card_str}")
    rank, suit = card_str[0].upper(), card_str[1].lower()
    if rank not in RANKS:
        raise ValueError(f"無效點數: {rank}")
    if suit not in SUITS:
        raise ValueError(f"無效花色: {suit}")
    return rank, suit

def card_to_display(card_str: str) -> str:
    """'Ah' -> 'A♥' (帶花色符號)"""
    rank, suit = str_to_card(card_str)
    return f"{rank}{SUIT_SYMBOLS[suit]}"

def hand_to_display(cards: List[str]) -> str:
    """['Ah', 'Kh'] -> 'A♥ K♥'"""
    return ' '.join(card_to_display(c) for c in cards)

def card_suit_color(card_str: str) -> str:
    """取得牌的顏色（紅/黑）"""
    _, suit = str_to_card(card_str)
    return SUIT_COLORS[suit]

def all_cards() -> List[str]:
    """回傳完整52張牌的列表"""
    return [f"{r}{s}" for r in RANKS for s in SUITS]

def is_valid_card(card_str: str) -> bool:
    """檢查牌型字串是否合法"""
    try:
        str_to_card(card_str)
        return True
    except ValueError:
        return False

def hand_notation(card1: str, card2: str) -> str:
    """
    將手牌轉為簡短記法，例如:
    'As', 'Ah' -> 'AA'  (口袋對)
    'As', 'Kh' -> 'AKo' (異花)
    'As', 'Ks' -> 'AKs' (同花)
    """
    r1, s1 = str_to_card(card1)
    r2, s2 = str_to_card(card2)
    
    # 確保較大牌在前
    idx1 = RANKS.index(r1)
    idx2 = RANKS.index(r2)
    if idx1 < idx2:
        r1, s1, r2, s2 = r2, s2, r1, s1
    
    if r1 == r2:
        return f"{r1}{r2}"          # 口袋對：AA, KK...
    elif s1 == s2:
        return f"{r1}{r2}s"         # 同花：AKs, QJs...
    else:
        return f"{r1}{r2}o"         # 異花：AKo, QJo...

# ──────────────────────────────
# 位置計算
# ──────────────────────────────

def get_position_name(seat_index: int, dealer_seat: int, total_players: int) -> str:
    """
    根據座位索引和莊家位置計算位置名稱
    seat_index: 0-based 座位號
    dealer_seat: 莊家座位號
    """
    # 計算相對莊家的偏移（莊家=BTN=0, 往左為+1）
    relative = (seat_index - dealer_seat) % total_players
    
    if total_players == 2:
        return POSITIONS_HEADSUP.get(relative, f"P{relative}")
    elif total_players == 6:
        # 6-max: BTN=0(dealer), SB=1, BB=2, UTG=3, HJ=4, CO=5
        pos_map = {0: 'BTN', 1: 'SB', 2: 'BB', 3: 'UTG', 4: 'HJ', 5: 'CO'}
        return pos_map.get(relative, f"P{relative}")
    elif total_players == 9:
        pos_map = {
            0: 'BTN', 1: 'SB', 2: 'BB',
            3: 'UTG', 4: 'UTG+1', 5: 'UTG+2',
            6: 'LJ', 7: 'HJ', 8: 'CO'
        }
        return pos_map.get(relative, f"P{relative}")
    else:
        return f"P{relative}"

def is_in_position(hero_pos: str, villain_pos: str) -> bool:
    """
    判斷英雄是否佔位（IP）
    在 postflop，BTN > CO > HJ > UTG > BB > SB（位置好壞）
    """
    order = ['SB', 'BB', 'UTG', 'UTG+1', 'UTG+2', 'LJ', 'HJ', 'CO', 'BTN']
    hero_idx = order.index(hero_pos) if hero_pos in order else 0
    villain_idx = order.index(villain_pos) if villain_pos in order else 0
    return hero_idx > villain_idx

def get_pot_odds(call_amount: float, pot_size: float) -> float:
    """
    計算底池賠率（需要的勝率才值得跟注）
    call_amount: 需要跟注的金額
    pot_size: 目前底池大小（不含跟注額）
    回傳: 需要的最低勝率 (0-1)
    """
    if call_amount <= 0:
        return 0.0
    total = pot_size + call_amount
    return call_amount / total

# ──────────────────────────────
# 牌型強度估算（簡易版，不依賴 eval7）
# ──────────────────────────────

PREFLOP_PREMIUM_HANDS = {
    'AA', 'KK', 'QQ', 'JJ', 'TT',
    'AKs', 'AQs', 'AJs', 'ATs',
    'AKo', 'AQo',
}

PREFLOP_STRONG_HANDS = {
    '99', '88', '77',
    'ATs', 'A9s', 'A8s',
    'KQs', 'KJs', 'KTs',
    'QJs', 'QTs', 'JTs',
    'AJo', 'ATo', 'KQo',
}

def hand_strength_category(card1: str, card2: str) -> str:
    """
    快速手牌分類（不需要 eval7）
    回傳: 'premium' / 'strong' / 'playable' / 'marginal'
    """
    notation = hand_notation(card1, card2)
    if notation in PREFLOP_PREMIUM_HANDS:
        return 'premium'
    if notation in PREFLOP_STRONG_HANDS:
        return 'strong'
    r1, r2 = str_to_card(card1)[0], str_to_card(card2)[0]
    idx1 = RANKS.index(r1.upper() if r1 in 'TJQKA' else r1)
    idx2 = RANKS.index(r2.upper() if r2 in 'TJQKA' else r2)
    if min(idx1, idx2) >= 8:  # 兩張都是 T 以上
        return 'playable'
    return 'marginal'

def estimate_equity_vs_random(card1: str, card2: str, board: List[str]) -> float:
    """
    用 eval7 估算對隨機對手的勝率
    需要安裝 eval7: pip install eval7
    若未安裝，回傳 -1
    """
    try:
        import eval7
        hand = [eval7.Card(c) for c in [card1, card2]]
        board_cards = [eval7.Card(c) for c in board] if board else []
        # eval7 不接受 "random" 範圍關鍵字;改用涵蓋全部 1326 種起手牌的範圍字串代表隨機對手,
        # 並傳入單一 HandRange(此版 eval7 API 回傳純量,而非序列)
        random_range = eval7.HandRange("22+,32+,42+,52+,62+,72+,82+,92+,T2+,J2+,Q2+,K2+,A2+")
        # py_hand_vs_range_exact 在公牌不足 3 張(翻牌前)無法正確列舉 runout,
        # 此時改用蒙地卡羅;翻牌後(>=3 張)用精確列舉,又快又準
        if len(board_cards) >= 3:
            equity = eval7.py_hand_vs_range_exact(hand, random_range, board_cards)
        else:
            equity = eval7.py_hand_vs_range_monte_carlo(hand, random_range, board_cards, 100000)
        return equity
    except ImportError:
        return -1.0
    except Exception:
        return -1.0


def estimate_equity_multiway(hero, board, n_opponents: int = 1,
                             iters: int = 10000) -> float:
    """蒙地卡羅估「hero vs N 個隨機對手」的攤牌勝率(含平分按人數折算)。
      - n_opponents=1 等同單挑;人數越多勝率越低(如 AA:vs1≈85% / vs3≈64% / vs5≈49%)。
      - 對手用「隨機全範圍」→ 對真實會續注的對手偏樂觀(高估),故多人建議須標低信心。
      - 未安裝 eval7 回 -1.0。
    hero/board: 牌字串如 'As','Kd'(rank 大寫、花色小寫 shdc)。"""
    if n_opponents < 1:
        n_opponents = 1
    try:
        import eval7
        import random as _r
    except ImportError:
        return -1.0
    try:
        hero_cards = [eval7.Card(c) for c in hero]
        board_cards = [eval7.Card(c) for c in board] if board else []
        dead = set(hero) | set(board)
        deck = [eval7.Card(r + s) for r in "23456789TJQKA" for s in "shdc"
                if (r + s) not in dead]
        need = 5 - len(board_cards)
        draw_n = n_opponents * 2 + need
        if draw_n > len(deck):
            return -1.0
        wins = 0.0
        for _ in range(iters):
            sample = _r.sample(deck, draw_n)
            opp = [sample[2 * i:2 * i + 2] for i in range(n_opponents)]
            runout = sample[2 * n_opponents:2 * n_opponents + need]
            full_board = board_cards + runout
            hs = eval7.evaluate(hero_cards + full_board)
            opp_scores = [eval7.evaluate(o + full_board) for o in opp]
            best = max(opp_scores)
            if hs > best:
                wins += 1.0
            elif hs == best:                      # 平手 → 按平分人數折算
                n_tie = sum(1 for sc in opp_scores if sc == hs)
                wins += 1.0 / (n_tie + 1)
        return wins / iters
    except Exception:
        return -1.0

# ──────────────────────────────
# 街道與行動工具
# ──────────────────────────────

def get_street(board: List[str]) -> str:
    """根據公牌數量判斷當前街道"""
    n = len(board)
    if n == 0:
        return 'preflop'
    elif n == 3:
        return 'flop'
    elif n == 4:
        return 'turn'
    elif n == 5:
        return 'river'
    else:
        return 'unknown'

def format_amount(amount: float, big_blind: float = 1.0) -> str:
    """將籌碼量格式化為 BB 或數字"""
    bb = amount / big_blind
    if bb == int(bb):
        return f"{int(bb)}BB"
    return f"{bb:.1f}BB"

def parse_action_string(action: str) -> Tuple[str, Optional[float]]:
    """
    解析行動字串
    'fold' -> ('fold', None)
    'call' -> ('call', None)
    'raise 150' -> ('raise', 150.0)
    'bet 75' -> ('bet', 75.0)
    """
    parts = action.strip().lower().split()
    if not parts:
        return ('unknown', None)
    action_type = parts[0]
    amount = float(parts[1]) if len(parts) > 1 else None
    return (action_type, amount)
