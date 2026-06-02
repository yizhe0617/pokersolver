"""
capture/table_reader.py
單桌感知 → GameState JSON。

把一張(撲克視窗的)截圖,經由版面自適應偵測(table_detector)+ 模板認牌
(CardRecognizer)+ 數字 OCR(OCRReader),組成 onlinepoker_coach 的
GameState JSON(可直接餵給 onlinepoker_coach 的 build_solver_commands /
TexasSolverAdapter 求解)。

可由視覺取得:hero_cards、board、street、pot(以及可選的 hero stack)。
無法純靠視覺可靠取得者(hero_role 位置、雙方 range)先用合理預設,
之後接上「按鈕/位置偵測」再補。
"""

from typing import Optional, List, Dict

import numpy as np

from utils.logger import logger
from capture.table_detector import detect_table, recognize_row, crop
from capture.position_detector import detect_button, estimate_hero_role

# 翻牌後通用寬鬆 range(暫用;之後可依位置精修)
GENERIC_RANGE = (
    "AA,KK,QQ,JJ,TT,99,88,77,66,55,44,33,22,"
    "AKs,AQs,AJs,ATs,A9s,A8s,A7s,A6s,A5s,A4s,A3s,A2s,"
    "KQs,KJs,KTs,K9s,QJs,QTs,JTs,T9s,98s,87s,76s,65s,54s,"
    "AKo,AQo,AJo,ATo,KQo,KJo,QJo"
)


def _street_from_board(board: List[str]) -> Optional[str]:
    n = len(board)
    return {3: "flop", 4: "turn", 5: "river"}.get(n)


def _read_pot(img_bgr: np.ndarray, board_region: Dict, ocr) -> Optional[float]:
    """底池在公牌正上方(N8 的「底池 : X BB」膠囊)。裁公牌上方一帶做 OCR。"""
    if ocr is None or board_region is None:
        return None
    x, y, w, h = board_region["bbox"]
    H, W = img_bgr.shape[:2]
    # 公牌上方 0.2h–1.1h 的水平帶,左右各放寬
    y0 = max(0, int(y - 1.1 * h))
    y1 = max(0, int(y - 0.15 * h))
    x0 = max(0, int(x - 0.15 * w))
    x1 = min(W, int(x + 1.15 * w))
    if y1 - y0 < 6 or x1 - x0 < 6:
        return None
    band = img_bgr[y0:y1, x0:x1]
    try:
        return ocr.read_number(ocr.preprocess_for_ocr(band))
    except Exception as e:
        logger.debug(f"底池 OCR 失敗: {e}")
        return None


def read_table(img_bgr: np.ndarray,
               recognizer,
               ocr=None,
               *,
               hero_role: str = "ip",
               default_stack: float = 100.0,
               default_pot: float = 10.0,
               oop_range: str = GENERIC_RANGE,
               ip_range: str = GENERIC_RANGE,
               detect_position: bool = True,
               hand_id: str = "auto") -> Optional[Dict]:
    """
    回傳 onlinepoker_coach 格式的 GameState dict;若非可解局面(無公牌/手牌不全)回 None。

    參數中 hero_role / range / default_stack 為暫時預設,待接上位置偵測後再精修。
    """
    det = detect_table(img_bgr)
    board_region = det["board"]
    hero_region = det["hero"]

    if board_region is None:
        logger.debug("未偵測到公牌區,略過")
        return None

    board = [c for c in recognize_row(img_bgr, board_region, recognizer) if c]
    street = _street_from_board(board)
    if street is None:
        logger.debug(f"公牌張數異常({len(board)}),略過")
        return None

    hero_cards: List[str] = []
    if hero_region is not None:
        hero_cards = [c for c in recognize_row(img_bgr, hero_region, recognizer) if c]
    if len(hero_cards) != 2:
        logger.debug(f"未取得 2 張英雄手牌(得 {hero_cards}),略過")
        return None

    pot = _read_pot(img_bgr, board_region, ocr)
    if pot is None or pot <= 0:
        pot = default_pot

    # 位置(oop/ip):嘗試用莊家按鈕偵測;失敗則沿用傳入的 hero_role 預設
    role = hero_role
    if detect_position:
        try:
            button = detect_button(img_bgr)
            detected = estimate_hero_role(img_bgr, hero_region, board_region, button)
            if detected in ("oop", "ip"):
                role = detected
        except Exception as e:
            logger.debug(f"位置偵測失敗,沿用預設 hero_role={hero_role}: {e}")

    state = {
        "hand_id": hand_id,
        "street": street,
        "hero_role": role,
        "hero_cards": hero_cards,
        "board": board,
        "pot": round(float(pot), 2),
        "effective_stack": round(float(default_stack), 2),
        "ranges": {"oop": oop_range, "ip": ip_range},
    }
    return state
