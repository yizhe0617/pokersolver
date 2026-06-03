"""
capture/stream_reader.py
單畫面多桌辨識 — 用於 OBS 虛擬攝影機抓到的「N8 實況串流」(POV 第一視角)。

一張串流畫面可能同時含多張 N8 牌桌:
  1. 綠氈分割 → 切出各桌 bounding box(濾除底部「綠地板」假桌)。
  2. 每桌讀:英雄底牌(底部桌緣)+ 公牌(中央)。

辨識配方(2026-06 實測有效):
  - 點數:切卡牌「**頂部點數列**」放大 5x 後 OCR;避開下方計時器/玩家名/Post Blind 等
    白字干擾(整張卡一起 OCR 會被雜訊蓋掉)。
  - 花色:卡片**背景色**分類(♠暗/♥紅/♦藍/♣綠),見 n8_detector.suit_from_color。
  - 防誤判:卡欄需「高>寬」(濾掉計時器方badge);過寬的白字團(底池/Post Blind 整句)被排除;
    點數 OCR 失敗(?)的欄位捨棄。

已知限制 / 續調:花色受相鄰紅色 UI(如國旗)干擾;快速棄牌(R&C)手牌變化極快;
桌數越多每桌越小、辨識越吃力(建議 1–2 桌)。
"""
from typing import List, Dict, Tuple

import cv2
import numpy as np

from capture.n8_detector import suit_from_color
from utils.logger import logger

# 各桌內相對帶(以該桌 bounding box 的寬高為基準)
BOARD_Y = (0.28, 0.52)   # 公牌:桌中央橫帶
BOARD_X = (0.16, 0.84)
HERO_Y = (0.80, 1.18)    # 英雄底牌:底部桌緣(略超出綠框下緣)
HERO_X = (0.30, 0.70)


def segment_tables(frame: np.ndarray, max_tables: int = 8) -> List[Tuple[int, int, int, int]]:
    """綠氈分割出各桌 box=(x,y,w,h)。濾除底部綠地板/過扁過方的假桌。"""
    H, W = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (35, 35, 30), (95, 255, 185))
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if not (W * 0.15 <= w <= W * 0.99):    # 上限放寬:放大/單一大桌可填滿畫面
            continue
        if not (H * 0.12 <= h <= H * 0.99):
            continue
        if not (1.0 <= w / float(h) <= 3.5):   # 放寬 aspect(含底部玩家區、放大裁切)
            continue
        if y > H * 0.72:                        # 排除底部綠地板
            continue
        boxes.append((x, y, w, h))
    return sorted(boxes)[:max_tables]


_RANKS = set("AKQJT23456789")


def _rank_char(text: str):
    """嚴格解析點數:只接受乾淨單一點數或 10/T;
    擋掉底池金額(1.5)、計時器(18)、玩家名等(回 None)。"""
    t = text.strip().upper().replace(" ", "")
    if t in ("10", "T"):
        return "T"
    if len(t) == 1 and t in _RANKS:
        return t
    return None


def _read_cards(frame: np.ndarray, y0: int, y1: int, x0: int, x1: int, ocr
                ) -> List[Tuple[str, Tuple[int, int, int, int]]]:
    """讀指定像素帶內的卡:整條頂部列 OCR 取點數+位置,依位置取卡身花色。
    回傳 [(label, abs_box), ...](x 由左到右),label 如 'Kd'。"""
    H, W = frame.shape[:2]
    y0, y1 = max(0, y0), min(H, y1)
    x0, x1 = max(0, x0), min(W, x1)
    sub = frame[y0:y1, x0:x1]
    if sub.size == 0 or ocr is None:
        return []
    sh, sw = sub.shape[:2]
    top = sub[0:max(10, int(sh * 0.58)), :]          # 點數列在卡牌頂部
    big = cv2.resize(top, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    try:
        poss = ocr.run_ocr_pos(big)
    except Exception:
        return []
    cards = []
    for text, cx, cy in poss:
        rk = _rank_char(text)
        if rk is None:
            continue
        sx = cx / 5.0                                 # 還原到 sub 座標(top 已 5x)
        sy = cy / 5.0                                 # 點數中心 y
        # 花色:取「點數周圍 + 略下方」的卡背景色(避開卡下的名牌/按鈕紅色)
        px0 = max(0, int(sx - sw * 0.045)); px1 = min(sw, int(sx + sw * 0.045))
        py0 = max(0, int(sy - sh * 0.04)); py1 = min(sh, int(sy + sh * 0.22))
        patch = sub[py0:py1, px0:px1]
        su = suit_from_color(patch) if patch.size else "?"
        if su == "?":
            continue                                  # 無明確卡色 → 視為非牌
        cards.append((rk + su, (x0 + int(sx) - 12, y0 + int(sy) - 8, 24, int(sh * 0.3)), sx))
    cards.sort(key=lambda c: c[2])
    return [(lab, box) for lab, box, _ in cards]


def analyze(frame: np.ndarray, ocr, max_tables: int = 8) -> List[Dict]:
    """整張畫面 → 各桌 {box, hero:[(label,box)], board:[(label,box)]}。"""
    tables = []
    for (x, y, w, h) in segment_tables(frame, max_tables):
        board = _read_cards(frame, y + int(BOARD_Y[0] * h), y + int(BOARD_Y[1] * h),
                            x + int(BOARD_X[0] * w), x + int(BOARD_X[1] * w), ocr)
        hero = _read_cards(frame, y + int(HERO_Y[0] * h), y + int(HERO_Y[1] * h),
                           x + int(HERO_X[0] * w), x + int(HERO_X[1] * w), ocr)
        tables.append({"box": (x, y, w, h), "board": board, "hero": hero})
    return tables


def draw(frame: np.ndarray, tables: List[Dict]) -> np.ndarray:
    """把偵測框 + 辨識牌名畫到畫面副本上。"""
    vis = frame.copy()
    for t in tables:
        x, y, w, h = t["box"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 180, 255), 2)
        for lab, (bx, by, bw, bh) in t["board"]:
            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 120, 0), 2)
            cv2.putText(vis, lab, (bx, max(12, by - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 120, 0), 2)
        for lab, (bx, by, bw, bh) in t["hero"]:
            cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (0, 80, 255), 2)
            cv2.putText(vis, lab, (bx, max(12, by - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 80, 255), 2)
        hero = [l for l, _ in t["hero"]]
        board = [l for l, _ in t["board"]]
        cv2.putText(vis, f"Hero:{hero} Board:{board}", (x, max(16, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 255, 60), 2)
    return vis
