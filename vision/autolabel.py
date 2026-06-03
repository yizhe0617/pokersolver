"""
vision/autolabel.py
對 N8 客戶端單桌截圖做卡牌自動偵測+標註(用於產 YOLO 訓練標籤)。

方法(比固定 band 可靠):
  1. 以「卡色」偵測彩色卡牌矩形(♦藍/♥紅/♣綠/♠暗)→ 直接得到框 + 花色。
  2. 要求框內含「白字」(點數/花色符號)→ 排除氈面/UI(無集中白字)。
  3. OCR 卡牌頂部點數列 → 點數。
花色來自卡色(可靠),點數來自 OCR;回傳 [(label, (x,y,w,h)), ...]。
"""
from typing import List, Tuple

import cv2
import numpy as np

from capture.stream_reader import _rank_char

# 卡色 HSV 範圍(OpenCV H:0-180)
_COLOR = {
    "d": [((95, 70, 60), (135, 255, 255))],                       # 藍(方塊)
    "h": [((0, 90, 70), (10, 255, 255)), ((165, 90, 70), (180, 255, 255))],  # 紅(紅心,色相環繞)
    "c": [((38, 55, 70), (88, 255, 210))],                        # 綠(梅花;與氈面重疊→靠白字確認)
}


def _ocr_rank(card, ocr) -> str:
    if ocr is None or card.size == 0:
        return ""
    h = card.shape[0]
    top = card[0:max(8, int(h * 0.60)), :]
    big = cv2.resize(top, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    try:
        for txt, _, _ in ocr.run_ocr_pos(big):
            r = _rank_char(txt)
            if r:
                return r
    except Exception:
        return ""
    return ""


def detect_cards(img: np.ndarray, ocr) -> List[Tuple[str, Tuple[int, int, int, int]]]:
    H, W = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 150), (180, 80, 255))

    cand = []  # ((x,y,w,h), suit)
    masks = {}
    for suit, ranges in _COLOR.items():
        m = np.zeros((H, W), np.uint8)
        for lo, hi in ranges:
            m |= cv2.inRange(hsv, lo, hi)
        masks[suit] = m
    # 黑桃:暗(低 V)
    masks["s"] = cv2.inRange(hsv, (0, 0, 0), (180, 255, 70))

    for suit, m in masks.items():
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if not (0.030 * W <= w <= 0.10 * W):
                continue
            if not (0.07 * H <= h <= 0.17 * H):
                continue
            if not (1.05 <= h / float(w) <= 1.9):     # 卡牌高>寬
                continue
            cand.append(((x, y, w, h), suit))

    cards = []
    for (x, y, w, h), suit in cand:
        wsub = white[y:y + h, x:x + w]
        if wsub.mean() < 8:                            # 框內白字太少 → 非牌(氈/UI)
            continue
        rank = _ocr_rank(img[y:y + h, x:x + w], ocr) or "?"   # OCR 失敗仍保留框,點數待人工修
        cards.append((rank + suit, (x, y, w, h)))

    # 去重:同位置被多色重複偵測 → 保留白字最多者(這裡簡化:IoU 高則去一)
    cards = _dedupe(cards)
    return cards


def _dedupe(cards):
    out = []
    for lab, (x, y, w, h) in cards:
        dup = False
        for i, (lab2, (x2, y2, w2, h2)) in enumerate(out):
            ix = max(0, min(x + w, x2 + w2) - max(x, x2))
            iy = max(0, min(y + h, y2 + h2) - max(y, y2))
            inter = ix * iy
            if inter > 0.5 * min(w * h, w2 * h2):
                dup = True
                break
        if not dup:
            out.append((lab, (x, y, w, h)))
    return sorted(out, key=lambda c: (c[1][1] // 40, c[1][0]))


def draw(img, cards):
    vis = img.copy()
    for lab, (x, y, w, h) in cards:
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 230, 255), 2)
        cv2.putText(vis, lab, (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 230, 255), 2)
    return vis
