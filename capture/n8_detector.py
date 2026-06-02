"""
capture/n8_detector.py
N8(绿色体验场德扑)專用牌桌辨識。

重大發現:N8 的牌是「**彩底白字**」——
  ♠=黑底、♥=紅底、♦=藍底、♣=綠底,點數與花色符號為白色。
因此通用的「白底卡輪廓」偵測(table_detector.py)對 N8 無效。

本模組改用對 N8 最穩的訊號:
  - **偵測**:白色點數字在中央板牌帶會形成一排白字團 → 以此定位卡欄。
  - **點數**:對白字做 OCR(RapidOCR;實測可讀 10/A/7…)。
  - **花色**:由卡片**背景色**分類(排除白字與綠氈後取主色):
      暗→♠, 紅→♥, 藍→♦, 綠→♣。

實測狀態(2026-06):
  - 在綠氈、板牌清楚的截圖上,正確讀出 `Ts Ah 7d`。
  - **已知限制 / TODO**(需更多真實截圖迭代校正):
      1. 花色分類目前假設**綠氈**;N8 氈色會變(綠/紅/藍),非綠氈時需另判。
      2. 板牌列的誤判過濾(底池文字/籌碼)仍需強化;目前以「點數 OCR 失敗(?)則捨棄」粗濾。
      3. 英雄手牌帶(hero band)位置尚未校準(需手牌朝上的截圖)。
      4. 點數 OCR 對 J/Q/K 等尚未全面驗證。
  - 因此本模組為「方法已驗證、強健性待續調」的基礎,尚未接入 read_table 主線。
"""

from typing import List, Tuple, Optional

import cv2
import numpy as np

from utils.logger import logger

# 板牌帶(相對視窗):中央橫帶
_BAND = (0.30, 0.64, 0.18, 0.82)  # (y0, y1, x0, x1) 比例


def _white_mask(img_bgr: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (0, 0, 160), (180, 90, 255))


def detect_card_columns(img_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """
    在中央板牌帶以白色點數字定位卡欄,回傳每欄 bbox=(x,y,w,h)(全圖座標)。
    以白字團的高度/寬度粗篩;誤判過濾交由 read_board 的 OCR 檢核。
    """
    H, W = img_bgr.shape[:2]
    y0, y1 = int(_BAND[0] * H), int(_BAND[1] * H)
    x0, x1 = int(_BAND[2] * W), int(_BAND[3] * W)
    band = img_bgr[y0:y1, x0:x1]
    bh, bw = band.shape[:2]

    white = _white_mask(band)
    dil = cv2.dilate(white, np.ones((9, 5), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    cols = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if 0.22 * bh <= h <= 0.95 * bh and 0.03 * bw <= w <= 0.22 * bw:
            cols.append((x + x0, y + y0, w, h))
    return sorted(cols)


def suit_from_color(card_crop: np.ndarray) -> str:
    """
    由卡片背景色分類花色(排除白字與綠氈後取主色)。
    回傳 's'/'h'/'d'/'c' 或 '?'。注意:目前假設綠氈。
    """
    hsv = cv2.cvtColor(card_crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    white = (v > 150) & (s < 70)
    felt_green = (h >= 46) & (h <= 74) & (s >= 105) & (v < 98)  # 排除暗綠氈
    body = (~white) & (~felt_green)
    if body.sum() < 20:
        return "?"
    colored = body & (s > 80) & (v > 55)
    if colored.sum() >= 18:
        hh = h[colored]
        red = int(((hh < 12) | (hh > 160)).sum())
        green = int(((hh >= 40) & (hh <= 95)).sum())   # 綠 / 青綠(梅花)
        blue = int(((hh >= 98) & (hh <= 134)).sum())
        m = max(red, green, blue)
        if m > 0:
            if m == red:
                return "h"
            if m == green:
                return "c"
            return "d"
    # 卡身彩色像素少 → 黑桃(暗)
    vb = v[body]
    return "s" if (vb < 88).mean() > 0.40 else "?"


def rank_from_ocr(card_crop: np.ndarray, ocr) -> str:
    """對卡片放大後 OCR,擷取點數(10→T)。回傳點數字元或 '?'。"""
    if ocr is None:
        return "?"
    big = cv2.resize(card_crop, (card_crop.shape[1] * 4, card_crop.shape[0] * 4),
                     interpolation=cv2.INTER_CUBIC)
    try:
        texts = ocr._run_ocr(big)
    except Exception:
        return "?"
    for t in texts:
        t = t.strip().upper()
        if t in ("10", "T") or ("1" in t and "0" in t and len(t) <= 3):
            return "T"
        for ch in t:
            if ch in "AKQJ23456789":
                return ch
    return "?"


def read_board(img_bgr: np.ndarray, ocr) -> List[str]:
    """
    偵測 + 辨識公牌,回傳如 ['Ts','Ah','7d']。
    粗濾:點數 OCR 失敗(?)的欄位視為非牌(底池文字/籌碼)而捨棄。
    """
    cards = []
    for x, y, w, h in detect_card_columns(img_bgr):
        crop = img_bgr[max(0, y - 4):y + h + 6, max(0, x - 3):x + w + 4]
        r = rank_from_ocr(crop, ocr)
        if r == "?":
            continue  # 非牌(誤判)→ 捨棄
        s = suit_from_color(crop)
        cards.append(r + s)
    return cards
