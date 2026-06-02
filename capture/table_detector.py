"""
capture/table_detector.py
版面自適應牌桌偵測 — 用 OpenCV 抓「白色牌輪廓」自動定位牌的位置,
不依賴固定像素座標。適用白底牌的客戶端(如 N8 绿色体验场德扑)。

核心想法:
- 牌是白底,牌桌是綠/紅/藍氈、頭像/籌碼/文字是其他顏色 → 用「低飽和+高亮度」
  HSV 遮罩抓出白色牌區塊,再依牌的尺寸/長寬比/填充度濾掉雜訊。
- 相鄰的公牌會連成一塊寬白區 → 依「寬度 / 單張牌寬」估算張數,之後交給
  CardRecognizer.recognize_cards() 等寬切割並模板匹配。
- 公牌 = 中央偏上、張數最多的群;英雄手牌 = 下方的牌群。
  因為是相對於整張視窗截圖判斷,視窗移動/縮放都能自適應。
"""

from typing import List, Dict, Optional, Tuple

import cv2
import numpy as np

# 撲克牌的寬/高比(單張),用來從寬白區估算張數
CARD_ASPECT = 0.71


def white_card_mask(img_bgr: np.ndarray) -> np.ndarray:
    """白色牌遮罩:低飽和(S 小)、高亮度(V 大)"""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 170), (180, 70, 255))
    # 閉運算填補牌面數字/花色造成的空洞;開運算去小雜點
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return mask


def find_card_regions(img_bgr: np.ndarray,
                      min_h_frac: float = 0.06,
                      max_h_frac: float = 0.24,
                      min_solidity: float = 0.6) -> List[Dict]:
    """
    找出白色牌區塊(每塊可能含多張相鄰牌)。
    回傳 list,每項: {bbox:(x,y,w,h), num_cards:int, cx:float, cy:float}
    """
    H, W = img_bgr.shape[:2]
    mask = white_card_mask(img_bgr)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    regions: List[Dict] = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        # 牌高需在合理範圍(相對視窗高度)
        if not (H * min_h_frac <= h <= H * max_h_frac):
            continue
        # 太窄者非牌(單張牌寬 ≈ 0.71*h;留點餘裕用 0.4)
        if w < 0.4 * h:
            continue
        # 填充度:牌接近實心矩形
        solidity = cv2.contourArea(c) / (w * h + 1e-6)
        if solidity < min_solidity:
            continue
        single_w = CARD_ASPECT * h
        n = max(1, int(round(w / single_w)))
        regions.append({
            "bbox": (x, y, w, h),
            "num_cards": n,
            "cx": x + w / 2.0,
            "cy": y + h / 2.0,
        })
    return regions


def pick_board_hero(regions: List[Dict], W: int, H: int
                    ) -> Tuple[Optional[Dict], Optional[Dict]]:
    """
    從偵測到的牌區塊中,挑出「公牌」與「英雄手牌」。
    - 公牌:中央偏上(cy 約 0.28–0.64 H)、張數最多、最靠近水平中心。
    - 英雄:張數 ≤2、位於公牌下方、最靠近底部。
    """
    if not regions:
        return None, None

    board_cands = [r for r in regions if 0.28 * H <= r["cy"] <= 0.64 * H]
    board = None
    if board_cands:
        board = max(board_cands, key=lambda r: (r["num_cards"], -abs(r["cx"] - W / 2.0)))

    hero = None
    lower = [r for r in regions
             if r["num_cards"] <= 2 and (board is None or r["cy"] > board["cy"])]
    if lower:
        hero = max(lower, key=lambda r: r["cy"])

    return board, hero


def detect_table(img_bgr: np.ndarray) -> Dict:
    """
    對一張(視窗)截圖做版面自適應偵測。
    回傳 {board: region|None, hero: region|None, regions: [...]}。
    region 的 bbox 可直接拿去裁切 + CardRecognizer.recognize_cards(crop, num_cards)。
    """
    H, W = img_bgr.shape[:2]
    regions = find_card_regions(img_bgr)
    board, hero = pick_board_hero(regions, W, H)
    return {"board": board, "hero": hero, "regions": regions}


def crop(img_bgr: np.ndarray, bbox: Tuple[int, int, int, int], pad: int = 0) -> np.ndarray:
    """依 bbox 裁切(可加 padding)"""
    x, y, w, h = bbox
    H, W = img_bgr.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    return img_bgr[y0:y1, x0:x1]


def recognize_row(img_bgr: np.ndarray, region: Dict, recognizer) -> List[Optional[str]]:
    """
    對一個牌區塊(可能含多張相鄰牌)做辨識,容許切割偏移:
    - 模板統一縮到「卡片尺寸」(寬 ≈ CARD_ASPECT × 區塊高)。
    - 每張牌取以預期位置為中心、加寬的切片,讓 matchTemplate 在其中滑動找最佳位置。
    比 CardRecognizer.recognize_cards 的等寬硬切更耐偏移。
    """
    x, y, w, h = region["bbox"]
    n = max(1, int(region["num_cards"]))
    row = crop(img_bgr, region["bbox"], pad=2)
    rh, rw = row.shape[:2]
    card_w = max(8, int(round(CARD_ASPECT * rh)))
    pitch = rw / n
    out: List[Optional[str]] = []
    for i in range(n):
        cx = (i + 0.5) * pitch
        half = card_w * 0.75               # 切片半寬:留滑動空間
        x0 = max(0, int(cx - half))
        x1 = min(rw, int(cx + half))
        sl = row[:, x0:x1]
        if sl.shape[1] < 8:
            out.append(None)
            continue
        tw = min(card_w, sl.shape[1])
        best, best_s = None, 0.0
        for card, tmpl in recognizer.templates.items():
            t = cv2.resize(tmpl, (tw, rh))
            if t.shape[0] > sl.shape[0] or t.shape[1] > sl.shape[1]:
                continue
            res = cv2.matchTemplate(sl, t, cv2.TM_CCOEFF_NORMED)
            _, mv, _, _ = cv2.minMaxLoc(res)
            if mv > best_s:
                best_s, best = mv, card
        out.append(best if best_s >= recognizer.threshold else None)
    return out
