"""
capture/position_detector.py
位置/按鈕偵測模組 — 偵測莊家按鈕(黃色圓形「D」)並推斷英雄座位的 oop/ip 角色。

核心想法:
- 莊家按鈕是帶有黑色「D」字的黃/金色實心圓形標記，坐落在綠色桌毯(felt)上。
- 用 HSV 色彩空間抓出黃/金色區域（涵蓋清晰截圖的純黃以及串流壓縮後的金黃色調）
  → 形態學清雜訊 → 找輪廓 →
  以「圓形度」+「長寬比」+「綠色桌毯背景」三重篩選，找出最符合的候選圓。
- 6-max 完整位置推算：按鈕相對比例座標對應到 6 個固定錨點，
  算出 offset(btn_seat - hero_seat) 再查表。

干擾物排除策略（五道篩選）:
1. 顏色：H=14-35（黃/金），S>60，V>90；排除橙火效果及黃綠色圓點（H>35）
2. 中心像素亮度：中心點 V ≥ 120；排除半透明文字覆蓋層（如「0.5 BB」底色偏暗）
3. 最小短邊尺寸：bbox 短邊 ≥ 12px；排除細窄文字框（如「.5 BB」bbox 高度=11px）
4. 綠色桌毯背景：按鈕周圍至少 40% 的採樣點為綠色桌毯色（H=50-95 或 130-162）
   → 排除：玩家座位號碼牌(在黑/暗背景)、emoji 表情(在黑色 UI 欄)、
           桌台邊框(在棕色背景)、旗幟標誌(在玩家面板上)
5. Y 軸截斷：排除影像底部 16% 的 UI 列（表情圖示、動作按鈕等）

已知限制:
- 在極小串流畫面中按鈕僅 8-12px，顏色因壓縮而偏金色（S 降低），
  仍可偵測但可靠度下降；置信度欄位反映此狀況。
- 若桌子版面客製化（按鈕顏色非黃/金色），偵測會失敗。
- detect_dealer_button() 為主要函式（加入中心亮度+短邊尺寸過濾）；
  detect_button() 為舊 API 向後相容包裝，呼叫 detect_dealer_button()。
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

# ──────────────────────────────────────────────────────────────
# 黃/金色按鈕的 HSV 篩選範圍
# 涵蓋兩種情境：
#   清晰截圖（955×658）: 純黃 H≈25, S≈200, V≈230
#   串流小圖（table ≈ 856×517）: 壓縮後金黃 H≈18, S≈120, V≈170
# ──────────────────────────────────────────────────────────────
_BTN_H_LOW  = 14    # 向金色方向放寬
_BTN_H_HIGH = 35    # 上限 35：排除黃綠色位置指示圓點（H≈39）
                    # 確認所有真實莊家按鈕 H≤28（清晰截圖 H≈28，串流壓縮 H≈15-21）
_BTN_S_LOW  = 60    # 串流壓縮後飽和度降低，放寬到 60
_BTN_S_HIGH = 255
_BTN_V_LOW  = 90    # 排除暗色
_BTN_V_HIGH = 255

# 圓形度閾值（因按鈕有 D 字孔，輪廓不完整圓；放寬至 0.45 再靠背景過濾）
_CIRCULARITY_THRESH = 0.45

# 長寬比（short/long）下限：排除旗幟黃條等細長矩形
_ASPECT_THRESH = 0.45

# 尺寸：以影像短邊為基準，按鈕通常佔 1.5%-4%（含串流小圖）
_SIZE_MIN_FRAC = 0.010   # 佔影像短邊的最小比例
_SIZE_MAX_FRAC = 0.060   # 佔影像短邊的最大比例

# ── 新增：中心像素亮度下限 ──
# 莊家按鈕中心是純黃/金色實心區域，V ≥ 150（清晰）或 ≥ 100（串流壓縮）。
# 「0.5 BB」等文字覆蓋層的輪廓中心通常落在半透明暗色底上，V ≈ 40-80。
_BTN_CENTER_V_MIN = 100

# ── 新增：bbox 最小短邊（絕對像素數）──
# 莊家按鈕直徑約 14-22px（清晰）或 12-18px（串流）；文字框高度可低至 8-11px。
_BTN_MIN_SHORT_SIDE_PX = 12

# 桌毯 HSV 範圍（用於背景核驗）
# N8 支援多種桌毯顏色：
#   綠色桌毯：H=50-95
#   紫色/紫羅蘭桌毯：H=130-162
# 兩種桌毯共同特徵：S>60, V=35-160（排除黑色 UI 背景與白色文字）
_FELT_H_RANGES = [(50, 95), (130, 162)]   # (H_low, H_high) 多段色相範圍
_FELT_S_LOW  = 60
_FELT_V_LOW  = 35
_FELT_V_HIGH = 160

# 底部 UI 截斷比例（emoji、動作按鈕在最底 16% 內）
_Y_CUTOFF_FRAC = 0.84


def _is_on_green_felt(img_bgr: np.ndarray, cx: float, cy: float,
                      check_r: int = 18) -> bool:
    """
    在候選按鈕中心周圍採樣，確認背景是否為綠色桌毯。

    採樣點避開按鈕本體（±10px 內），掃描半徑 check_r 的矩形格點（間距 4px）。
    若至少 40% 的採樣點符合桌毯色（H=50-95, S>70, V=40-155），回傳 True。
    """
    H, W = img_bgr.shape[:2]
    icx, icy = int(round(cx)), int(round(cy))
    green_count = 0
    total = 0
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    for dy in range(-check_r, check_r + 1, 4):
        for dx in range(-check_r, check_r + 1, 4):
            if abs(dx) < 10 and abs(dy) < 10:
                continue   # 跳過按鈕本體
            ny, nx = icy + dy, icx + dx
            if not (0 <= ny < H and 0 <= nx < W):
                continue
            h_val, s_val, v_val = int(hsv[ny, nx, 0]), int(hsv[ny, nx, 1]), int(hsv[ny, nx, 2])
            total += 1
            in_felt_hue = any(lo <= h_val <= hi for lo, hi in _FELT_H_RANGES)
            if (in_felt_hue
                    and s_val > _FELT_S_LOW
                    and _FELT_V_LOW <= v_val <= _FELT_V_HIGH):
                green_count += 1
    if total == 0:
        return False
    return (green_count / total) >= 0.40


def detect_dealer_button(img_bgr: np.ndarray) -> Optional[Dict]:
    """
    在截圖中偵測莊家按鈕（黃/金色圓形「D」標記）。

    改良版（相較於舊版 detect_button 新增兩道過濾）:
    - 中心像素亮度 V ≥ 100：排除「0.5 BB」等半透明文字覆蓋（中心 V ≈ 40-80）。
    - bbox 最小短邊 ≥ 12px：排除細窄文字框（高度=11px 的 ".5 BB" 等）。

    演算步驟:
    1. 轉 HSV → 抓黃/金色遮罩（H=14-35, S>60, V>90）。
    2. 橢圓核閉運算（3×3）填補 D 字孔。
    3. 截斷底部 UI 列（y > 84% 影像高度）。
    4. 找外輪廓；計算面積、圓形度、長寬比、絕對尺寸。
    5. 篩選：
       a. 尺寸合理（比例 1%-6% 影像短邊）
       b. bbox 短邊 ≥ 12px（新增）
       c. 長寬比 ≥ 0.45（排除細長矩形）
       d. 圓形度 ≥ 0.45
       e. 中心像素 V ≥ 100（新增，排除暗色文字覆蓋）
       f. 背景為綠色桌毯（H=50-95 或 130-162）
    6. 取「圓形度 × 長寬比」分數最高的候選輪廓回傳。

    Parameters
    ----------
    img_bgr : np.ndarray
        BGR 格式的截圖（全視窗或牌桌裁切圖皆可）。

    Returns
    -------
    dict | None
        ``{'bbox': (x, y, w, h), 'cx': float, 'cy': float, 'circularity': float}``
        或 ``None``（未偵測到）。
    """
    H, W = img_bgr.shape[:2]
    short_side = min(H, W)
    y_cutoff = int(H * _Y_CUTOFF_FRAC)

    # ── 1. HSV 遮罩 ──
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array([_BTN_H_LOW,  _BTN_S_LOW,  _BTN_V_LOW],  dtype=np.uint8)
    upper = np.array([_BTN_H_HIGH, _BTN_S_HIGH, _BTN_V_HIGH], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    # ── 2. 閉運算填補 D 字孔（橢圓核 3×3）──
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    # ── 3. 截斷底部 UI 列 ──
    mask[y_cutoff:, :] = 0

    # ── 4. 找外輪廓 ──
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best: Optional[Dict] = None
    best_score = -1.0

    for c in contours:
        area = cv2.contourArea(c)
        if area < 8:
            continue

        x, y, cw, ch = cv2.boundingRect(c)
        sz = max(cw, ch)

        # ── 5a. 尺寸篩選（以影像短邊比例計算）──
        sz_frac = sz / short_side
        if not (_SIZE_MIN_FRAC <= sz_frac <= _SIZE_MAX_FRAC):
            continue

        # ── 5b. 最小短邊絕對尺寸（排除細窄文字框）──
        if min(cw, ch) < _BTN_MIN_SHORT_SIDE_PX:
            continue

        # ── 5c. 長寬比篩選（排除細長矩形旗幟等）──
        aspect = min(cw, ch) / (max(cw, ch) + 1e-6)
        if aspect < _ASPECT_THRESH:
            continue

        # ── 5d. 圓形度篩選 ──
        perimeter = cv2.arcLength(c, closed=True)
        if perimeter < 1e-6:
            continue
        circularity = (4.0 * math.pi * area) / (perimeter ** 2)
        if circularity < _CIRCULARITY_THRESH:
            continue

        cx_f = float(x + cw / 2.0)
        cy_f = float(y + ch / 2.0)

        # ── 5e. 中心像素亮度核驗（排除半透明文字覆蓋層）──
        icx, icy = int(round(cx_f)), int(round(cy_f))
        icx = max(0, min(W - 1, icx))
        icy = max(0, min(H - 1, icy))
        center_v = int(hsv[icy, icx, 2])
        if center_v < _BTN_CENTER_V_MIN:
            continue

        # ── 5f. 綠色桌毯背景核驗（最關鍵一道）──
        if not _is_on_green_felt(img_bgr, cx_f, cy_f):
            continue

        # ── 6. 綜合評分 ──
        score = circularity * aspect
        if score > best_score:
            best_score = score
            best = {
                "bbox":        (x, y, cw, ch),
                "cx":          cx_f,
                "cy":          cy_f,
                "circularity": circularity,
            }

    return best


def detect_button(img_bgr: np.ndarray) -> Optional[Dict]:
    """
    向後相容包裝：呼叫 detect_dealer_button()。

    舊有呼叫端（stream_advisor.py、table_reader.py 等）無需修改。

    Parameters
    ----------
    img_bgr : np.ndarray
        BGR 格式截圖。

    Returns
    -------
    dict | None
        同 detect_dealer_button()。
    """
    return detect_dealer_button(img_bgr)


def estimate_hero_role(
    img_bgr:      np.ndarray,
    hero_region:  Optional[Dict],
    board_region: Optional[Dict],
    button:       Optional[Dict],
) -> Optional[str]:
    """
    根據按鈕位置推斷英雄在本手牌的角色（oop / ip）。

    簡化規則（heads-up 或英雄固定坐下方的版型）:
    - 英雄的牌通常在視窗下半部。
    - Heads-up: 莊家（按鈕）後行動 = IP；
      若按鈕中心在影像下半部（y > H/2），代表按鈕靠近英雄座位側
      → 英雄持有按鈕 → 英雄為 IP。
    - 若按鈕偏上（靠近對手/公牌區）→ 英雄為 OOP。
    - 若 hero_region 可用，改以「按鈕 cy 是否比英雄 cy 更靠近影像中心」判斷：
      |btn_cy - img_center_y| < |hero_cy - img_center_y| → 按鈕偏上 → OOP；
      否則按鈕偏下（與英雄同側）→ IP。

    已知限制:
    - 此為粗略的幾何判斷，僅適用於 heads-up 或英雄固定坐底部的版型。
    - 6-max 完整位置推算需要先用 TODO: detect_seats 辨識所有座位。
    - 若按鈕偵測失敗（button 為 None），無法推斷，回傳 None。

    Parameters
    ----------
    img_bgr : np.ndarray
        BGR 格式截圖（用於取得影像尺寸）。
    hero_region : dict | None
        detect_table() 回傳的英雄牌區塊；含 'cy' 欄位。
    board_region : dict | None
        detect_table() 回傳的公牌區塊；目前預留備用。
    button : dict | None
        detect_button() 回傳的按鈕資訊；含 'cx', 'cy' 欄位。

    Returns
    -------
    'oop' | 'ip' | None
        英雄的位置角色；button 為 None 時回傳 None。
    """
    # 按鈕未偵測到，無法推斷
    if button is None:
        return None

    H, W = img_bgr.shape[:2]
    img_center_y = H / 2.0
    btn_cy = button["cy"]

    if hero_region is not None:
        hero_cy = hero_region["cy"]
        # 按鈕到影像中心的距離 vs. 英雄到影像中心的距離
        # 若按鈕比英雄更靠近影像中心（偏上），代表按鈕在對手側 → 英雄 OOP
        # 若按鈕比英雄更遠離影像中心（同在下方），代表按鈕與英雄同側 → 英雄 IP
        # 按鈕屬於離它最近的座位:若按鈕離英雄牌(hero_cy)比離其鏡像位置
        # (H - hero_cy,代表桌子對側=對手座位)更近 → 英雄持有按鈕 → 英雄 IP;
        # 反之按鈕在對手側 → 英雄 OOP。比單純「距中心」更穩(英雄牌常在最底)。
        mirror_cy = H - hero_cy
        if abs(btn_cy - hero_cy) <= abs(btn_cy - mirror_cy):
            return "ip"
        else:
            return "oop"
    else:
        # 無英雄牌位置資訊，純粹以按鈕 cy 相對影像中心判斷
        # 下半部 → 英雄側 → IP；上半部 → 對手側 → OOP
        if btn_cy > img_center_y:
            return "ip"
        else:
            return "oop"


# ──────────────────────────────────────────────────────────────
# 6-max 位置推算（按鈕偵測 + 座位角度映射）
# ──────────────────────────────────────────────────────────────

# N8 6-max 桌的座位錨點（比例座標，相對桌框 crop 尺寸）
# hero 固定是 seat_idx=0（底部中央）
_SEAT_ANCHORS_6MAX = [
    (0.50, 0.90),   # 0: hero（底部中央）
    (0.15, 0.72),   # 1: bottom-left
    (0.10, 0.38),   # 2: mid-left
    (0.50, 0.12),   # 3: top-center
    (0.85, 0.38),   # 4: mid-right
    (0.85, 0.72),   # 5: bottom-right
]

# offset(btn_seat - hero_seat) % 6 → 位置名稱
_OFFSET_TO_POSITION = {
    0: "BTN",  # hero 持鈕
    1: "SB",
    2: "BB",
    3: "UTG",
    4: "HJ",
    5: "CO",
}

# IP/OOP 映射（翻後簡化規則）
_POSITION_IP_OOP = {
    "BTN": "ip",
    "CO":  "ip",
    "HJ":  "ip",
    "UTG": "oop",
    "SB":  "oop",
    "BB":  "oop",
}


def estimate_position_6max(
    crop: "np.ndarray",
    button: "Optional[Dict]",
) -> "tuple[str, Optional[str]]":
    """
    根據按鈕偵測結果推算 hero 在 6-max 桌的位置名稱與 IP/OOP 角色。

    演算步驟:
    1. 若 button=None → fallback: 呼叫 estimate_hero_role 做幾何判斷 → 回傳 (role, None)
    2. 正規化按鈕中心座標為比例值
    3. 計算歐氏距離至各錨點，取最近的 btn_seat_idx
    4. offset = (btn_seat_idx - 0) % 6 → 查表得位置名稱
    5. 回傳 (hero_role, position_name)

    Parameters
    ----------
    crop   : BGR ndarray，桌框截取圖
    button : detect_button() 回傳值（含 'cx','cy'）或 None

    Returns
    -------
    (hero_role: str, position_name: str | None)
        hero_role 永遠有值('ip'/'oop')，不會 crash；
        position_name 可能為 None（fallback 時）。
    """
    import math as _math

    H, W = crop.shape[:2]

    if button is None:
        # fallback: 純幾何判斷 IP/OOP
        role = estimate_hero_role(crop, None, None, None) or "ip"
        return (role, None)

    # 按鈕比例座標
    btn_rx = button["cx"] / W
    btn_ry = button["cy"] / H

    # 找最近錨點
    best_idx = 0
    best_dist = float("inf")
    for idx, (ax, ay) in enumerate(_SEAT_ANCHORS_6MAX):
        d = _math.hypot(btn_rx - ax, btn_ry - ay)
        if d < best_dist:
            best_dist = d
            best_idx = idx

    offset = best_idx % 6   # hero 固定 seat=0
    position_name = _OFFSET_TO_POSITION.get(offset, "BTN")
    hero_role = _POSITION_IP_OOP.get(position_name, "ip")

    return (hero_role, position_name)


# ──────────────────────────────────────────────────────────────
# 混合式位置偵測（盲注 OCR 為主 + 按鈕為輔）
# ──────────────────────────────────────────────────────────────

# (hero_seat - bb_seat) % 6 → hero 位置
# 順時針順序：BTN → SB → BB → UTG → HJ → CO → (BTN)
# hero 比 BB 逆時針幾格：
#   hero == BB  → (0 - bb_offset) = 0 → BB
#   hero =  SB  →  (SB 比 BB 逆時針 1 格) → 5 (因為 SB 是 BB 前一個，即 (0-1)%6=5)
# 等效映射：
#   (0 - (bb_seat - hero_seat)) % 6 = (hero_seat - bb_seat) % 6
_HERO_BB_OFFSET_TO_POSITION = {
    0: "BB",   # hero == BB
    1: "UTG",  # hero 比 BB 順時針 1 格
    2: "HJ",
    3: "CO",
    4: "BTN",
    5: "SB",   # hero 比 BB 逆時針 1 格 (= 順時針 5 格)
}

# 盲注 OCR 偵測參數
# 搜尋範圍：綠氈中央區域（排除底部英雄區與頂部對手區）
_BLIND_SEARCH_X1_FRAC = 0.05   # 搜尋 x 起始比例
_BLIND_SEARCH_X2_FRAC = 0.95   # 搜尋 x 結束比例
_BLIND_SEARCH_Y1_FRAC = 0.10   # 搜尋 y 起始比例（排除最上方玩家名字）
_BLIND_SEARCH_Y2_FRAC = 0.80   # 搜尋 y 結束比例（排除英雄底部 UI）


def _parse_blind_value(text: str) -> Optional[float]:
    """
    解析盲注文字回浮點數（BB 單位）。
    接受：'0.5 BB'、'0.5BB'、'1 BB'、'1BB'、'.5BB' 等。
    回傳浮點數或 None。
    """
    import re
    t = text.strip().lower().replace(" ", "")
    # 找「數字+bb」格式
    m = re.search(r"([\d]*\.?[\d]+)\s*bb", t)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            return None
    return None


def _find_blind_seats(
    crop: np.ndarray,
    ocr,
    debug: bool = False,
) -> "tuple[Optional[int], Optional[int], Optional[dict], Optional[dict]]":
    """
    在 crop（桌框截取）中用 OCR 找 SB（0.5 BB）與 BB（1 BB）的籌碼文字，
    並映射到最近的 _SEAT_ANCHORS_6MAX 座位索引。

    Parameters
    ----------
    crop : BGR ndarray
    ocr  : OCRReader 實例（需有 run_ocr_pos 方法）
    debug: True 時印偵測細節

    Returns
    -------
    (sb_seat_idx, bb_seat_idx, sb_info, bb_info)
        sb_seat_idx / bb_seat_idx : int 或 None（找不到時）
        sb_info / bb_info : {'rx': float, 'ry': float, 'text': str} 或 None
    """
    import math as _math

    if ocr is None:
        return None, None, None, None

    H, W = crop.shape[:2]
    # 截取搜尋區域
    x0 = int(W * _BLIND_SEARCH_X1_FRAC)
    x1 = int(W * _BLIND_SEARCH_X2_FRAC)
    y0 = int(H * _BLIND_SEARCH_Y1_FRAC)
    y1 = int(H * _BLIND_SEARCH_Y2_FRAC)
    roi = crop[y0:y1, x0:x1]
    if roi.size == 0:
        return None, None, None, None

    # OCR 取帶位置的文字片段
    try:
        ocr_results = ocr.run_ocr_pos(roi)   # [(text, cx, cy), ...]
    except Exception as e:
        if debug:
            print(f"[blind_ocr] run_ocr_pos 失敗: {e}")
        return None, None, None, None

    if debug:
        print(f"[blind_ocr] OCR 原始結果: {ocr_results}")

    sb_cand = None   # {'rx', 'ry', 'text', 'val'}
    bb_cand = None

    for text, rx_roi, ry_roi in ocr_results:
        val = _parse_blind_value(text)
        if val is None:
            continue
        # 換算回 crop 比例座標
        rx = (x0 + rx_roi) / W
        ry = (y0 + ry_roi) / H
        info = {"rx": rx, "ry": ry, "text": text, "val": val}

        # 0.5 BB 為 SB；1 BB 為 BB（允許些微誤差，0.4-0.6 / 0.8-1.2）
        if 0.4 <= val <= 0.6:
            # SB 候選：選離 hero 座位（0.5, 0.9）較遠的（SB 下注在桌面中央附近）
            if sb_cand is None:
                sb_cand = info
            elif _math.hypot(rx - 0.5, ry - 0.9) > _math.hypot(sb_cand["rx"] - 0.5, sb_cand["ry"] - 0.9):
                sb_cand = info
        elif 0.85 <= val <= 1.15:
            # BB 候選：選離座位錨點最近的
            if bb_cand is None:
                bb_cand = info
            # 若有多個 1BB 候選，取距離所有非 hero 錨點更近的
            # （保守策略：先取第一個）

    if debug:
        print(f"[blind_ocr] SB 候選: {sb_cand}")
        print(f"[blind_ocr] BB 候選: {bb_cand}")

    def _nearest_seat(rx, ry):
        best_idx, best_d = 0, float("inf")
        for idx, (ax, ay) in enumerate(_SEAT_ANCHORS_6MAX):
            d = _math.hypot(rx - ax, ry - ay)
            if d < best_d:
                best_d = d
                best_idx = idx
        return best_idx, best_d

    sb_seat, sb_dist = (None, None)
    bb_seat, bb_dist = (None, None)
    sb_info_out, bb_info_out = None, None

    if sb_cand is not None:
        idx, d = _nearest_seat(sb_cand["rx"], sb_cand["ry"])
        sb_seat = idx
        sb_dist = d
        sb_info_out = sb_cand
        if debug:
            print(f"[blind_ocr] SB → seat {idx} (dist={d:.3f})")

    if bb_cand is not None:
        idx, d = _nearest_seat(bb_cand["rx"], bb_cand["ry"])
        bb_seat = idx
        bb_dist = d
        bb_info_out = bb_cand
        if debug:
            print(f"[blind_ocr] BB → seat {idx} (dist={d:.3f})")

    # 交叉確認：SB 應比 BB 順時針晚一格（SB_seat = (BB_seat - 1) % 6）
    if sb_seat is not None and bb_seat is not None:
        expected_sb = (bb_seat - 1) % 6
        if sb_seat != expected_sb:
            if debug:
                print(f"[blind_ocr] 警告：SB seat={sb_seat} 不符合 BB seat={bb_seat} 的預期 {expected_sb}，以距離較小者為準")
            # 以較可信的那個（距離較小的）為準
            if sb_dist is not None and bb_dist is not None:
                if sb_dist < bb_dist:
                    # 以 SB 為準，重算 BB
                    bb_seat = (sb_seat + 1) % 6
                else:
                    # 以 BB 為準，重算 SB
                    sb_seat = (bb_seat - 1) % 6

    return sb_seat, bb_seat, sb_info_out, bb_info_out


def estimate_position_hybrid(
    crop: np.ndarray,
    ocr,
    button: "Optional[Dict]" = None,
    debug: bool = False,
) -> "tuple[Optional[str], Optional[str], str]":
    """
    混合式 hero 位置偵測（盲注 OCR 為主 + 莊家按鈕為輔）。

    演算步驟：
    1. 盲注偵測（主）：在 crop 中找「0.5 BB」（SB）與「1 BB」（BB）文字，
       映射到最近的座位錨點，由 BB 座位推算 hero 位置。
    2. 按鈕交叉確認（輔）：若 detect_dealer_button 找到按鈕，驗證
       btn_seat == (sb_seat - 1) % 6（BTN 在 SB 前一個）。
       一致 → confidence='high'；不一致 → 以盲注為準，confidence='medium'。
    3. Fallback：盲注讀不到 → 改用 estimate_position_6max（按鈕幾何）。
       兩者都讀不到 → (None, None, 'low')。

    Parameters
    ----------
    crop   : BGR ndarray，桌框截取圖
    ocr    : OCRReader 實例（需有 run_ocr_pos 方法），可為 None（啟動 fallback）
    button : detect_button() 回傳值（含 'cx','cy'）或 None
    debug  : True 時印偵測細節

    Returns
    -------
    (hero_role, position_name, confidence)
        hero_role    : 'ip' | 'oop' | None
        position_name: 'BTN'|'SB'|'BB'|'UTG'|'HJ'|'CO' | None
        confidence   : 'high' | 'medium' | 'low'
            'high'   = 盲注+按鈕均一致
            'medium' = 盲注有效但按鈕不一致，或只有盲注無按鈕
            'low'    = 純按鈕幾何 fallback，或兩者都讀不到
    """
    import math as _math

    H, W = crop.shape[:2]

    # ── 1. 盲注偵測 ─────────────────────────────────────────────
    sb_seat, bb_seat, sb_info, bb_info = _find_blind_seats(crop, ocr, debug=debug)

    if debug:
        print(f"[hybrid] SB seat={sb_seat}, BB seat={bb_seat}")

    if bb_seat is not None:
        # 由 BB 座位推算 hero 位置
        # (hero_seat=0 比 bb_seat 偏移幾格順時針)
        offset = (0 - bb_seat) % 6
        position_name = _HERO_BB_OFFSET_TO_POSITION.get(offset, "BB")
        hero_role = _POSITION_IP_OOP.get(position_name, "ip")

        if debug:
            print(f"[hybrid] BB offset={offset} → pos={position_name}, role={hero_role}")

        confidence = "medium"  # 預設：盲注有效，待按鈕確認

        # ── 2. 按鈕交叉確認 ──────────────────────────────────────
        if button is not None:
            btn_rx = button["cx"] / W
            btn_ry = button["cy"] / H
            # 找按鈕最近座位
            best_btn_idx, best_d = 0, float("inf")
            for idx, (ax, ay) in enumerate(_SEAT_ANCHORS_6MAX):
                d = _math.hypot(btn_rx - ax, btn_ry - ay)
                if d < best_d:
                    best_d = d
                    best_btn_idx = idx

            # BTN 應在 SB 前一個，SB 在 BB 前一個
            # 若 sb_seat 已知：BTN = (sb_seat - 1) % 6
            # 若 sb_seat 未知：BTN = (bb_seat - 2) % 6
            if sb_seat is not None:
                expected_btn = (sb_seat - 1) % 6
            else:
                expected_btn = (bb_seat - 2) % 6

            if best_btn_idx == expected_btn:
                confidence = "high"
                if debug:
                    print(f"[hybrid] 按鈕 seat={best_btn_idx} 符合預期 {expected_btn} → confidence=high")
            else:
                if debug:
                    print(f"[hybrid] 按鈕 seat={best_btn_idx} 不符合預期 {expected_btn} → 以盲注為準 confidence=medium")
        else:
            # 無按鈕資訊，盲注單獨有效
            if sb_seat is not None:
                # SB+BB 均有，互相驗證過，信心稍高
                confidence = "medium"
            else:
                confidence = "medium"

        return (hero_role, position_name, confidence)

    # ── 3. 盲注失敗 → 純按鈕幾何 fallback ─────────────────────
    if debug:
        print("[hybrid] 盲注 OCR 失敗，fallback 到 estimate_position_6max")

    if button is not None:
        hero_role, position_name = estimate_position_6max(crop, button)
        return (hero_role, position_name, "low")

    # 兩者都讀不到
    return (None, None, "low")


# ──────────────────────────────────────────────────────────────
# 合成測試
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    合成測試：
    1. 用 numpy/OpenCV 繪製一張深綠底圖。
    2. 在指定位置畫一個黃色實心圓 + 白色「D」文字模擬莊家按鈕。
    3. 驗證 detect_button() 找到的中心與預期位置的誤差 < 18px。
    4. 給假的 hero_region（cy 偏大，模擬英雄在下方）驗證
       estimate_hero_role() 回傳合法的 'oop' 或 'ip'，且不拋出例外。
    """
    import sys

    # ── 繪製合成測試圖 ──
    IMG_W, IMG_H = 1280, 720
    # 深綠色牌桌背景
    canvas = np.full((IMG_H, IMG_W, 3), (30, 100, 30), dtype=np.uint8)

    # 莊家按鈕位置（圓心）
    BTN_CX, BTN_CY = 700, 230
    BTN_RADIUS = 18

    # 畫黃色實心圓
    cv2.circle(canvas, (BTN_CX, BTN_CY), BTN_RADIUS, (0, 220, 220), thickness=-1)

    # 在圓上疊加白色「D」
    font_scale = 0.7
    thickness  = 2
    text       = "D"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    text_x = BTN_CX - tw // 2
    text_y = BTN_CY + th // 2
    cv2.putText(canvas, text, (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)

    # ── 測試 1：detect_button ──
    result = detect_button(canvas)
    print(f"[detect_button] result = {result}")

    assert result is not None, "detect_button() 應偵測到黃色圓形按鈕，但回傳 None"

    dist = math.hypot(result["cx"] - BTN_CX, result["cy"] - BTN_CY)
    print(f"[detect_button] 中心誤差 = {dist:.1f} px（上限 18 px）")
    assert dist < 18, (
        f"detect_button() 回傳中心 ({result['cx']:.1f}, {result['cy']:.1f}) "
        f"與預期 ({BTN_CX}, {BTN_CY}) 誤差 {dist:.1f} px，超過允許值 18 px"
    )
    print("[detect_button] PASS OK")

    # ── 測試 2：estimate_hero_role（有 hero_region）──
    # 英雄牌在畫面下方（cy = 600），公牌在中央（cy = 350）
    fake_hero_region  = {"bbox": (540, 570, 200, 80), "cx": 640.0, "cy": 610.0, "num_cards": 2}
    fake_board_region = {"bbox": (400, 310, 480, 80), "cx": 640.0, "cy": 350.0, "num_cards": 3}

    role_with_hero = estimate_hero_role(canvas, fake_hero_region, fake_board_region, result)
    print(f"[estimate_hero_role] (有 hero_region) role = {role_with_hero}")
    assert role_with_hero in ("oop", "ip"), (
        f"estimate_hero_role() 應回傳 'oop' 或 'ip'，但回傳 {role_with_hero!r}"
    )
    print("[estimate_hero_role] PASS OK")

    # ── 測試 3：estimate_hero_role（無 hero_region）──
    role_no_hero = estimate_hero_role(canvas, None, None, result)
    print(f"[estimate_hero_role] (無 hero_region) role = {role_no_hero}")
    assert role_no_hero in ("oop", "ip"), (
        f"estimate_hero_role() 無 hero_region 時應回傳 'oop' 或 'ip'，但回傳 {role_no_hero!r}"
    )
    print("[estimate_hero_role] PASS OK")

    # ── 測試 4：button 為 None 時應回傳 None ──
    role_none = estimate_hero_role(canvas, fake_hero_region, fake_board_region, None)
    assert role_none is None, (
        f"button 為 None 時 estimate_hero_role() 應回傳 None，但回傳 {role_none!r}"
    )
    print("[estimate_hero_role] button=None -> None PASS OK")

    print("\n全部測試通過。")
    sys.exit(0)
