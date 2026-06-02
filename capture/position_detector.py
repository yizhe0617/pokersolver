"""
capture/position_detector.py
位置/按鈕偵測模組 — 偵測莊家按鈕(黃色圓形「D」)並推斷英雄座位的 oop/ip 角色。

核心想法:
- 莊家按鈕通常是帶有白色「D」字的黃色實心圓形標記。
- 用 HSV 色彩空間抓出黃色區域 → 形態學清雜訊 → 找輪廓 →
  以「圓形度」和「面積」雙重篩選，找出最符合的候選圓。
- heads-up/6max 簡化判斷：英雄座位通常在視窗下方；
  按鈕中心若落在影像下半部（同側英雄），代表英雄目前持有按鈕 → IP；
  反之按鈕在對手側（上半部）→ 英雄為 OOP。

已知限制:
- 目前僅使用按鈕中心相對影像高度的粗略規則，並非完整的 6-max 位置推算。
- 若桌子版面客製化（按鈕顏色非黃色、或圓形標記不存在），偵測會失敗。
- 多人桌位置判斷需完整座位辨識，請見 TODO: detect_seats。
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

# ──────────────────────────────────────────────────────────────
# 黃色按鈕的 HSV 篩選範圍
# N8 綠色體驗場德扑的莊家按鈕為飽和黃色實心圓
# ──────────────────────────────────────────────────────────────

# 黃色的色相範圍：OpenCV H 通道為 0-179；黃色約 20-38
_BTN_H_LOW  = 18    # 略向橙色方向放寬，容許環境光偏色
_BTN_H_HIGH = 40
_BTN_S_LOW  = 120   # 排除白/灰（低飽和）
_BTN_S_HIGH = 255
_BTN_V_LOW  = 150   # 排除暗色
_BTN_V_HIGH = 255

# 圓形度閾值：4π·面積 / 周長² > 此值才視為「夠圓」
_CIRCULARITY_THRESH = 0.60

# 面積佔整張影像的比例上下限（相對整幅影像）
_AREA_FRAC_MIN = 0.0002
_AREA_FRAC_MAX = 0.01


def detect_button(img_bgr: np.ndarray) -> Optional[Dict]:
    """
    在截圖中偵測莊家按鈕（黃色圓形「D」標記）。

    演算步驟:
    1. 轉 HSV → 抓黃色遮罩。
    2. 閉運算填補字元孔洞，開運算去小雜點。
    3. 找外輪廓；計算每個輪廓的面積與圓形度。
    4. 篩選：面積在合理範圍 AND 圓形度 > 閾值。
    5. 取「圓形度最高、面積最大」的候選輪廓回傳。

    Parameters
    ----------
    img_bgr : np.ndarray
        BGR 格式的截圖（全視窗或牌桌裁切圖皆可）。

    Returns
    -------
    dict | None
        ``{'bbox': (x, y, w, h), 'cx': float, 'cy': float}``
        或 ``None``（未偵測到）。
    """
    H, W = img_bgr.shape[:2]
    img_area = H * W

    # ── 1. HSV 遮罩 ──
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array([_BTN_H_LOW,  _BTN_S_LOW,  _BTN_V_LOW],  dtype=np.uint8)
    upper = np.array([_BTN_H_HIGH, _BTN_S_HIGH, _BTN_V_HIGH], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)

    # ── 2. 形態學：先閉運算填孔（5×5），再開運算去小雜點（3×3）──
    kernel_close = np.ones((5, 5), dtype=np.uint8)
    kernel_open  = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel_open)

    # ── 3. 找外輪廓 ──
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best: Optional[Dict] = None
    best_score = -1.0  # 綜合評分（圓形度為主，面積為輔）

    for c in contours:
        area = cv2.contourArea(c)

        # 面積篩選（相對整幅影像）
        area_frac = area / img_area
        if not (_AREA_FRAC_MIN <= area_frac <= _AREA_FRAC_MAX):
            continue

        # 圓形度篩選
        perimeter = cv2.arcLength(c, closed=True)
        if perimeter < 1e-6:
            continue
        circularity = (4.0 * math.pi * area) / (perimeter ** 2)
        if circularity < _CIRCULARITY_THRESH:
            continue

        # 綜合評分：圓形度為主要因素，面積對數作為次要（偏好較大的圓）
        score = circularity + 0.1 * math.log1p(area)

        if score > best_score:
            best_score = score
            x, y, w, h = cv2.boundingRect(c)
            best = {
                "bbox": (x, y, w, h),
                "cx":   float(x + w / 2.0),
                "cy":   float(y + h / 2.0),
            }

    return best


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
# TODO: detect_seats — 6-max 完整座位偵測（後續迭代實作）
# 規劃：偵測每個座位的籌碼/頭像框中心，結合按鈕位置計算 UTG/HJ/CO/BTN/SB/BB；
#        再對應英雄座位給出精確的 oop/ip 或完整位置名稱。
# ──────────────────────────────────────────────────────────────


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
