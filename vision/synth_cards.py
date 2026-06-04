"""
vision/synth_cards.py
合成 N8 風格卡牌(「彩底白字」:♠暗 / ♥紅 / ♦藍 / ♣綠 底 + 白色點數與花色)。

提供 make_card(rank, suit) → (bgr, alpha),可指定尺寸;用於 synth_dataset 合成訓練圖。
52 類別固定順序見 CLASSES(index = 類別 id)。
"""
from typing import Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

RANKS = "23456789TJQKA"
SUITS = "shdc"
# 52 張牌 + 卡背(back,index 52)= 53 類。
# 'back' = 一位對手「還在牌局」的整副蓋牌(**兩張卡背一起框成一個物件**):
#   - 1 個 back 偵測 = 1 位對手 → 直接數框=對手數(免配對群聚)。
#   - 雙卡圖案比單張更獨特 → 不易與桌邊/國旗等「單塊紅」混淆(色/模板自動法踩過此雷)。
CLASSES = [r + s for r in RANKS for s in SUITS] + ["back"]   # 53,index 即 class id
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

# N8 彩底(BGR)— 由真實截圖取色校正(較不飽和;合成時再加顏色抖動做域隨機化)
_SUIT_BGR = {
    "s": (55, 50, 48),    # 黑桃:暗(近黑)
    "h": (55, 50, 175),   # 紅心:紅
    "d": (165, 128, 89),  # 方塊:藍(實測真實卡身均值)
    "c": (78, 145, 88),   # 梅花:綠
}
_SUIT_SYM = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}
_ARIAL = r"C:\Windows\Fonts\arialbd.ttf"
_SYMB = r"C:\Windows\Fonts\seguisym.ttf"


def make_card(rank: str, suit: str, w: int = 72, h: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """回傳 (bgr[h,w,3], alpha[h,w]);alpha 為圓角卡的遮罩(0/255)。"""
    bgr = _SUIT_BGR[suit]
    rgb = (bgr[2], bgr[1], bgr[0])
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    rad = max(4, int(w * 0.12))
    d.rounded_rectangle([1, 1, w - 2, h - 2], radius=rad, fill=rgb + (255,))

    disp = "10" if rank == "T" else rank
    sym = _SUIT_SYM[suit]
    white = (255, 255, 255, 255)
    f_rank = ImageFont.truetype(_ARIAL, max(10, int(h * 0.26)))
    f_suit = ImageFont.truetype(_SYMB, max(9, int(h * 0.22)))
    f_big = ImageFont.truetype(_ARIAL, max(16, int(h * 0.46)))

    # 左上角:點數 + 花色 pip
    d.text((int(w * 0.07), int(h * 0.02)), disp, font=f_rank, fill=white)
    d.text((int(w * 0.09), int(h * 0.30)), sym, font=f_suit, fill=white)
    # 中央大點數(N8 風格)
    tb = d.textbbox((0, 0), disp, font=f_big)
    tw = tb[2] - tb[0]
    d.text(((w - tw) / 2 - tb[0], int(h * 0.42)), disp, font=f_big, fill=white)

    arr = np.array(img)
    bgr_img = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
    alpha = arr[:, :, 3]
    return bgr_img, alpha


def sheet() -> np.ndarray:
    """產生 52 張卡的拼貼圖(肉眼比對用)。"""
    cards = [make_card(r, s)[0] for r in RANKS for s in SUITS]
    rows = []
    for i in range(0, 52, 13):
        rows.append(np.hstack([cv2.copyMakeBorder(c, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=(30, 30, 30))
                               for c in cards[i:i + 13]]))
    return np.vstack(rows)


if __name__ == "__main__":
    cv2.imwrite("synth_cards_sheet.png", sheet())
    print("wrote synth_cards_sheet.png", len(CLASSES), "classes")
