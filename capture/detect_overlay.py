"""
capture/detect_overlay.py
即時偵測畫框視覺化(校正 / 測試用)。

抓 N8 牌桌視窗 → 偵測公牌 / 英雄牌 → 在畫面上畫框 + 標出辨識的牌 →
以 OpenCV 視窗顯示(每桌一個視窗),按 q 結束。

用途:讓使用者直接看「有沒有辨識到、框有沒有貼對」,並找出花色誤判的案例。
- 即時模式:run()(N8 開啟時抓視窗)。
- 離線模式:run(samples_dir=...)(跑 samples 資料夾的截圖,按任意鍵下一張)。

辨識法(N8 彩底白字):點數=OCR 白字、花色=卡片背景色(見 n8_detector)。
板牌帶 / 英雄帶位置為相對視窗比例,視窗大小不同(4 桌 / 8 桌)會自動適應。
"""

import glob
import time
from typing import List, Tuple

import cv2
import numpy as np

from utils.logger import logger
from capture.window_finder import find_poker_windows, grab_window_np
from capture.ocr_reader import OCRReader
from capture.n8_detector import suit_from_color, rank_from_ocr
from capture.position_detector import detect_button

# 相對視窗的偵測帶 (y0, y1, x0, x1)
BOARD_BAND = (0.28, 0.62, 0.18, 0.82)
HERO_BAND = (0.64, 0.92, 0.34, 0.66)   # 英雄座位在底部中央


def _cols_in_band(img_bgr: np.ndarray, band) -> List[Tuple[int, int, int, int]]:
    H, W = img_bgr.shape[:2]
    y0, y1, x0, x1 = [int(b * d) for b, d in zip(band, [H, H, W, W])]
    sub = img_bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 160), (180, 90, 255))
    dil = cv2.dilate(white, np.ones((9, 5), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bh, bw = y1 - y0, x1 - x0
    out = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if 0.22 * bh <= h <= 0.95 * bh and 0.025 * bw <= w <= 0.22 * bw:
            out.append((x + x0, y + y0, w, h))
    return sorted(out)


def annotate(img_bgr: np.ndarray, ocr) -> np.ndarray:
    """回傳畫上偵測框 + 辨識牌名的影像副本。"""
    vis = img_bgr.copy()
    for band, color, tag in [(BOARD_BAND, (255, 90, 0), "board"),
                             (HERO_BAND, (0, 70, 255), "hero")]:
        for x, y, w, h in _cols_in_band(img_bgr, band):
            crop = img_bgr[max(0, y - 4):y + h + 6, max(0, x - 3):x + w + 4]
            rk = rank_from_ocr(crop, ocr)
            if rk == "?":
                continue   # OCR 失敗 → 視為非牌(底池文字/籌碼)
            label = rk + suit_from_color(crop)
            cv2.rectangle(vis, (x - 3, y - 4), (x + w + 4, y + h + 6), color, 2)
            cv2.putText(vis, label, (x - 3, max(12, y - 7)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    # 莊家按鈕(黃色 D 圓)
    btn = detect_button(img_bgr)
    if btn:
        bx, by, bw, bh = btn["bbox"]
        cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (0, 255, 255), 2)
        cv2.putText(vis, "BTN", (bx, max(12, by - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
    return vis


def run(title_key: str = "德扑", samples_dir: str = None, poll: float = 0.4):
    """
    即時(或離線)顯示偵測畫框。按 q 離開。
    samples_dir 給定時跑截圖(按任意鍵換下一張)。
    """
    ocr = OCRReader()

    if samples_dir:
        files = sorted(glob.glob(samples_dir.rstrip("/\\") + "/*.png"))
        logger.info(f"離線模式:{len(files)} 張截圖,按任意鍵下一張、q 離開")
        for f in files:
            img = cv2.imread(f)
            if img is None:
                continue
            cv2.imshow("N8 偵測 (samples)", annotate(img, ocr))
            if (cv2.waitKey(0) & 0xFF) == ord("q"):
                break
        cv2.destroyAllWindows()
        return

    logger.info(f"即時模式:尋找標題含「{title_key}」的 N8 視窗,按 q 離開")
    try:
        while True:
            wins = find_poker_windows(title_key)
            if not wins:
                blank = np.full((180, 520, 3), (30, 30, 30), dtype=np.uint8)
                cv2.putText(blank, f"no N8 window ('{title_key}')", (20, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
                cv2.imshow("N8 detect", blank)
            for i, w in enumerate(wins):
                img = grab_window_np(w)
                if img is None:
                    continue
                cv2.imshow(f"N8 detect #{i + 1}", annotate(img, ocr))
            if (cv2.waitKey(max(1, int(poll * 1000))) & 0xFF) == ord("q"):
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import sys
    sd = sys.argv[1] if len(sys.argv) > 1 else None
    run(samples_dir=sd)
