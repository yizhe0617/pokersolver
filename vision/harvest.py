"""
vision/harvest.py
從實況串流自動採集「真實 N8 卡牌」並標註(用會動的 band+OCR 法)。

合成卡訓練的 YOLO 對真實畫面 domain gap 太大 → 改用真卡訓練。
本採集器:虛擬攝影機 → 各桌 hero/board 帶找白字卡欄 → OCR 點數 + 背景色花色 →
裁切「整張卡」存到 cards_real/<label>/(如 cards_real/Kd/000.png)。
以 phash 去重避免同一手重複存;每類設上限。

之後用 vision.synth_dataset 以這些真卡(取代合成卡)合成訓練圖再重訓 → 對真實畫面才準。

用法:PYTHONPATH=. python -m vision.harvest --seconds 300 --cap 60
"""
import argparse
import os
import time

import cv2
import numpy as np

from capture.virtual_cam import VirtualCam
from capture.ocr_reader import OCRReader
from capture.stream_reader import segment_tables, BOARD_Y, BOARD_X, HERO_Y, HERO_X, _rank_char
from capture.n8_detector import suit_from_color
from utils.logger import logger

OUT = r"C:/pokersolver/cards_real"


def _white_cols(sub):
    if sub.size == 0:
        return []
    h, w = sub.shape[:2]
    hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
    white = cv2.inRange(hsv, (0, 0, 160), (180, 90, 255))
    dil = cv2.dilate(white, np.ones((9, 5), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        x, y, cw, ch = cv2.boundingRect(c)
        if 0.20 * h <= ch <= 0.98 * h and 0.05 * w <= cw <= 0.32 * w and ch >= 1.15 * cw:
            out.append((x, y, cw, ch))
    return sorted(out)


def _phash(img):
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (8, 8)).astype(np.float32)
    return (g > g.mean()).flatten()


def _label_card(card, ocr):
    if card.size == 0:
        return None
    top = card[0:max(8, int(card.shape[0] * 0.55)), :]
    big = cv2.resize(top, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    try:
        poss = ocr.run_ocr_pos(big)
    except Exception:
        return None
    rk = None
    for txt, _, _ in poss:
        rk = _rank_char(txt)
        if rk:
            break
    if not rk:
        return None
    su = suit_from_color(card)
    if su == "?":
        return None
    return rk + su


def harvest(seconds=300, per_class_cap=60):
    ocr = OCRReader()
    cam = VirtualCam()
    if not cam.ok:
        print("✗ 無攝影機;請先在 OBS 啟動虛擬攝影機")
        return
    counts, hashes = {}, {}
    saved = 0
    t_end = time.time() + seconds
    last_log = 0
    H = W = None
    while time.time() < t_end:
        frame = cam.read()
        if frame is None:
            time.sleep(0.02)
            continue
        H, W = frame.shape[:2]
        for (tx, ty, tw, th) in segment_tables(frame):
            for (Y, X) in [(HERO_Y, HERO_X), (BOARD_Y, BOARD_X)]:
                y0 = max(0, ty + int(Y[0] * th)); y1 = min(H, ty + int(Y[1] * th))
                x0 = max(0, tx + int(X[0] * tw)); x1 = min(W, tx + int(X[1] * tw))
                sub = frame[y0:y1, x0:x1]
                for (cx, cy, cw, ch) in _white_cols(sub):
                    px0 = max(0, cx - int(cw * 0.28)); px1 = min(sub.shape[1], cx + cw + int(cw * 0.28))
                    py0 = max(0, cy - int(ch * 0.10)); py1 = min(sub.shape[0], cy + ch + int(ch * 0.20))
                    card = sub[py0:py1, px0:px1]
                    label = _label_card(card, ocr)
                    if not label:
                        continue
                    if counts.get(label, 0) >= per_class_cap:
                        continue
                    ph = _phash(card)
                    seen = hashes.setdefault(label, [])
                    if any(int((ph != h).sum()) < 6 for h in seen):
                        continue   # 與近期樣本太像 → 跳過
                    seen.append(ph)
                    d = os.path.join(OUT, label)
                    os.makedirs(d, exist_ok=True)
                    cv2.imwrite(os.path.join(d, f"{counts.get(label, 0):03d}.png"), card)
                    counts[label] = counts.get(label, 0) + 1
                    saved += 1
        if time.time() - last_log > 8:
            last_log = time.time()
            logger.info(f"採集中… saved={saved} classes={len(counts)}/52 "
                        f"剩 {int(t_end - time.time())}s")
    cam.release()
    print(f"\n採集完成:saved={saved}, classes={len(counts)}/52")
    print("各類數量:", dict(sorted(counts.items())))
    missing = [r + s for r in "23456789TJQKA" for s in "shdc" if (r + s) not in counts]
    print("尚缺:", missing)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=300)
    ap.add_argument("--cap", type=int, default=60)
    args = ap.parse_args()
    harvest(args.seconds, args.cap)
