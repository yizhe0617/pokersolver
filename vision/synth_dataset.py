"""
vision/synth_dataset.py
合成 YOLO 訓練集:把 synth_cards 的卡牌隨機貼到背景圖 → 自動產生 YOLO 標註(免手工)。

特點:
  - 卡牌隨機尺寸/位置(可成簇,模擬 hero 2 張、board 3–5 張)→ 教 YOLO「不靠固定位置」。
  - 影像增強:亮度/對比、模糊、雜訊、輕微色偏 → 提升對真實串流的泛化。
  - 輸出 ultralytics 標準結構:images/{train,val}、labels/{train,val}、data.yaml。

用法:
  python -m vision.synth_dataset --out dataset --bg _debug --train 800 --val 120
背景圖:給真實牌桌截圖最好(學會在桌面情境中找牌);不足時自動補合成氈面。
"""
import argparse
import glob
import os
import random
from typing import List, Tuple

import cv2
import numpy as np

from vision.synth_cards import make_card, CLASSES, CLASS_TO_ID, RANKS, SUITS


def _load_backgrounds(bg_dir: str, size: Tuple[int, int]) -> List[np.ndarray]:
    W, H = size
    bgs = []
    for p in glob.glob(os.path.join(bg_dir, "*.png")) + glob.glob(os.path.join(bg_dir, "*.jpg")):
        im = cv2.imread(p)
        if im is None:
            continue
        h, w = im.shape[:2]
        if w < 200 or h < 150:
            continue
        bgs.append(cv2.resize(im, (W, H)))
    # 補幾張合成氈面背景(綠/紅/藍氈 + 雜訊),增加多樣性
    for base in [(60, 110, 50), (40, 40, 120), (110, 70, 30)]:
        felt = np.full((H, W, 3), base, np.uint8)
        felt = cv2.add(felt, (np.random.randn(H, W, 3) * 8).astype(np.int16).clip(-30, 30).astype(np.uint8))
        bgs.append(felt)
    return bgs


def _paste(canvas: np.ndarray, card_bgr: np.ndarray, alpha: np.ndarray, x: int, y: int):
    h, w = card_bgr.shape[:2]
    H, W = canvas.shape[:2]
    if x < 0 or y < 0 or x + w > W or y + h > H:
        return
    a = (alpha.astype(np.float32) / 255.0)[:, :, None]
    roi = canvas[y:y + h, x:x + w].astype(np.float32)
    canvas[y:y + h, x:x + w] = (a * card_bgr + (1 - a) * roi).astype(np.uint8)


def _augment(img: np.ndarray) -> np.ndarray:
    # 亮度/對比
    alpha = random.uniform(0.75, 1.25)
    beta = random.uniform(-25, 25)
    img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    # 輕微色偏(模擬不同氈色/串流壓縮)
    if random.random() < 0.5:
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[:, :, 0] = (hsv[:, :, 0] + random.randint(-6, 6)) % 180
        img = cv2.cvtColor(hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    # 模糊 / 雜訊
    if random.random() < 0.5:
        k = random.choice([3, 3, 5, 7])
        img = cv2.GaussianBlur(img, (k, k), 0)
    if random.random() < 0.4:
        img = cv2.add(img, (np.random.randn(*img.shape) * random.uniform(3, 10)).astype(np.int16).clip(-40, 40).astype(np.uint8))
    # JPEG 壓縮假影(模擬串流/YouTube 壓縮)→ 縮小 sim-to-real 落差
    if random.random() < 0.6:
        q = random.randint(28, 75)
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return img


# 預渲染 52 張基準卡(大尺寸),合成時直接縮放 → 避免每次貼都跑 PIL,快很多
_BASE_H = 220
_BASE = {rs: make_card(rs[0], rs[1], int(_BASE_H * 0.72), _BASE_H) for rs in CLASSES}


def _gen_one(bgs: List[np.ndarray]) -> Tuple[np.ndarray, List[Tuple[int, float, float, float, float]]]:
    canvas = random.choice(bgs).copy()
    H, W = canvas.shape[:2]
    labels = []
    n = random.randint(2, 12)
    placed = []  # 已放區域,避免大量重疊
    tries = 0
    while len(placed) < n and tries < n * 8:
        tries += 1
        rank = random.choice(RANKS)
        suit = random.choice(SUITS)
        ch = random.randint(int(H * 0.05), int(H * 0.16))   # 卡高 5–16% 影像高
        cw = max(8, int(ch * 0.72))
        b_bgr, b_a = _BASE[rank + suit]
        card = cv2.resize(b_bgr, (cw, ch), interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(b_a, (cw, ch), interpolation=cv2.INTER_AREA)
        # 每張卡顏色抖動(域隨機化)→ 對真實色調/光影泛化
        gain = np.random.uniform(0.82, 1.18, 3)
        bias = np.random.uniform(-18, 18, 3)
        card = np.clip(card.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
        if random.random() < 0.5:                       # 偶爾輕微模糊單張卡(壓縮/縮放感)
            card = cv2.GaussianBlur(card, (3, 3), 0)
        x = random.randint(0, W - cw)
        y = random.randint(0, H - ch)
        # 允許輕微重疊(成簇),但不要幾乎完全蓋住
        ok = True
        for (px, py, pw, ph) in placed:
            ix = max(0, min(x + cw, px + pw) - max(x, px))
            iy = max(0, min(y + ch, py + ph) - max(y, py))
            if ix * iy > 0.35 * cw * ch:
                ok = False
                break
        if not ok:
            continue
        _paste(canvas, card, alpha, x, y)
        placed.append((x, y, cw, ch))
        cls = CLASS_TO_ID[rank + suit]
        labels.append((cls, (x + cw / 2) / W, (y + ch / 2) / H, cw / W, ch / H))
    return _augment(canvas), labels


def generate(out: str, bg_dir: str, n_train: int, n_val: int, size=(1280, 720), seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    bgs = _load_backgrounds(bg_dir, size)
    print(f"背景圖 {len(bgs)} 張")
    for split, n in [("train", n_train), ("val", n_val)]:
        idir = os.path.join(out, "images", split)
        ldir = os.path.join(out, "labels", split)
        os.makedirs(idir, exist_ok=True)
        os.makedirs(ldir, exist_ok=True)
        for i in range(n):
            img, labels = _gen_one(bgs)
            cv2.imwrite(os.path.join(idir, f"{split}_{i:05d}.jpg"), img)
            with open(os.path.join(ldir, f"{split}_{i:05d}.txt"), "w") as f:
                for cls, cx, cy, w, h in labels:
                    f.write(f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
        print(f"{split}: {n} 張")
    yaml_path = os.path.join(out, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(out)}\n")
        f.write("train: images/train\nval: images/val\n")
        f.write(f"nc: {len(CLASSES)}\n")
        f.write("names: [" + ", ".join(f"'{c}'" for c in CLASSES) + "]\n")
    print(f"data.yaml -> {yaml_path}")
    return yaml_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--bg", default="../_debug")
    ap.add_argument("--train", type=int, default=800)
    ap.add_argument("--val", type=int, default=120)
    args = ap.parse_args()
    generate(args.out, args.bg, args.train, args.val)
