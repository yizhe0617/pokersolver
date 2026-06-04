"""
vision/realdata.py
用「使用者標註的真實牌」做 copy-paste 增強訓練集。

問題:純合成牌不transfer;人工標 250 張太累。
解法:從已標註圖**裁出真實牌**(框+類別都正確)→ 當素材**隨機貼到背景**生成大量
訓練圖(每張牌多次、各尺寸/位置)→ 真實外觀(會transfer)+ 無限量。

流程:
  extract_crops(labeled_dir)  → crops/<label>/*.png(真卡素材) + bg/*.png(去牌後的桌面背景)
  compose(...)                → YOLO 訓練集(images/labels/data.yaml)
"""
import argparse
import glob
import os
import random
import shutil
from typing import List

import cv2
import numpy as np

from vision.synth_cards import CLASSES

CROPS = r"C:/pokersolver/realset/crops"
BG = r"C:/pokersolver/realset/bg"


def extract_crops(labeled_dir: str, out_crops: str = CROPS, out_bg: str = BG,
                  append: bool = False):
    """從已標圖裁真卡素材 + inpaint 背景。
    append=True:從各類現有檔案續編號(不覆蓋),用於合併多個標註來源(如舊 Downloads + newview)。"""
    os.makedirs(out_bg, exist_ok=True)
    counts = {}
    if append:                                  # 續編:以各類現有最大索引 +1 起算
        for label in CLASSES:
            ex = glob.glob(os.path.join(out_crops, label, "*.png"))
            mx = max([int(os.path.splitext(os.path.basename(p))[0])
                      for p in ex if os.path.splitext(os.path.basename(p))[0].isdigit()],
                     default=-1)
            if ex:
                counts[label] = mx + 1
    pngs = [p for p in glob.glob(os.path.join(labeled_dir, "*.png"))]
    n_imgs = 0
    for png in pngs:
        tx = png[:-4] + ".txt"
        if not os.path.exists(tx) or os.path.getsize(tx) == 0:
            continue
        if os.path.basename(tx) == "classes.txt":
            continue
        img = cv2.imread(png)
        if img is None:
            continue
        H, W = img.shape[:2]
        mask = np.zeros((H, W), np.uint8)
        rows = [l.split() for l in open(tx) if l.strip()]
        for r in rows:
            cls = int(r[0]); cx, cy, bw, bh = map(float, r[1:5])
            x0 = max(0, int((cx - bw / 2) * W)); x1 = min(W, int((cx + bw / 2) * W))
            y0 = max(0, int((cy - bh / 2) * H)); y1 = min(H, int((cy + bh / 2) * H))
            if x1 - x0 < 6 or y1 - y0 < 8:
                continue
            label = CLASSES[cls]
            d = os.path.join(out_crops, label); os.makedirs(d, exist_ok=True)
            cv2.imwrite(os.path.join(d, f"{counts.get(label,0):03d}.png"), img[y0:y1, x0:x1])
            counts[label] = counts.get(label, 0) + 1
            mask[y0:y1, x0:x1] = 255
        # 去牌:inpaint 把牌填成周圍桌面 → 乾淨背景
        bg = cv2.inpaint(img, cv2.dilate(mask, np.ones((5, 5), np.uint8)), 4, cv2.INPAINT_TELEA)
        cv2.imwrite(os.path.join(out_bg, os.path.basename(png)), bg)
        n_imgs += 1
    print(f"處理 {n_imgs} 張標註圖 → 真卡素材 {sum(counts.values())} 張,涵蓋 {len(counts)}/52 類")
    missing = [c for c in CLASSES if c not in counts]
    print("缺的牌:", missing)
    return counts


# ---- 合成(copy-paste)----
def _load_crops(crops_dir):
    lib = {}
    for label in CLASSES:
        fs = glob.glob(os.path.join(crops_dir, label, "*.png"))
        imgs = [cv2.imread(f) for f in fs]
        imgs = [im for im in imgs if im is not None]
        if imgs:
            lib[label] = imgs
    return lib


def _augment(img, degrade: bool = True):
    """整張畫面層級增強。degrade=True 時模擬實機擷取畫質損失(雜訊/動態模糊/強壓縮)。"""
    a = random.uniform(0.8, 1.2); b = random.uniform(-20, 20)
    img = cv2.convertScaleAbs(img, alpha=a, beta=b)
    if random.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    if degrade:
        # 高斯雜訊(感測/視訊編碼雜訊)
        if random.random() < 0.45:
            sigma = random.uniform(3, 12)
            noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        # 輕微動態模糊(影片動態/拖影)
        if random.random() < 0.25:
            k = random.choice([3, 5])
            kern = np.zeros((k, k), np.float32); kern[k // 2, :] = 1.0 / k
            img = cv2.filter2D(img, -1, kern)
    q_lo = 22 if degrade else 35                      # degrade 時放寬到更低品質
    if random.random() < 0.55:
        q = random.randint(q_lo, 80)
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return img


def _degrade_sprite(spr, cw: int, ch: int):
    """模擬實機小牌:被縮到 ~24-52px 高再放大回貼上尺寸 → 高頻細節喪失。
    這是 hero 牌(~30px 經 two-stage 放大到 480px)真實樣貌的核心 domain gap。"""
    th = random.randint(24, 52)
    tw = max(6, int(cw * th / max(1, ch)))
    spr = cv2.resize(spr, (tw, th), interpolation=cv2.INTER_AREA)
    return cv2.resize(spr, (cw, ch), interpolation=cv2.INTER_LINEAR)


def _gen_one(bgs, lib, labels_pool, degrade: bool = True):
    canvas = random.choice(bgs).copy()
    H, W = canvas.shape[:2]
    labels = []
    n = random.randint(2, 9)
    placed = []
    tries = 0
    while len(placed) < n and tries < n * 8:
        tries += 1
        label = random.choice(labels_pool)
        sprite = random.choice(lib[label])
        sh0, sw0 = sprite.shape[:2]
        ch = random.randint(int(H * 0.07), int(H * 0.17))
        cw = max(8, int(ch * sw0 / max(1, sh0)))
        if cw >= W or ch >= H:
            continue
        spr = cv2.resize(sprite, (cw, ch), interpolation=cv2.INTER_AREA)
        # 色/模糊抖動
        spr = cv2.convertScaleAbs(spr, alpha=random.uniform(0.85, 1.15), beta=random.uniform(-12, 12))
        # 實機小牌降質:縮到極小再放大(模擬 hero 牌細節喪失)
        if degrade and random.random() < 0.6:
            spr = _degrade_sprite(spr, cw, ch)
        x = random.randint(0, W - cw); y = random.randint(0, H - ch)
        ok = True
        for (px, py, pw, ph) in placed:
            ix = max(0, min(x + cw, px + pw) - max(x, px)); iy = max(0, min(y + ch, py + ph) - max(y, py))
            if ix * iy > 0.35 * cw * ch:
                ok = False; break
        if not ok:
            continue
        canvas[y:y + ch, x:x + cw] = spr
        placed.append((x, y, cw, ch))
        cid = CLASSES.index(label)
        labels.append((cid, (x + cw / 2) / W, (y + ch / 2) / H, cw / W, ch / H))
    return _augment(canvas, degrade), labels


def compose(out, n_train=2000, n_val=200, crops_dir=CROPS, bg_dir=BG, seed=0, degrade=True):
    random.seed(seed); np.random.seed(seed)
    lib = _load_crops(crops_dir)
    labels_pool = list(lib.keys())
    bgs = [cv2.imread(f) for f in glob.glob(os.path.join(bg_dir, "*.png"))]
    bgs = [b for b in bgs if b is not None]
    # 補幾張合成氈背景
    if bgs:
        H, W = bgs[0].shape[:2]
    else:
        H, W = 658, 955
    for base in [(60, 110, 50), (45, 45, 110)]:
        bgs.append(np.full((H, W, 3), base, np.uint8))
    print(f"素材 {len(labels_pool)} 類、背景 {len(bgs)} 張、降質模擬={'開' if degrade else '關'}")
    for split, n in [("train", n_train), ("val", n_val)]:
        idir = os.path.join(out, "images", split); ldir = os.path.join(out, "labels", split)
        for d in (idir, ldir):              # 清舊圖/標籤/.npy/.cache → 避免 ultralytics 載到 stale 快取
            if os.path.isdir(d):
                shutil.rmtree(d)
            os.makedirs(d, exist_ok=True)
        for i in range(n):
            img, labs = _gen_one(bgs, lib, labels_pool, degrade)
            cv2.imwrite(os.path.join(idir, f"{split}_{i:05d}.jpg"), img)
            with open(os.path.join(ldir, f"{split}_{i:05d}.txt"), "w") as f:
                for cid, cx, cy, w, h in labs:
                    f.write(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
        print(f"{split}: {n}")
    with open(os.path.join(out, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(f"path: {os.path.abspath(out)}\ntrain: images/train\nval: images/val\n")
        f.write(f"nc: {len(CLASSES)}\nnames: [" + ", ".join(f"'{c}'" for c in CLASSES) + "]\n")
    print("data.yaml 完成")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", default=r"C:\Users\Chuan\Downloads\1414527\raw_screenshots\raw_screenshots")
    ap.add_argument("--out", default=r"C:/pokersolver/realset/cp_dataset")
    ap.add_argument("--train", type=int, default=2000)
    ap.add_argument("--val", type=int, default=200)
    ap.add_argument("--extract_only", action="store_true")
    ap.add_argument("--no_degrade", action="store_true", help="關閉實機降質模擬(A/B 對照用)")
    args = ap.parse_args()
    extract_crops(args.labeled)
    if not args.extract_only:
        compose(args.out, args.train, args.val, degrade=not args.no_degrade)
