"""
capture/template_builder.py
自動模板裁切模組 — 從真實截圖或合成圖批次裁出 52 張卡牌模板，
供 CardRecognizer 進行模板匹配使用。

工作流程:
1. 對每張截圖呼叫 detect_table() 取得公牌/英雄牌區塊。
2. 呼叫 crop_single_cards() 依 region['num_cards'] 把牌區塊切成單張。
3. 若提供 recognizer，用 recognize_row() 自動辨識牌名並以牌名存檔；
   若無 recognizer，存成 unlabeled_{n}.png 供人工核對。
4. 回傳 {'saved', 'covered', 'missing'} 統計資訊。

N8 绿色体验场德扑 客戶端特性:
- 4 色牌(♠黑 / ♥紅 / ♦藍 / ♣綠),白底
- 公牌最多 5 張橫排，英雄手牌 2 張橫排
- 視窗標題含「德扑」
"""

from __future__ import annotations

import os
import glob as _glob
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from utils.logger import logger
from utils.poker_utils import all_cards
from capture.table_detector import (
    CARD_ASPECT,
    crop,
    detect_table,
    recognize_row,
)


# ──────────────────────────────────────────────────────────────────────────────
# 主要函式：單區塊切牌
# ──────────────────────────────────────────────────────────────────────────────

def crop_single_cards(img_bgr: np.ndarray, region: Dict) -> List[np.ndarray]:
    """
    依 region['num_cards'] 將牌區塊等距切成單張牌子圖。

    切片中心邏輯與 recognize_row() 相同:
    - 單張牌寬 card_w ≈ CARD_ASPECT × 區塊高
    - 各牌中心 cx_i = (i + 0.5) × pitch，pitch = 區塊寬 / num_cards
    - 每張以 card_w*0.75 為半寬裁切（與 recognize_row 滑動窗口一致），
      確保模板能略微容忍對齊偏差

    參數:
        img_bgr: 完整截圖(BGR ndarray)
        region:  detect_table 回傳的 region dict，必須含 'bbox' 與 'num_cards'

    回傳:
        list[ndarray] — 長度等於 region['num_cards']，每項為單張牌子圖(BGR)
    """
    n = max(1, int(region["num_cards"]))
    # pad=2 與 recognize_row 保持一致，讓邊緣不被裁掉
    row = crop(img_bgr, region["bbox"], pad=2)
    rh, rw = row.shape[:2]

    # 單張牌的估算寬度(取整，最小 8 px)
    card_w = max(8, int(round(CARD_ASPECT * rh)))
    pitch = rw / n  # 每張牌的等距間隔

    slices: List[np.ndarray] = []
    for i in range(n):
        cx = (i + 0.5) * pitch          # 此張牌的中心 x(在 row 座標中)
        half = card_w * 0.75            # 切片半寬，留滑動空間
        x0 = max(0, int(cx - half))
        x1 = min(rw, int(cx + half))
        sl = row[:, x0:x1]
        if sl.shape[1] < 4:             # 太窄時補空白
            sl = np.ones((rh, card_w, 3), dtype=np.uint8) * 255
        slices.append(sl)

    return slices


# ──────────────────────────────────────────────────────────────────────────────
# 主要函式：從圖片列表建立模板
# ──────────────────────────────────────────────────────────────────────────────

def build_templates_from_images(
    images: List[np.ndarray],
    out_dir: str,
    recognizer=None,
) -> Dict:
    """
    對多張截圖批次偵測、裁切、儲存卡牌模板。

    處理流程:
    1. detect_table(img) → board region / hero region
    2. crop_single_cards(img, region) → 單張牌子圖列表
    3. 若 recognizer 不為 None:
       - 用 recognize_row(img, region, recognizer) 取得牌名
       - 有辨識結果且目標檔不存在 → 存成 {out_dir}/{牌名}.png
       - 同時更新 recognizer.templates (in-memory，下一輪辨識即可使用)
    4. 若 recognizer 為 None → 存成 {out_dir}/unlabeled_{n}.png

    參數:
        images:     BGR ndarray 列表(截圖)
        out_dir:    模板輸出目錄，不存在會自動建立
        recognizer: CardRecognizer 實例或 None

    回傳:
        {
          'saved':   [已存的牌名或檔名],
          'covered': sorted list，本次執行後 out_dir 中已涵蓋的合法牌名，
          'missing': sorted list，52 張中尚未涵蓋的牌名
        }
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    saved: List[str] = []          # 本次新存的檔案(牌名或 unlabeled_*)
    unlabeled_idx = _next_unlabeled_index(out_path)  # 未標記序號起點

    for img_idx, img in enumerate(images):
        if img is None or img.size == 0:
            logger.warning(f"第 {img_idx} 張圖為空，略過")
            continue

        det = detect_table(img)
        regions_to_process: List[Optional[Dict]] = [det["board"], det["hero"]]

        for region in regions_to_process:
            if region is None:
                continue

            # ── 取得牌名清單(若有 recognizer) ────────────────────────────
            if recognizer is not None:
                card_names = recognize_row(img, region, recognizer)
            else:
                card_names = [None] * region["num_cards"]

            # ── 裁出單張牌子圖 ────────────────────────────────────────────
            card_imgs = crop_single_cards(img, region)

            # ── 逐張存檔 ──────────────────────────────────────────────────
            for card_img, card_name in zip(card_imgs, card_names):
                if card_img is None or card_img.size == 0:
                    continue

                if recognizer is not None and card_name is not None:
                    # 有辨識到牌名 → 以牌名存檔
                    dest = out_path / f"{card_name}.png"
                    if dest.exists():
                        logger.debug(f"模板已存在，跳過: {dest.name}")
                        continue
                    if cv2.imwrite(str(dest), card_img):
                        # 同步更新 recognizer 的 in-memory 模板
                        recognizer.templates[card_name] = card_img
                        saved.append(card_name)
                        logger.info(f"已存模板: {dest.name}")
                    else:
                        logger.warning(f"寫入失敗: {dest}")
                else:
                    # 無辨識結果或無 recognizer → 存成 unlabeled
                    fname = f"unlabeled_{unlabeled_idx:04d}.png"
                    dest = out_path / fname
                    if cv2.imwrite(str(dest), card_img):
                        saved.append(fname)
                        unlabeled_idx += 1
                        logger.debug(f"已存未標記: {fname}")
                    else:
                        logger.warning(f"寫入失敗: {dest}")

    # ── 統計已涵蓋 / 尚缺 ────────────────────────────────────────────────────
    covered = _covered_cards(out_path)
    all52 = set(all_cards())
    missing = sorted(all52 - covered)

    return {
        "saved": saved,
        "covered": sorted(covered),
        "missing": missing,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 主要函式：從目錄建立模板
# ──────────────────────────────────────────────────────────────────────────────

def build_templates_from_dir(
    screenshots_dir: str,
    out_dir: str,
    recognizer=None,
) -> Dict:
    """
    讀取 screenshots_dir 內所有 *.png / *.jpg，用 cv2.imread 載入，
    再呼叫 build_templates_from_images()。

    參數:
        screenshots_dir: 含截圖的資料夾路徑
        out_dir:         模板輸出目錄
        recognizer:      CardRecognizer 實例或 None

    回傳: 同 build_templates_from_images()
    """
    screenshots_path = Path(screenshots_dir)
    patterns = ["*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG"]
    files: List[Path] = []
    for pat in patterns:
        files.extend(sorted(screenshots_path.glob(pat)))

    if not files:
        logger.warning(f"在 {screenshots_dir} 找不到任何 png/jpg 截圖")
        return {"saved": [], "covered": [], "missing": sorted(all_cards())}

    images: List[np.ndarray] = []
    for f in files:
        img = cv2.imread(str(f), cv2.IMREAD_COLOR)
        if img is None:
            logger.warning(f"無法讀取圖片: {f}")
            continue
        images.append(img)
        logger.debug(f"已載入截圖: {f.name}")

    logger.info(f"共載入 {len(images)} 張截圖（目錄: {screenshots_dir}）")
    return build_templates_from_images(images, out_dir, recognizer)


# ──────────────────────────────────────────────────────────────────────────────
# 內部輔助
# ──────────────────────────────────────────────────────────────────────────────

def _covered_cards(out_path: Path) -> set:
    """掃描 out_path，回傳已存在模板且合法牌名的集合。"""
    all52 = set(all_cards())
    covered = set()
    for f in out_path.glob("*.png"):
        name = f.stem  # 去掉副檔名
        if name in all52:
            covered.add(name)
    return covered


def _next_unlabeled_index(out_path: Path) -> int:
    """找出下一個可用的 unlabeled_XXXX 序號。"""
    existing = list(out_path.glob("unlabeled_*.png"))
    if not existing:
        return 0
    indices = []
    for f in existing:
        try:
            indices.append(int(f.stem.split("_", 1)[1]))
        except (ValueError, IndexError):
            pass
    return max(indices) + 1 if indices else 0


# ──────────────────────────────────────────────────────────────────────────────
# 合成測試 (__main__)
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    合成測試:
    1. 用 PIL 畫一張白底 4 色牌桌圖(公牌 5 張 + 英雄手牌 2 張)。
    2. 預先以同一批合成圖建立一個「有完整 52 張模板的 CardRecognizer」。
    3. 呼叫 build_templates_from_images([合成圖], 暫存目錄, recognizer)。
    4. 驗證 covered 至少包含這局 7 張牌，且命名符合 'Rs' 格式。
    """
    import sys
    import tempfile
    import shutil

    # Windows 控制台預設 cp950/cp936，無法輸出 ✓ 等 Unicode 字元 → 強制 UTF-8 輸出
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # PIL 與 numpy 在 venv 中均已安裝
    from PIL import Image, ImageDraw, ImageFont

    # ── 合成參數 ──────────────────────────────────────────────────────────────
    IMG_W, IMG_H = 1280, 720          # 模擬視窗尺寸
    # N8 4色牌花色對應顯示顏色(BGR)
    SUIT_COLOR_BGR = {
        's': (30, 30, 30),            # 黑桃 — 深灰近黑
        'h': (0, 40, 220),            # 愛心 — 紅
        'd': (200, 60, 0),            # 方塊 — 藍
        'c': (30, 160, 30),           # 梅花 — 綠
    }

    def _draw_card_pil(draw: ImageDraw.Draw,
                       x: int, y: int, cw: int, ch: int,
                       rank: str, suit: str) -> None:
        """
        在 PIL ImageDraw 上畫一張簡易白底牌。
        rank: 點數字元(如 'A','K','T','2')
        suit: 花色字元('s','h','d','c')
        """
        # 白底圓角矩形(PIL 無原生圓角，用 rectangle 模擬)
        draw.rectangle([x, y, x + cw - 1, y + ch - 1],
                       fill=(255, 255, 255), outline=(180, 180, 180), width=2)
        # 花色對應顏色(RGB for PIL)
        color_bgr = SUIT_COLOR_BGR[suit]
        color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
        # 左上角顯示點數 + 花色符號
        symbols = {'s': '♠', 'h': '♥', 'd': '♦', 'c': '♣'}
        text = rank + symbols[suit]
        # 嘗試載入字體，失敗時用預設
        try:
            font = ImageFont.truetype("arial.ttf", size=max(12, ch // 4))
        except Exception:
            font = ImageFont.load_default()
        draw.text((x + 3, y + 2), text, fill=color_rgb, font=font)

    def _make_synthetic_table(board_cards: List[str],
                               hero_cards: List[str]) -> np.ndarray:
        """
        合成牌桌截圖:
        - 綠色氈背景
        - 公牌橫排置中偏上(cy ≈ 0.42 * H)
        - 英雄手牌橫排置中偏下(cy ≈ 0.82 * H)
        回傳 BGR ndarray
        """
        # 牌桌背景(綠氈)
        img_pil = Image.new("RGB", (IMG_W, IMG_H), color=(34, 139, 34))
        draw = ImageDraw.Draw(img_pil)

        # 根據視窗高度決定牌的尺寸
        card_h = int(IMG_H * 0.13)      # 牌高約 13% 視窗高
        card_w = int(CARD_ASPECT * card_h)
        gap = int(card_w * 0.12)        # 牌間小間距

        def _draw_row(cards: List[str], center_y_frac: float) -> None:
            n = len(cards)
            total_w = n * card_w + (n - 1) * gap
            x_start = (IMG_W - total_w) // 2
            y_top = int(IMG_H * center_y_frac) - card_h // 2
            for i, card in enumerate(cards):
                rank, suit = card[:-1], card[-1]
                cx = x_start + i * (card_w + gap)
                _draw_card_pil(draw, cx, y_top, card_w, card_h, rank, suit)

        # 公牌放在偏上中央(cy ≈ 0.42H，符合 pick_board_hero 的 0.28–0.64 範圍)
        _draw_row(board_cards, 0.42)
        # 英雄手牌放在偏下中央(cy ≈ 0.82H，位於公牌之下)
        _draw_row(hero_cards, 0.82)

        # 轉 BGR
        arr = np.array(img_pil)
        return arr[:, :, ::-1].copy()

    # ── 本局牌面 ──────────────────────────────────────────────────────────────
    BOARD_CARDS = ['Ah', 'Kd', 'Tc', '7s', '2h']   # 5 張公牌(river)
    HERO_CARDS  = ['Qs', 'Jh']                       # 英雄手牌
    ALL_7       = set(BOARD_CARDS + HERO_CARDS)

    print("=" * 60)
    print("[合成測試] capture/template_builder.py")
    print(f"  本局牌面: 公牌={BOARD_CARDS}  英雄={HERO_CARDS}")
    print("=" * 60)

    # ── 建立合成圖 ────────────────────────────────────────────────────────────
    synth_img = _make_synthetic_table(BOARD_CARDS, HERO_CARDS)
    print(f"[1] 合成圖尺寸: {synth_img.shape[1]}x{synth_img.shape[0]}")

    # ── 建立含完整 52 張合成模板的 CardRecognizer ─────────────────────────────
    # 先把 52 張合成牌存到暫存目錄，再用它初始化 CardRecognizer
    tmp_tmpl = tempfile.mkdtemp(prefix="pokertest_tmpl_")
    try:
        # 產生每張牌的合成模板(小圖)
        T_H = int(IMG_H * 0.13)
        T_W = int(CARD_ASPECT * T_H)
        from utils.poker_utils import RANKS, SUITS

        for r in RANKS:
            for s in SUITS:
                card_str = r + s
                mini = Image.new("RGB", (T_W, T_H), color=(255, 255, 255))
                d = ImageDraw.Draw(mini)
                symbols = {'s': '♠', 'h': '♥', 'd': '♦', 'c': '♣'}
                color_bgr = SUIT_COLOR_BGR[s]
                color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
                try:
                    font = ImageFont.truetype("arial.ttf", size=max(12, T_H // 4))
                except Exception:
                    font = ImageFont.load_default()
                text = r + symbols[s]
                d.text((3, 2), text, fill=color_rgb, font=font)
                arr_t = np.array(mini)[:, :, ::-1].copy()  # RGB→BGR
                cv2.imwrite(os.path.join(tmp_tmpl, f"{card_str}.png"), arr_t)

        # 使用 CardRecognizer 載入這些合成模板
        from capture.card_recognizer import CardRecognizer
        recognizer = CardRecognizer(template_dir=tmp_tmpl, threshold=0.55)
        print(f"[2] 初始化 CardRecognizer，已載入 {len(recognizer.templates)}/52 張合成模板")

        # ── 呼叫 build_templates_from_images(第一輪:純模板匹配) ──────────────
        tmp_out = tempfile.mkdtemp(prefix="pokertest_out_")
        try:
            result = build_templates_from_images(
                images=[synth_img],
                out_dir=tmp_out,
                recognizer=recognizer,
            )
            saved    = result["saved"]
            covered  = set(result["covered"])
            missing  = result["missing"]

            print(f"[3] 第一輪結果:")
            print(f"    saved   : {saved}")
            print(f"    covered : {sorted(covered)}")
            print(f"    missing : {missing[:10]}{'...' if len(missing) > 10 else ''}")

            all52 = set(all_cards())

            # 1. covered 中的牌名必須是合法的 52 張之一
            illegal = covered - all52
            assert not illegal, f"covered 含非法牌名: {illegal}"

            # 2. 驗證至少有 7 張子圖被裁出並存檔
            total_saved = len(saved)
            assert total_saved >= 7, (
                f"期望至少 7 張子圖被存下，但只存了 {total_saved} 張。saved={saved}"
            )
            print(f"    ✓ 至少 {total_saved} 張子圖已存檔")

            # 3. saved 中的牌名格式驗證(若有標記名稱)
            for name in saved:
                if not name.startswith("unlabeled_"):
                    assert len(name) == 2, f"牌名格式異常: {name}"
                    assert name in all52, f"儲存了非法牌名: {name}"

        finally:
            shutil.rmtree(tmp_out, ignore_errors=True)

        # ── 第二輪:patch recognize_row 確保 build_templates_from_images 命名存檔 ──
        # 策略:用 unittest.mock.patch 讓 recognize_row 依 region 位置固定回傳
        # 已知牌名，模擬辨識完全正確的情況，驗證存檔與 covered 統計正確。
        print("[4] 第二輪：patch recognize_row 驗證命名存檔路徑…")
        import unittest.mock as _mock

        det2 = detect_table(synth_img)

        def _fake_recognize_row(img_bgr, region, recognizer_ignored):
            """
            mock recognize_row:依 region['num_cards'] 回傳對應牌名清單。
            - 公牌區(num_cards==5) → 回傳 BOARD_CARDS
            - 英雄區(num_cards==2) → 回傳 HERO_CARDS
            - 其他 → 全 None
            """
            n = region.get("num_cards", 0)
            if n == 5:
                return list(BOARD_CARDS)
            elif n == 2:
                return list(HERO_CARDS)
            return [None] * n

        # 在當前執行模組的命名空間內替換 recognize_row。
        # 注意: 從 __main__ 直接執行時模組名稱為 "__main__"，
        # 而以 import 方式匯入時為 "capture.template_builder"，故兩者都 patch。
        _mod_name = __name__  # "__main__" 或 "capture.template_builder"
        with _mock.patch(
            f"{_mod_name}.recognize_row",
            side_effect=_fake_recognize_row,
        ):
            tmp_out2 = tempfile.mkdtemp(prefix="pokertest_out2_")
            try:
                # 使用同一個 recognizer(已有完整 52 張合成模板)；
                # recognize_row 被 patch，threshold 不影響此輪
                result2 = build_templates_from_images(
                    images=[synth_img],
                    out_dir=tmp_out2,
                    recognizer=recognizer,
                )
                covered2 = set(result2["covered"])
                missing_from_hand2 = ALL_7 - covered2

                print(f"    saved   : {result2['saved']}")
                print(f"    covered : {sorted(covered2)}")

                # covered 必須包含本局所有 7 張牌
                assert not missing_from_hand2, (
                    f"第二輪後 covered 仍缺少本局牌: {missing_from_hand2}"
                )
                # 確認存檔名稱格式正確(每項長度 2 且屬於合法 52 張)
                _all52 = set(all_cards())
                for name in result2["saved"]:
                    assert len(name) == 2 and name in _all52, (
                        f"存檔名稱格式/合法性異常: {name!r}"
                    )
                print(f"    ✓ covered 已包含本局所有 {len(ALL_7)} 張牌（命名正確）")
            finally:
                shutil.rmtree(tmp_out2, ignore_errors=True)

        print("[5] 所有斷言通過 ✓")
        sys.exit(0)

    finally:
        shutil.rmtree(tmp_tmpl, ignore_errors=True)
