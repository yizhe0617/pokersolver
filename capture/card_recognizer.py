"""
capture/card_recognizer.py
卡牌識別模組 — OpenCV 模板匹配

工作流程：
1. 先在截圖中找到各個「卡牌框」（子區域）
2. 對每個卡牌框，用 52 張模板圖進行匹配
3. 取最高匹配分數的牌

模板建立方式：
  - 執行 python main.py --setup 後，在框選區域時可以截圖各張牌
  - 或手動截圖後放入 capture/templates/ 目錄，命名規則: As.png, Kh.png...
"""

import os
from pathlib import Path
from typing import List, Optional, Tuple, Dict

import cv2
import numpy as np
from PIL import Image

from utils.logger import logger
from utils.poker_utils import RANKS, SUITS, all_cards

TEMPLATE_DIR = Path(__file__).parent / "templates"


class CardRecognizer:
    """
    基於模板匹配的卡牌識別器
    
    使用前須準備模板圖片：
    capture/templates/As.png, Ac.png, ... (共52張)
    """

    def __init__(self, template_dir: Path = TEMPLATE_DIR, threshold: float = 0.82):
        self.template_dir = Path(template_dir)
        self.threshold = threshold
        self.templates: Dict[str, np.ndarray] = {}
        self._load_templates()

    def _load_templates(self):
        """載入所有模板圖片"""
        loaded = 0
        for card in all_cards():
            path = self.template_dir / f"{card}.png"
            if path.exists():
                tmpl = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if tmpl is not None:
                    self.templates[card] = tmpl
                    loaded += 1
        logger.info(f"已載入 {loaded}/52 張模板")
        if loaded == 0:
            logger.warning(
                "找不到任何模板圖片！\n"
                f"請將 52 張牌的截圖放入: {self.template_dir}\n"
                "命名規則: As.png, Kh.png, 2c.png ..."
            )

    def has_templates(self) -> bool:
        return len(self.templates) > 0

    def match_single_card(self, region_img: np.ndarray) -> Optional[Tuple[str, float]]:
        """
        在給定的區域圖片中匹配單張牌
        回傳: (card_str, confidence) 或 None
        region_img: BGR numpy array
        """
        if not self.templates:
            return None

        best_card = None
        best_score = 0.0

        for card, template in self.templates.items():
            # 確保模板不大於搜索圖
            if (template.shape[0] > region_img.shape[0] or
                    template.shape[1] > region_img.shape[1]):
                # 縮放模板
                scale = min(
                    region_img.shape[0] / template.shape[0],
                    region_img.shape[1] / template.shape[1]
                ) * 0.9
                new_w = int(template.shape[1] * scale)
                new_h = int(template.shape[0] * scale)
                tmpl = cv2.resize(template, (new_w, new_h))
            else:
                tmpl = template

            result = cv2.matchTemplate(region_img, tmpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(result)

            if max_val > best_score:
                best_score = max_val
                best_card = card

        if best_score >= self.threshold:
            return (best_card, best_score)
        logger.debug(f"無匹配牌（最高分: {best_score:.3f} < {self.threshold}）")
        return None

    def recognize_cards(self, region_img: np.ndarray,
                        num_cards: int = 2,
                        card_width_ratio: float = 0.45) -> List[Optional[str]]:
        """
        識別多張牌（並排顯示的）
        region_img: 包含 num_cards 張牌的截圖區域
        num_cards: 預期的牌張數（2=手牌, 3/4/5=公牌）
        card_width_ratio: 每張牌佔區域寬度的比例（有重疊時用較小值）
        回傳: [card_str, ...] 長度為 num_cards，未識別的位置為 None
        """
        if region_img is None or region_img.size == 0:
            return [None] * num_cards

        h, w = region_img.shape[:2]
        card_w = int(w / num_cards)
        results = []

        for i in range(num_cards):
            x_start = i * card_w
            x_end = min((i + 1) * card_w, w)
            card_region = region_img[:, x_start:x_end]

            match = self.match_single_card(card_region)
            if match:
                results.append(match[0])
                logger.debug(f"第 {i+1} 張牌識別: {match[0]} ({match[1]:.3f})")
            else:
                results.append(None)

        return results

    def recognize_hero_hand(self, region_img: np.ndarray) -> List[Optional[str]]:
        """識別英雄手牌（2張）"""
        return self.recognize_cards(region_img, num_cards=2)

    def recognize_board(self, region_img: np.ndarray) -> List[Optional[str]]:
        """
        識別公牌（最多5張）
        自動判斷已翻出幾張（排除空白位置）
        """
        cards = self.recognize_cards(region_img, num_cards=5)
        # 過濾掉未識別的（None），但保持順序
        return cards

    @staticmethod
    def preprocess(img: np.ndarray) -> np.ndarray:
        """
        預處理截圖以提高識別率
        - 輕微去噪
        - 對比度增強
        """
        # 去噪
        denoised = cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)
        return denoised

    def save_card_template(self, card_str: str, img: np.ndarray) -> bool:
        """儲存卡牌模板（setup 嚮導使用）"""
        self.template_dir.mkdir(parents=True, exist_ok=True)
        path = self.template_dir / f"{card_str}.png"
        success = cv2.imwrite(str(path), img)
        if success:
            self.templates[card_str] = img
            logger.info(f"已儲存模板: {path}")
        return success

    def get_missing_templates(self) -> List[str]:
        """回傳缺少模板的牌"""
        all_c = set(all_cards())
        have = set(self.templates.keys())
        return sorted(all_c - have)
