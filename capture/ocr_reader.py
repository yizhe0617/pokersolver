"""
capture/ocr_reader.py
OCR 模組 — 使用 EasyOCR 讀取螢幕上的數字（籌碼、底池大小）
"""

import re
from typing import Optional

import numpy as np
from PIL import Image

from utils.logger import logger


class OCRReader:
    """
    使用 EasyOCR 識別螢幕上的數字文字
    支援: 籌碼數量、底池大小、下注額
    """

    def __init__(self, lang: str = 'en'):
        self.lang = lang
        self._reader = None   # 延遲載入（EasyOCR 初始化較慢）
        self._available: Optional[bool] = None  # None=未檢查, True=可用, False=不可用

    def _get_reader(self):
        """延遲初始化 EasyOCR（首次呼叫時載入模型）"""
        if self._available is False:
            return None  # 已確認不可用，靜默跳過
        if self._reader is None:
            try:
                import easyocr
                logger.info("正在初始化 EasyOCR（首次載入需要幾秒）...")
                self._reader = easyocr.Reader([self.lang], gpu=False, verbose=False)
                self._available = True
                logger.info("EasyOCR 初始化完成")
            except ImportError:
                self._available = False
                logger.warning("EasyOCR 未安裝，OCR 功能將停用。如需啟用請執行: pip install easyocr")
                return None
        return self._reader

    def read_number(self, img: np.ndarray) -> Optional[float]:
        """
        從圖片讀取數字（籌碼/底池）
        支援格式:
          - "1,234.56" -> 1234.56
          - "1.2k"     -> 1200.0
          - "BB"       -> None（非數字）
          - "45.50"    -> 45.5
        """
        if img is None or img.size == 0:
            return None

        try:
            reader = self._get_reader()
            if reader is None:
                return None
            results = reader.readtext(img, detail=0, allowlist='0123456789.,kKmMbB$€')
            if not results:
                return None

            text = ''.join(results).strip().lower()
            return self._parse_chip_amount(text)
        except Exception as e:
            logger.debug(f"OCR 讀取失敗: {e}")
            return None

    def read_text(self, img: np.ndarray) -> str:
        """讀取圖片中的文字（不限數字）"""
        if img is None or img.size == 0:
            return ""
        try:
            reader = self._get_reader()
            if reader is None:
                return ""
            results = reader.readtext(img, detail=0)
            return ' '.join(results).strip()
        except Exception as e:
            logger.debug(f"OCR 讀取失敗: {e}")
            return ""

    @staticmethod
    def _parse_chip_amount(text: str) -> Optional[float]:
        """
        解析籌碼金額字串
        '1,234.56' -> 1234.56
        '1.2k'     -> 1200.0
        '2.5m'     -> 2500000.0
        '$45'      -> 45.0
        """
        if not text:
            return None

        # 去除貨幣符號
        text = re.sub(r'[$€£]', '', text).strip()

        # 處理 k/m/b 後綴
        multiplier = 1.0
        if text.endswith('k'):
            multiplier = 1_000.0
            text = text[:-1]
        elif text.endswith('m'):
            multiplier = 1_000_000.0
            text = text[:-1]
        elif text.endswith('b'):
            multiplier = 1_000_000_000.0
            text = text[:-1]

        # 去除逗號（千位分隔符）
        text = text.replace(',', '')

        try:
            return float(text) * multiplier
        except ValueError:
            return None

    def preprocess_for_ocr(self, img: np.ndarray) -> np.ndarray:
        """
        預處理圖片以提升 OCR 準確率
        - 轉灰階
        - 二值化
        - 放大（小圖字體 OCR 效果較差）
        """
        import cv2
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img.copy()

        # 放大 3 倍
        h, w = gray.shape
        large = cv2.resize(gray, (w * 3, h * 3), interpolation=cv2.INTER_CUBIC)

        # 自適應二值化（處理不同背景色）
        binary = cv2.adaptiveThreshold(
            large, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 2
        )
        # 轉回 3 通道（EasyOCR 接受 BGR）
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


class FallbackOCR:
    """
    簡易備用 OCR（不依賴 EasyOCR，使用正則從截圖像素推算）
    僅在 EasyOCR 不可用時使用，準確率較低
    """

    def read_number(self, img: np.ndarray) -> Optional[float]:
        """嘗試用 Tesseract 讀取（若已安裝）"""
        try:
            import pytesseract
            from PIL import Image as PILImage
            pil_img = PILImage.fromarray(img[:, :, ::-1])  # BGR -> RGB
            text = pytesseract.image_to_string(
                pil_img,
                config='--psm 7 --oem 3 -c tessedit_char_whitelist=0123456789.,kKmM$'
            )
            return OCRReader._parse_chip_amount(text.strip())
        except Exception:
            return None
