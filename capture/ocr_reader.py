"""
capture/ocr_reader.py
OCR 模組 — 使用 RapidOCR(onnxruntime)讀取螢幕上的數字（籌碼、底池大小）
原本使用 EasyOCR(會帶入數 GB 的 PyTorch);改用輕量 RapidOCR,
對「讀數字」這類受限字元集任務準確度相當,且啟動更快、體積小很多。
"""

import re
from typing import Optional

import numpy as np
from PIL import Image

from utils.logger import logger


class OCRReader:
    """
    使用 RapidOCR(onnxruntime)識別螢幕上的數字文字
    支援: 籌碼數量、底池大小、下注額
    """

    def __init__(self, lang: str = 'en'):
        self.lang = lang  # 保留參數相容;RapidOCR 內建中英數模型,讀數字不需指定語言
        self._reader = None  # 延遲載入（OCR 初始化較慢）

    def _get_reader(self):
        """延遲初始化 RapidOCR（首次呼叫時載入 ONNX 模型）"""
        if self._reader is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
                logger.info("正在初始化 RapidOCR（首次載入需要幾秒）...")
                self._reader = RapidOCR()
                logger.info("RapidOCR 初始化完成")
            except ImportError:
                logger.error("RapidOCR 未安裝，請執行: pip install rapidocr-onnxruntime")
                raise
        return self._reader

    def _run_ocr(self, img: np.ndarray):
        """執行 RapidOCR,回傳文字片段清單(依文字框左緣 x 由左到右排序)"""
        reader = self._get_reader()
        result, _elapse = reader(img)   # result: None 或 [[box, text, score], ...]
        if not result:
            return []
        # 依文字框最左 x 座標排序,避免一個數字被拆成多框時順序錯亂(如 "1,234.56")
        def _left_x(item):
            try:
                return min(pt[0] for pt in item[0])
            except Exception:
                return 0
        return [item[1] for item in sorted(result, key=_left_x)]

    def run_ocr_pos(self, img: np.ndarray):
        """執行 OCR,回傳 [(text, x_center, y_center), ...](原圖像素座標)。
        供卡牌辨識用:取得每段文字的位置以配對點數與花色。"""
        reader = self._get_reader()
        result, _elapse = reader(img)
        if not result:
            return []
        out = []
        for item in result:
            box, text = item[0], item[1]
            try:
                xs = [pt[0] for pt in box]
                ys = [pt[1] for pt in box]
                out.append((text, sum(xs) / len(xs), sum(ys) / len(ys)))
            except Exception:
                continue
        return out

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
            texts = self._run_ocr(img)
            if not texts:
                return None
            # RapidOCR 無 allowlist;交由 _parse_chip_amount 以正則濾出數字
            text = ''.join(texts).strip().lower()
            return self._parse_chip_amount(text)
        except Exception as e:
            logger.debug(f"OCR 讀取失敗: {e}")
            return None

    def read_text(self, img: np.ndarray) -> str:
        """讀取圖片中的文字（不限數字）"""
        if img is None or img.size == 0:
            return ""
        try:
            texts = self._run_ocr(img)
            return ' '.join(texts).strip()
        except Exception as e:
            logger.debug(f"OCR 讀取失敗: {e}")
            return ""

    @staticmethod
    def _parse_chip_amount(text: str) -> Optional[float]:
        """
        解析金額字串為數值。支援:
          '底池 : 41.5 BB' -> 41.5    (BB = 大盲單位,值不變)
          '224.2 BB'       -> 224.2
          '1,234.56'       -> 1234.56
          '1.2k'           -> 1200.0
          '2.5m'           -> 2500000.0
          '$45'            -> 45.0
        """
        if not text:
            return None
        text = text.strip().lower().replace('，', ',')

        # "BB"(大盲)單位:取「緊鄰 bb 前」的數字(避免抓到玩家名裡的數字,如 GambleDuke0704)
        if 'bb' in text:
            m = re.search(r'(\d[\d,]*\.?\d*)\s*bb', text)   # 優先:X BB 的 X
            if m:
                return float(m.group(1).replace(',', ''))
            m = re.search(r'\d[\d,]*\.?\d*', text)
            return float(m.group().replace(',', '')) if m else None

        # 去除中文(底池)/冒號/貨幣/空白等雜訊,只留數字與 k/m/b 後綴
        text = re.sub(r'[^0-9.,kmb]', '', text)

        multiplier = 1.0
        if text.endswith('k'):
            multiplier = 1_000.0; text = text[:-1]
        elif text.endswith('m'):
            multiplier = 1_000_000.0; text = text[:-1]
        elif text.endswith('b'):
            multiplier = 1_000_000_000.0; text = text[:-1]

        text = text.replace(',', '')
        try:
            return float(text) * multiplier
        except ValueError:
            m = re.search(r'\d+(\.\d+)?', text)
            return float(m.group()) * multiplier if m else None

    def preprocess_for_ocr(self, img: np.ndarray) -> np.ndarray:
        """
        為 RapidOCR 預處理:僅放大「小圖」以提升小字辨識率。
        RapidOCR 自帶文字偵測與前處理,額外的灰階+二值化反相(原為 EasyOCR 調校)
        反而會降低準確率(實測 raw 6/10 vs 舊 preprocess 3/10),故移除。
        """
        import cv2
        if img is None or img.size == 0:
            return img
        h, w = img.shape[:2]
        scale = 3 if max(h, w) < 200 else 1   # 只有小圖才放大;大圖維持原樣
        if scale > 1:
            img = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
        return img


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
