"""
capture/screen_capture.py
螢幕截圖模組 — 使用 mss 進行快速低延遲截圖
"""

import time
from typing import Dict, Optional, Tuple
from pathlib import Path

import mss
import mss.tools
import numpy as np
from PIL import Image

from utils.logger import logger


class Region:
    """螢幕區域定義"""
    def __init__(self, x: int, y: int, width: int, height: int, name: str = ""):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.name = name

    def to_mss_dict(self) -> Dict:
        return {"left": self.x, "top": self.y, "width": self.width, "height": self.height}

    def is_valid(self) -> bool:
        return self.width > 0 and self.height > 0

    def __repr__(self):
        return f"Region({self.name}: x={self.x}, y={self.y}, w={self.width}, h={self.height})"


class ScreenCapture:
    """
    螢幕截圖管理器
    用法:
        sc = ScreenCapture(monitor_index=1)
        img = sc.capture_region(region)      # 回傳 PIL.Image
        arr = sc.capture_region_np(region)   # 回傳 np.ndarray (BGR)
    """

    def __init__(self, monitor_index: int = 1):
        self.monitor_index = monitor_index
        self._sct = mss.mss()
        self._monitors = self._sct.monitors
        logger.info(f"ScreenCapture 初始化，監視器: {monitor_index}，共 {len(self._monitors)-1} 個")

    def get_monitor_info(self) -> Dict:
        """取得當前監視器資訊"""
        if self.monitor_index >= len(self._monitors):
            logger.warning(f"監視器 {self.monitor_index} 不存在，使用監視器 1")
            self.monitor_index = 1
        return self._monitors[self.monitor_index]

    def capture_full_screen(self) -> Image.Image:
        """截取完整螢幕"""
        monitor = self.get_monitor_info()
        with mss.mss() as sct:
            screenshot = sct.grab(monitor)
            return Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")

    def capture_region(self, region: Region) -> Optional[Image.Image]:
        """
        截取指定區域，回傳 PIL.Image (RGB)
        若區域無效，回傳 None
        """
        if not region.is_valid():
            logger.warning(f"無效截圖區域: {region}")
            return None

        try:
            with mss.mss() as sct:
                screenshot = sct.grab(region.to_mss_dict())
                img = Image.frombytes("RGB", screenshot.size, screenshot.bgra, "raw", "BGRX")
                return img
        except Exception as e:
            logger.error(f"截圖失敗 ({region.name}): {e}")
            return None

    def capture_region_np(self, region: Region) -> Optional[np.ndarray]:
        """
        截取指定區域，回傳 numpy array (BGR，與 OpenCV 相容)
        """
        img = self.capture_region(region)
        if img is None:
            return None
        # PIL RGB -> numpy BGR
        arr = np.array(img)
        return arr[:, :, ::-1].copy()

    def capture_regions(self, regions: Dict[str, Region]) -> Dict[str, Optional[Image.Image]]:
        """
        批次截取多個區域
        regions: {'hero_cards': Region(...), 'board': Region(...), ...}
        """
        results = {}
        for name, region in regions.items():
            results[name] = self.capture_region(region)
        return results

    def save_region(self, region: Region, path: str) -> bool:
        """截取區域並儲存為檔案（用於建立模板）"""
        img = self.capture_region(region)
        if img is None:
            return False
        try:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            img.save(path)
            logger.info(f"已儲存截圖: {path}")
            return True
        except Exception as e:
            logger.error(f"儲存截圖失敗: {e}")
            return False

    def benchmark(self, region: Region, n: int = 20) -> float:
        """測試截圖速度（回傳每秒幾幀）"""
        start = time.perf_counter()
        for _ in range(n):
            self.capture_region_np(region)
        elapsed = time.perf_counter() - start
        fps = n / elapsed
        logger.info(f"截圖效能: {fps:.1f} FPS")
        return fps


def region_from_config(cfg: Dict, name: str) -> Region:
    """從 config dict 建立 Region 物件"""
    r = cfg.get(name, {})
    return Region(
        x=r.get('x', 0),
        y=r.get('y', 0),
        width=r.get('width', 0),
        height=r.get('height', 0),
        name=name
    )
