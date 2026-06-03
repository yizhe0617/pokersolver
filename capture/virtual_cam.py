"""
capture/virtual_cam.py
讀取 OBS 虛擬攝影機(或任何攝影機)畫面,作為「實況串流」的擷取來源。

為何用虛擬攝影機:
  - N8 客戶端對視窗開了抗截圖(WDA_EXCLUDEFROMCAPTURE),mss/WGC/PrintWindow 一律抓不到。
  - 改抓「實況串流播放畫面」即可繞過;而 OBS「啟動虛擬攝影機」會以 DirectShow
    輸出乾淨全解析度影像,**不受視窗最小化/被遮影響**,最適合連續多桌讀取。

用法:
    cam = VirtualCam()              # 自動尋找可用攝影機 index、強制 1440p
    frame = cam.read()              # -> BGR ndarray 或 None
    cam.release()
"""
import time
from typing import Optional

import numpy as np
import cv2

from utils.logger import logger


class VirtualCam:
    def __init__(self, width: int = 2560, height: int = 1440,
                 index: Optional[int] = None, backend: int = cv2.CAP_DSHOW):
        self.width = width
        self.height = height
        self.backend = backend
        self.cap: Optional[cv2.VideoCapture] = None
        self.index = index if index is not None else self._find_index()
        if self.index is not None:
            self._open(self.index)

    def _find_index(self) -> Optional[int]:
        """掃 index 0..5,回傳第一個能讀到非全黑畫面的攝影機。"""
        for idx in range(0, 6):
            cap = cv2.VideoCapture(idx, self.backend)
            ok = cap.isOpened()
            frame = None
            if ok:
                for _ in range(5):
                    r, f = cap.read()
                    if r and f is not None:
                        frame = f
                    time.sleep(0.03)
            cap.release()
            if frame is not None and float(frame.mean()) > 5:
                logger.info(f"找到攝影機 index={idx}({frame.shape[1]}x{frame.shape[0]})")
                return idx
        logger.error("找不到可用攝影機 — OBS 虛擬攝影機是否已啟動?")
        return None

    def _open(self, idx: int) -> None:
        self.cap = cv2.VideoCapture(idx, self.backend)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)

    def read(self) -> Optional[np.ndarray]:
        if self.cap is None:
            return None
        r, f = self.cap.read()
        return f if (r and f is not None) else None

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    @property
    def ok(self) -> bool:
        return self.cap is not None
