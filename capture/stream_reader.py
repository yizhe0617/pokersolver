"""
capture/stream_reader.py
單畫面多桌綠氈分割 —— 供 vision.detect_yolo 切出實況串流畫面中的各牌桌 bounding box。
"""
from typing import List, Tuple

import cv2
import numpy as np


def segment_tables(frame: np.ndarray, max_tables: int = 8) -> List[Tuple[int, int, int, int]]:
    """綠氈分割出各桌 box=(x,y,w,h)。濾除底部綠地板/過扁過方的假桌。"""
    H, W = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, (35, 35, 30), (95, 255, 185))
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)
        if not (W * 0.15 <= w <= W * 0.99):    # 上限放寬:放大/單一大桌可填滿畫面
            continue
        if not (H * 0.12 <= h <= H * 0.99):
            continue
        if not (1.0 <= w / float(h) <= 3.5):   # 放寬 aspect(含底部玩家區、放大裁切)
            continue
        if y > H * 0.72:                        # 排除底部綠地板
            continue
        boxes.append((x, y, w, h))
    return sorted(boxes)[:max_tables]
