"""
capture/window_finder.py
多牌桌視窗偵測 — 依視窗標題列舉所有撲克桌視窗,並對各視窗區域截圖。

用 pygetwindow 取得視窗位置/大小(支援多開、跨螢幕),用 mss 截各視窗畫面。
因為下游(table_detector)是版面自適應的,只要把「該視窗的截圖」交給它即可,
不需知道視窗內部座標 → 視窗移動/縮放自動跟隨。
"""

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from PIL import Image

from utils.logger import logger

try:
    import pygetwindow as gw
except Exception:  # pragma: no cover
    gw = None

import mss


@dataclass
class TableWindow:
    title: str
    left: int
    top: int
    width: int
    height: int
    handle: object = None  # 原始 pygetwindow 物件(可用來 activate/偵測最小化)

    @property
    def rect(self):
        return (self.left, self.top, self.width, self.height)


def find_poker_windows(title_substr: str = "德扑",
                       min_w: int = 300, min_h: int = 200) -> List[TableWindow]:
    """
    列舉標題含 title_substr 的可見視窗(每張牌桌一個)。
    N8 標題形如「N8 绿色体验场德扑 16 - 100 / 200」→ 預設用「德扑」當關鍵字。
    """
    if gw is None:
        logger.error("pygetwindow 未安裝,無法做多桌視窗偵測")
        return []

    key = title_substr.lower()
    out: List[TableWindow] = []
    try:
        windows = gw.getAllWindows()
    except Exception as e:
        logger.error(f"列舉視窗失敗: {e}")
        return []

    for w in windows:
        title = (getattr(w, "title", "") or "").strip()
        if not title or key not in title.lower():
            continue
        # 過濾最小化 / 太小的視窗
        if getattr(w, "isMinimized", False):
            continue
        width = int(getattr(w, "width", 0))
        height = int(getattr(w, "height", 0))
        if width < min_w or height < min_h:
            continue
        out.append(TableWindow(
            title=title,
            left=int(w.left), top=int(w.top),
            width=width, height=height,
            handle=w,
        ))
    logger.info(f"偵測到 {len(out)} 張牌桌視窗(關鍵字「{title_substr}」)")
    return out


def grab_window_np(win: TableWindow) -> Optional[np.ndarray]:
    """截取整個視窗區域,回傳 BGR ndarray(與 OpenCV / table_detector 相容)"""
    try:
        with mss.mss() as sct:
            mon = {"left": win.left, "top": win.top, "width": win.width, "height": win.height}
            shot = sct.grab(mon)
            img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
            return np.array(img)[:, :, ::-1].copy()  # RGB -> BGR
    except Exception as e:
        logger.error(f"截取視窗失敗 ({win.title[:20]}): {e}")
        return None


def list_all_titles() -> List[str]:
    """除錯用:列出所有非空視窗標題"""
    if gw is None:
        return []
    try:
        return [t for t in gw.getAllTitles() if t and t.strip()]
    except Exception:
        return []
