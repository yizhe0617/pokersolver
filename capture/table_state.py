"""
capture/table_state.py
to_call 偵測 —— 供多人底池啟發式(solver/multiway_advisor)判斷與計算。

to_call:輪 hero 行動時的紅色「Call X」按鈕金額(OCR 底部動作條);可 check 時 0。
  非 hero 行動(無 call/check 按鈕)回 None。
  (活躍對手人數已改用 vision.detect_yolo.CardYOLO.count_opponents() 偵測。)

⚠ 需依實機按鈕 ROI 微調。多人建議本就標低信心。
"""
import re
from typing import Optional, Tuple

import cv2
import numpy as np


# ── to_call(動作按鈕) ─────────────────────────────────────────
_AMT_RE = re.compile(r"(\d[\d.,]*)")
_CHECK_RE = re.compile(r"ch[e3]c?k")         # check/chek/ch3ck
_CALL_RE = re.compile(r"ca[l1][l1]?")        # call/cal/cal1/ca11
_FOLD_RE = re.compile(r"f[o0][l1]d")         # fold/f0ld/fo1d
_BTN_Y0, _BTN_Y1 = 1.00, 1.16                # 動作按鈕列(相對桌框高);排除上方 hero 籌碼條


def _ocr_action_strip(frame, table_box, ocr, y0_frac):
    """OCR 桌底「動作按鈕列」窄帶;回 (poss=[(text,cx,cy)], 按鈕紅色 y 範圍 or None)。"""
    x, y, w, h = table_box
    H, W = frame.shape[:2]
    y0 = y + int(h * y0_frac); y1 = min(H, y + int(h * _BTN_Y1))
    x0 = max(0, x + int(w * 0.20)); x1 = min(W, x + w)
    strip = frame[max(0, y0):y1, x0:x1]
    if strip.size == 0:
        return None, None
    big = cv2.resize(strip, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    yr = None                                # 紅色按鈕列 y 範圍(big 座標),用於過濾非按鈕 token
    try:
        hsv = cv2.cvtColor(big, cv2.COLOR_BGR2HSV)
        red = cv2.inRange(hsv, (0, 120, 100), (15, 255, 255)) | \
              cv2.inRange(hsv, (160, 120, 100), (180, 255, 255))
        if red.any():
            ys = np.where(red.any(axis=1))[0]
            yr = (int(ys.min()), int(ys.max()))
    except Exception:
        pass
    try:
        return ocr.run_ocr_pos(big), yr
    except Exception:
        return None, None


def read_to_call(frame: np.ndarray, table_box, ocr) -> Tuple[Optional[float], str]:
    """讀 hero 面對的跟注額。回 (to_call, note):
      None = 無法判定(可能非 hero 行動);0.0 = 可過牌(check);>0 = 跟注額(BB)。
    ROI 只框桌底「紅色動作按鈕列」(排除上方 hero 籌碼條 —— 其數字也帶 BB,是先前誤讀主因)。"""
    if ocr is None:
        return None, "no-ocr"
    poss, yr = _ocr_action_strip(frame, table_box, ocr, _BTN_Y0)
    if not poss:                             # strip 空(桌框可能含 padding)→ 放寬上邊界重試
        poss, yr = _ocr_action_strip(frame, table_box, ocr, 0.94)
    if not poss:
        return None, "empty"
    # 紅按鈕列 y 範圍過濾:只留按鈕列內 token(排除偶爾混入的籌碼/名字)
    if yr is not None:
        lo, hi = yr
        poss = [(t, cx, cy) for t, cx, cy in poss if lo - 15 <= cy <= hi + 15]
    toks = [(t.strip().lower(), cx) for t, cx, _cy in poss]
    if any(_CHECK_RE.search(t) for t, _ in toks):
        return 0.0, "check"
    call_x = next((cx for t, cx in toks if _CALL_RE.search(t)), None)
    fold_x = next((cx for t, cx in toks if _FOLD_RE.search(t)), None)
    amts = []                                # 只取帶 bb 的金額
    for t, cx in toks:
        if "bb" in t:
            m = _AMT_RE.search(t)
            if m:
                try:
                    amts.append((float(m.group(1).replace(",", "")), cx))
                except ValueError:
                    pass
    if call_x is not None and amts:          # 主:最靠近 Call 的金額
        return min(amts, key=lambda a: abs(a[1] - call_x))[0], "call"
    if fold_x is not None and amts:          # 後備:Fold 右邊第一個金額=跟注額(Fold|Call X|Raise Y)
        right = sorted([(v, cx) for v, cx in amts if cx > fold_x], key=lambda a: a[1])
        if right:
            return right[0][0], "fold-right-guess"
    return None, "no-call"
