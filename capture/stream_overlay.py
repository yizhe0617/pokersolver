"""
capture/stream_overlay.py
YOLO 即時串流多桌偵測畫框 — 來源為 OBS 虛擬攝影機(實況串流)。

按鍵:q 離開、s 存檔當前標註畫面。需先在 OBS 點「啟動虛擬攝影機」。
"""
import time
from pathlib import Path

import cv2

from utils.logger import logger
from capture.virtual_cam import VirtualCam


def run_yolo(weights: str, scale: float = 0.6, conf: float = 0.45):
    """YOLO 版即時檢視:整張畫面一次偵測所有牌(GPU 快,內聯滿幀),依桌歸組 hero/board。"""
    from vision.detect_yolo import CardYOLO, group_by_table

    cam = VirtualCam()
    if not cam.ok:
        logger.error("找不到攝影機 — 請先在 OBS 點「啟動虛擬攝影機」")
        print("✗ 找不到攝影機。請先在 OBS 啟動虛擬攝影機")
        return
    logger.info(f"YOLO 串流模式:{weights}")
    det = CardYOLO(weights, conf=conf)
    print("YOLO 偵測中… 視窗按 q 離開、s 存檔")
    try:
        while True:
            frame = cam.read()
            if frame is None:
                time.sleep(0.02)
                continue
            dets = det.detect(frame)
            tables = group_by_table(frame, dets)
            vis = frame.copy()
            for label, c, (x, y, w, h) in dets:
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 255), 2)
                cv2.putText(vis, f"{label} {c:.2f}", (x, max(12, y - 5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
            for t in tables:
                tx, ty, tw, th = t["box"]
                cv2.rectangle(vis, (tx, ty), (tx + tw, ty + th), (0, 180, 80), 2)
                cv2.putText(vis, f"Hero:{t['hero']} Board:{t['board']}", (tx, max(16, ty - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 255, 60), 2)
            disp = cv2.resize(vis, None, fx=scale, fy=scale)
            cv2.imshow("N8 YOLO multi-table (q=quit s=save)", disp)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("s"):
                cv2.imwrite(f"yolo_shot_{int(time.time())}.png", vis)
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    default_weights = Path(__file__).resolve().parent.parent / "weights" / "best.pt"
    run_yolo(str(default_weights))
