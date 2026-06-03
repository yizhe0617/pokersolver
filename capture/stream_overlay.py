"""
capture/stream_overlay.py
即時串流多桌偵測畫框 — 來源為 OBS 虛擬攝影機(實況串流)。

效能架構(避免卡頓):
  - **主執行緒**:只負責「抓 frame + 畫上次的框 + 顯示」,跑滿 FPS,影片不凍。
  - **背景執行緒**:對最新 frame 跑 stream_reader.analyze(含 OCR,較重),更新框結果。
  - **差異偵測**:畫面幾乎沒變(牌沒動)時略過 OCR,大幅省算力、降低延遲。
這樣 OCR 再慢也只影響「框多久更新一次」,不會卡住影片本身。

按鍵:q 離開、s 存檔當前標註畫面。需先在 OBS 點「啟動虛擬攝影機」。
"""
import threading
import time

import cv2
import numpy as np

from utils.logger import logger
from capture.ocr_reader import OCRReader
from capture.virtual_cam import VirtualCam
from capture import stream_reader as sr


class _Shared:
    def __init__(self):
        self.frame = None
        self.tables = []
        self.lock = threading.Lock()
        self.stop = False
        self.fps_analyze = 0.0


def _analyze_worker(shared: _Shared, ocr, diff_thresh: float = 1.8):
    """背景執行緒:持續對最新 frame 做辨識;畫面沒變則略過 OCR。"""
    last_small = None
    last_t = time.time()
    while not shared.stop:
        with shared.lock:
            f = None if shared.frame is None else shared.frame.copy()
        if f is None:
            time.sleep(0.02)
            continue
        # 差異偵測:縮成小灰階比對,變化太小就不重算
        small = cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.int16)
        if last_small is not None and float(np.mean(np.abs(small - last_small))) < diff_thresh:
            time.sleep(0.05)
            continue
        last_small = small
        tables = sr.analyze(f, ocr)
        now = time.time()
        with shared.lock:
            shared.tables = tables
            shared.fps_analyze = 1.0 / max(1e-3, now - last_t)
        last_t = now


def run(scale: float = 0.6):
    ocr = OCRReader()
    cam = VirtualCam()
    if not cam.ok:
        logger.error("找不到攝影機 — 請先在 OBS 點「啟動虛擬攝影機」")
        print("✗ 找不到攝影機。請先在 OBS 啟動虛擬攝影機,再執行 python main.py --stream")
        return

    shared = _Shared()
    worker = threading.Thread(target=_analyze_worker, args=(shared, ocr), daemon=True)
    worker.start()

    logger.info("串流模式啟動(分執行緒):q=離開、s=存檔")
    print("串流偵測中… 視窗按 q 離開、s 存檔當前畫面")
    try:
        while True:
            frame = cam.read()
            if frame is None:
                time.sleep(0.02)
                continue
            with shared.lock:
                shared.frame = frame
                tables = shared.tables
                afps = shared.fps_analyze
            vis = sr.draw(frame, tables)
            cv2.putText(vis, f"analyze {afps:.1f}/s", (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            disp = cv2.resize(vis, None, fx=scale, fy=scale)
            cv2.imshow("N8 stream multi-table (q=quit s=save)", disp)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            if k == ord("s"):
                fn = f"stream_shot_{int(time.time())}.png"
                cv2.imwrite(fn, vis)
                logger.info(f"已存檔 {fn}")
    finally:
        shared.stop = True
        cam.release()
        cv2.destroyAllWindows()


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
    run()
