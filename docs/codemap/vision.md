# YOLO 卡牌偵測 codemap

> 專案：pokersolver ｜ 上層：[專案總覽](../../codemap.md)

## 架構

- **職責**：以 YOLO 物件偵測做實況串流卡牌辨識——一次前向找出整張串流畫面所有牌的**框 + 類別**（52 類 rank+suit + 第 53 類卡背 `back`），並於兩階段模式對小英雄牌做 canvas 放大精辨。
- **位置**：串流感知層的核心偵測器；由 `capture/stream_advisor.py` 與 `capture/stream_overlay.py` 呼叫，並依賴 `capture.stream_reader.segment_tables` 切出各牌桌框。
- **對外介面**：`CardYOLO`、`group_by_table`。
- **相依**：`ultralytics`、`torch` / `onnxruntime`、`numpy`、`capture.stream_reader.segment_tables`。
- **備註**：2026-12 已移除離線合成與訓練腳本（`synth_cards.py`、`synth_dataset.py`、`realdata.py`、`harvest.py`、`autolabel.py`、`train_yolo.py`），僅保留執行期推論與已訓練權重 [weights/best.pt](../../weights/best.pt)。

## 模塊

### `vision/detect_yolo.py`

- **用途**：執行期推論；含全圖模式、SAHI 切片模式、兩階段模式（主線）與卡背計數。
- **關鍵函式**：
  - `CardYOLO(weights, conf, imgsz).detect(frame)` → `[(label, conf, (x,y,w,h))]`
  - `CardYOLO.count_opponents(table_bgr, conf=0.45, imgsz=1920)` → `(對手數, [confs])`：數 `back` 框（對手蓋牌對）供 multiway 判活躍人數。
  - `CardYOLO.detect_tables_two_stage(frame, ...)` — **【主線 API】兩階段小英雄牌偵測**：Stage1 imgsz=1280 全桌推論得 board；Stage2a canvas 精辨 hero 框；Stage2b 向左一個卡寬推斷第二張 hero。
  - `CardYOLO.detect_tables(frame)` — **【Fallback】** 逐桌裁切單次推論。
  - `CardYOLO.detect_tables_sahi(...)` — **【備用】** SAHI 切片推論。
  - `CardYOLO._canvas_detect_patch(...)` — 將小 patch 置入綠色畫布放大精辨。
  - `group_by_table(frame, dets)` — 全圖偵測後依桌框分組。
  - `_iou()`、`_nms_cross()`、`_pick_best()` — SAHI cross-label NMS 工具。

> **權重解析**（`main._resolve_weights`，高→低）：`--weights` → `config.yaml:yolo.weights` → `weights/best.pt`。

## 導覽

- ⬆ 專案總覽：[codemap.md](../../codemap.md)
- 🔗 相關：[capture.md](./capture.md) ｜ [main.md](./main.md)
