# 畫面擷取與辨識 codemap

> 專案：pokersolver ｜ 上層：[專案總覽](../../codemap.md)

## 架構

- **職責**：透過 OBS 虛擬攝影機擷取實況串流畫面，進行牌桌分割、位置/盲注偵測、底池/籌碼/動作條 OCR，並串接 YOLO 與求解器提供即時 HUD 建議。（2026-12 已移除過時的螢幕截圖、模板匹配、視窗枚舉與舊版 `--multi`/`--detect` 模組。）
- **位置**：位於資料流最上游。從 OBS 虛擬攝影機讀取影像，與 `vision.detect_yolo` 協作產生結構化牌局狀態，下游交由 `solver` 與 `hud` 處理。
- **對外介面**：
  - `VirtualCam` — OBS 虛擬攝影機讀取。
  - `segment_tables()` — 綠氈多桌分割。
  - `OCRReader` — RapidOCR 數字與文字讀取。
  - `estimate_position_hybrid()` / `detect_dealer_button()` — 盲注 OCR + 按鈕偵測混合位置判定。
  - `read_to_call()` — 動作按鈕列跟注額 OCR。
  - `run_advisor_hud()` / `run_yolo()` — `--stream` 主建議與檢視進入點。
- **相依**：`utils.logger`、`vision.detect_yolo`、`solver.*`、`hud.multi_hud`、`ui.solver_panel`、`OpenCV (cv2)`、`numpy`、`rapidocr_onnxruntime`。

---

## 模塊

### `capture/virtual_cam.py`
- **用途**：讀取 OBS 虛擬攝影機畫面，繞過 N8 客戶端 `WDA_EXCLUDEFROMCAPTURE` 抗截圖限制。
- **關鍵**：`VirtualCam(width, height, index, backend=CAP_DSHOW)` — `_find_index()` 掃 0..5 找有效訊號源，`read()` 回傳 BGR ndarray。

### `capture/stream_reader.py`
- **用途**：單張串流畫面綠氈分割（供 `vision.detect_yolo` 切出各牌桌 box）。
- **關鍵**：`segment_tables(frame, max_tables=8)` — 依綠氈 HSV 遮罩、長寬比（1.0–3.5）與位置濾除底部綠地板，回傳排序後桌框清單。（2026-12 已移除過時的 band-OCR 讀牌與 `n8_detector` 依賴。）

### `capture/ocr_reader.py`
- **用途**：以 RapidOCR（onnxruntime）讀取畫面數字與位置化文字（底池、籌碼、盲注、動作按鈕）。
- **關鍵**：`OCRReader`、`read_number()`、`read_text()`、`run_ocr_pos()`、`preprocess_for_ocr()`、`FallbackOCR`。

### `capture/position_detector.py`
- **用途**：偵測莊家按鈕（黃色 D 圓形）與盲注文字，推算 hero 位置名稱與 IP/OOP 角色。
- **關鍵**：`detect_dealer_button()`、`detect_button()`、`estimate_hero_role()`、`estimate_position_6max()`、`estimate_position_hybrid()`。

### `capture/table_state.py`
- **用途**：偵測輪 hero 行動時的跟注額（供多人底池啟發式計算）。
- **關鍵**：`read_to_call(frame, table_box, ocr)` / `_ocr_action_strip()` — OCR 桌底紅色動作按鈕列，回傳 `(to_call | 0.0 | None, note)`。（2026-12 已移除棄用的色彩法 `count_active_opponents()`，改由 `CardYOLO.count_opponents()` 負責。）

### `capture/stream_overlay.py`
- **用途**：YOLO 即時串流多桌畫框檢視。
- **關鍵**：`run_yolo(weights, scale=0.6, conf=0.45)`（2026-12 已移除舊 band-OCR `run()` 迴圈）。

### `capture/stream_advisor.py`
- **用途**：`main.py` / `--stream` 主流程：OBS 虛擬攝影機 → `CardYOLO.detect_tables_two_stage()` → 翻前圖表 / 翻後單挑 TexasSolver / 多人啟發式 → `MultiHudManager` + `SolverControlPanel`。
- **關鍵**：`run_advisor_hud(weights, conf=0.45)`、`run_advisor()`、`_read_pot_ocr()`、`_read_stack_ocr()`、`_build_state()`、`pos_cache` 位置快取；`__main__` 預設權重指向 `weights/best.pt`。

---

## 導覽

- ⬆ 專案總覽：[codemap.md](../../codemap.md)
- ⬆ 工作根總覽：[codemap.md](../../../codemap.md)
- 🔗 相關模組：[vision.md](./vision.md) ｜ [main.md](./main.md) ｜ [utils.md](./utils.md)
