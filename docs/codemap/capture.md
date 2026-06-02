# 畫面擷取與辨識 codemap

> 專案：pokersolver ｜ 上層：[專案總覽](../../codemap.md)

## 架構

- **職責**：本模組負責從螢幕擷取撲克牌桌畫面，並將原始像素資料轉換為結構化的牌局資訊——包含手牌、公牌字串與籌碼數值，是整個 pipeline 的感知層。
- **位置**：位於資料流最上游。外部沒有來源，直接讀取作業系統螢幕；輸出的牌字串（如 `"As"`、`"Kh"`）與浮點籌碼量，再傳遞給下游的牌局狀態管理與求解器模組。
- **對外介面**：
  - `ScreenCapture` — 取得螢幕截圖（`PIL.Image` 或 `np.ndarray`）。
  - `Region` / `region_from_config()` — 描述與建立螢幕座標區域。
  - `CardRecognizer` — 基於 OpenCV 模板匹配識別手牌與公牌。
  - `OCRReader` / `FallbackOCR` — 使用 EasyOCR（或備援 Tesseract）讀取籌碼數值。
- **相依**：
  - `utils.logger`（日誌）
  - `utils.poker_utils`（`RANKS`、`SUITS`、`all_cards()`，用於枚舉 52 張牌）
  - 外部函式庫：`mss`、`Pillow`、`numpy`、`OpenCV (cv2)`、`EasyOCR`、`pytesseract`（備援）

---

## 模塊

### `capture/screen_capture.py`

- **用途**：封裝 `mss` 函式庫，提供單一區域或批次區域的低延遲截圖，並可選擇回傳 PIL.Image 或 BGR numpy array。
- **關鍵類別 / 函式**：
  - `Region(x, y, width, height, name)` — 螢幕矩形區域資料類別，`to_mss_dict()` 轉換為 mss 所需格式，`is_valid()` 驗證尺寸不為零（行 18–35）。
  - `ScreenCapture(monitor_index)` — 管理 mss 連線；`capture_region(region)` 回傳 `PIL.Image`（行 66–82）；`capture_region_np(region)` 回傳 BGR ndarray（行 84–93）；`capture_regions(regions)` 批次截取（行 95–103）；`save_region()` 儲存模板截圖（行 105–117）；`benchmark()` 測量 FPS（行 119–127）。
  - `region_from_config(cfg, name)` — 從設定檔 dict 建構 `Region` 物件（行 130–139）。
- **備註**：每次截圖都在 `with mss.mss()` context manager 內重建連線（非重用 `self._sct`），可避免多執行緒競爭；`capture_region_np` 透過 `arr[:, :, ::-1]` 將 RGB 轉為 OpenCV 相容的 BGR，並以 `.copy()` 確保記憶體連續。

---

### `capture/card_recognizer.py`

- **用途**：讀取 `capture/templates/` 目錄中的 52 張牌模板圖片，用 OpenCV `matchTemplate`（`TM_CCOEFF_NORMED`）識別截圖中的手牌與公牌。
- **關鍵類別 / 函式**：
  - `CardRecognizer(template_dir, threshold=0.82)` — 初始化時呼叫 `_load_templates()` 將所有存在的模板載入 `self.templates` dict（行 37–59）。
  - `match_single_card(region_img)` — 對單一卡牌區域跑全模板比對，若最高分 ≥ `threshold` 則回傳 `(card_str, score)`，否則回傳 `None`（行 64–101）；模板大於搜索圖時自動縮放至 0.9 倍。
  - `recognize_cards(region_img, num_cards, card_width_ratio)` — 水平等分 `region_img` 為 `num_cards` 份，分別呼叫 `match_single_card`，回傳長度固定的 list（行 103–132）。
  - `recognize_hero_hand(region_img)` — 固定 `num_cards=2`（行 134–136）。
  - `recognize_board(region_img)` — 固定 `num_cards=5`，未識別位置保留 `None`（行 138–145）。
  - `preprocess(img)` — 靜態方法，用 `fastNlMeansDenoisingColored` 去噪（行 147–156）。
  - `save_card_template(card_str, img)` — setup 嚮導用，寫入模板並更新 `self.templates`（行 158–166）。
  - `get_missing_templates()` — 回傳尚未建立模板的牌名清單（行 168–172）。
- **備註**：模板命名規則為 `{rank}{suit}.png`（例如 `As.png`、`2c.png`），由 `utils.poker_utils.all_cards()` 枚舉；`threshold=0.82` 為預設信心門檻，過低易誤判，過高在低解析度畫面下易漏識別。

---

### `capture/ocr_reader.py`

- **用途**：用 EasyOCR 讀取螢幕上的數字文字（籌碼量、底池大小、下注額），並解析 `1.2k`、`2.5m`、`1,234.56` 等多種格式為浮點數；提供備援的 Tesseract 實作。
- **關鍵類別 / 函式**：
  - `OCRReader(lang='en')` — EasyOCR 讀取器；採延遲初始化，首次呼叫 `_get_reader()` 時才載入模型（行 21–36）。
  - `read_number(img)` — 呼叫 EasyOCR，限制字元集為 `0-9.,kKmMbB$€`，再透過 `_parse_chip_amount()` 轉為 float（行 38–60）。
  - `read_text(img)` — 不限字元集的通用文字讀取（行 62–72）。
  - `_parse_chip_amount(text)` — 靜態方法，處理貨幣符號、`k/m/b` 後綴與千位逗號（行 74–107）。
  - `preprocess_for_ocr(img)` — 轉灰階 → 放大 3 倍 → 自適應二值化（`ADAPTIVE_THRESH_GAUSSIAN_C`）→ 轉回 3 通道，改善小字體識別率（行 109–133）。
  - `FallbackOCR.read_number(img)` — 備援實作，呼叫 `pytesseract`，使用 `--psm 7` 單行模式；解析邏輯仍委派給 `OCRReader._parse_chip_amount()`（行 136–154）。
- **備註**：EasyOCR 初始化耗時（首次約數秒），必須避免在每幀迴圈中重複建立實例；`FallbackOCR` 僅在 EasyOCR 不可用時啟用，準確率較低。

---

## 導覽

- ⬆ 專案總覽：[codemap.md](../../codemap.md)
- ⬆ 工作根總覽：[codemap.md](../../../codemap.md)
- 🔗 相關模組：[utils.md](./utils.md)
