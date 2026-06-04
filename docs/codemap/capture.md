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
- **備註**：OCR 引擎現為 **RapidOCR(onnxruntime)**（非 EasyOCR；`read_number` 不再用 allowlist,改由正則濾數字）；初始化耗時(首次約數秒)，必須避免每幀重建實例。新增 `run_ocr_pos(img)`：回傳 `[(text, x_center, y_center), …]`，供卡牌辨識依位置配對點數與花色。

---

## 模塊（實況串流擷取與多桌辨識,2026-06 新增）

> 背景：N8 客戶端對視窗開了抗截圖(`WDA_EXCLUDEFROMCAPTURE`),直接截客戶端視窗一律失敗。
> 解法:改擷取「實況串流畫面」(OBS 虛擬攝影機),一張畫面可含多桌 → 切割後各自辨識。

### `capture/virtual_cam.py`
- **用途**：讀取 OBS 虛擬攝影機(或任意攝影機)畫面,作為串流擷取來源;不受視窗最小化/被遮影響。
- **關鍵**：`VirtualCam(width, height, index, backend=CAP_DSHOW)` — `_find_index()` 掃 0..5 找能讀到非全黑畫面的裝置;`read()` 回傳 BGR ndarray;`ok` 表是否開啟成功。

### `capture/stream_reader.py`
- **用途**：單張串流畫面 → 多桌辨識(英雄底牌 + 公牌)。
- **關鍵**：
  - `segment_tables(frame)` — 綠氈分割各桌 box,以長寬比(1.2–2.6)、尺寸、位置(排除底部綠地板)濾除假桌。
  - `_read_cards(frame, y0,y1,x0,x1, ocr)` — **辨識配方**:切該帶「頂部點數列」放大 5x 整條 OCR(`run_ocr_pos`)取點數+位置;`_rank_char` 嚴格過濾(只收乾淨單一點數/10,擋底池/計時器);花色取**點數周圍卡背景色**(`n8_detector.suit_from_color`)。
  - `analyze(frame, ocr)` — 對各桌讀 `BOARD_*`/`HERO_*` 帶,回傳 `[{box, hero:[(label,box)], board:[…]}]`;`draw()` 畫框+牌名。
- **續調**：公牌 band 校準(常只抓到部分);花色受相鄰紅色 UI 干擾;桌數越多每桌越小越難讀。

### `capture/stream_overlay.py`
- **用途**：`main.py --stream` 進入點 — 虛擬攝影機 → `analyze` → 畫框即時顯示。
- **關鍵**：`run(scale, ocr_interval)` — 節流:每 `ocr_interval` 秒重辨識一次,其餘畫面沿用上次結果;按 `q` 離開、`s` 存檔。

---

---

### `capture/position_detector.py`（2026-06 更新）

- **用途**：偵測桌框 crop 中的莊家按鈕（黃色「D」圓形）與盲注文字，並推算 hero 的位置名稱與 IP/OOP 角色。
- **關鍵函式**：
  - `detect_dealer_button(img_bgr)` — **主要按鈕偵測函式（改良版）**：HSV 黃/金色遮罩（H=14-35）+ 五道篩選：
    - 圓形度 ≥ 0.45、長寬比 ≥ 0.45、尺寸比例 1%-6%（短邊）
    - bbox 短邊 ≥ 12px（排除細窄文字框如「.5 BB」高度=11px）
    - 中心像素 V ≥ 100（排除半透明文字覆蓋層，中心 V ≈ 40-80）
    - 綠色桌毯背景核驗（H=50-95 或 130-162，周圍 ≥ 40% 桌毯色）
    - 回傳 `{bbox, cx, cy, circularity}` 或 None。
  - `detect_button(img_bgr)` — 向後相容包裝，等同呼叫 `detect_dealer_button()`。
  - `estimate_hero_role(img_bgr, hero_region, board_region, button)` — 幾何判斷 ip/oop（heads-up / 固定下方版型）。
  - `estimate_position_6max(crop, button)` — 純按鈕幾何的 6-max 座位映射（舊版邏輯，可靠度較低）。
    - 6 個比例錨點 `_SEAT_ANCHORS_6MAX`（hero=bottom-center），找最近錨點 → offset → 查 `_OFFSET_TO_POSITION`（BTN/SB/BB/UTG/HJ/CO）。
    - button=None 時 fallback 到幾何判斷 → `'ip'`。回傳 `(hero_role, position_name)`，不 crash。
  - **`_parse_blind_value(text)`** — 解析盲注文字（'0.5 BB'/'1 BB' 等）為浮點數。
  - **`_find_blind_seats(crop, ocr, debug)`** — OCR 找桌面 '0.5 BB'（SB）與 '1 BB'（BB）籌碼文字，
    換算比例座標後對最近的 `_SEAT_ANCHORS_6MAX` 映射；SB/BB 交叉確認（距離小者優先）。
    回傳 `(sb_seat, bb_seat, sb_info, bb_info)`。
  - **`estimate_position_hybrid(crop, ocr, button, debug)`** — **混合式偵測（主要 API）**：
    - 盲注 OCR（主）：找到 BB → `(0 - bb_seat) % 6` → 查 `_HERO_BB_OFFSET_TO_POSITION`（BB/UTG/HJ/CO/BTN/SB）。
    - 按鈕交叉確認（輔）：btn_seat == expected_btn → confidence='high'；不一致以盲注為準 → 'medium'。
    - Fallback：盲注失敗 → `estimate_position_6max` → confidence='low'。
    - 回傳 `(hero_role, position_name, confidence)`。
- **可靠度**：
  - 盲注 OCR（翻前無人加注）：左桌 pos_table0 實測 PASS（confidence=high）；
    加注後或翻後籌碼收走則讀不到，自動 fallback confidence=low（誠實回報）。
  - 純按鈕幾何：單桌截圖 85%（213/250）；串流 crop 70-85%（依壓縮品質）；confidence=low。
- **測試**：`_debug/test_dealer_button.py`（17 項，ALL PASS）；`_debug/test_hybrid_position.py`（混合式驗證）。

---

### `capture/stream_advisor.py`（2026-06 更新）

- **用途**：OBS 虛擬攝影機 → YOLO 兩階段偵測 → 翻前/翻後分流 → HUD 即時建議。
- **位置偵測（混合式）**：呼叫 `estimate_position_hybrid(crop, ocr, button=btn)`：
  - 盲注 OCR 讀到 → 高/中信心位置（翻前才有效）。
  - 盲注讀不到 → fallback 按鈕幾何 → confidence='low'。
  - **位置快取 `pos_cache`(per 牌桌 ti)**:偵到 high/medium 即快取;同一手牌(`tuple(hero)` 相同)後續變 low(盲注入底池讀不到)→ **沿用快取位置**;hero 牌變(新一手)清快取;hero 空不動。修正「單挑盲注消失→位置中途亂跳」。
- **翻前/翻後分流**：
  - preflop（board 空 + 2 手牌）→ `advise_preflop()` 查圖表 + 位置名稱 → HUD，不呼叫 solver。
    - 低信心時傳 `pos_name=None`；strategy 加 `pos_uncertain=True` 提示 HUD 顯示「位置不確定」。
    - **多人翻前**:`count_opponents()`(快取 key=`(hero,())`)≥2 → action display 加 `[多人N人]` 前綴(前綴在 pos_uncertain 拷貝前,不改 RFI);state 帶 `n_opponents`。
  - postflop（board≥3 + 2 手牌）→ OCR 讀 pot/stack →「數對手 → 多人/單挑分流」：
    - `det.count_opponents()` 數卡背(快取 per `(hero,board)` spot 避免每幀重跑 1920 推論)。
    - **≥2 對手(3+人)→ `advise_multiway()`**(勝率+底池賠率,低信心,不進 solver);`to_call` 由 `table_state.read_to_call()`(失敗 None,只顯勝率)。state 帶 `n_opponents`。
    - **否則單挑 → 既有 `_build_state` → solver**(路徑不變)。低信心時 fallback 幾何 `hero_role_pf`。
- **OCR 函式**：`_read_pot_ocr(crop)` / `_read_stack_ocr(crop)`，三層 fallback。
- **OCR 單例**：`_get_ocr()` 延遲初始化，啟動時背景暖機，不阻塞主流程。
- **state 欄位**：`position`、`pot_source`、`range_pct`；**新增** `pos_confidence`（'high'/'medium'/'low'）。
- `run_advisor`（非 HUD 舊模式）完全不動。

### `capture/table_state.py`（2026-06 新增，groundwork）

- **用途**：多人底池啟發式所需的 ① 活躍對手數 ② to_call。
- **`count_active_opponents(table_bgr, hero_cx_frac)`**：`_card_back_mask()` 抓栗紅卡背 → 形狀過濾 → 鄰近群聚成座位 → 回 `(對手數, 'low')`。
- **`read_to_call(frame, table_box, ocr)`**：OCR 桌底「動作按鈕列」。**ROI 收窄 y0=1.00h**(排除上方 hero 籌碼條,其數字也帶 BB=先前誤讀 143.4 主因);`_ocr_action_strip()` 以紅色 mask 定位按鈕列 y 範圍過濾 token;`check`→0、`Call X`→近 call 之金額、後備「Fold 右側第一金額=跟注額」、strip 空放寬 0.94h 重試。回 `(to_call|0|None, note)`。
- **⚠ 現況**：靜態圖驗證**不夠準**——對手數過數(國旗/紅 UI 誤判)、to_call 抓到籌碼。**穩健版改用 YOLO `back` 類別**(檔尾 TODO);本檔色偵測暫當自動標註器。**未接 stream_advisor**。

---

## 導覽

- ⬆ 專案總覽：[codemap.md](../../codemap.md)
- ⬆ 工作根總覽：[codemap.md](../../../codemap.md)
- 🔗 相關模組：[utils.md](./utils.md)
