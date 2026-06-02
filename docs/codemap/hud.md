# HUD 疊加介面 codemap

> 專案：pokersolver ｜ 上層：[專案總覽](../../codemap.md)

## 架構
- **職責**：提供即時撲克策略的螢幕疊加顯示（HUD）。`overlay.py` 負責渲染永遠置頂的透明 tkinter 視窗，將 GTO 行動建議、行動頻率長條圖、Equity 與 EV 即時呈現給使用者；`setup_wizard.py` 負責首次啟動時引導使用者框選螢幕上的各個感興趣區域（手牌、公牌、底池、籌碼），並將座標與 solver 路徑寫入 `config.yaml`。
- **位置**：位於資料流的最末端（輸出層）。上游由牌局感知（螢幕擷取 / OCR）與策略計算（TexasSolver 呼叫）模組推送結果；`PokerHUD` 接收後透過 `self.after(0, ...)` 回排主執行緒佇列完成 UI 更新。`SetupWizard` 則屬於啟動前的組態階段，不介入執行時資料流，僅產出 `config.yaml`。
- **對外介面**：
  - `PokerHUD(config)` — 主 HUD 視窗，`run()` 啟動 tkinter 主迴圈；`update_hand_info()`、`show_computing()`、`update_strategy()`、`update_equity()`、`show_error()` 供外部執行緒呼叫。
  - `SetupWizard(config_path).run()` — 設定嚮導，執行後將區域座標與 solver 路徑寫入 YAML。
  - `RegionSelector(parent, title, instruction)` — 可獨立使用的全螢幕框選對話框，`get_selection()` 回傳 `(x, y, width, height)`。
- **相依**：
  - `utils.logger`（`logger` 物件，兩個檔案均使用）
  - `utils.poker_utils`（`hand_to_display`、`card_to_display`、`SUIT_SYMBOLS`，在 `update_hand_info` 內懶載入）
  - 標準函式庫：`tkinter`、`yaml`、`threading`、`pathlib`

## 模塊

### `hud/overlay.py`
- **用途**：實作永遠置頂、可拖曳、支援透明度的 tkinter HUD 視窗，用於即時顯示 GTO 策略建議。
- **關鍵類別 / 函式**：
  - `PokerHUD(tk.Tk)` — 繼承 `tk.Tk`，整個 HUD 的根視窗（第 21 行）。必須在主執行緒建立並呼叫 `run()` 啟動 `mainloop()`。
  - `_build_window()` — 設定無邊框（`overrideredirect`）、永遠置頂（`-topmost`）、透明度（`-alpha`）及初始位置，並綁定拖曳與雙擊事件（第 71 行）。
  - `_set_initial_position(position)` — 依 `config["position"]`（`topleft` / `topright` / `bottomleft` / `bottomright` / `custom`）計算初始幾何位置（第 90 行）。
  - `_build_ui()` — 建構標題列、手牌資訊列、主建議區、行動頻率列、統計列等所有 tk 元件（第 115 行）。
  - `update_hand_info(hero_cards, position, board, pot, eff_stack, big_blind)` — 執行緒安全的手牌資訊更新，內部透過 `self.after(0, ...)` 回到主執行緒（第 203 行）；懶載入 `utils.poker_utils`（`hand_to_display`、`card_to_display`、`SUIT_SYMBOLS`）進行牌面格式化。
  - `show_computing(is_computing)` — 顯示或隱藏「正在計算 GTO 策略...」指示燈（第 231 行）。
  - `update_strategy(strategy)` — 接收行動字典（含 `actions` 清單與 `ev`），清除舊頻率條後重新繪製各行動的彩色長條圖與百分比（第 243 行）。
  - `update_equity(equity)` — 以綠/紅色顯示手牌勝率（第 325 行）。
  - `show_error(message)` — 以警告色顯示錯誤訊息（第 334 行）。
  - `_toggle_compact(event)` — 雙擊標題切換視窗高度 280px ↔ 30px（第 366 行）。
  - `run()` — 呼叫 `mainloop()` 進入事件迴圈（第 373 行）。
- **備註**：所有更新方法均使用 `self.after(0, _update)` 確保執行緒安全，因 tkinter 不允許非主執行緒直接操作 UI 元件。`COLORS` 與 `ACTION_COLOR` 以類別變數定義色彩主題，方便統一替換。頻率條實際寬度計算：`fill_w = max(4, int(bar_w * freq))`，最小 4px 以保持可見性。

### `hud/setup_wizard.py`
- **用途**：啟動前的一次性設定嚮導，引導使用者以滑鼠框選螢幕上的撲克區域並寫入 `config.yaml`。
- **關鍵類別 / 函式**：
  - `RegionSelector(tk.Toplevel)` — 全螢幕半透明（`alpha=0.35`）框選視窗（第 26 行）。`_on_press` / `_on_drag` / `_on_release` 實作拖曳矩形繪製；`get_selection()` 回傳 `(x, y, width, height)` 或 `None`（第 109 行）。框選結果寬高均須大於 10px，否則提示重試。
  - `SetupWizard` — 設定嚮導主控器（第 114 行）。
  - `SetupWizard.STEPS` — 類別常數，定義 4 個步驟（`hero_cards`、`board_cards`、`pot`、`hero_stack`），其中前兩項為必填（第 120 行）。
  - `SetupWizard.__init__(config_path)` — 載入現有 `config.yaml`，建立隱藏的 `tk.Tk` 根視窗（第 147 行）。
  - `SetupWizard.run()` — 逐步顯示 `messagebox.askyesno` 提示並開啟 `RegionSelector`，收集座標後呼叫 `_setup_solver_path()` 再呼叫 `_save_config()`（第 165 行）。
  - `_setup_solver_path()` — 以 `filedialog.askopenfilename` 讓使用者選取 `console_solver.exe`，寫入 `config["solver"]["executable"]`（第 223 行）。
  - `_save_config()` — 以 `yaml.dump` 將設定寫回 `config.yaml`（第 160 行）。
- **備註**：`run()` 中使用 `time.sleep(0.6)` 確保提示框完全消失後才顯示全螢幕框選視窗，避免 UI 殘影。必填步驟（`required: True`）若使用者選擇跳過，會透過 `messagebox.showwarning` 提示並設定重試旗標，但目前邏輯中 `i -= 1` 在 `for` 迴圈中無效（設計陷阱）。`RegionSelector` 以 `Toplevel` 形式依附在 `SetupWizard.root` 上，透過 `wait_window` 達到模態效果。

## 導覽
- ⬆ 專案總覽：[codemap.md](../../codemap.md)
- ⬆ 工作根總覽：[codemap.md](../../../codemap.md)
