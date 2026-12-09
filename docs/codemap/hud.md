# HUD 疊加介面 codemap

> 專案：pokersolver ｜ 上層：[專案總覽](../../codemap.md)

## 架構
- **職責**：提供即時撲克策略的螢幕疊加顯示（HUD）。`overlay.py` 負責單桌透明置頂視窗（`--manual`/`--test`）；`multi_hud.py` 負責實況串流多桌浮動 HUD（`--stream`）。（2026-12 已移除過時的 `setup_wizard.py`。）
- **位置**：位於資料流的最末端（輸出層）。上游由 `stream_advisor` 或手動輸入推送結果，透過 `self.after(0, ...)` 回排主執行緒完成 UI 更新。
- **對外介面**：
  - `PokerHUD(config)` — 單桌 HUD 視窗，`run()` 啟動 tkinter 主迴圈；`update_hand_info()`、`show_computing()`、`update_strategy()`、`update_equity()`、`show_error()` 供外部執行緒呼叫。
  - `MultiHudManager` — 實況串流多桌 Toplevel HUD 管理器（見 `hud/multi_hud.py`）。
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

### `hud/multi_hud.py`
- **用途**：單一 `tk.Tk` root 管理多張可拖曳透明置頂 `Toplevel` 牌桌 HUD 視窗，供 `capture/stream_advisor.py` 即時更新與自動清理消失牌桌。

## 導覽
- ⬆ 專案總覽：[codemap.md](../../codemap.md)
- ⬆ 工作根總覽：[codemap.md](../../../codemap.md)
