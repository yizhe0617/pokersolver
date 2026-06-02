# 主程式進入點 codemap

> 專案：pokersolver ｜ 上層：[專案總覽](../../codemap.md)

## 架構

- **職責**：作為整個撲克 GTO 策略助手的 CLI 進入點，依據命令列參數分派至四種執行模式（`--setup`、`--test`、`--manual`、自動），並負責讀取 `config.yaml`、初始化日誌系統，以及協調 capture / game_state / solver / hud 等子模組的組裝與啟動。

- **位置**：呼叫鏈最頂層。從 `config.yaml` 取得所有設定，向下驅動：
  - `capture` 層（截圖與識別）→ `game_state` 層（牌局狀態）→ `solver` 層（GTO 求解）→ `hud` 層（畫面顯示）
  - 在自動模式中以背景執行緒運行識別迴圈，在主執行緒啟動 HUD tkinter 事件迴圈。

- **對外介面**：無公開 API；以 `if __name__ == "__main__"` 作為唯一進入點，透過 `argparse` 解析 `--setup`、`--manual`、`--test`、`--log` 旗標。

- **相依**：
  - [capture 模組](./capture.md)：`ScreenCapture`、`CardRecognizer`、`OCRReader`（僅自動模式）
  - [game_state 模組](./game_state.md)：`GameState`、`ActionType`
  - [solver 模組](./solver.md)：`SolverConfigGenerator`、`TexasSolverRunner`
  - [hud 模組](./hud.md)：`PokerHUD`、`SetupWizard`
  - [utils 模組](./utils.md)：`setup_logger`、`logger`、`get_street`、`estimate_equity_vs_random`

---

## 模塊

### `main.py`

- **用途**：CLI 進入點，實作四種執行模式並串接所有子模組。

- **關鍵類別 / 函式**：

  - `load_config(path)` (第 23 行) — 以 `yaml.safe_load` 讀取 `config.yaml`，找不到時回傳空 dict 並提示執行 `--setup`；所有模式皆依賴此函式取得設定。

  - `run_setup()` (第 35 行) — 懶載入 `hud.setup_wizard.SetupWizard` 並呼叫 `wizard.run()`，引導使用者完成初始設定（螢幕區域、solver 路徑等）。

  - `run_test_mode()` (第 42 行) — 不依賴任何識別或 solver；以背景執行緒 `simulate()` 透過 `time.sleep` 模擬翻牌／轉牌流程，依序呼叫 `hud.update_hand_info()`、`hud.show_computing()`、`hud.update_strategy()`、`hud.update_equity()` 展示 HUD 顯示效果。

  - `run_manual_mode()` (第 119 行) — 以 `tk.Toplevel` 建立手動輸入面板，收集手牌、位置、籌碼、底池、公牌後，在 `on_solve()` callback (第 218 行) 中依序：
    1. 組裝 `GameState`（`add_player`、`set_hero_cards`、`set_board`、`set_pot`）
    2. 呼叫 `estimate_equity_vs_random` 更新 equity 顯示
    3. 以 `SolverConfigGenerator.generate_commands(state)` 產生 solver 指令
    4. 以 `TexasSolverRunner.solve_async(commands, callback=on_result, ...)` 非同步求解，結果由 `on_result` 回呼更新 HUD

  - `run_auto_mode()` (第 315 行) — 完整自動模式；初始化 `ScreenCapture`、`CardRecognizer`、`OCRReader`、`GameState`、`SolverConfigGenerator`、`TexasSolverRunner`，啟動背景執行緒 `detection_loop()` (第 372 行)：
    - 每隔 `update_interval_ms` 毫秒循環一次
    - 依序截圖識別手牌 (`recognize_hero_hand`) → 公牌 (`recognize_board`) → OCR 底池 (`read_number`)
    - 呼叫 `state.is_ready_for_solver()` 判斷是否需重新求解
    - 透過 `runner.solve_async` 非同步送出求解，callback `on_result` 更新 HUD 策略與 equity

  - `if __name__ == "__main__"` 主區塊 (第 452 行) — 解析 argparse 參數、呼叫 `setup_logger`、印出啟動 banner，最後依優先順序分派：`--setup` > `--test` > `--manual` > 自動模式。

- **備註**：
  - 四種模式均在主執行緒呼叫 `hud.run()`（tkinter 主迴圈），背景工作（識別迴圈、simulate）以 `daemon=True` 執行緒運行，主執行緒結束時自動清除。
  - `run_auto_mode` 在進入前會檢查 `regions_cfg.get("hero_cards")`，若未完成 setup 直接 `sys.exit(1)`，防止無效啟動。
  - `run_manual_mode` 會在 solver executable 不存在時以 `messagebox.showwarning` 提示下載連結，不直接崩潰。
  - 所有子模組均為懶載入（在函式內 import），啟動時間最短化，且各模式不會互相污染依賴。

---

## 導覽

- ⬆ 專案總覽：[codemap.md](../../codemap.md)
- ⬆ 工作根總覽：[codemap.md](../../../codemap.md)
- 相關模組：[capture.md](./capture.md) ｜ [game_state.md](./game_state.md) ｜ [solver.md](./solver.md) ｜ [hud.md](./hud.md) ｜ [utils.md](./utils.md)
