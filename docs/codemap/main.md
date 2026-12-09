# 主程式進入點 codemap

> 專案：pokersolver ｜ 上層：[專案總覽](../../codemap.md)

## 架構

- **職責**：作為整個撲克 GTO 策略助手的 CLI 進入點，依據命令列參數分派至三種執行模式（`--stream` 預設實況串流、`--manual`、`--test`），並負責讀取 `config.yaml` 與初始化日誌系統。
- **位置**：呼叫鏈最頂層。從 `config.yaml` 取得設定，預設走實況串流（OBS 虛擬攝影機 → YOLO 辨識 → solver / 圖表建議 → 多桌 HUD）。
- **對外介面**：`if __name__ == "__main__"` 透過 `argparse` 解析 `--stream`（預設）、`--manual`、`--test`、`--weights`、`--log` 旗標。
- **相依**：
  - [capture 模組](./capture.md)：`stream_advisor.run_advisor_hud`、`stream_overlay.run_yolo`
  - [vision 模組](./vision.md)：`weights/best.pt` 權重解析
  - [game_state 模組](./game_state.md)：`GameState`、`ActionType`（`--manual`）
  - [solver 模組](./solver.md)：`SolverConfigGenerator`、`TexasSolverRunner`（`--manual`）
  - [hud 模組](./hud.md)：`PokerHUD`（`--manual`、`--test`）、`MultiHudManager`（`--stream`）
  - [utils 模組](./utils.md)：`setup_logger`、`logger`、`get_street`、`estimate_equity_vs_random`

---

## 模塊

### `main.py`

- **用途**：CLI 進入點，串接 `--stream`（預設）、`--manual`、`--test` 三種執行模式（2026-12 已移除過時的 `--setup`、`--multi`、`--detect` 及螢幕截圖自動模式）。
- **關鍵類別 / 函式**：
  - `load_config(path)` — 以 `yaml.safe_load` 讀取 `config.yaml`，找不到時回傳空 dict。
  - `run_test_mode()` — 以假資料在背景執行緒模擬翻牌／轉牌流程並驅動 `PokerHUD`。
  - `run_manual_mode()` — 以 `tk.Toplevel` 建立手動輸入面板，組裝 `GameState` 後非同步呼叫 `TexasSolverRunner` 更新 `PokerHUD`。
  - `_resolve_weights(cli_weights)` — 依 `--weights` > `config.yaml:yolo.weights` > `weights/best.pt` 優先序解析 YOLO 權重路徑。
  - `run_stream_mode(advisor=True, weights=None)` — 串流主流程：解析權重後啟動 `capture.stream_advisor.run_advisor_hud(weights)`（或無 solver 時 `stream_overlay.run_yolo(weights)`）；未找到權重則提示並返回。
  - `if __name__ == "__main__"` — 解析參數並分派 `--test`、`--manual`、預設 `run_stream_mode()`。

---

## 導覽

- ⬆ 專案總覽：[codemap.md](../../codemap.md)
- ⬆ 工作根總覽：[codemap.md](../../../codemap.md)
- 相關模組：[capture.md](./capture.md) ｜ [vision.md](./vision.md) ｜ [game_state.md](./game_state.md) ｜ [solver.md](./solver.md) ｜ [hud.md](./hud.md) ｜ [utils.md](./utils.md)
