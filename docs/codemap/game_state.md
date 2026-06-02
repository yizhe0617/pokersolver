# 牌局狀態機 codemap

> 專案：pokersolver ｜ 上層：[專案總覽](../../codemap.md)

## 架構

- **職責**：追蹤整手牌從翻牌前到攤牌的完整即時狀態，包含玩家手牌、位置、公牌、底池、籌碼以及各街道的行動序列。同時提供判斷當前局面是否已具備足夠資訊以呼叫 solver 的閘門邏輯。
- **位置**：位於資料流的核心中樞。上游由 `capture`（螢幕擷取）或手動輸入更新狀態；下游由 `solver` 模組讀取狀態摘要，再交由 `hud` 顯示結果。
- **對外介面**：
  - `GameState` — 狀態機主類別，提供狀態更新與查詢的所有公開方法。
  - `Action.to_solver_str()` — 將行動轉換為 TexasSolver 可接受的格式字串。
  - `GameState.is_ready_for_solver()` — 判斷是否可觸發 solver 呼叫的布林閘門。
  - `GameState.to_summary_dict()` — 輸出供顯示與日誌用的摘要字典。
- **相依**：
  - `utils.poker_utils`（`get_street`、`get_position_name`、`STREETS`）— 用於街道判斷與位置名稱正規化。
  - `utils.logger`（`logger`）— 統一日誌記錄。

## 模塊

### `game_state/state_manager.py`

- **用途**：定義牌局狀態的全部資料結構與狀態機邏輯，是系統中唯一的局面真值來源（single source of truth）。
- **關鍵類別 / 函式**：
  - `Street`（Enum，第 21 行）— 定義五個街道階段：`PREFLOP`、`FLOP`、`TURN`、`RIVER`、`SHOWDOWN`。
  - `ActionType`（Enum，第 29 行）— 定義五種行動類型：`FOLD`、`CHECK`、`CALL`、`BET`、`RAISE`。
  - `Action`（dataclass，第 37 行）— 記錄單一行動，包含玩家、類型、金額與時間戳；`to_solver_str()` 方法（第 44 行）負責格式化輸出給 TexasSolver。
  - `PlayerState`（dataclass，第 55 行）— 儲存單一玩家的位置、籌碼、是否為英雄、是否仍在局中及底牌。
  - `GameState.__init__()` / `reset()`（第 74、79 行）— 初始化或重置所有狀態，產生新的 `hand_id`，並以 `STREETS` 常數初始化各街道行動串列。
  - `GameState.set_board()`（第 107 行）— 更新公牌並自動透過 `get_street()` 偵測街道轉換，驅動 `self.street` 狀態。
  - `GameState.add_action()`（第 135 行）— 記錄行動、累計底池，並在 `FOLD` 時將玩家標記為退出。
  - `GameState.get_effective_stack()`（第 174 行）— 計算英雄對上最短對手的有效籌碼，為 solver 輸入的關鍵數值。
  - `GameState.is_ready_for_solver()`（第 205 行）— 檢查手牌（2 張非 None）、位置、有效籌碼大於零、公牌至少 3 張，四個條件全滿足才回傳 `True`。
  - `GameState.to_summary_dict()`（第 190 行）— 聚合所有關鍵欄位為字典，供 HUD 顯示與 logger 使用。
- **備註**：
  - `set_hero_cards()` 同時寫入 `PlayerState.hole_cards` 與備援的 `self._hero_cards`；`get_hero_cards()` 讀取時優先取 `_hero_cards`，若不存在再查 `PlayerState`。此雙重儲存設計源於英雄玩家尚未加入 `players` 字典時的容錯需求，需注意兩者可能短暫不同步。
  - `add_action()` 中底池累計邏輯僅加總 `BET`/`RAISE`/`CALL` 的金額，不扣除舊有下注；若上游傳入的是「追加額」而非「總額」則正確，但若傳入「下注總額」將導致底池重複計算，呼叫端需注意。
  - 依賴 `utils.poker_utils.STREETS` 常數作為行動字典的鍵集合，確保各街道均預先初始化，不會有 `KeyError`。

## 導覽

- ⬆ 專案總覽：[codemap.md](../../codemap.md)
- ⬆ 工作根總覽：[codemap.md](../../../codemap.md)
- 🔗 相關模組（待建立）：`./utils.md`、`./capture.md`、`./solver.md`、`./hud.md`
