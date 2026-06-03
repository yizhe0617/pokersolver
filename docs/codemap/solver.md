# TexasSolver 介面層 codemap

> 專案：pokersolver ｜ 上層：[專案總覽](../../codemap.md)

## 架構

- **職責**：本模組是 pokersolver 應用程式與外部 `console_solver.exe`（TexasSolver v0.2.0）之間的唯一橋接層。負責兩件事：(1) 將應用層的 `GameState` 轉換為 TexasSolver 所需的多行命令序列；(2) 以 subprocess 呼叫 solver 執行檔，非同步等待結果，並將輸出的 JSON 策略檔解析成應用層可直接使用的行動頻率結構。

- **位置**：
  - 上游：`game_state.state_manager.GameState`（由 UI 或訊號解析層填充）→ 傳入 `SolverConfigGenerator.generate_commands()`
  - 下游：`TexasSolverRunner` 以 subprocess 呼叫 `console_solver.exe`，輸出 JSON 策略檔，解析後以 `SolverResult` 回傳 callback，最終交由 UI 層顯示建議行動。

- **對外介面**：
  - `SolverConfigGenerator(bet_sizes, raise_sizes, accuracy, max_iterations, thread_num, allin_threshold, current_street_only)` — 命令產生器，主要入口為 `generate_commands(state, output_path)`。
  - `TexasSolverRunner(executable, timeout)` — 求解執行器，主要入口為 `solve_async(commands, callback, output_file, hero_cards)` 與同步版 `solve_sync()`。
  - `SolverResult` — 求解結果容器，提供 `get_recommended_action()` 與 `get_action_frequencies()` 兩個查詢方法。

- **相依**：
  - `game_state.state_manager`（`GameState`, `Street`）— 牌局狀態資料來源
  - `utils.poker_utils`（`is_in_position`, `hand_notation`）— 位置判斷與手牌符號轉換
  - `utils.logger`（`logger`）— 日誌
  - `onlinepoker_coach.cards`（`combo_keys`）— 在解析策略時取得特定手牌的 combo 鍵，跨模組耦合點
  - `numpy`（選用）— 計算所有 combo 的平均策略頻率

---

## 模塊

### `solver/config_generator.py`

- **用途**：根據 `GameState` 產生符合 TexasSolver v0.2.0 命令格式的完整命令字串，並可選擇性地儲存到臨時檔案。

- **關鍵類別 / 函式**：
  - `SolverConfigGenerator` （第 55 行）— 核心類別，封裝所有命令產生邏輯；建構子參數均可覆蓋預設值（下注尺寸、精度、迭代數、執行緒數等）。
  - `generate_commands(state, output_path)` （第 76 行）— 主要方法，接受 `GameState`，回傳 `(命令字串, 輸出JSON路徑)` tuple 或 `None`（資訊不足時）。依序產生：`set_pot` → `set_effective_stack` → `set_board` → `set_range_oop/ip` → `set_bet_sizes`（含 OOP/IP 各街道 bet/raise/donk/allin）→ `set_allin_threshold` → `build_tree` → solver 參數 → `start_solve` → `dump_result`。
  - `_get_range(position, hero_cards)` （第 179 行）— 查表 `DEFAULT_RANGES`，若已知英雄手牌則將對應 combo 標記 weight=1（格式：`AKo:1`）後附加入 range 字串；呼叫 `hand_notation()` 將具體牌（`['As','Kh']`）轉為手牌符號（`AKo`）。
  - `_get_streets_to_configure(current_street)` （第 172 行）— 靜態方法，決定要設定哪些街道的下注尺寸（preflop 時產生全部三個街道；flop 起只產生當前街道及後續街道）。
  - `_normalize_position(pos)` （第 215 行）— 靜態方法，將 `UTG+1`、`LJ`、`MP` 等別名映射到 `DEFAULT_RANGES` 的標準位置鍵。
  - `save_commands_to_file(commands)` （第 230 行）— 將命令字串寫入 UTF-8 臨時 `.txt` 檔，回傳路徑。

- **備註**：
  - `current_street_only=True`（預設）時，`streets_to_configure` 只包含當前街道（preflop 例外，仍產生全三街），以縮小 game tree 規模；設為 `False` 時改由 `_get_streets_to_configure()` 決定，包含當前及後續街道。無論哪種模式，迴圈內對「非當前街道」均只使用 `bet_sizes[0]` 單一尺寸；對當前街道則取前兩項（`bet_sizes[:2]`）。
  - 模組頂層的 `DEFAULT_RANGES` 字典依位置存放 GTO 開牌範圍（簡化版），`random` 為保底值。
  - `pot` 與 `effective_stack` 以大盲數（`big_blind` 單位）取整傳入，最小值為 1，避免 solver 崩潰。
  - `_format_bet_sizes()` 雖已定義（第 226 行），但 `generate_commands()` 並未使用它——實際以 `",".join(str(x) for x in ...)` 直接拼接，此方法目前為死碼。

---

### `solver/texas_solver.py`

- **用途**：以 subprocess 呼叫 `console_solver.exe`，提供同步與非同步兩種執行方式，並解析 solver 輸出的 JSON 策略檔為結構化行動頻率。

- **關鍵類別 / 函式**：
  - `SolverResult` （第 20 行）— 求解結果容器（非 dataclass），含 `success`、`strategy`、`raw_output`、`error`、`elapsed_seconds` 等欄位；`get_recommended_action()` 回傳 `frequency` 最高的行動字典，`get_action_frequencies()` 回傳 `{行動: 頻率}` 字典。
  - `TexasSolverRunner` （第 48 行）— 執行器，建構子接受 `executable` 路徑與 `timeout` 秒數。
  - `is_available()` （第 65 行）— 以 `Path.exists()` 檢查執行檔是否存在。
  - `solve_sync(commands, output_file, hero_cards)` （第 69 行）— 同步執行；以 `subprocess.Popen` 啟動 solver（stdin 輸入命令字串），等待完成後讀取 JSON 策略檔。超時時呼叫 `proc.kill()`。
  - `solve_async(commands, callback, output_file, hero_cards)` （第 135 行）— 非同步版；啟動 `daemon=True` 的背景執行緒執行 `solve_sync()`，並以 `_request_id` 機制丟棄過期回呼（多次觸發時只保留最新一次結果）。若已有求解正在執行，先呼叫 `terminate()` 強制結束舊進程。
  - `_parse_output_file(json_path, hero_cards)` （第 171 行）— 讀取 JSON 後委派 `_process_strategy()` 處理。
  - `_process_strategy(raw, hero_cards)` （第 200 行）— 靜態方法，從 solver JSON 的 `strategy.strategy` 子鍵取得各 combo 頻率；優先查詢 `hero_cards` 的 combo 鍵（呼叫 `onlinepoker_coach.cards.combo_keys()`），找不到時以 `numpy.mean` 計算所有 combo 平均。
  - `_parse_action_str(action_str, frequency)` （第 273 行）— 模組層級函式，解析 `"raise:150"` 或 `"BET 25.000000"` 格式，回傳含 `action`、`size`、`frequency`、`display`（中文標示）的字典。

- **備註**：
  - `solve_async()` 的競態防護依賴 `self._request_id` 整數計數器：每次呼叫遞增，執行緒完成時比對是否仍為最新請求，若不符則靜默丟棄，不觸發 callback，也不更新 `_running` 旗標。
  - `_process_strategy()` 跨模組引入 `from onlinepoker_coach.cards import combo_keys`，形成 `solver` ↔ `onlinepoker_coach` 的雙向依賴（`onlinepoker_coach/texas_solver.py` 本身也從 `onlinepoker_coach.cards` 匯入），屬設計上值得注意的耦合點。
  - 策略 JSON 輸出格式假設 `{"actions": [...], "strategy": {"strategy": {combo_key: [freq, ...]}}}` 結構，與 `onlinepoker_coach/texas_solver.py` 中 `_first_strategy_node()` 遞迴搜尋的方式不同（見下節差異說明）。

---

## 兩套並行介面的差異

本專案存在兩套分別封裝 TexasSolver 的介面，各自服務不同層次的呼叫方：

| 面向 | `solver/texas_solver.py` + `solver/config_generator.py` | `onlinepoker_coach/texas_solver.py` |
|---|---|---|
| **設計風格** | 物件導向，`SolverConfigGenerator` + `TexasSolverRunner` 分離關注點，支援非同步 callback | 函式式為主，`TexasSolverAdapter` 類別薄封裝，核心邏輯以模組層級函式實作 |
| **命令輸入方式** | 命令字串透過 **stdin** 傳入（`subprocess.Popen` + `communicate(input=commands)`）| 命令寫入 **檔案**，再以 `-i <file>` 旗標傳給 solver（`subprocess.run([..., "-i", str(command_file)])`）|
| **非同步支援** | 有（`solve_async` + daemon thread + `_request_id` 競態防護）| 無（僅 `subprocess.run` 阻塞呼叫，可選 `stream_logs` 參數）|
| **Range 來源** | 從 `DEFAULT_RANGES` 字典查表，依位置填入 GTO 預設範圍；支援英雄手牌 weight 標記 | Range 直接來自 `GameState.ranges.ip / .oop`（由呼叫端預先填入，不自行查表）|
| **下注尺寸設定** | `generate_commands()` 依街道動態產生，支援 `current_street_only` 模式縮小樹規模；river allin 單獨處理 | `_bet_size_commands()` 固定對所有三個街道產生完整設定，包含 river donk；allin 對每個 role/street 均設定 |
| **JSON 解析策略** | `_process_strategy()` 直接假設固定路徑 `strategy.strategy` 取 combo 字典；找不到 hero_cards 時用 numpy 平均 | `_first_strategy_node()` 遞迴遍歷整個 JSON 樹尋找第一個含 `actions` 與 `strategy` 的節點，更具韌性 |
| **結果封裝** | `SolverResult`（mutable class，含 `raw_output`、`elapsed_seconds`）| `SolverRunResult`（frozen dataclass，含 `command_file`、`output_file` 路徑）|
| **錯誤處理** | 捕捉所有例外，填入 `result.error` 字串，不拋出 | 呼叫端須處理 `FileNotFoundError` 與 `RuntimeError` |
| **主要使用場景** | 即時對局輔助（UI 層觸發，不可阻塞）| 批次分析或後端離線求解（可接受阻塞）|

---

---

### `solver/preflop_advisor.py`（2026-06 新增）

- **用途**：翻前開牌建議，查 RFI 範圍圖表，不呼叫外部 solver。供 `stream_advisor.py` preflop 分流使用。
- **關鍵函式**：
  - `advise_preflop(hero_cards, position, stack_bb)` — 主入口，回傳 strategy dict（格式與 HUD 相容）。
    - 正規化 `hand_notation(hero_cards[0], hero_cards[1])` → 手牌符號（如 `'64s'`）。
    - 查 `DEFAULT_RANGES[position]`（重用 `config_generator.DEFAULT_RANGES`）。
    - 判斷 in_range → raise（`display="開牌 (raise) [符號]"`）或 fold（`display="棄牌 (fold) [符號]"`）。
    - position=None 或 hero_cards 不足 → 回傳 wait strategy，不 crash。
  - `is_hand_in_range(notation, range_str)` — O(n) token 比對，去掉 weight 後綴再比較。
  - `range_pct(range_str)` — 粗估 range 百分比（len(tokens)/169×100）。
- **回傳格式**：
  ```python
  {"actions": [{"action": "raise"/"fold", "frequency": 1.0, "display": "..."}],
   "ev": None, "position": "BTN", "range_pct": 52.1, "in_range": True}
  ```
- **相依**：`solver.config_generator.DEFAULT_RANGES`、`utils.poker_utils.hand_notation`。

### `solver/multiway_advisor.py`（2026-06 新增）

- **用途**：多人底池（3+ 人）**啟發式**建議。TexasSolver 寫死 2 人（heads-up），多人給不了真解，故改用「勝率(vs N 家) + 底池賠率」給**參考**決策。**非 GTO、一律標低信心**。
- **關鍵函式**：
  - `advise_multiway(hero, board, n_opponents, pot, to_call, hero_role, iters)` — 主入口。`n_opponents`=對手數（不含 hero）。
    - `estimate_equity_multiway()` 算勝率 → 乘 `_realization_factor()`（人數越多、OOP 越低）得「實現勝率」當決策依據；顯示仍用原始勝率。
    - 有 `to_call` → 比 `get_pot_odds()`：差距 >`_MARGIN`(0.08) 給 call、<−0.08 給 fold、之間標「接近·參考」。無 `to_call` → 只給勝率事實。
    - 回傳含 `confidence="low"`、`multiway=True`、`equity`、`pot_odds`；資訊寫進 `actions[].display`（前綴 `[多人N人·低信心]`），HUD 不需改即可顯示。
- **誠實邊界**：勝率以隨機對手估（高估）；純賠率忽略後續街道（隱含賠率）；勝率≠實現 EV。僅數學決定性時給明確 fold/call。
- **相依**：`utils.poker_utils.estimate_equity_multiway`、`get_pot_odds`。
- **待接線**：`stream_advisor` 後翻分流要接此函式,需先有「活躍人數偵測」+「to_call OCR」（vision 待辦,需實機調校）。目前 postflop 仍全部走單挑 solver。

---

## 導覽
- ⬆ 專案總覽：[codemap.md](../../codemap.md)
- ⬆ 工作根總覽：[codemap.md](../../../codemap.md)
- 🔗 相關模組：[onlinepoker_coach](./onlinepoker_coach.md)
