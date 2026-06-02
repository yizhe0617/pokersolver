# 命令列教練子套件 codemap

> 專案：pokersolver ｜ 上層：[專案總覽](../../codemap.md)

## 架構

- **職責**：提供一個可獨立執行的命令列介面（CLI），接受 JSON 格式的牌局狀態檔，將其轉譯為 TexasSolver 求解指令，驅動外部 `console_solver.exe` 完成 GTO 求解，並將英雄手牌的最佳行動建議以 JSON 格式輸出至標準輸出。整個子套件不依賴外層 `main.py` 的 HUD / Tkinter / 螢幕識別，是一個自足的批次求解工具。
- **位置**：
  - **上游**：使用者透過 `python -m onlinepoker_coach <game_state.json> --solver <console_solver.exe>` 啟動；輸入為 JSON 檔案，無需 GUI。
  - **下游**：呼叫外部 `console_solver.exe`（TexasSolver 二進位）進行求解，輸出求解結果 JSON 及行動建議至標準輸出。
  - **與外層 `main.py` 的關係**：外層 `main.py` 是圖形化自動/手動模式的入口（需要 Tkinter、螢幕截圖、`solver/texas_solver.TexasSolverRunner`），`onlinepoker_coach` 則是完全獨立的 CLI 子套件，兩者共享「呼叫 TexasSolver 二進位」的概念但使用不同的包裝類別（本子套件使用自己的 `TexasSolverAdapter`）。兩個入口互不依賴，可分開部署。
- **對外介面**：
  - `python -m onlinepoker_coach`（透過 `__main__.py` 呼叫 `cli.main()`）
  - `cli.main(argv)` — 程式化呼叫入口（可接受字串清單）
  - `GameState.from_json(data)` — 將原始字典反序列化為結構化狀態物件
  - `build_solver_commands(state, output_file)` — 純函式，產生指令清單（`--dry-run` 模式使用）
  - `TexasSolverAdapter.solve(state, ...)` — 完整求解並回傳結果
- **相依**：本子套件為自足模組，無跨套件相依；僅依賴 Python 標準函式庫（`argparse`、`json`、`subprocess`、`pathlib`、`dataclasses`）。

---

## 模塊

### `onlinepoker_coach/__init__.py`

- **用途**：套件初始化，宣告版本號，不匯出任何公開類別。
- **關鍵類別 / 函式**：`__version__ = "0.1.0"` — 版本字串（第 5 行）；`__all__ = ["__version__"]`（第 3 行）。
- **備註**：套件文字說明為 `"Local poker coach primitives."`，定位明確為本機端教練工具。

---

### `onlinepoker_coach/__main__.py`

- **用途**：`python -m onlinepoker_coach` 的執行進入點，將控制流委派給 `cli.main()`。
- **關鍵類別 / 函式**：直接呼叫 `from .cli import main`，並以 `raise SystemExit(main())` 確保程序回傳正確結束碼（第 1–4 行）。
- **備註**：極簡設計，唯一職責是橋接 `__main__` 協定與 `cli.main()`，使子套件可作為模組直接執行。

---

### `onlinepoker_coach/cli.py`

- **用途**：命令列參數解析、流程協調、最終 JSON 輸出。
- **關鍵類別 / 函式**：
  - `main(argv)` （第 12–53 行）— 整個 CLI 的主流程：
    1. 使用 `argparse` 解析 `game_state`（必填路徑）、`--solver`、`--workdir`、`--timeout`、`--quiet`、`--dry-run` 六個參數。
    2. 呼叫 `GameState.from_json()` 反序列化輸入 JSON。
    3. `--dry-run` 時只呼叫 `build_solver_commands()` 並列印指令，不啟動 solver。
    4. 正常模式下建立 `TexasSolverAdapter`，呼叫 `adapter.solve()`，將 `hand_id`、`command_file`、`output_file`、`advice`（解析後的行動建議）序列化成 JSON 輸出至 stdout，並回傳 `0`。
- **備註**：`--solver` 僅在非 `--dry-run` 模式下為必填；`--quiet` 控制 solver logs 是否串流至終端機，對應 `stream_logs=not args.quiet`。

---

### `onlinepoker_coach/cards.py`

- **用途**：撲克牌格式驗證與正規化工具函式庫。
- **關鍵類別 / 函式**：
  - `normalize_card(card)` （第 7–16 行）— 將單張牌字串（如 `"ah"`、`"TD"`）正規化為 `"Ah"`、`"Td"` 格式；點數大寫、花色小寫，無效格式拋 `ValueError`。
  - `normalize_cards(cards, expected_min, expected_max)` （第 19–27 行）— 批次正規化並驗證張數範圍及無重複牌。
  - `combo_keys(cards)` （第 30–42 行）— 給定兩張手牌，產生四種鍵值變體（正序/反序、大寫/小寫），供在 solver JSON 輸出中查找英雄 combo 策略時使用。
- **備註**：`RANKS = "23456789TJQKA"`、`SUITS = "cdhs"` 定義合法集合（第 3–4 行）；`combo_keys()` 的容錯設計是為了應對 solver 輸出中 combo 鍵格式不一致的情況。

---

### `onlinepoker_coach/models.py`

- **用途**：牌局狀態的資料模型定義，負責 JSON 輸入的反序列化與驗證。
- **關鍵類別 / 函式**：
  - `Ranges` （第 12–23 行）— 凍結 dataclass，持有 `oop`（位置外）與 `ip`（位置內）的範圍字串；`from_json()` 驗證兩欄位必填。
  - `BetSizes` （第 26–48 行）— 凍結 dataclass，定義三條街（flop/turn/river）的下注與加注倍率清單及 allin 門檻；預設值為合理的 GTO 常用尺寸（50%/75%）。
  - `SolverSettings` （第 51–71 行）— 凍結 dataclass，控制 solver 執行參數：執行緒數、精度、最大迭代次數、輸出間隔、dump 輪數、是否使用同構優化。
  - `GameState` （第 74–108 行）— 頂層凍結 dataclass，聚合以上三個 dataclass 及英雄角色（`oop`/`ip`）、手牌、公牌、底池、有效籌碼；`from_json()` 為主要反序列化入口，內部呼叫 `normalize_cards()` 驗證牌面。
  - `_int_list(value)` （第 111–114 行）— 私有工具函式，將純量或清單統一轉換成 `list[int]`，容錯 `BetSizes` 的 JSON 輸入格式。
- **備註**：所有 dataclass 均為 `frozen=True`，確保狀態物件在流程中不可變；`Role = Literal["oop", "ip"]` 以型別別名明確限定英雄角色值（第 8 行）。

---

### `onlinepoker_coach/texas_solver.py`

- **用途**：TexasSolver 指令建構、外部程序呼叫、輸出解析，是子套件的核心求解邏輯。
- **關鍵類別 / 函式**：
  - `SolverRunResult` （第 13–19 行）— 凍結 dataclass，封裝求解結果：指令檔路徑（`command_file`）、輸出檔路徑（`output_file`）、stdout/stderr 字串、以及解析後的策略字典（`parsed`，型別 `dict | None`）。
  - `TexasSolverAdapter` （第 22–86 行）— 主要適配器類別：
    - `__init__(solver_path, workdir)` — 解析並儲存 solver 可執行檔與工作目錄的絕對路徑。
    - `build_command_file(state)` — 建立工作目錄，生成 `{hand_id}_texassolver_input.txt` 指令檔（第 27–35 行）。
    - `output_path(state)` — 回傳 `{hand_id}_strategy.json` 的完整路徑（第 37–38 行）。
    - `solve(state, timeout_seconds, stream_logs)` — 驅動整個求解流程：建立指令檔 → 執行 `subprocess.run` → 解析輸出 → 回傳 `SolverRunResult`（第 40–86 行）；`stream_logs=True` 時不使用 `capture_output`，讓 solver 日誌直接串流至終端機。
  - `build_solver_commands(state, output_file)` （第 89–114 行）— 純函式，依 `GameState` 建構完整的 TexasSolver 命令清單（`set_pot`、`set_effective_stack`、`set_board`、`set_range_*`、bet sizes、`build_tree`、`start_solve`、`dump_result`）。
  - `parse_solver_output(output_file, hero_cards)` （第 117–137 行）— 解析 solver 輸出 JSON，找出英雄手牌 combo 的策略向量，並以最高頻率行動為 `recommended_action`。
  - `_first_strategy_node(value)` （第 157–170 行）— 遞迴搜尋 solver JSON 中第一個同時包含 `actions` 與 `strategy` 欄位的節點，應對 solver 輸出結構的不一致性。
  - `_extract_actions(node)` （第 173–179 行）— 從策略節點提取行動名稱清單，相容 dict 與 list 兩種格式。
  - `_extract_strategy(node, hero_cards)` （第 182–193 行）— 利用 `combo_keys()` 在 strategy dict 中查找英雄 combo 的頻率向量。
- **備註**：`solve()` 中 `check=False` 是刻意的設計，讓程式自行判斷錯誤而非讓 `subprocess` 拋例外，以便在回傳碼非零時附帶 stdout/stderr 提供更豐富的錯誤訊息。

---

## 導覽

- 專案總覽：[codemap.md](../../codemap.md)
- 工作根總覽：[codemap.md](../../../codemap.md)
