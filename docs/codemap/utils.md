# 共用工具 codemap

> 專案：pokersolver ｜ 上層：[專案總覽](../../codemap.md)

## 架構

- **職責**：提供整個 pokersolver 專案共用的基礎工具，涵蓋撲克牌的字串表示與轉換、手牌記法正規化、位置計算、底池賠率、手牌強度快速分類、街道判斷、行動字串解析，以及統一的日誌初始化與全域 logger 物件。
- **位置**：位於呼叫鏈的最底層，被所有業務模組（遊戲引擎、UI、策略分析等）引用；本身不依賴任何專案內部模組，只依賴 Python 標準庫與選用的第三方套件 `eval7`。
- **對外介面**：
  - `poker_utils.py`：純函式集合，直接 `from utils.poker_utils import <函式>` 使用。
  - `logger.py`：透過模組層級的 `logger` 物件或 `setup_logger()` 函式取得 `logging.Logger`。
- **相依**：無專案內部相依；外部依賴為 Python 標準庫（`logging`、`os`、`pathlib`、`itertools`、`typing`）及選用套件 `eval7`（僅 `estimate_equity_vs_random()` 使用，未安裝時優雅降級回傳 `-1.0`）。

## 模塊

### `utils/poker_utils.py`

- **用途**：撲克牌型轉換、位置計算、勝率估算等純工具函式的集合。
- **關鍵類別 / 函式**：
  - `card_to_str(rank, suit)` (L36) — 將 rank 與 suit 合併為標準二字元字串（如 `'Ah'`）。
  - `str_to_card(card_str)` (L40) — 解析二字元字串，回傳 `(rank, suit)` tuple，無效輸入拋出 `ValueError`。
  - `card_to_display(card_str)` (L51) — 轉換為帶花色符號的顯示字串，如 `'A♥'`。
  - `hand_to_display(cards)` (L56) — 對手牌列表批次轉換為顯示字串。
  - `card_suit_color(card_str)` (L60) — 回傳花色對應的 HEX 色碼（紅色代表紅心/方塊，綠色代表梅花，深藍黑代表黑桃）。
  - `all_cards()` (L65) — 回傳完整 52 張牌的字串列表。
  - `is_valid_card(card_str)` (L69) — 驗證牌型字串合法性，回傳 `bool`。
  - `hand_notation(card1, card2)` (L77) — 將雙張手牌正規化為慣用記法（`AA`、`AKs`、`AKo`），較大牌自動排前。
  - `get_position_name(seat_index, dealer_seat, total_players)` (L104) — 依座位號與莊家位置計算位置名稱，支援 2、6、9 人桌。
  - `is_in_position(hero_pos, villain_pos)` (L129) — 判斷 hero 是否相對 villain 佔位（IP）。
  - `get_pot_odds(call_amount, pot_size)` (L139) — 計算底池賠率，回傳需要的最低勝率（0–1 浮點數）。
  - `hand_strength_category(card1, card2)` (L169) — 快速手牌分類，回傳 `'premium'`、`'strong'`、`'playable'`、`'marginal'`，不依賴 `eval7`。
  - `estimate_equity_vs_random(card1, card2, board)` (L186) — 呼叫 `eval7` 估算對單一隨機對手（單挑）的精確勝率；`eval7` 未安裝或發生例外時回傳 `-1.0`。
  - `estimate_equity_multiway(hero, board, n_opponents=1, iters=10000)` — 蒙地卡羅估「hero vs N 個隨機對手」攤牌勝率（含平分按人數折算）；多人底池建議用（`solver/multiway_advisor`）。對手用隨機全範圍 → 偏樂觀，故須標低信心。未裝 `eval7` 回 `-1.0`。
  - `get_street(board)` (L207) — 依公牌數量（0/3/4/5）判斷當前街道字串。
  - `format_amount(amount, big_blind)` (L221) — 將籌碼量格式化為 BB 單位字串。
  - `parse_action_string(action)` (L228) — 解析行動字串（如 `'raise 150'`），回傳 `(action_type, amount)` tuple。
- **備註**：
  - 模組頂部定義 `RANKS`、`SUITS`、`SUIT_SYMBOLS`、`SUIT_COLORS`、`POSITIONS_6MAX`、`POSITIONS_HEADSUP`、`STREETS`、`PREFLOP_PREMIUM_HANDS`、`PREFLOP_STRONG_HANDS` 等常數，供函式與外部模組共用。
  - `str_to_card()` 是大多數其他函式的內部入口點，對輸入做了正規化（rank 轉大寫、suit 轉小寫）並在格式錯誤時提前報錯，是所有解析邏輯的防線。
  - `estimate_equity_vs_random()` 對 `eval7` 採用 try/except 選用依賴設計，確保在未安裝時不影響其餘功能。

### `utils/logger.py`

- **用途**：提供統一的日誌初始化工廠函式，並在模組載入時建立可直接匯入的全域 `logger` 物件。
- **關鍵類別 / 函式**：
  - `setup_logger(name, log_file, level)` (L11) — 建立並設定 `logging.Logger`，同時附加控制台（`StreamHandler`）與檔案（`FileHandler`）兩個 handler；使用 `if logger.handlers` 守衛防止重複初始化；自動建立日誌目錄（`mkdir(parents=True, exist_ok=True)`）。
  - `logger` (L44) — 模組層級的全域 logger，以預設值（name=`"poker_advisor"`、file=`"logs/poker_advisor.log"`、level=`"INFO"`）初始化；其他模組可直接 `from utils.logger import logger` 使用。
- **備註**：
  - 日誌格式為 `[HH:MM:SS] LEVEL    name | message`，便於快速辨識來源。
  - `setup_logger()` 設計為可重複呼叫而不會重複附加 handler，適合在多個模組中安全呼叫。
  - 若需要自訂 logger 名稱或輸出路徑（例如不同子系統分開記錄），可直接呼叫 `setup_logger()` 取得獨立 logger，而無需使用全域 `logger`。

## 導覽

- ⬆ 專案總覽：[codemap.md](../../codemap.md)
- ⬆ 工作根總覽：[codemap.md](../../../codemap.md)
