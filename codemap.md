# 📦 pokersolver — 專案 Codemap

> Python 線上撲克 GTO 即時助手(純建議,不自動操作)。
> 上層:[工作根總覽](../codemap.md)。

## 架構總覽

- **進入點**:`main.py`,提供 `--manual` / `--test` / `--setup` / `--multi`(多桌自動)/ 自動 五種模式。
- **核心流程**:`capture`(截圖辨識)→ `game_state`(狀態機)→ `solver`(產生設定並呼叫 TexasSolver)→ `hud`(顯示建議)。
- **求解引擎**:透過 `solver/` 以 subprocess 呼叫外部 [TexasSolver](../TexasSolver/codemap.md) 的 `console_solver.exe`。
- **獨立子套件**:`onlinepoker_coach/` 為可單獨執行的命令列版本(`python -m onlinepoker_coach`),與外層 `main.py` 為不同入口。

```
capture ─→ game_state ─→ solver ──(subprocess)──→ TexasSolver
                              │
                              └─→ hud(顯示 GTO 頻率)
utils:被各層共用(牌型轉換、位置、勝率、log)
```

## 模組地圖(`docs/codemap/`)

| 模組 | 說明 | 文件 |
|------|------|------|
| 主程式進入點 | CLI 進入點與四種執行模式 | [main.md](./docs/codemap/main.md) |
| 畫面擷取與辨識 | 螢幕截圖、卡牌模板匹配、OCR 讀籌碼 | [capture.md](./docs/codemap/capture.md) |
| 牌局狀態機 | 維護與更新牌局狀態 | [game_state.md](./docs/codemap/game_state.md) |
| TexasSolver 介面層 | 產生求解設定並 subprocess 呼叫引擎 | [solver.md](./docs/codemap/solver.md) |
| HUD 疊加介面 | 透明置頂視窗顯示策略建議 | [hud.md](./docs/codemap/hud.md) |
| 共用工具 | 牌型轉換、位置計算、勝率估算、log | [utils.md](./docs/codemap/utils.md) |
| 命令列教練子套件 | 可獨立執行的 CLI 版本 | [onlinepoker_coach.md](./docs/codemap/onlinepoker_coach.md) |

## 多桌自動系統(2026-06 新增)

> `python main.py --multi`:主控台 + 每桌浮動 HUD,自動偵測所有 N8 牌桌 → 各自感知/求解。
> 各模組詳細「架構/模塊」文件整理中(暫見各檔頂部 docstring);以下登記新模組:

| 模組 | 檔案 | 說明 |
|------|------|------|
| 版面自適應偵測 | `capture/table_detector.py` | 白色牌輪廓偵測(通用/合成)+ `recognize_row` |
| **N8 專用辨識** | `capture/n8_detector.py` | N8 彩底白字:白字定位、點數 OCR、花色=背景色(方法已驗證,強健性續調) |
| 單桌感知→JSON | `capture/table_reader.py` | 截圖 → GameState JSON(整合位置偵測) |
| 位置/按鈕偵測 | `capture/position_detector.py` | 莊家按鈕偵測 + oop/ip 推斷 |
| 多桌視窗 | `capture/window_finder.py` | 列舉 N8 視窗 + 各自截圖 |
| 多桌編排 | `capture/multi_table.py` | 每桌 session + 常駐 solver,跨桌並行 |
| 自動模板 | `capture/template_builder.py` | 從真實截圖自動裁卡牌模板 |
| 常駐求解器 | `solver/persistent_solver.py` | 字典載一次、進程常駐重用 |
| JSON 求解 | `solver/json_runner.py` | GameState JSON → 當前街道指令 → 求解 |
| 每桌 HUD | `hud/multi_hud.py` | 單 root + 每桌 Toplevel 浮動 HUD |
| 主控台 | `ui/control_panel.py` | Start/Stop + 各桌總覽 dashboard |
| 即時畫框工具 | `capture/detect_overlay.py` | 抓視窗→偵測→畫框顯示(`main.py --detect`,測試/校正用) |

> 擷取限制:N8 為硬體渲染視窗,被遮時 `mss` 抓不到;多桌穩定擷取待整合 WGC(`windows-capture`)。

## 導覽

- ⬆ 工作根總覽:[codemap.md](../codemap.md)
- 🔧 求解引擎:[TexasSolver](../TexasSolver/codemap.md)
