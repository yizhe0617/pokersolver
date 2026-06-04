# 📦 pokersolver — 專案 Codemap

> Python 線上撲克 GTO 即時助手(純建議,不自動操作)。
> 上層:[工作根總覽](../codemap.md)。

## 架構總覽

- **進入點**:`main.py`,提供 `--manual` / `--test` / `--setup` / `--multi`(多桌自動)/ `--detect`(視窗畫框校正)/ `--stream`(實況串流多桌,可 `--weights` 指定權重)/ 自動 等模式。權重解析見 `_resolve_weights`(`--weights` > `config.yaml:yolo.weights` > `weights/best.pt` > `../runs/*/weights`)。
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
| **YOLO 卡牌偵測** | 合成資料訓練 YOLO,scale/版面無關的最穩辨識;含兩階段偵測(canvas 放大+配對推斷,解小英雄牌) | [vision.md](./docs/codemap/vision.md) |

## 多桌自動系統(2026-06 新增)

> `python main.py --multi`:主控台 + 每桌浮動 HUD,自動偵測所有 N8 牌桌 → 各自感知/求解。
> 各模組詳細「架構/模塊」文件整理中(暫見各檔頂部 docstring);以下登記新模組:

| 模組 | 檔案 | 說明 |
|------|------|------|
| 版面自適應偵測 | `capture/table_detector.py` | 白色牌輪廓偵測(通用/合成)+ `recognize_row` |
| **N8 專用辨識** | `capture/n8_detector.py` | N8 彩底白字:白字定位、點數 OCR、花色=背景色(方法已驗證,強健性續調) |
| 單桌感知→JSON | `capture/table_reader.py` | 截圖 → GameState JSON(整合位置偵測) |
| 位置/按鈕偵測 | `capture/position_detector.py` | 莊家按鈕偵測 + oop/ip 推斷；`detect_dealer_button`（改良：+中心亮度篩選+短邊尺寸篩選，排除 pot 文字誤報）；`detect_button` 向後相容；`estimate_position_6max`（按鈕幾何）；**`estimate_position_hybrid`（盲注 OCR 為主 + 按鈕交叉確認，帶 confidence='high'/'medium'/'low'）**|
| 多桌視窗 | `capture/window_finder.py` | 列舉 N8 視窗 + 各自截圖 |
| 多桌編排 | `capture/multi_table.py` | 每桌 session + 常駐 solver,跨桌並行 |
| 自動模板 | `capture/template_builder.py` | 從真實截圖自動裁卡牌模板 |
| 常駐求解器 | `solver/persistent_solver.py` | 字典載一次、進程常駐重用 |
| JSON 求解 | `solver/json_runner.py` | GameState JSON → 當前街道指令 → 求解 |
| **翻前圖表建議** | `solver/preflop_advisor.py` | 翻前 RFI 開牌建議（查 DEFAULT_RANGES，不呼叫 solver）;`advise_preflop(hero_cards, position, stack_bb)` |
| **多人底池建議** | `solver/multiway_advisor.py` | 3+ 人啟發式（勝率 vs N 家 + 底池賠率，**非 GTO·低信心**）;`advise_multiway(...)`。**已接 stream_advisor**(對手≥2 觸發);活躍人數由 YOLO `back`(cp4),to_call 由 table_state |
| **桌面狀態偵測** | `capture/table_state.py` | `read_to_call()`(動作按鈕讀跟注額,已接 multiway)。`count_active_opponents()`(色法數人)**已棄用**——改用 `CardYOLO.count_opponents()`(YOLO `back`,穩健) |
| 每桌 HUD | `hud/multi_hud.py` | 單 root + 每桌 Toplevel 浮動 HUD |
| 主控台 | `ui/control_panel.py` | Start/Stop + 各桌總覽 dashboard(舊 --multi 模式) |
| **Solver 主控面板** | `ui/solver_panel.py` | `--stream` HUD 用;即時調 CPU solver 收斂度(accuracy/迭代/執行緒)、引擎選擇(CPU live / GPU 離線禁用)。改 `solver_cfg`,solver_worker 每次解前讀 |
| 即時畫框工具 | `capture/detect_overlay.py` | 抓視窗→偵測→畫框顯示(`main.py --detect`,測試/校正用) |
| **實況串流擷取** | `capture/virtual_cam.py` | 讀 OBS 虛擬攝影機(繞過抗截圖,輸出乾淨 1440p) |
| **單畫面多桌辨識** | `capture/stream_reader.py` | 綠氈分割多桌 → 英雄/公牌辨識(頂列OCR點數 + 卡背景色花色) |
| 串流即時檢視 | `capture/stream_overlay.py` | 虛擬攝影機 → 多桌畫框即時顯示(band 或 YOLO 偵測) |
| **YOLO+Solver 建議** | `capture/stream_advisor.py` | 虛擬攝影機 → YOLO 辨識 → (preflop) 圖表建議 / (postflop) OCR pot/stack + solver → HUD 建議疊加(`main.py --stream` 主流程)；位置偵測改用 `estimate_position_hybrid`（盲注 OCR 為主+按鈕輔助）；低信心翻前顯示「位置不確定」 |

> **擷取限制(重要)**:N8 客戶端對牌桌視窗開了抗截圖 `WDA_EXCLUDEFROMCAPTURE`(0x11)→ mss/PrintWindow/WGC 對該視窗一律抓不到。**解法**:抓「實況串流畫面」而非客戶端本體 —— OBS 載入串流 →「啟動虛擬攝影機」→ `capture/virtual_cam.py` 讀取。需 **POV 第一視角**串流才看得到英雄底牌(觀戰視角底牌全蓋)。
> 續調:公牌(board)band 校準;桌數越多每桌越小、辨識越難(建議 1–2 桌)。

> ⚠️ **`solver-lab/`(隔離平行專案,非本專案一部分)**:repo 內另有 `solver-lab/` 資料夾,為「開源解算器整合計畫」的發想沙盒 —— **與本專案程式碼不互通、不納入本 codemap 與 AGENTS.md 同步規則**,自帶文件見 [solver-lab/README.md](./solver-lab/README.md)。

## 導覽

- ⬆ 工作根總覽:[codemap.md](../codemap.md)
- 🔧 求解引擎:[TexasSolver](../TexasSolver/codemap.md)
