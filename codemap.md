# 📦 pokersolver — 專案 Codemap

> Python 線上撲克 GTO 即時助手(純建議,不自動操作)。
> 上層:[工作根總覽](../codemap.md)。

## 架構總覽

- **進入點**:`main.py`,預設走實況串流模式(`--stream`,亦可 `--manual` / `--test`)。權重解析見 `_resolve_weights`(`--weights` > `config.yaml:yolo.weights` > `weights/best.pt`)。
- **核心流程**:`capture`(OBS 虛擬攝影機 + 位置/籌碼 OCR)+ `vision`(YOLO 卡牌偵測)→ `solver`(翻前圖表 / 多人啟發式 / TexasSolver)→ `hud`(多桌浮動建議顯示)。
- **求解引擎**:透過 `solver/` 以 subprocess 呼叫外部 [TexasSolver](../TexasSolver/codemap.md) 的 `console_solver.exe`。
- **獨立子套件**:`onlinepoker_coach/` 為可單獨執行的命令列版本(`python -m onlinepoker_coach`),與外層 `main.py` 為不同入口。

```
OBS 虛擬攝影機 ─→ vision(YOLO) + capture(位置/OCR) ─→ solver ─→ hud(多桌浮動顯示)
                                                         └─(subprocess)─→ TexasSolver
utils:被各層共用(牌型轉換、位置、勝率、log)
```

## 模組地圖(`docs/codemap/`)

| 模組 | 說明 | 文件 |
|------|------|------|
| 主程式進入點 | CLI 進入點與執行模式(`--stream`/`--manual`/`--test`) | [main.md](./docs/codemap/main.md) |
| 畫面擷取與辨識 | 虛擬攝影機、牌桌分割、位置/OCR、串流建議主流程 | [capture.md](./docs/codemap/capture.md) |
| 牌局狀態機 | 維護與更新牌局狀態(供 `--manual`) | [game_state.md](./docs/codemap/game_state.md) |
| TexasSolver 介面層 | 產生求解設定並 subprocess 呼叫引擎 | [solver.md](./docs/codemap/solver.md) |
| HUD 疊加介面 | 透明置頂視窗顯示策略建議 | [hud.md](./docs/codemap/hud.md) |
| 共用工具 | 牌型轉換、位置計算、勝率估算、log | [utils.md](./docs/codemap/utils.md) |
| 命令列教練子套件 | 可獨立執行的 CLI 版本 | [onlinepoker_coach.md](./docs/codemap/onlinepoker_coach.md) |
| **YOLO 卡牌偵測** | 執行期推論(`detect_yolo.py`:兩階段放大偵測 + 卡背計數) | [vision.md](./docs/codemap/vision.md) |

## 實況串流模組(精簡後保留)

| 模組 | 檔案 | 說明 |
|------|------|------|
| 牌桌分割 | `capture/stream_reader.py` | 綠氈分割多桌 `segment_tables()`(供 `vision.detect_yolo` 使用) |
| 位置/按鈕偵測 | `capture/position_detector.py` | 莊家按鈕偵測 + oop/ip 推斷;`estimate_position_hybrid`(盲注 OCR 為主 + 按鈕輔助) |
| 常駐求解器 | `solver/persistent_solver.py` | 字典載一次、進程常駐重用 |
| JSON 求解 | `solver/json_runner.py` | GameState JSON → 當前街道指令 → 求解 |
| **翻前圖表建議** | `solver/preflop_advisor.py` | 翻前 RFI 開牌建議（查 DEFAULT_RANGES，不呼叫 solver）;`advise_preflop(hero_cards, position, stack_bb)` |
| **多人底池建議** | `solver/multiway_advisor.py` | 3+ 人啟發式（勝率 vs N 家 + 底池賠率，**非 GTO·低信心**）;`advise_multiway(...)`。**已接 stream_advisor**(對手≥2 觸發);活躍人數由 YOLO `back`,to_call 由 table_state |
| **桌面狀態偵測** | `capture/table_state.py` | `read_to_call()`(動作按鈕讀跟注額,已接 multiway);舊色偵測 `count_active_opponents()` 已移除 |
| 每桌 HUD | `hud/multi_hud.py` | 單 root + 每桌 Toplevel 浮動 HUD |
| **Solver 主控面板** | `ui/solver_panel.py` | `--stream` HUD 用;即時調 CPU solver 收斂度(accuracy/迭代/執行緒)、引擎選擇(CPU live / GPU 離線禁用)。改 `solver_cfg`,solver_worker 每次解前讀 |
| **實況串流擷取** | `capture/virtual_cam.py` | 讀 OBS 虛擬攝影機(繞過抗截圖,輸出乾淨 1440p) |
| 串流即時檢視 | `capture/stream_overlay.py` | `run_yolo()` 虛擬攝影機 → YOLO 偵測畫框即時顯示 |
| **YOLO+Solver 建議** | `capture/stream_advisor.py` | 虛擬攝影機 → YOLO 辨識 → (preflop) 圖表建議 / (postflop) OCR pot/stack + solver → HUD 建議疊加(`main.py` / `--stream` 主流程)；位置偵測改用 `estimate_position_hybrid`；低信心翻前顯示「位置不確定」 |

> **擷取限制(重要)**:N8 客戶端對牌桌視窗開了抗截圖 `WDA_EXCLUDEFROMCAPTURE`(0x11)→ mss/PrintWindow/WGC 對該視窗一律抓不到。**解法**:抓「實況串流畫面」而非客戶端本體 —— OBS 載入串流 →「啟動虛擬攝影機」→ `capture/virtual_cam.py` 讀取。需 **POV 第一視角**串流才看得到英雄底牌(觀戰視角底牌全蓋)。
> 續調:公牌(board)band 校準;桌數越多每桌越小、辨識越難(建議 1–2 桌)。

> ⚠️ **`solver-lab/`(隔離平行專案,非本專案一部分)**:repo 內另有 `solver-lab/` 資料夾,為「開源解算器整合計畫」的發想沙盒 —— **與本專案程式碼不互通、不納入本 codemap 與 AGENTS.md 同步規則**,自帶文件見 [solver-lab/README.md](./solver-lab/README.md)。

## 導覽

- ⬆ 工作根總覽:[codemap.md](../codemap.md)
- 🔧 求解引擎:[TexasSolver](../TexasSolver/codemap.md)
