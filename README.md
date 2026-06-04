# ♠ 線上撲克 GTO 策略助手

> 即時 GTO 分析助手，基於 [TexasSolver](https://github.com/bupticybee/TexasSolver) 核心引擎。  
> **所有操作完全由你自己執行，本工具只提供策略建議，不進行任何自動化操作。**

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 功能特色

- 📺 **即時串流分析**：透過 OBS 虛擬攝影機讀取牌桌畫面 → YOLO 辨識 → 自動給建議（`--stream`）
- 🃏 **即時 GTO 策略建議**：翻牌後每手在 10~20 秒內給出 GTO 最優行動頻率
- 🪟 **多桌同時**：一畫面多桌各自獨立辨識、各自一個 HUD 浮窗
- 🧠 **YOLO 卡牌辨識**：以真卡 copy-paste 訓練的 YOLO11(53 類)偵測底牌/公牌 + **對手卡背**(取代舊模板匹配)
- 👥 **自動數對手 + 多人偵測**：YOLO 偵測「卡背對」數活躍對手 → 翻前標「多人N人」、翻後 3+ 人自動切換建議
- 📈 **翻前開牌建議**：依位置查 RFI 範圍圖表（不需 solver）；混合式位置偵測(盲注 OCR 為主 + 按鈕輔助,一手內快取防盲注消失亂跳)
- 🎲 **多人底池啟發式**：3+ 人時改用「勝率 + 底池賠率」參考(非 GTO，明確標低信心)
- 📊 **HUD 透明疊加顯示**：永遠置頂、可拖曳、可調透明度
- 🎯 **特定手牌策略**：精準查找你當前手牌組合的 GTO 頻率（非平均值）
- ⚡ **快速求解優化**：「當前街道聚焦」模式，速度比完整求解快 20 倍以上
- 🖱️ **手動輸入模式**：無需截圖設定即可立即使用

---

## 系統需求

- Python 3.9+
- Windows 10/11（TexasSolver 僅支援 Windows）
- [TexasSolver v0.2.0](https://github.com/bupticybee/TexasSolver/releases) — 需另行下載
- **即時串流模式(`--stream`)額外需要**：
  - NVIDIA GPU（YOLO 推論；torch CUDA）
  - [OBS Studio](https://obsproject.com/) + 啟動「虛擬攝影機」(把牌桌畫面/串流送進虛擬相機)
  - 已訓練的 YOLO 權重(見「即時串流模式」)

---

## 快速開始

### 第一步：安裝 Python 依賴

```bash
pip install -r requirements.txt
```

### 第二步：下載 TexasSolver

前往 [TexasSolver Releases](https://github.com/bupticybee/TexasSolver/releases) 下載 `TexasSolver-v0.2.0-Windows.zip`，解壓後記住 `console_solver.exe` 的路徑。

### 第三步：設定 config.yaml

```bash
# 複製範本設定檔
copy config.yaml.example config.yaml
```

用文字編輯器打開 `config.yaml`，修改 solver 路徑：

```yaml
solver:
  executable: "C:/你的路徑/TexasSolver/console_solver.exe"
```

### 第四步：立即試用（手動輸入模式）

```bash
python main.py --manual
```

在彈出的視窗中輸入手牌、位置、公牌，點擊「分析策略」即可！

---

## 所有執行模式

| 指令 | 說明 |
|------|------|
| `python main.py --manual` | 手動輸入模式（**推薦新手先用這個**）|
| `python main.py --stream` | **即時串流模式**：OBS 虛擬相機 → YOLO 辨識 → solver → HUD（主力）|
| `python main.py --detect` | 即時畫框檢視（測試/校正 YOLO 偵測,不解算）|
| `python main.py --test` | 測試 HUD 顯示效果（不需要 Solver）|
| `python main.py --setup` | 執行截圖區域設定嚮導（舊自動模式前必做）|
| `python main.py` | 舊自動截圖識別模式（模板匹配）|

---

## 即時串流模式（`--stream`，主力)

讀 OBS 虛擬攝影機畫面 → YOLO 偵測底牌/公牌 → 翻前查圖表 / 翻後接 solver → HUD 疊加。

**為何用 OBS 虛擬相機**：部分客戶端(如 N8)對牌桌視窗開了抗截圖(`WDA_EXCLUDEFROMCAPTURE`)，
mss/PrintWindow/WGC 一律抓不到。解法 = 把畫面/串流載入 OBS →「啟動虛擬攝影機」→ 本工具讀虛擬相機。
> 需 **POV 第一視角**畫面才看得到自己底牌(觀戰視角底牌全蓋)。

**流程**：
1. OBS 載入牌桌畫面/串流 → 右下「啟動虛擬攝影機」。
2. 準備 YOLO 權重(見下「權重載入」)。
3. `python main.py --stream` → 各桌浮窗顯示建議。點 HUD 後 `Esc` 結束。

**權重載入(怎麼接 best.pt)**——`--stream` 依下列**優先序**自動解析,第一個存在的就用:

| 優先 | 來源 | 說明 |
|---|---|---|
| 1 | `--weights <路徑>` | 指令參數,最高優先。例 `python main.py --stream --weights D:/x/best.pt` |
| 2 | `config.yaml` 的 `yolo.weights` | 持久設定 |
| 3 | **`weights/best.pt`** | **把檔丟進 repo 的 `weights/` 即可,最簡單** |
| 4 | `../runs/{n8real_cp,n8real,n8cards}/weights/best.pt` | 訓練輸出(相對 repo,跨機台通用) |

> 拿到別人給的 `best.pt`:**丟進 `weights/best.pt` 直接 `--stream`** 即可。類別名稱已烤進 `.pt`,
> 推論**不需要** classes.txt。`*.pt` 已被 gitignore,不會誤上傳。

**訓練自己的 YOLO 權重**(真卡才認得真牌)：
```bash
# 1) 用 labelImg 標真實截圖(52 類,見 labeling/classes.txt)
# 2) 真卡 copy-paste 合成訓練集(+ 實機降質增強)
python -m vision.realdata --labeled <你的標註資料夾>
# 3) 訓練
python -m vision.train_yolo --data C:/pokersolver/realset/cp_dataset/data.yaml --name n8real_cp --epochs 80
```
細節見 `docs/codemap/vision.md`。**接別套 YOLO / 對接 solver 的介面規格**見 `docs/detect_solver_interface.md`。

---

## 舊自動模式：卡牌模板建立(legacy)

> 舊的「截圖 + 模板匹配」模式;新專案建議改用上面的 `--stream`(YOLO)。
> 自動識別模式需要 52 張牌的截圖模板，需針對你使用的撲克平台製作。

1. 在你的撲克平台上，等待各種牌出現在牌桌上
2. 使用截圖工具截取**單張牌**的圖片（約 50×70 像素）
3. 儲存至 `capture/templates/` 目錄
4. 按照命名規則命名：`As.png`, `Kh.png`, `2c.png`, `Td.png`...

**花色代碼：** `s`=♠  `h`=♥  `d`=♦  `c`=♣  
**點數代碼：** `2`-`9`、`T`=10、`J`、`Q`、`K`、`A`

> 由於各平台（PokerStars / GGPoker / 888poker 等）UI 差異很大，模板圖片需要為特定平台製作。

---

## HUD 操作說明

| 操作 | 功能 |
|------|------|
| **拖曳標題列** | 移動 HUD 位置 |
| **雙擊** | 切換緊湊/完整顯示模式 |
| 修改 `config.yaml` 中 `hud.opacity` | 調整透明度（0.0–1.0）|
| 修改 `config.yaml` 中 `hud.position` | 設定初始位置 |

---

## 專案結構

```
pokersolver/
├── main.py                  # 主程式（--stream / --detect / --manual / --test / --setup）
├── config.yaml.example      # 設定檔範本（複製為 config.yaml 後修改）
├── capture/
│   ├── virtual_cam.py       # 讀 OBS 虛擬攝影機（繞過抗截圖）
│   ├── stream_advisor.py    # 串流主流程：YOLO → (翻前圖表/翻後 solver/多人啟發式) → HUD
│   ├── stream_reader.py     # 綠氈分割多桌 + 卡牌辨識
│   ├── position_detector.py # 混合式位置偵測（盲注 OCR + 按鈕，一手內快取）
│   ├── table_state.py       # to_call（動作按鈕 OCR）；多人啟發式用
│   ├── ocr_reader.py        # RapidOCR 讀底池/籌碼數字
│   └── card_recognizer.py   # 舊模板匹配（legacy）
├── vision/                  # YOLO 偵測（53 類：52 牌 + 對手卡背 back）
│   ├── detect_yolo.py       # CardYOLO：兩階段小英雄牌偵測 + count_opponents（數卡背）
│   ├── realdata.py          # 真卡 copy-paste + 實機降質 合成訓練集
│   └── train_yolo.py        # ultralytics 訓練（disk+workers 快取，~2x）
├── game_state/state_manager.py   # 牌局狀態機
├── solver/
│   ├── config_generator.py  # 產生 TexasSolver 命令
│   ├── json_runner.py       # state JSON → 當前街道指令 → 求解
│   ├── preflop_advisor.py   # 翻前 RFI 開牌建議（不呼叫 solver）
│   ├── multiway_advisor.py  # 多人底池啟發式（勝率+賠率，低信心）
│   └── texas_solver.py      # Solver subprocess 介面（非同步 + 防 Race Condition）
├── hud/multi_hud.py         # 每桌一個透明浮動 HUD
├── utils/poker_utils.py     # 牌型轉換、位置、勝率(單挑/多人)估算
└── docs/
    ├── codemap/             # 各模組架構/模塊文件
    └── detect_solver_interface.md   # 偵測→solver 對接規格（給協作者）
```

---

## 常見問題

**Q: Solver 一直超時怎麼辦？**  
A: 在 `config.yaml` 中將 `iterations` 降低至 `30`，或增加 `timeout` 到 `60`。

**Q: Windows 上 Solver 崩潰（exit code 3221225477）？**  
A: 將 `thread_num` 設為 `1`（預設值），多執行緒在部分 Windows 環境下會導致記憶體崩潰。

**Q: HUD 顯示的策略與我的手牌不符？**  
A: 確保公牌欄位有輸入至少 3 張牌（Solver 僅支援翻牌後分析），且確認每次分析後只有一個 HUD 視窗在執行。

**Q: 可以解多人底池嗎？**  
A: TexasSolver 寫死「2 人(heads-up)」，多人(3+)給不了真 GTO 解。本工具在多人時改用「勝率 + 底池賠率」啟發式並**明確標示低信心**(`solver/multiway_advisor.py`)，僅供參考。翻前則用 RFI 圖表(與人數無關)。

**Q: 可以用在 Mac/Linux 上嗎？**  
A: TexasSolver 目前僅提供 Windows 版執行檔，其他平台需自行從原始碼編譯。

---

## 免責聲明

本工具為純個人學習與研究用途，設計為**純建議系統**，不進行任何自動點擊或操作。  
使用前請確認你所在撲克平台對於「策略顧問工具」的規定。作者不對任何使用後果負責。

---

## 致謝

- [TexasSolver](https://github.com/bupticybee/TexasSolver) — 優秀的開源 GTO 求解引擎
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) — 卡牌偵測
- [RapidOCR](https://github.com/RapidAI/RapidOCR) — 底池/籌碼數字識別（輕量,取代 EasyOCR）
- [eval7](https://github.com/julianandrews/pyeval7) — 勝率估算
