# ♠ 線上撲克 GTO 策略助手

> 即時 GTO 分析助手，基於 [TexasSolver](https://github.com/bupticybee/TexasSolver) 核心引擎。  
> **所有操作完全由你自己執行，本工具只提供策略建議，不進行任何自動化操作。**

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![Platform](https://img.shields.io/badge/Platform-Windows-lightgrey)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 功能特色

- 🃏 **即時 GTO 策略建議**：每手牌在 10~20 秒內給出 GTO 最優行動頻率
- 📊 **HUD 透明疊加顯示**：永遠置頂、可拖曳、可調透明度
- 🎯 **特定手牌策略**：精準查找你當前手牌組合的 GTO 頻率（非平均值）
- ⚡ **快速求解優化**：「當前街道聚焦」模式，速度比完整求解快 20 倍以上
- 🖱️ **手動輸入模式**：無需截圖設定即可立即使用
- 🔍 **自動識別模式**：截圖 + 模板匹配自動讀取牌桌資訊

---

## 系統需求

- Python 3.9+
- Windows 10/11（TexasSolver 僅支援 Windows）
- [TexasSolver v0.2.0](https://github.com/bupticybee/TexasSolver/releases) — 需另行下載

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
| `python main.py --test` | 測試 HUD 顯示效果（不需要 Solver）|
| `python main.py --setup` | 執行截圖區域設定嚮導（自動模式前必做）|
| `python main.py` | 自動截圖識別模式 |

---

## 自動模式：卡牌模板建立

自動識別模式需要 52 張牌的截圖模板，需針對你使用的撲克平台製作。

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
onlinepoker/
├── main.py                  # 主程式（--setup / --manual / --test / 自動模式）
├── config.yaml.example      # 設定檔範本（複製為 config.yaml 後修改）
├── requirements.txt
├── capture/
│   ├── screen_capture.py    # 截圖模組
│   ├── card_recognizer.py   # 卡牌識別（模板匹配）
│   ├── ocr_reader.py        # OCR 讀取籌碼數字
│   └── templates/           # 52張牌模板（需自行製作）
├── game_state/
│   └── state_manager.py     # 牌局狀態機
├── solver/
│   ├── config_generator.py  # 產生 TexasSolver 命令
│   └── texas_solver.py      # Solver subprocess 介面（非同步 + 防 Race Condition）
├── hud/
│   ├── overlay.py           # HUD 透明疊加視窗
│   └── setup_wizard.py      # 截圖區域設定嚮導
└── utils/
    ├── poker_utils.py        # 牌型轉換、位置計算、勝率估算
    └── logger.py
```

---

## 常見問題

**Q: Solver 一直超時怎麼辦？**  
A: 在 `config.yaml` 中將 `iterations` 降低至 `30`，或增加 `timeout` 到 `60`。

**Q: Windows 上 Solver 崩潰（exit code 3221225477）？**  
A: 將 `thread_num` 設為 `1`（預設值），多執行緒在部分 Windows 環境下會導致記憶體崩潰。

**Q: HUD 顯示的策略與我的手牌不符？**  
A: 確保公牌欄位有輸入至少 3 張牌（Solver 僅支援翻牌後分析），且確認每次分析後只有一個 HUD 視窗在執行。

**Q: 可以用在 Mac/Linux 上嗎？**  
A: TexasSolver 目前僅提供 Windows 版執行檔，其他平台需自行從原始碼編譯。

---

## 免責聲明

本工具為純個人學習與研究用途，設計為**純建議系統**，不進行任何自動點擊或操作。  
使用前請確認你所在撲克平台對於「策略顧問工具」的規定。作者不對任何使用後果負責。

---

## 致謝

- [TexasSolver](https://github.com/bupticybee/TexasSolver) — 優秀的開源 GTO 求解引擎
- [EasyOCR](https://github.com/JaidedAI/EasyOCR) — 籌碼數字識別
