# slab-ui 風格規格(M4 風格交付)

> **用途**:給「詳細前端」實作者的設計規格。視覺與互動風格已由 [mockup.html](./mockup.html) 定案(靜態,可直接開瀏覽器看);本檔把**設計 token / 元件 / 資料綁定**寫成可照做的規格。
> **資料來源**:後端是 `slab-cli`(stdio/JSON,見 [../../slab-cli](../../slab-cli) 與 [protocol.rs](../../slab-cli/src/protocol.rs));或日後 Tauri command 直呼 `slab-cfr`。本 UI **不直接連 pokersolver/TexasSolver**(隔離鐵律)。
> **技術目標**:Tauri + Vue(M4-B);mockup 為 vanilla HTML/CSS/JS,搬到 Vue 元件時保留 token 與互動語意即可。

---

## 1. 美學方向 — "felt & brass instrument"

撲克氈黑底 + 黃銅金點綴 + 精密數據儀表。長時間 study 不疲勞(深色)、數字優先(等寬)、主角是 **13×13 策略矩陣**(像科學儀器的讀數盤)。**避免**通用深色 dashboard、purple-gradient、Inter/Roboto/系統字。

## 2. 字體

| 用途 | 字體 | 來源 |
|---|---|---|
| 標題 / 品牌 / 區塊標籤 | **Bricolage Grotesque**(700/800) | Google Fonts |
| 數據 / 手牌標籤 / 數字 / 內文 | **IBM Plex Mono**(400/500/600) | Google Fonts |

數字一律用等寬(對齊、可掃讀)。

## 3. 設計 token(CSS 變數,見 mockup `:root`)

```
基底:   --felt #0b0e0c / --felt-2 #0f1411 / --panel #131915 / --panel-2 #171e19
線:     --line rgba(228,222,200,.09) / --line-strong rgba(228,222,200,.16)
墨:     --ink #e8e3d4 / --ink-dim #9aa093 / --ink-faint #5f655b
黃銅:   --brass #d4a548 / --brass-bright #efc878 / --brass-deep #a87f2e
```
- **黃銅 = 品牌色 + 互動色**(SOLVE 按鈕、選中態、focus、active tab)。克制使用、當重點。
- �white 文字偏暖(--ink),非純白。
- 背景有 radial 漸層(中心略亮)+ 極淡 SVG noise grain 疊層(氛圍,opacity ~0.035)。

## 4. 動作色盤(categorical — 全 UI 一致)

| 動作 | token | 色 | 語意 |
|---|---|---|---|
| Fold | `--fold` | `#46555f` 板岩灰藍 | 放棄 |
| Check | `--check` | `#2f9e8f` 青 | 過牌 |
| Call | `--call` | `#57b06a` 綠 | 跟注 |
| Bet | `--bet` | `#d99a3a` 琥珀 | 下注 |
| Raise | `--raise` | `#d96b3a` 橙紅 | 加注 |
| All-in | `--allin` | `#c64a44` 緋紅 | 全下 |

矩陣每格 = 這些色的**水平堆疊條**,寬度 = 該手該動作頻率(strategy)。圖例、per-action 條、可用動作標籤全用同一組色。

## 5. 牌色(撲克花色,白牌面上)

`♦ #2a6fb0` / `♥ #c0392b` / `♣ #1f7a3d` / `♠ #1a1a1a`。牌面用暖白卡片 `#f4f0e4` + 陰影。

## 6. 版面(桌面三欄,~1280px+)

```
┌─ topbar(52px):品牌 + 即時讀數(exploitability / game value / nodes / backend / status)
├─ rail(296px)│ board(flex,主角)              │ detail(332px)
│  spot 輸入   │ nav 麵包屑 → board 大圖 + 節點資訊 │ 選中手牌:EV/equity stat
│  + knobs     │ + view 切換(Strategy/EV/Equity)  │ + per-action 策略條
│  + SOLVE     │ + 13×13 矩陣                       │ + 範圍頻率 + 圖例 + 解算摘要
```
手機/平板:單欄堆疊(rail → board → detail),矩陣維持正方、可橫向捲動;本回合不細做(詳細前端負責 RWD)。

## 7. 元件 ↔ slab-cli JSON 資料綁定(**核心交付**)

mockup 中以 `data-bind="<路徑>"` 標出。對應後端契約(見 protocol.rs):

| UI 元素 | slab-cli 指令 / 欄位 |
|---|---|
| SOLVE 按鈕 | 送 `{"cmd":"solve", ...SpotConfig}` |
| OOP/IP range textarea | `solve.oop_range` / `solve.ip_range`(字串) |
| Board 卡片 | `solve.flop`("Kc9d4s") / `solve.turn` / `solve.river` |
| Pot/Stack/Bet/Raise/Iter/Accuracy | `solve.pot/stack/bet_sizes/raise_sizes/iterations/target_exploitability` |
| Bunching 開關 | `solve.bunching_fold_ranges`([str];空=關) |
| int16 開關 | `solve.compression`(bool) |
| topbar 讀數 | solve **response**:`exploitability` / `game_value_oop·ip` / `memory_bytes` / `num_oop·ip_hands` |
| nav 麵包屑(action history) | 送 `{"cmd":"navigate","history":[i,...]}`;crumb 顯示 = response `available_actions` 累積 |
| board 大圖 + 「to act」 | navigate/node **response**:`board[]` / `current_player`(0=OOP,1=IP,−1=終端/機會) / `is_terminal` / `is_chance` |
| 可用動作 chips | node response `available_actions[]`(`{kind, amount?, card?}`) |
| **13×13 矩陣(Strategy)** | `{"cmd":"strategy"}` → `hands[]`(每手 `{c1,c2,label}`)+ `strategy[]`(row-major `[action][hand]`)+ `actions[]`。**矩陣格 = label 聚合**(如 "AKs"=4 combos):把同 label 的 hand 依 combos 加權平均成一格的動作混合。 |
| **矩陣(EV / Equity 熱圖)** | `{"cmd":"values","player":p}` → `ev[]` / `equity[]`(逐手);格值 = 同 label 加權平均;色 = diverging(EV)/ sequential(equity) |
| 右欄手牌 detail | 選中 label → 該 label 的 strategy 行 + ev/equity;`hands[]` 提供 combos 數 |
| 解算摘要 | solve response 全欄 |

**label 聚合規則**:`hands[].label` 已是 "AA"/"AKs"/"AKo";矩陣 13×13 以 label 分組,格內動作混合/EV/equity = 該 label 所有 combo 依手數加權平均(對子 6、同花 4、非同花 12)。

## 8. 互動 / 動效(mockup 已示範)

- 載入:矩陣格 staggered 縮放進場(`animation-delay` 隨 i+j)、board 發牌動畫。
- hover 格:放大 1.18× + 黃銅邊;點選:黃銅外框 + 同步右欄 detail。
- view 切換(Strategy/EV/Equity):同一矩陣重上色(條 ↔ 熱圖),不重排。
- focus 輸入:黃銅邊 + 微光。SOLVE:hover 抬升、active 下沉。
- 高影響時刻優先(一次編排好的載入 staggered),勝過零散微互動。

## 9. 範圍邊界(本風格交付)

- 純**視覺/互動風格 + 資料綁定規格**;真實取數、RWD 細節、狀態管理、Tauri 綁定 = 詳細前端。
- mockup 數據為樣本(JS 依 hand strength 生成),非真解;接上 slab-cli 後以真 JSON 取代。
- 機會節點查 EV 待 M4(後端 `cfvalues_chance`);bunching 解可跑,導覽穿過發牌待 M4-3b。UI 對 `is_chance` 節點應顯示「發牌中/選代表牌」而非 EV grid。
