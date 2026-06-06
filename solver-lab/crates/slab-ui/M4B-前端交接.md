# M4-B 前端交接 — study UI

> **給誰**:接手實作 study UI 詳細前端的開發者。
> **一句話**:依 [design/mockup.html](./design/mockup.html)(風格)+ [design/style-spec.md](./design/style-spec.md)(元件↔資料綁定)+ `slab-cli` 的 JSON 契約,做出可跑的 GTO study UI。

---

## 0. 你拿到什麼

| 檔案 | 是什麼 |
|---|---|
| [design/mockup.html](./design/mockup.html) | 定案的視覺/互動風格(靜態,瀏覽器直接開)。"felt & brass instrument" 美學;13×13 策略矩陣為主角;Strategy/EV/Equity 三視圖、選格→右欄逐手 detail。 |
| [design/style-spec.md](./design/style-spec.md) | 設計 token / 字體 / 動作色盤 + **元件 ↔ slab-cli JSON 資料綁定對照表**(§7)。照著就能把 UI 接上真資料。 |
| `slab-cli`(bin `slab`)| 後端引擎的 **JSON 介面**(進程邊界)。你的前端只跟它對話。契約見 [../slab-cli/src/protocol.rs](../slab-cli/src/protocol.rs) 與 style-spec §7。 |

---

## 1. 🚧 鐵律:**前端可動,後端不可碰**

- ✅ **你可自由修改的區(前端區)**:`crates/slab-ui/`(含 `design/`)。在這裡新增 Tauri / Vue / 任何前端程式碼、資產、樣式。
- ⛔ **你不可碰的區(後端區,鎖定)**:`slab-core` / `slab-eval` / `slab-tree` / `slab-bunching` / `slab-equity` / `slab-cfr` / `slab-cli`(引擎 + 接口)。**一行都不要改。**
- **你與後端唯一的介面 = `slab-cli` 的 JSON 契約**。把它當成**不可變的 API**:你送 JSON、收 JSON,僅此而已。
- **為什麼這麼嚴**:後端每一條演算法都對 oracle(開源 postflop-solver)做過**逐位元 / 數值交叉驗證** + **多維對抗式驗證**。撲克解算器的特性是「**排列錯一格 → 靜默算錯整個解**」——錯了不會報錯,只會給你一個看起來合理但其實錯的解。所以後端動刀的門檻極高。

## 2. 後端需要改怎麼辦(**backend change protocol**)

前端若需要後端目前沒有的東西(新 JSON 欄位、新查詢、新參數、per-street 不同 bet sizes…):

1. **不要自己改後端**。
2. **提需求**(issue / PR 描述要什麼、為什麼、期望的 JSON 形狀)。
3. 後端維護者(或具同等紀律者)依**最嚴謹流程**處理,缺一不可:
   - **① 對 oracle 錨點逐函式移植**(零幻覺,附 `file:line`,不憑記憶發明)。
   - **② oracle 數值 gate**:對 postflop-solver 同 spot 交叉驗證(EV / equity / exploitability 在容差內,理想逐位元)。
   - **③ 多方對抗式驗證**:多個獨立 agent 審查 + 對抗式 refute,**0 confirmed bug** 才算過。
   - **④ `cargo build --workspace` 0 warning + 既有 gate 全綠**(非回歸)。
4. 即:**後端只增不破**,每次改動都要過這套「多方驗證 + 最嚴謹」流程才動刀。

> 這跟整個 solver-lab 後端一路走來的紀律一致(見 [../../README.md](../../README.md) changelog:每個里程碑都是「逐 phase 移植 → oracle gate → 對抗式驗證」)。

## 3. 工作清單(M4-B)

- [ ] **T1 工具鏈**:裝 node/npm + Tauri CLI + Vue(裝前先確認版本相容)。決定**桌面(Tauri,計畫目標)** 或先 web-only 驗證。
- [ ] **T2 引擎橋接**:Tauri 後端以**子進程** spawn `slab`(`cargo build --release -p slab-cli` → bin `slab`),走 stdin/stdout **逐行 JSON**;常駐(solve 一次、後續 navigate/strategy/values 重用同一解)。包成前端可呼叫的 async API;處理 `{"ok":false,"error":...}`。
- [ ] **T3 元件化**:把 mockup 拆成 Vue 元件 —— `TopBar`(讀數)/ `SpotRail`(輸入+旋鈕+SOLVE)/ `BoardNav`(麵包屑+board+節點資訊)/ `StrategyMatrix`(13×13)/ `HandDetail`(右欄)。**保留 style-spec 的 token 與動作色盤**。
- [ ] **T4 Solve 流程**:SpotRail → 組 `{"cmd":"solve",...}` → loading 態 → SolveResult 寫進 TopBar(exploitability / game value / 手數 / memory)。
- [ ] **T5 策略矩陣**:`{"cmd":"strategy"}` → 用 `hands[].label` **聚合成 13×13**(同 label 的 combo 依手數加權平均:對子 6 / 同花 4 / 非同花 12)→ 動作混合條;view 切 EV/Equity 時改用 `{"cmd":"values","player":p}` 的 `ev[]`/`equity[]` 重上色(熱圖)。
- [ ] **T6 導覽**:nav 麵包屑 ↔ `{"cmd":"navigate","history":[...]}`;點可用動作 → 推進並重畫;board / 行動方 / 可用動作 ← node response;**`is_chance` 節點顯示「發牌中 / 選代表牌」而非 EV grid**;`is_terminal` 顯示終端(無策略)。
- [ ] **T7 手牌 detail**:選格 → 該 label 的 per-action 策略條 + EV + equity(右欄)。
- [ ] **T8 旋鈕**:迭代 / accuracy / bunching 開關 / int16 / CPU·GPU → solve JSON 欄位(`iterations`/`target_exploitability`/`bunching_fold_ranges`/`compression`/backend)。
- [ ] **T9 邊界情形**:未 solve、error、終端節點、機會節點、空範圍 → 友善提示,不崩。
- [ ] **T10 RWD**:桌面三欄優先;手機/平板單欄堆疊、矩陣維持正方可捲。
- [ ] **T11 位置單挑標籤(HU by position)**:後端是 **HU 兩位置 = OOP(先動)/ IP(後動)**,**無位置概念**(純 OOP/IP)。做「Button vs BB」單挑時,前端只需:**把 OOP 標成「BB」、IP 標成「BTN/SB」**(後翻時有按鈕者最後行動=IP=Button;BB 先行動=OOP),送 solve 時 `oop_range`=BB 範圍、`ip_range`=Button 範圍 + 設該對局 pot/effective_stack。可附**位置範圍預設**(如 BB 防守較寬、BTN 開牌範圍)+ SPR 顯示。**全在前端**(後端 OOP/IP JSON 契約已足,無需改後端)。**注意**:後端是**後翻**解算器(翻前/盲注不建模,用 pot+範圍當輸入)、**僅 HU**(多人 3+ 是 Tier B,未做)。

**✅ 驗收**:能載一個 spot、跑解、瀏覽策略 / EV / equity grid、沿動作樹導覽、旋鈕生效(至少 bunching 開關 + 迭代數);視覺與 mockup 一致。**全程不改後端任一 crate。**

## 4. 介面契約速查

- 完整綁定表:[design/style-spec.md §7](./design/style-spec.md)。
- 契約原始定義:[../slab-cli/src/protocol.rs](../slab-cli/src/protocol.rs)(`Request` / `SpotConfig` / `*Result`)。
- 手動試:`cargo run -p slab-cli`(或 release bin `slab`),逐行貼 JSON,例:
  ```json
  {"cmd":"solve","oop_range":"AA,KK,QQ,AKs","ip_range":"AA,KK,QQ,AKs","flop":"Td9d6h","turn":"Qc","river":"2c","pot":60,"stack":200,"bet_sizes":"50%","initial_state":"river","iterations":500}
  {"cmd":"node"}
  {"cmd":"strategy"}
  {"cmd":"values","player":0}
  ```
- 預覽風格:`python -m http.server --directory crates/slab-ui/design` → 開 `mockup.html`。
