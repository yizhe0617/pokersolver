# Phase 1 架構設計書 — Tier A+(HU 精確解 + GPU equity)

> ⚠️ **隔離平行專案**(同 [README.md](./README.md) 之隔離宣告)。本書**不**納入主專案 codemap/changelog 同步規則。
>
> **依據**:已拍板 D1–D4(見 [決策摘要.md](./決策摘要.md))、已查證事實(見 [查證結果.md](./查證結果.md))。
> **範圍**:只設計 **Phase 1 = Tier A+**(HU 精確、GPU equity、**不訓神經網路**)。Tier B(DDLS/CFVnet/多人品質)只在 §11 留接縫,不在此展開。
> **狀態**:🟡 設計稿(仍**不動 code**);本書即「拍板後下一步②寫架構設計書」的產物。

---

## 0. 一頁總覽(TL;DR)

- **要做**:一個 **單語言(Rust)、HU(2 人)後翻**的**精確** CFR 解算器,**精確 bunching**(≤4 家蓋牌修正牌庫),終端節點 equity 用 **CUDA C++ kernel** 批次加速;**L1 無損壓縮**(int16 + 同構)。**全程不需訓練、不需 NN、不依賴 Postgres**。
- **不做**(推 Tier B / Phase 2):多人(6-max)、L2 有損抽象、DDLS、CFVnet、跨深度 nodelocking。
- **一句話架構**:`Rust 引擎(建樹 + DCFR+ 迭代 + bunching 機率)──粗界面 FFI 批次──> CUDA C++ equity kernel`;同一引擎核心對外開**兩個消費面**(D2):**study UI(Tauri)** 與 **live CLI(進程邊界接回 pokersolver)**。
- **為何叫 A+ 而非 A**:純 CPU 古典(Tier A)精確但慢;A+ 在**唯一適合 GPU 的熱點(終端 equity 大批次計算)**上 offload,**保住精確、拿到加速、又不引入神經網路**——這是 §0「免費 + 精確 + 家用」最有機會成立的路(batch⑩ 法1)。
- **階段對標(R7 校準)**:Phase 1 的成功標準 = **對標 Desktop Postflop / postflop-solver(同等精確 + GPU 加速 + 更好 UI)**,**非**對標 GTO Wizard AI(那是 Tier B 長期北極星)。oracle 即 postflop-solver → 定位與驗收一致;別把 Tier B 的標準套到 Phase 1。

---

## 1. 範圍界定(Scope)

### 1.1 Phase 1 要交付(IN)
1. **HU 後翻精確解**:輸入(盤面、雙方範圍、堆疊、下注樹)→ 輸出每個 infoset 的 GTO 頻率與 EV。範圍/盤面為**輸入**(同 Desktop Postflop 定位:postflop solver,翻前範圍給定)。
2. **精確 bunching**:輸入 ≤4 家蓋牌範圍 → 精確組合數修正剩餘牌庫 → 套用於終端節點評估(zero 啟發式/zero 抽象)。
3. **GPU equity kernel**:把終端/showdown 節點的 equity 計算打包成矩陣,CUDA C++ 批次運算。
4. **L1 無損壓縮**:int16 + float32 縮放(regret/strategy 砍半)、同構合併(省 25–66%)。
5. **兩個消費面**(D2):study 圖形介面 + live 程式驅動介面。

> 📌 **「棄牌範圍」如何進場(常見疑問,釘死)**:Phase 1 的棄牌(蓋牌)範圍**只透過 bunching 一個管道進來,且只當「牌庫條件化(card-removal)」輸入 —— 不是把那些人當賽局樹裡的決策玩家**。實際解的賽局**永遠是 2 人**(英雄 vs 唯一還在的對手);蓋牌的 ≤4 家翻前就走了、**零決策節點、無策略要解**,他們的範圍只重新加權「剩下哪些牌還在」(board 發牌 / 對手手牌組合 / blocker 意義)。→ 故仍是 **HU 精確解**,非多人解(真多人=他們也在打、也要解策略=Tier B)。**bunching 可開關**:**M1 不含任何棄牌範圍**(均勻牌庫,等同一般 TexasSolver/Desktop Postflop)、**M2 才**把蓋牌範圍當輸入做條件化。

### 1.2 Phase 1 明確不做(OUT)
- ❌ 多人(3+ 人)精確解 —— bunching 成本在終端節點超線性惡化,多人精確幾近物理對撞(batch⑨)。多人留 Tier B 或近似。
- ❌ **L2 有損抽象**(K-Means/Sinkhorn 桶化)—— batch⑫ 否決(壞精確 + 爆硬體 + artifacts)。**評估演算法直接移植 `postflop-solver`,不接任何抽象。**
- ❌ DDLS / CFVnet / 任何需訓練的價值網路 —— 那是 Tier B。
- ❌ Postgres / 伺服器級依賴 —— 違背「點兩下就跑」。

### 1.3 設計原則(被 12 批 + 查證釘死的鐵則)
- **借演算法、不借碼**:無 copy-paste 合併;單語言從零重寫(batch⑤⑧⑫)。
- **粗粒度 FFI**:GPU 是**批次 offload**(一次送一整批終端節點),**不是**每節點一次跨語言呼叫 → 規避 batch⑤ 點名的「高頻 FFI context-switch 損耗」。
- **訓練/推論分離**:Phase 1 **無訓練階段**(古典 CFR,不學網)→ 天然輕量。
- **隔離合規**:與 pokersolver **不共用碼**;live 接回走**進程邊界**(§7.2),不是 import。

---

## 2. 系統架構總覽

```
┌──────────────────────── 消費面(D2)────────────────────────┐
│   study UI(Tauri+Vue)              live CLI(stdio/JSON)   │
│   人看圖、調參、瀏覽策略樹            pokersolver 子進程驅動    │
└───────────────┬───────────────────────────┬────────────────┘
                │   (同一引擎 API / library)  │
        ┌───────┴───────────────────────────┴────────┐
        │            Rust 引擎核心(slab-*)            │
        │  建樹 → DCFR+ 迭代 ──┐                       │
        │  bunching 機率修正    │  L1:int16 + 同構     │
        │  infoset/regret 儲存  │                       │
        └───────────┬──────────┘                       │
                    │ 粗界面 FFI(批次終端節點)         │
        ┌───────────┴───────────────────────────────────┐
        │      CUDA C++ equity kernel(slab-equity-cuda)  │
        │  終端節點打包成矩陣 → 批次 equity 相乘 → 回傳 CFV │
        └─────────────────────────────────────────────────┘
```

**主資料流(一次求解)**:
`輸入(盤面 + 雙方範圍 + ≤4 蓋牌 + 堆疊 + 下注樹設定)`
→ ① **建樹**(slab-tree)
→ ② **bunching 預運算**(slab-bunching:精確組合數 → 修正後的牌庫/牌阻機率)
→ ③ **DCFR+ 迭代迴圈**(slab-cfr:CPU 遍歷樹、累積 regret/strategy)
　　　— 每次到**終端/showdown 節點**:把該批節點的 reach × equity 交給 GPU(§5)
→ ④ **收斂**(達 accuracy 或迭代上限)→ 抽出平均策略
→ ⑤ **輸出**(每 infoset 頻率/EV)→ 餵 study UI 或 live CLI。

---

## 3. 模組分解(Rust workspace,crate 佈局)

> 命名前綴 `slab-`(solver-lab)。一個 Cargo workspace,多 crate;GPU 為單獨 crate 經 FFI。

| crate | 職責 | 借鑑來源(演算法/概念) | 授權考量 |
|-------|------|----------------------|----------|
| **`slab-core`** | 共用型別:`Card`/`Hand`/`Board`/`Range`/`Action`/`Street`、錯誤型別、int16 縮放工具 | 通用撲克表示 | 自寫 |
| **`slab-eval`** | 手牌強度評估(7 張取最佳 5 張、快速 rank) | **實際移植來源 = postflop-solver `hand.rs`+`hand_table.rs`**(near-verbatim port);概念初期參考 Robopoker `rbp-cards`(R3-L1,見 [NOTICES.md](./NOTICES.md) / 改造計畫 M1-A1) | postflop AGPL;Robopoker MIT(僅概念) |
| **`slab-tree`** | HU 後翻賽局樹建構;下注尺寸樹、raise-cap(Shark 式選單,**可選**) | Desktop Postflop 樹結構 + Shark 2.0 剪枝**選單概念** | 借概念 |
| **`slab-bunching`** | **精確** ≤4 蓋牌組合數修正 → 修正後牌阻/牌庫機率(§6) | Desktop Postflop **bunching 數學**(唯一精確實作) | AGPL 數學;自寫實作 |
| **`slab-equity`** | equity 計算介面;**CPU 參考實作**(正確性對照) + 呼叫 GPU 後端 | 標準 showdown equity | 自寫 |
| **`slab-equity-cuda`** | **CUDA C++ kernel** + `build.rs`(nvcc)+ **FFI 粗界面**(§5.2) | Supremus「custom kernel + 一次載入」**概念**(非碼) | 自寫 CUDA |
| **`slab-cfr`** | **DCFR+** 主迴圈、infoset/regret/strategy 儲存(int16)、同構合併(L1)、收斂判定 | DCFR/DCFR+(Brown&Sandholm / Supremus 採用) | 借演算法 |
| **`slab-cli`** | stdio/JSON **live 介面**(§7.2);可常駐(dictionary 載一次) | 鏡像 TexasSolver `console_solver` 的驅動模式**概念** | 自寫 |
| **`slab-ui`** | **Tauri + Vue** study 前端(承 Desktop Postflop UI) | Desktop Postflop 前端(可 fork) | AGPL;D4 自用不觸發 |

> 🔒 **`slab-eval` 移植聲明(R3-L1/R5-L2 更新)**:**實際移植來源 = postflop-solver `hand.rs`+`hand_table.rs`(AGPL,near-verbatim)**;Robopoker(MIT)僅初期概念參考、**非**移植來源,不 `cargo add robopoker`、不接 `rbp-database`(查證:Robopoker 實跑 ~1TB RAM,不可當引擎跑)。

---

## 4. 核心引擎設計(slab-cfr / slab-tree)

### 4.1 賽局樹(slab-tree)
- **HU 後翻**:節點 = {chance(發牌)、決策(check/bet/call/raise/fold)、終端(showdown/fold)}。
- **下注樹可配置**:bet sizes(% pot 列表)、raise 次數上限。**Shark 式 raise-cap≤3→all-in / Force Donk Check 做成「選單開關」**——但注意 batch⑦ 標注:A+ **沒有記憶體牆**(HU 樹本就可控、且 GPU 解的是 equity 不是塞樹),所以**剪枝是「縮小求解規模/加速」的選項,不是被迫**;預設可放寬,讓動作空間更完整。
- **街道範圍(Q5)**:Phase 1 鎖 **flop/turn/river 後翻**;翻前範圍為輸入。

### 4.2 Infoset / regret / strategy 儲存
- 每 infoset 存:`regret_sum[action]`、`strategy_sum[action]`(累積)。
- **int16 量化(L1)**:以 float32 縮放因子把 regret/strategy 壓成 int16 → **RAM 砍半**(查證:Desktop Postflop / Shark 皆用 int16)。縮放/反縮放工具在 `slab-core`,熱路徑避免精度漂移(累積用較寬類型、儲存才壓)。
- **記憶體佈局**:infoset 連續陣列、action 維度內聚,利於 CPU 快取與後續 GPU 打包。

### 4.3 CFR 核心變體 = **DCFR+**(拍板 Q23)
- **選 DCFR+** 理由:通用最快、**Supremus 實證採用**、精確全樹更新(無採樣噪音,契合「精確」訴求)。早期迭代不對稱折扣 + 重視近期數據 → 收斂快。
- **保留替代**:`slab-cfr` 把「折扣/遺憾匹配規則」抽象成 trait,日後可換 **PCFR+**(大樹)或 **MCCFVFP**(多人/採樣,Tier B 用);Phase 1 預設 DCFR+。
- **動態剪枝(可選,Tier A+ 可用)**:Regret-based / Best-response / Dynamic-Threshold(batch⑪ B 類,非 EVPA——EVPA 查證未證實且屬 Tier B,**不採用**)。

### 4.4 同構壓縮(L1,無損)
- 花色同構合併等價盤面/手牌(省 25–66%);**在送 GPU 前由 CPU 做**(§5.4),VRAM 比 RAM 更稀缺。
- **L1 全保留、L2 全不用**(batch⑫ 收斂結論)。

---

## 5. CPU–GPU 異構 equity 管線(Tier A+ 核心,batch⑩ 法1)

### 5.1 為何 equity 天生適合 GPU、且是唯一該 offload 的點
- CFR 每次到**終端/showdown 節點**要算:`CFV(hero_hand) = Σ_villain reach(villain) × equity(hero_hand, villain)`。
- 對整個範圍而言,這就是 **equity 矩陣 × reach 向量**(或跨節點批次 → 矩陣×矩陣)——**大批次、規則一致、無分支** → **GPU 的甜區**。
- **bunching 的成本正好也落在這裡**(batch⑨:精確組合數在終端節點)→ GPU 化終端評估 = 同時打掉 bunching 的瓶頸。
- ⚠️ **只 offload 這裡**:樹遍歷、infoset 更新、bunching 的「邏輯分支重」機率修正**留 CPU**(查證 batch⑥:naive 把整個 CFR 丟 GPU 反而輸單執行緒 CPU;Kim&Sandholm 即反例)。

### 5.2 粗界面 FFI 設計(關鍵,規避 batch⑤ 損耗)
- **邊界形狀**:`fn batch_equity(packed: &EquityBatch) -> Vec<Cfv>`,**一次呼叫處理「一整批終端節點」**,不是每節點一次。
- **資料一次過界(R5-H1)**:CPU 端將一批終端節點的動態資料(如 `cfreach` 等)打包成連續緩衝 → 單次 FFI 拷貝進 GPU。**注意:Global 唯讀表(如 `hand_strength` 與 `bunching_arena`)嚴禁打包在每節點中**,必須單次載入 GPU 常駐,Batch 內僅傳遞 index 以免塞爆 PCIe。
- **理想**:靜態的 equity 相關表**一次載入 GPU 常駐**,迭代間只搬「會變的 reach 向量」→ 進一步壓低 PCIe 往返。(R6-H1: 賽局樹遍歷完全在 CPU 執行,**無需**將賽局樹載入 GPU)。
- → **粗粒度 = FFI 呼叫次數低到可忽略**,batch⑤ 的「每秒數百萬次 context switch」不會發生。

### 5.3 CUDA kernel(slab-equity-cuda)
- **核心運算**:equity 矩陣批乘(showdown:勝/負/和 → 0/1/0.5 加權;turn/flop:對剩餘牌 roll-out 後加權)。
- **bunching 接點**:把 bunching 修正後的牌阻/組合權重**乘進** reach 或 equity 權重(§6.2)——kernel 收的是**已被 bunching 校正過的權重**,精確性在進 kernel 前就保住。
- **建置**:`build.rs` 呼叫 `nvcc`;**目標 sm_120(Blackwell / RTX 50)需 CUDA Toolkit ≥ 12.8**(查證確認;⚠️本機 RTX 5070 Ti 屬 Blackwell,務必 ≥12.8)。
- **D3 印證**:走 **CUDA C++**,**不賭 rust-cuda 對 Blackwell**(查證:rust-cuda 已復活但未確認 sm_120)、**不要 wgpu**(跨廠商對單一 NVIDIA + 未來 NN 無益)。

### 5.4 記憶體預算與 Float32 傳輸 (R6-M1)
- GPU kernel 只接收 `f32` 的 `cfreach` 向量,`int16` 壓縮純屬 CPU 端(`strategy`/`regret`)的記憶體優化。GPU 計算時只吃解壓縮後的 `f32` 向量,與 CPU 的 `int16` 儲存格式完全解耦。
- equity 表 / 大型常駐結構(如 `bunching_arena`)使用標準 Float32 或 Float16 存放,視精度需求而定。

---

## 6. Bunching 模組(slab-bunching)

### 6.1 精確組合數修正(零啟發式)
- 輸入:≤4 家(6-max 場景)蓋牌範圍。
- 運算:**精確列舉/組合數**計算「這些牌被拿走後,剩餘牌庫的非線性機率修正」(蓋掉弱牌 → A/K/Q/J 與同花連張密度上升)。
- **本質**(batch⑨):還原「≤4 家蓋牌後、**剩 2 人單挑**」的真實牌庫 → 產出 **HU** 解,不是多人解。
- **棄牌範圍 = 牌庫條件化、非賽局樹玩家**:那 ≤4 家**不進賽局樹、無決策節點、無策略**;其範圍只改變「剩餘牌庫機率」,被解的賽局**仍嚴格是 2 人**。**可開關**:不開 bunching = 均勻牌庫、**不含**任何棄牌範圍(M1);開 = 才條件化(M2)。詳見 §1.1 釘死說明。

> 🎯 **為何「算進棄牌範圍」是更 GTO、而非「猜牌」**(常見疑問②):
> - **不碰讀牌**:只動「牌庫層」(還剩哪些牌),不動「策略層」(怎麼面對對手範圍)——對手仍是完整範圍、仍算不可剝削解。**不把對手放在某幾手**(那才是反 GTO 的 levelling)。
> - **與 blocker 同原理**:你持 A♠ → 對手堅果同花組合變少,這是**精確去牌機率、本就是 GTO 的一部分**;bunching = 把同一招用在**蓋牌者帶走的牌**上,不是猜牌。
> - **是「好假設 vs 壞假設」,非「假設 vs 無假設」**:GTO = 對**真實牌庫分佈**不可剝削。**不開** bunching 等於隱含假設「蓋牌者拿**隨機牌**」= 已知為錯 → 解在真實局裡反而**可被剝削**;**開** bunching 用真實分佈 → **更不可剝削 = 更 GTO**。
> - **誤差來源縮小**:方法本身**零近似**(精確組合數);唯一不確定 = 輸入的蓋牌範圍,但翻前範圍研究最透徹、修正方向(低張被蓋多)對任何合理範圍都成立 → **對輸入不敏感**,且仍勝過「隨機牌」假設。
> - **務實**:效應通常小(零點幾~幾 % 權益位移)、成本大(終端節點)→ 故做成**可開關(M1 關 / M2 開)+ GPU 加速**;GTO Wizard 亦視為進階選項。

### 6.2 與 equity kernel 的接點
- bunching 修正體現為**牌阻/組合權重的調整**,在 CPU 端算好,作為**權重**併入送 GPU 的批次(§5.2)。
- → kernel 端**無需懂 bunching**:它只做加權 equity;精確性由 CPU 預運算保證。**這讓「精確 bunching」與「GPU 加速」乾淨解耦**。

### 6.3 正確性驗證(必做)
- **黃金對照**:同一盤面/範圍,`slab-bunching`+`slab-equity` 的終端 CFV 必須**逐數字對齊 Desktop Postflop 的 bunching 輸出**(它是唯一精確實作、可當 oracle)。
- 先用 `slab-equity` 的 **CPU 參考實作**對照,再驗 GPU kernel 與 CPU 參考一致(§9 M2/M3 驗收)。

---

## 7. 兩個消費面(D2:study + live)

> **同一個引擎核心**,兩種前端;UI 隨基底白送(承 Desktop Postflop)。

### 7.1 Study(slab-ui:Tauri + Vue)
- Fork / 重建 Desktop Postflop 風格前端:輸入範圍/盤面/下注樹、跑解、瀏覽策略樹與頻率、EV 熱圖。
- 暴露 Phase 1 旋鈕:DCFR+ 迭代/accuracy、raise-cap 開關、bunching 開關、GPU/CPU 後端切換。

### 7.2 Live:CLI/IPC 接回 pokersolver(**進程邊界,不破隔離 — 關鍵**)
- 🔒 **鐵律遵守**:solver-lab 與 pokersolver **不共用碼**。所以「接回 live」**不是** import,而是 **`slab-cli` 開一個 stdio/JSON 子進程介面**,**鏡像 pokersolver 現在驅動 TexasSolver `console_solver` 的模式**(子進程 + JSON 指令 + 常駐重用)。
- **誰來接**:未來**由 pokersolver 那一側**自行決定是否把它的 solver 呼叫層指向 `slab-cli`(那是 pokersolver 的改動,受其自身 AGENTS.md 規範,**不在本資料夾**)。solver-lab 只負責**提供一個相容的 CLI 介面**。
- **好處**:零程式碼耦合、可獨立版本、live/study 共用同一引擎二進位。
- **協定(TBD)**:盡量對齊 TexasSolver console 的輸入/輸出契約以利「drop-in 替換」;細節待 M4 定。

### 7.3 共用引擎
- `slab-ui` 與 `slab-cli` 都只依賴 `slab-cfr`/`slab-tree`/`slab-bunching`/`slab-equity` 這組 library crate → 引擎一套、雙頭消費。

---

## 8. 授權與隔離合規(D4 + 鐵律)

- **D4 純自用不分發** → 🟢 **AGPL 多半不觸發**:可自由 fork Desktop Postflop 前端、借其 bunching 數學、借 TexasSolver 概念。**唯一保留**:日後若對外分發 / 讓他人經網路使用 → AGPL 生效 → 故**保留出處紀錄**(每個借鑑點在 crate 註記來源),保留彈性。
- **`slab-eval`** = **postflop-solver `hand.rs`+`hand_table.rs` 的 near-verbatim port(AGPL)**;D4 純自用不觸發(Robopoker 僅初期概念參考、非移植來源)。R5-L2 殘留修正。
- **隔離**:本資料夾自帶文件、**不**納主 codemap/changelog;live 接回走進程邊界(§7.2),維持與 pokersolver 程式碼不互通。

---

## 9. Phase 1 里程碑(P0 → P2)與驗收

| 里程碑 | 內容 | 驗收標準 |
|--------|------|----------|
| **M0 骨架** ✅ | Cargo workspace + 9 crate 空殼 + `slab-core` 型別 + CI 編譯 | ✅ **達成(2026-06-05)**:`cargo build`/`test` 全綠,`slab-core` 5 測試過(含「型別可表示 HU 後翻 spot」) |
| **M1 HU CFR(純 CPU)** | `slab-tree` + `slab-cfr`(DCFR+)+ `slab-eval` + `slab-equity` CPU 參考實作 | 一個已知 HU 後翻 spot,**收斂到與 TexasSolver/Desktop Postflop 一致的策略**(可接受誤差內) |
| **M2 精確 bunching** | `slab-bunching` 精確組合數 + 併入終端權重 | 開 bunching 後終端 CFV **逐數字對齊 Desktop Postflop bunching 輸出** |
| **M3 GPU equity** | `slab-equity-cuda` kernel + 粗界面 FFI + 常駐載入 | GPU 結果 = CPU 參考(誤差內);**對中大型 spot 有實測加速**(對照 M1 純 CPU);RTX 5070 Ti / CUDA ≥12.8 跑通 |
| **M4 雙消費面** | `slab-cli`(stdio/JSON 常駐)+ `slab-ui`(Tauri study) | UI 可跑解看圖;CLI 可被一支測試 driver(模擬 pokersolver)子進程驅動 |
| **L1 壓縮** | int16 + 同構(穿插 M1–M3) | RAM/VRAM 量測下降、策略不失真 |

> **P3 多路(Tier A 近似)/ P4 Tier B(DDLS+CFVnet)** 不在 Phase 1;見 §11。

> **🪜 MVP / 降風險選項(R7,記錄待命)**:若想更早有端到端可展示成果、或 M1 工作量超期,可採「**先包後替**」路徑——先寫 `slab-cli` 包裝 postflop-solver 進程(借其引擎)+ `slab-ui` 跑通端到端,再逐子系統(`slab-eval`→`slab-cfr`→…)以自寫模組替換。**注意**:postflop-solver 為 AGPL,純自用驅動其進程在 D4 下可行,但日後分發需審 AGPL §13(見 §8)。此為**選項、非取代**從零重寫的 M1 主線。

> **📊 GPU 投資回報門檻(R7,M3 前置決策)**:M2 完成後、進 M3 **前**,先做一次定量實驗——用 postflop-solver(或 M2 的 slab CPU 參考)**開 bunching** 解一個典型中型 turn spot(雙方各 ~200 combo),記錄達 exploitability ≤ pot×0.005 的**迭代數與耗時**。**若純 CPU 已能在數十秒內收斂 → M3(GPU)優先度下調**(M1+M2+M4 的純 CPU 精確解本身即完整可用的 Phase 1 交付物)。GPU 達標門檻建議:中型 spot **≥3× CPU 加速**(對照 M3.md G0-1 的 back-of-envelope 粗估)。

---

## 10. 風險與未決(對應 Q + 查證)

| 風險 / 未決 | 內容 | 緩解 / 待辦 |
|------------|------|------------|
| **CUDA / Blackwell** | ✅ **已驗(2026-06-05 pre-flight)**:本機 **CUDA Toolkit 13.1**(≫12.8 門檻)+ **RTX 5070 Ti / 16GB VRAM / driver 610.47** → sm_120 地基無虞 | 剩 M3 實際以 nvcc 編 sm_120 並跑通(待 code) |
| **Rust / MSVC 工具鏈** ✅ | pre-flight 時 rustc/cargo + MSVC 皆缺 | ✅ **已補(2026-06-05)**:Rust **1.96**(msvc)+ **VS Build Tools 2022**(C++ workload;linker 由 rustc 自動偵測,免 dev shell)→ `cargo build/test` 綠 |
| **DCFR+ 收斂正確性** | 自寫 CFR 易有細微 bug | M1 以 TexasSolver/Desktop Postflop 為 oracle 對照 |
| **bunching×GPU 正確性** | 精確權重併入 kernel 不可失真 | §6.3 黃金對照;先 CPU 參考再 GPU |
| **FFI 粒度** | 太細會回到 batch⑤ 損耗 | 強制「一批一呼叫 + 樹常駐 GPU」設計 |
| **家用硬體校準(Q20)** | 「家用」= 你的 **RTX 5070 Ti**(非 DGX Spark) | 目標訂在單張消費級 GPU 可跑 HU 精確秒級;多人不在此 phase |
| **bunching-as-prior(Q22)** | batch⑫ 基本否決 | Phase 1 **不碰**(bunching 只走 HU 精確終端,不餵抽象) |
| **live 協定** | 與 TexasSolver console 契約對齊程度 | M4 定;先以最小 JSON 指令集起步 |
| **`postflop-solver hand.rs` 移植工作量** | 奈秒評估移植需驗證效能 | M1 以基準測試比對與源碼效能 |

---

## 11. 與 Tier B 的接縫(只留縫,不施工)

Phase 1 刻意讓這些**日後可復用 / 可替換**,不為 Tier B 預先付出成本:
- ♻️ **可復用**:`slab-core`/`slab-eval`/`slab-tree`(部分)/`slab-bunching`/`slab-equity-cuda`(equity kernel)/`slab-ui`。
- 🔁 **要換 / 新增**:`slab-cfr` 的 trait 換成 **MCCFVFP / PCFR+**(多人/採樣);**新增** DDLS lookahead + **Deep CFVnet**(需訓練 + GPU)+ PBS 表示。
- 🧷 **bunching→Tier B 的已知難點**(batch⑨⑩):若 Tier B 要保 bunching,需讓 **CFVnet 訓練的 range 空間涵蓋「被淨化」分佈**,或把 bunching 編碼進 PBS;**Phase 1 把 bunching 做成乾淨、可被 PBS 引用的權重模組**,正是為此留縫。
- ⛔ **不為 Tier B 做的事**:不引入抽象(L2)、不引入 Postgres、不在 Phase 1 訓任何網。

---

## 導覽
- 設計依據:[決策摘要.md](./決策摘要.md)(D1–D4)、[查證結果.md](./查證結果.md)(事實核對)、[README.md](./README.md)(12 批發想全紀錄、Q1–Q23)。
- 本書為 solver-lab 自足文件,**不**指向主專案 codemap。
