# solver-lab — 開源解算器整合計畫(獨立平行專案)

> ⚠️ **隔離宣告 / ISOLATION NOTICE**
>
> - 本資料夾(`C:\pokersolver\pokersolver\solver-lab\`)是 **pokersolver repo 內的隔離子資料夾**(平行專案),**已進入 Phase 1 動工(M0 起,2026-06-05)**;與主程式**僅資料夾/程式碼層級不互通**(同 repo 版控)。
> - **與現有 `pokersolver` / `TexasSolver` / `TexasSolverGPU` 完全不互通**:不共用程式碼、不互相 import、不共用設定。
> - **不納入**工作根 `codemap.md`、各專案 `codemap.md`、`changelog.md` 的同步規則(AGENTS.md §3/§5 不套用到本資料夾)。
> - **本資料夾內已開始寫 code**(Phase 1 / Tier A+ 引擎,Rust workspace);**但仍不改動其他專案的任何檔案、不與之互通**。發想全紀錄見下、設計見 [Phase1-架構設計書.md](./Phase1-架構設計書.md)。
> - **已正式開工(M0)**;是否日後拉出獨立 git repo、建立本資料夾專屬的 AGENTS.md 規則,待後續評估。

---

## 0. 這是什麼

**一句話**:打造**免費開源**的撲克超級解算器,對標商業天花板 **GTO Wizard AI**,讓多路 GTO 能在消費級電腦上**使用**。

**重大認知(batch⑤ 後)**:這**不是**「合併 4 個 repo」,而是「**選定單一語言、從零重寫一個現代架構引擎**,把各開源專案的**演算法與數學當參考**移植進去」。理由見 §8。

**價值主張**:商業超級解算器(GTO Wizard Ultra)**月費 $279–359**,因雲端 NN 推論 + 秒級多路要 GPU 叢集。**開源界目前無對等品。**

**狀態**:🟢 **已動工(Phase 1 M0 完成,2026-06-05)**:Rust workspace(9 `slab-` crate)+ `slab-core` 型別落地,`cargo build`/`test` 綠。發想全紀錄與 **Qx**(見 §10)續為設計依據;下一步 M1。

> ✅ **已查證(2026-06-04,deep-research + 補查,見 [查證結果.md](./查證結果.md))**:
> - **Desktop Postflop**(AGPL/Rust+Tauri/精確 bunching/DCFR/停更)、**Robopoker**(MIT/13 rbp-crates/Postgres 14+)、**Shark 2.0**(真!24parida,C++,剪枝)、**MCCFVFP**(真論文 arXiv 2309.03084 NeurIPS'24)、**TexasSolverGPU**(確認**閉源** EULA/GUI-only)、**GTO Wizard**(9-max 翻前/3-way 翻後,abstraction-free+DDLS)、**CUDA 12.8=Blackwell**、**Supremus/DeepStack/ReBeL/flop-subsets** 皆真。
> - 🔴 **重大修正**:Robopoker「Pluribus 等級」**零 benchmark + 實跑要 ~1TB RAM** → **只能借演算法重寫、不能當引擎跑**。
> - 🟠 **剔除/降級**:Parallel CFR「47–54ms/DGX」、EVPA pruning、4×PioSolver、rust-cuda 對 Blackwell ── 未證實,不納入假設。

---

## 1. 背景與動機

- 主專案限制:TexasSolver = 2 人;TexasSolverGPU = 閉源無 CLI;多人只能低信心啟發式。
- 基底候選 **Desktop Postflop**:Rust(`postflop-solver`)+ Tauri,AGPL-3.0,作者停更鼓勵 fork;int16 + 同構 + **精確 bunching**;痛點:慢、吃 RAM。
- 核心挑戰:多路決策樹 **超指數 $O(A^n)$** → 全樹展開破 **TB~PB** 記憶體(記憶體牆)。

---

## 2. 目標 / 成功標準(草案,待確認)

- 多人(6-max / 8-max)GTO,**消費級電腦可使用(inference)**。
- 保留 bunching 的精確數學理解 + 好 UI。
- (待確認 Q7/Q15)即時 vs 離線、目標品質層級(Tier A 近似 vs Tier B abstraction-free)。

---

## 3. 候選開源專案 / 技術 / 演算法(當「參考來源」,非直接連結)

| 名稱 | 連結(待查) | 角色/可借用什麼 | 多人? | 授權 | 備註 |
|------|------|------|--------|------|------|
| **Desktop Postflop** | `b-inary/desktop-postflop` | UI(Tauri)+ **bunching 數學** + int16/同構 | ❌ HU | AGPL-3.0 | 用 **Discounted CFR**(精確全樹更新) |
| **postflop-solver** | `b-inary/postflop-solver` | Rust 引擎參考 | ❌ | AGPL-3.0 | 同上 |
| **Robopoker** | 疑 `krukah/robopoker` | **奈秒手牌評估** + 抽象演算法 | ✅ MCCFR | 待查(疑 MIT) | **13+ crates**:`rbp-cards`/`rbp-clustering`/`rbp-transport`/`rbp-mccfr`(External Sampling)/`rbp-database`。⚠️`rbp-database` 綁 **PostgreSQL 14+**(訓練 16-core/120GB)→ 非輕量,借演算法重寫(Q18) |
| **TexasSolver(CPU)** | `bupticybee/TexasSolver` | 平行運算思維 | ❌ 2 人 | AGPL v3 | 開源 |
| **TexasSolver GPU** | `bupticybee/TexasSolverGPU` | GPU 並行**概念** | ? | ⚠️爭議 | 閉源 GUI,只當概念(Q2) |
| **Shark 2.0** | 待查 | 剪枝啟發式(加注≤3、Force Donk) | ❌ HU | 稱開源 | 用 Discounted CFR。出處待查(Q3) |
| **🆕 MCCFVFP** | Qi Ju et al. **2024 論文** | **6-max CFR+FP 演算法**(無需 NN) | ✅ 6-max | 論文可重實作 | info sets 30萬→**1.7億**;比 MCCFR 快 ~40%(Q16) |
| **L3 DDLS/CFVnet** | `DeepHoldem`/`rebel`/`OpenSpiel` | abstraction-free 價值網路 | ✅ | 各異 | 基底 4 專案皆無此層(Q12) |
| _GPU 後端_ | `wgpu`/`rust-cuda`/FFI | Rust GPU 運算 | — | MIT/Apache | M4 選項(Q11) |

---

## 4. 需求 / 限制

- ⚠️ **AGPL 傳染**(Q8):全鏈 AGPL → 接回 private pokersolver 分發/商用受限。
- **GPU 選型**(Q11):wgpu(跨平台)vs rust-cuda/FFI(NVIDIA,Blackwell sm_120 待查)。
- **訓練 vs 推論分離(關鍵)**:6-max 抽象藍圖 / CFVnet 的**訓練**重(Postgres/120GB/GPU 叢集,一次性、可由維護者或雲端做);**推論/使用**可較輕、跑家用電腦(DeepStack 推論可單 GPU)。→ 「免費 + 家用」靠的是「**預訓練好的成品**對外分發」。

---

## 5. 四合一模組(WHAT — 借演算法,非借代碼)

- **M1 基底**:Desktop Postflop — UI + **bunching 數學** + int16/同構。
- **M2 多人+手牌評估**:Robopoker — `rbp-cards`(奈秒評估)+ 抽象演算法(K-Means/Sinkhorn)。⚠️ batch⑫:抽象(L2)會壞精確/爆硬體/出 artifacts → **建議只取 `rbp-cards`;抽象不用**(多人品質改走 Tier B abstraction-free)。
- **M3 剪枝**:Shark 2.0 — Raise Cap≤3、Force Donk Check(做成 GUI 選單)。
- **M4 速度**:GPU 平行(借 TexasSolver GPU + Parallel CFR **思維**)。

> ⚠️ **batch⑤ 修正**:早期「無縫併入/嫁接」**過於樂觀**。這些專案**無法 copy-paste 合併**(四重衝突,見 §8)。M1–M4 一律理解為「**借演算法與數學,在單語言新引擎裡重寫**」。

---

## 6. 三層防護網(HOW — 縮小狀態空間的手段)

- **🛡️ L1 剪枝+壓縮**:int16+float32 縮放(砍半)、同構(省 25%~2/3)、啟發式剪枝。
- **🛡️ L2 狀態抽象**:Sinkhorn/EMD + K-Means 把 ~3.1 兆狀態 → 水桶;同桶同策略。**有損近似、不需訓 NN。**
- **🛡️ L3 DDLS+CFVnet**:只推 1~2 步,葉節點(PBS)offload GPU,Deep CFVnet ms 級預測 EV;即時重解。**abstraction-free、貼近 Nash,但需訓練。**
- **L2 與 L3 是替代路線**(SOTA 多用 L3 取代 L2),非單純疊加 → 最大抉擇 **Q15**。

### DDLS 深入(batch⑦)— 運作三步 + 特性
- **三步**:① 極小 **Lookahead**(只推幾步)→ ② 觸及葉節點調 **Deep CFVnet**(數十億手訓練)ms 級估 EV、取代剩餘子賽局 → ③ **走一步算一步**即時重解(Re-solving)。
- ✅ **記憶體極小 → 動作空間反而更豐富**:不必為塞進 RAM 而刪掉合理的下注尺寸 / 加注次數。
- ✅ **秒級多路**:9-max 翻前 / 3-max 翻後 幾秒得高精度解。
- ⚠️ **Nodelocking 只在局部 Lookahead 內有效**:超過預測深度,NN 估值會**假設雙方回到完美 GTO** → 無法把「對手犯錯」假設傳遞到深處(study / 剝削用途的限制,Q21)。

> ⚠️ **Claude 標注 — DDLS 與 L1 剪枝其實衝突**:Shark 2.0 的激進剪枝(加注≤3、Force Donk)是為了「塞進 RAM」的**權宜**;但 **DDLS 直接消除了記憶體牆,反而能容納更豐富動作空間** → 走 DDLS(Tier B)時 **M3 剪枝多半不需要、甚至有害**(會刪掉合理戰術)。**M3 的必要性取決於 Tier**:Tier A(古典)需要 M3;Tier B(DDLS)可丟掉 M3。

### Bunching 機制與其代價(batch⑨)
- **機制**:輸入 ≤4 家蓋牌範圍(6-max)→ **精確組合數計算**(`correctly counts card combinations`,**零啟發式、零抽象、零機率捷徑**)→ 非線性預運算修正剩餘牌庫(蓋掉弱牌 → 大牌 A/K/Q/J 與同花連張密度上升)→ 套用在**終端節點(terminal/leaf)**評估。
- **本質是 HU**:bunching 還原的是「≤4 家蓋牌後、**剩 2 人單挑**」的真實牌庫 → **bunching ≠ 多人解算**,而是「**修正過牌庫的 HU 解**」。
- **慢的根因**:精確要求**正好落在終端節點評估** → 開 bunching = 終端節點時間複雜度上升 → 全局變慢。

> ⚠️ **Claude 標注(關鍵,牽動 Tier B)**:
> - bunching 的成本**正好落在 DDLS 用 CFVnet 取代的那個位置(leaf/終端)**。→「**精確 bunching + DDLS**」= **CFVnet 必須用 bunching 修正過的資料訓練**(更難、更貴),否則 DDLS 的 leaf 估值根本不含 bunching。這把 Q6 從「並存難」升級成「**Tier B 要 bunching 就得訓一個更貴的網**」。
> - bunching = **精確組合數**;抽象/CFVnet = **近似**。**Q22(bunching 當 prior)其實是把精確降級成近似** → 丟掉 bunching 存在的唯一理由(精確性)。不是免費午餐,PoC 必須量化「保留多少精度」。
> - 多人時終端節點爆炸 → 精確 bunching 成本**超線性**惡化 → 再次指向「**HU 才精確 bunching、多人只能近似**」。

### Bunching × GPU 加速三法(batch⑩)
> 目標:打掉 bunching 的**終端節點瓶頸**。三條可組合:
1. **CPU-GPU 異構管線(Parallel CFR 7 階段)— ⭐不需 NN**:
   - **CPU** 算「蓋牌造成的非線性機率修正」(邏輯分支重,並行於 infoset × tree-node 兩維)。
   - **GPU** 把葉/終端節點打包成**矩陣**,custom CUDA kernel 批次做**權益(equity)矩陣相乘** → 消滅 CPU 逐一算組合數的時延。
   - ⭐ **保留『精確 bunching』又拿 GPU 加速,且不必訓練神經網路** → §0 那句「精確」最有機會成立的路(暫稱 **Tier A+**)。終端節點本就是大批次 equity 計算,天生適合 GPU。
2. **DDLS + GPU CFVnet(Tier B)**:短 lookahead(1~2 步)截斷;**PBS 此時已含 bunching 修正過的高牌/同花密度** → 送 GPU;Deep CFVnet ms 級估 EV 取代殘局硬算。
   - 🟢 **回應 batch⑨ 疑慮**:bunching **可被編碼進 PBS(range/belief)** 餵網,**未必要訓一個 bunching 專屬網** —— **前提:CFVnet 訓練的 range 空間需涵蓋這類『被淨化』分佈**(否則泛化失準)。
3. **同構 + int16 壓縮(GPU 記憶體優化)— 正交**:VRAM < RAM,送 GPU 前先由 CPU 做同構合併(省 25~66%)+ int16,再進管線。

> 🧭 **Claude 判讀(重要 — Tier 從二元變光譜)**:
> - **Tier A**:純 CPU 古典,HU 精確、多人近似(免費家用、慢)。
> - **Tier A+(batch⑩ 法1,新)**:**精確引擎 + GPU equity kernel**,**保精確、加速、不需 NN**。HU 精確 bunching 的最佳加速點。
> - **Tier B(法2)**:DDLS+CFVnet,bunching 隨 PBS 走,多人秒級,需訓網 + GPU。
> → Q15 不再非黑即白:**「HU 用 Tier A+ 拿精確 bunching 秒解、多人用 Tier B 或近似」可混搭。**

### 演算法加速技術目錄(batch⑪ — 都是「借演算法」項)

**A. CFR 核心變體(選一當引擎核心,Q23)**
| 變體 | 機制 | 適用 |
|------|------|------|
| DCFR / **DCFR+** | 早期迭代不對稱折扣、重視近期數據 | 通用最快;Supremus 用 DCFR+ |
| **PCFR+** | 預測性遺憾匹配(預測未來遺憾走向) | 大型賽局 |
| **MCCFVFP** | CFR 反事實值 + Fictitious Play 最佳反應 | MC 採樣 + 多被支配策略;比 MCCFR 快 **20–50%** |

**B. 動態剪枝(可達 ~100×)**:Regret-based(跳不可達子樹)、Best-response(剔相對最佳反應的劣勢動作)、Dynamic Threshold(動態砍低機率分支)、**EVPA**(專為 **DDLS**:用 NN 建 CFV 上下界,剪掉「樂觀估值 < 兄弟悲觀估值」的動作)。

**C. 降維/抽象**:同構(省 25–66%)、卡牌桶化(Sinkhorn/EMD + K-Means,依「未來潛力」)、**Flop Subsets**(遺傳演算法把 **1,755 翻牌 → 25/74/184** 代表子集,翻前用)。

**D. 啟發式限制(Shark)**:Raise Cap≤3→all-in、Force Donk Check。

> 🧭 **Claude 判讀(對應 Tier)**:
> - **引擎核心**先選 CFR 變體(**Q23**):Tier A/A+ 建議 **DCFR+** 或 **MCCFVFP**;Tier B(DDLS)配 **PCFR+/DCFR+**。
> - **EVPA** 是 Tier B(DDLS)專屬剪枝;Regret / Best-response / Threshold 剪枝 Tier A/A+ 都能用。
> - **Flop Subsets** 解「翻前/翻牌**廣度**」,與 bunching(後翻**深度**)正交 → 可並用。

---

## 7. 競品與前沿(SOTA)

- **GTO Wizard AI(天花板)**:**9-max 翻前 / 3-max 翻後** 多路;DDLS「Fast Mode」+ 數十億手訓練的 **Deep CFVnet**;**abstraction-free**。
- **MCCFVFP solver(Qi Ju 2024)**:CFR+Fictitious Play;6-max 52 張 NL;info sets 30萬→**1.7億**;比 MCCFR 快 ~40%;商業上線(閉源)。⭐**演算法公開可重實作、不需 NN**。
- **Pluribus(CMU)**:首個 6-max 擊敗人類;抽象 + 實時深度受限子博弈(GTO Wizard 雛形)。
- **ReBeL(Meta AI)**:RL+Search;PBS 局部深度受限;**證明** 2p 零和收斂 Nash(Meta 有開源,撲克部分受限)。
- 全是雲端付費,因 NN+秒級多路要 GPU 叢集。**免費唯一途徑 = 開源自行重寫。**

### 🖥️ GPU 加速框架(batch⑥)— M4/L3 的具體參考

| 框架 | 出處 | 關鍵 | 開源? |
|------|------|------|--------|
| **Supremus** | Minimal AI + FAIR(**Noam Brown**) | CUDA/C++ **全 GPU**、custom kernels、賽局樹**一次載入 GPU**(運算期不再搬資料→低延遲)、**DCFR+**;1000 迭代 **0.8s**,比 DeepStack **快 6×+** | 疑閉源/商業(Q19) |
| **Parallel CFR** | 清華 Boning Li & Longbo Huang | 即時 DLS 專用;CFR 拆 **7 階段**;**CPU-GPU 異構管線**(CPU 跑樹/infoset、GPU 跑葉節點批次 NN 推論);單 GPU(**DGX Spark** 桌機級)對 **10 億節點**子賽局 **47–54ms/迭代** | 論文(代碼待查 Q19) |
| **Kim & Sandholm 2026** | 學術 | sequence-form CFR 改成**線性代數**上 GPU。⚠️**缺 DLS/剪枝**,且 **GPU 版仍慢於最佳單執行緒 CPU(PokerRL)** | 論文 |

> ⚠️ **batch⑥ 關鍵警訊(Claude 標注)**:**「把 CFR 丟上 GPU」≠ 自動變快**。Kim & Sandholm 的 GPU 線性代數版**反而輸給單執行緒 CPU(PokerRL)**。真正快的是**對的 GPU 設計**(Supremus 的 custom kernel + 一次載入 / Parallel CFR 的異構管線)——**不是 naive port**。呼應 §8:M4 要「**照論文重寫一個對的 GPU 引擎**」,非接現成。
> 另:Parallel CFR 的「47–54ms」跑在 **DGX Spark**(NVIDIA 桌機級 AI 設備,約 $3–4k),**不是一般遊戲 PC** → 「家用」定義要校準(Q20)。

---

## 8. 技術衝突與整合現實(Reality Check,batch⑤ 核心)

> **結論先講:「模組拼湊(Copy & Paste)」行不通,必須「重構/重寫(Rewrite)」。** 四大衝突:

1. **🔴 靜態博弈樹 vs GPU 異構管線(最致命)**:Desktop Postflop/TexasSolver = **表格化靜態 CFR**(記憶體完整展開存每節點);GPU 異構並行 + 實時 NN 前向推理需完全不同的底層 + CPU 執行緒同步 → 兩者**完全無法相容**,底層得砍掉重練。
2. **🔴 CFR 演算法/資料結構水土不服**:Desktop Postflop/Shark = **Discounted CFR**(精確無損全樹更新);Robopoker = **External Sampling MCCFR + K-Means 抽象**。「精確 bunching」**掛不上**「採樣+模糊抽象」引擎,遺憾值/機率的資料結構根本不同。
3. **🟠 跨語言 FFI 效能損耗**:Rust(Desktop Postflop/Robopoker)↔ C++/CUDA(Shark/TexasSolver GPU)。CFR 內迴圈每秒遍歷數百萬~數千萬節點,高頻 FFI 的 context switch + 記憶體複製**會抵銷掉合併的效能好處**。
4. **🟠 輕量本地 vs 重度資料庫環境衝突**:Desktop Postflop/Shark = 輕量本地(int16,筆電可跑);**Robopoker 為 6-max 抽象強制依賴獨立 PostgreSQL 14+(高並行藍圖寫入)**。合併後「點兩下就跑的桌面軟體」會變成「要架伺服器 + 16 核 + 120GB RAM 的龐然大物」,違背「給一般玩家用」初衷。

### 解法(batch⑤ 建議)
1. **統一語言**:選一種(全 **Rust** 求記憶體安全,或全 **C++/CUDA** 求極致硬體控制),避免高頻跨語言呼叫。
2. **擁抱現代架構**:**放棄 Tabular CFR,從零實作 DDLS + NN 預測**;在新框架裡重寫 Desktop Postflop 的 bunching 數學 + Robopoker 的快速手牌評估。

### 🧭 Claude 的補充判讀
- batch⑤ 的「解法 2(重寫成 DDLS+NN)」其實**等於選了 Tier B**(對標 GTO Wizard,需訓練/GPU)。
- 但「**統一語言**」這件事**兩條 Tier 都需要**;而要解掉上面 4 個衝突,**不一定**非得上 NN——**「單語言、古典、乾淨重寫(Tier A:L1+L2 或 MCCFVFP)」也同樣解掉衝突 1–4**(單一 CFR 變體、不引入 GPU 異構、不依賴 Postgres),且仍跑得動家用電腦。
- 所以 **Q15 仍是核心岔路**;batch⑤ 不改變「要選 Tier」,只是把「不能 copy-paste、必須重寫」這件事釘死了。

### 整合實作藍圖(batch⑧)— ⚠️ 無前例、需源碼級重構
> **重要現實:網路上「沒有」Robopoker × Desktop Postflop 的整合教學/範例。** 我們的方案是從架構**推導的理論藍圖**,屬「未開發處女地」。

**現況**:
- **Desktop Postflop**:前端 = **Tauri + Vue.js + TypeScript**;作者停更、開放 fork,但**無引擎串接文件**。
- **Robopoker**:**13+ 個 crates**(`rbp-cards`/`rbp-clustering`/`rbp-transport`/`rbp-mccfr`/`rbp-database`…),自帶架構 + DB 依賴,**無第三方 UI 整合範例**。

**四步(理論)**:
1. **保前端、換引擎**:Fork Desktop Postflop,留 Tauri/Vue UI,抽掉 `postflop-solver`,改引 Robopoker。
2. **`rbp-cards` 手牌評估**:Cargo.toml 載入,替換牌力評估邏輯。
3. **(最難)bunching 嫁接抽象**:抽 Desktop Postflop 的 **bunching 機率修正函數** → 把修正後機率當 **先驗(prior)** 餵 `rbp-clustering` + `rbp-transport` → Robopoker 基於「修正過的牌庫」做多路抽象。
4. **演算法/儲存衝突**:Discounted CFR(int16/RAM)換成 `rbp-mccfr`(External Sampling MCCFR)→ 需本地架 **PostgreSQL 14+**,用 `rbp-database` 高頻寫入。

> ⚠️ **Claude 標注**:
> - **Step 3「bunching 當 prior 餵抽象」= Q6 的一個具體解法候選**(讓無損 bunching 與有損抽象不再正面衝突,改為 bunching→prior→clustering)。**屬未驗證理論,正確性待證。**
> - **Step 4 直接走回 batch⑤ 衝突**:採 `rbp-mccfr` + `rbp-database`/PostgreSQL = 繼承 Robopoker **重量級 DB 依賴**,違背「輕量家用」。→ 想保持輕量:要嘛**只在訓練階段**用(訓練/推論分離,Q18),要嘛**自行輕量重實作抽象**(如 MCCFVFP)而非直接接 `rbp-database`。
> - 再次印證:**源碼級重構/重寫,不是 API 串接。**

### 為何「硬塞傳統抽象化」是死路(batch⑫ — 反對 M2 直接整合)
> batch⑫ 直接論證:把 Robopoker 的**有損抽象(L2,K-Means/Sinkhorn)**塞進精確解算器是壞主意。四衝突:
1. **精確 × 模糊水桶 數學矛盾**:精算的 bunching 機率餵進 K-Means → 聚類中被**模糊化、混進同一水桶** → 摧毀 bunching 精確、前面昂貴計算白做。**→ 直接打臉 Q22(bunching-as-prior),batch⑫ 視為徒勞。**
2. **演算法/資料結構不相容**:Discounted CFR(靜態全展開+int16)× External Sampling MCCFR(動態建樹+軌跡採樣)→ 必須徹底重寫一方儲存/更新邏輯(同 batch⑤#2)。
3. **DB 硬體失控**:抽象資料巨大(**單河牌圈抽象 = 3.02 GB**)→ 強制 PostgreSQL 14+;官方建議 **16-core vCPU + 120GB RAM** 單機訓練 → 輕量桌面變伺服器巨獸(同 batch⑤#4,+具體數字)。
4. **抽象 Artifacts(策略失真)**:水桶把不同手牌當戰術等價 → 資訊遺失 → **怪異打法**。例(GTO Wizard 研究):6-max 100bb 大量用 **K3s 3-bet 卻不用 K5s**(阻擋/權益實現相近)→ 高精度 study 無法接受。

> 🧭 **Claude 判讀(收斂結論)**:
> - batch⑫ 譴責的是 **L2 有損抽象**;**L1 無損(同構/int16)不受影響**,仍該用。
> - **基本否決「Tier A 用 Robopoker 抽象做多人」**:壞精確 + 爆硬體 + 出 artifacts。M2 的「抽象」只能借**概念**,不宜當品質路線。
> - 選項收斂為:**HU 精確 → Tier A+;多人要品質 → 只能 abstraction-free 的 Tier B(DDLS+CFVnet);多人要便宜 → 啟發式/MCCFVFP 的近似(明示低信心)。** 這正是 GTO Wizard 放棄抽象、走 Fast Mode 的原因。

---

## 9. 開發藍圖(Roadmap 草案)

- **P0 地基(新)**:選語言(Q17,建議 Rust)→ 設計**單一引擎核心**(乾淨重寫,非連結 repo)。
- **P1**:重寫手牌評估(參考 Robopoker `rbp-cards`)+ HU 後翻 CFR(參考 Desktop Postflop)+ bunching 數學。
- **P2**:Shark 2.0 式剪枝選單 + int16/同構壓縮。
- **P3 多路(Tier A)**:重實作 **MCCFVFP** 或 L2 抽象 → 6-max **近似** GTO(家用電腦)。
- **P4 研究 track(Tier B,解耦)**:DDLS + Deep CFVnet,接現成或自訓 → 對標 GTO Wizard。

---

## 10. 待釐清問題(Qx)

> **最關鍵:Q15(目標 Tier)/ Q17(語言)/ Q12(L3 算力)/ Q8(AGPL)。**

- **Q1 基底**:Desktop Postflop 當「參考起點」(非 fork 直接改)是否 OK?
- **Q2 🟡 TexasSolverGPU**:只當概念 → 閉源繞過。待證 4× PioSolver。
- **Q3 Shark 2.0 出處** / **Q4 Robopoker 真實性與授權**:待查證。
- **Q5 街道範圍**:全街 vs 後翻為主?
- **Q6 ⚠️ fidelity 張力**:bunching 無損 / 抽象有損 / CFVnet 學習近似,難共存 → 可能「HU 精確、多人近似」。batch⑧ 給候選解:**bunching 機率當 prior 餵 clustering**(未驗證,Q22)。
- **Q7 效能目標**:即時秒級 vs 離線?
- **Q8 ⚠️ AGPL 傳染/商用**:接回 private pokersolver 如何處理?
- **Q9 查證 sweep**:補完後 Claude 查 repo/論文。
- **Q10 授權混用** / **Q11 GPU 路線(wgpu vs rust-cuda)**。
- **Q12 ⚠️⚠️ L3 算力**:CFVnet 需訓練,4 專案皆無。自訓 vs 接現成?
- **Q13 產品定位**:上 L3 → 從「solver」變「即時撲克 AI」。
- **Q14 MVP**:Tier A 先落地、L3 當 research track。同意?
- **Q15 ⚠️⚠️ 目標 Tier(全案最大抉擇)**:Tier A(L1+L2/MCCFVFP,免費家用、近似)vs Tier B(L3 CFVnet,對標 GTO Wizard,需訓練+GPU)。**batch⑩ 新增 Tier A+**(精確引擎 + GPU equity kernel,保精確、不需 NN)→ 實務上可「**HU 用 A+ 精確秒解、多人用 B 或近似**」混搭,不必全押一邊。
- **Q16 🆕 MCCFVFP**:是否當 6-max 主力路線?
- **Q17 🆕 ⚠️ 語言統一**:全 Rust(安全、基底/Robopoker 都是 Rust、wgpu/rust-cuda 可用)vs 全 C++/CUDA(極致硬體控制)?**Claude 傾向 Rust。**
- **Q18 🆕 Robopoker 重依賴**:確認 Robopoker 需 Postgres/16-core/120GB?若是 → 它只能「借演算法重寫」,且**訓練(重)與推論(輕)必須分離**(訓練由維護者/雲端做、分發成品)。
- **Q19 🆕 GPU 框架開源性**:Supremus(疑閉源/商業)、Parallel CFR(論文,代碼是否公開?)能否取得?→ 決定 M4 是「接現成」還是「照論文重寫」。配合查證 sweep(Q9)。
- **Q20 🆕 家用硬體校準**:你心中「家用電腦」= 一般遊戲 PC(你的 **RTX 5070 Ti**)還是接受 **DGX Spark 等級($3–4k 桌機級 AI 設備)**?Parallel CFR 的 47–54ms 是後者。這界定 Tier B 推論的可行性與目標。
- **Q21 🆕 Nodelocking / Study 需求**:這個解算器要不要「設定對手犯錯(節點鎖定)」做剝削/study?若要 → DDLS 的 nodelocking **只在局部生效**(超過 lookahead 即回 GTO),是先天限制。也牽動引擎設計與 Tier 取捨。
- **Q22 🆕 bunching-as-prior 可行性(batch⑧ Step 3)**:把 bunching 機率修正當 **prior** 餵 K-Means/Sinkhorn 抽象,數學上正確嗎?能否讓多人也保有部分 bunching 精度?這是 Q6 張力的關鍵,值得**早期做小 PoC 驗證**(屬未開發領域,無前例)。batch⑨ 補:bunching 是**精確組合數**,當 prior = 把精確降級為近似 → PoC 須量化「**保留多少精度**」,且 bunching 成本落在終端節點(=DDLS 的 CFVnet 替代位置)。⛔ **batch⑫ 強烈反對**:餵進 K-Means 會被模糊化、混桶 → bunching 精度被抹掉,等於白算 → **Q22 基本應放棄**,除非 PoC 證明能保住精度(機率低)。
- **Q23 🆕 CFR 核心變體**:引擎核心選哪個?**DCFR+**(通用快、Supremus 驗證)/ **PCFR+**(預測式、大賽局)/ **MCCFVFP**(MC 採樣、多人、快 20–50%)。可能組合:Tier A+ 用 DCFR+、多人路線用 MCCFVFP。

---

## 11. 決策紀錄(decisions log)

- 2026-06-04 — 建隔離資料夾,獨立平行專案、不互通、不動 code。
- 2026-06-04 — batch①②③④:Desktop Postflop 基底 → 四合一模組(M1–M4)→ 三層防護網(L1/L2/L3)→ 競品 SOTA(GTO Wizard/MCCFVFP/Pluribus/ReBeL);浮現 Tier A/B 抉擇(Q15)+ MCCFVFP 務實路線(Q16)。
- 2026-06-04 — **batch⑤(重大)**:四大技術衝突(靜態樹×GPU 異構 / Discounted CFR×MCCFR / FFI 高頻損耗 / 輕量×Postgres 120GB)→ **結論:不能 copy-paste,必須單語言重寫**。專案性質從「合併 4 repo」改為「**單語言從零重寫、借演算法**」。新增 Q17(語言)、Q18(Robopoker 重依賴 + 訓練/推論分離)。**Q15 仍待拍板。**
- 2026-06-04 — batch⑥:GPU 加速框架調查(**Supremus** 全 GPU/DCFR+/6× DeepStack、**Parallel CFR** 7 階段異構管線/47–54ms@DGX Spark、**Kim&Sandholm** sequence-form linalg、GTO Wizard Fast Mode)。**關鍵警訊:GPU≠自動加速**(Kim&Sandholm 輸單執行緒 PokerRL)→ 需「對的 GPU 設計」,強化 §8「照論文重寫」。多為閉源/論文。新增 Q19(框架開源性)、Q20(家用硬體校準)。
- 2026-06-04 — batch⑦:DDLS 深入(三步 + 特性)。**關鍵:DDLS 消除記憶體牆 → 動作空間更豐富,與 L1 Shark 剪枝衝突;M3 必要性取決於 Tier**(Tier A 需、Tier B 可丟)。Nodelocking 在 DDLS 下僅局部有效(新增 Q21)。
- 2026-06-04 — batch⑧:整合實作藍圖(**無前例 / 源碼級重構**)。釐清 Desktop Postflop 前端=Tauri+Vue+TS、Robopoker=13+ crates(含 `rbp-mccfr`/`rbp-database`)。**Step 3 bunching-as-prior = Q6 候選解(未驗證,新增 Q22);Step 4 走回 batch⑤ 重量級 DB 衝突 → 強化訓練/推論分離或輕量重實作。** 再證「重寫非串接」。
- 2026-06-04 — batch⑨:Desktop Postflop bunching 機制 = **終端節點的精確組合數計算**(非啟發式),本質是「修正牌庫的 **HU** 解」。**關鍵發現:bunching 成本落在 leaf = DDLS 用 CFVnet 取代的位置 → 「精確 bunching + DDLS」需訓練 bunching-aware 的網(更貴);Q22 的 bunching-as-prior 是把精確降級為近似。** 強化「HU 精確、多人近似」判斷。
- 2026-06-04 — batch⑩:Bunching × GPU 加速三法(CPU 算機率修正 + GPU equity 矩陣 / DDLS+CFVnet 且 bunching 隨 PBS / 同構+int16)。**兩大進展:① 新增 Tier A+(精確引擎 + GPU equity kernel,不需 NN)→ Tier 從二元變光譜,可混搭;② 回應 batch⑨——bunching 可編碼進 PBS 餵網,未必要訓 bunching 專屬網(但訓練 range 須涵蓋淨化分佈)。** 更新 Q15。
- 2026-06-04 — batch⑪:演算法加速技術目錄(A. CFR 變體 DCFR+/PCFR+/MCCFVFP;B. 剪枝 Regret/BR/Threshold/**EVPA**(DDLS 專屬);C. 同構/桶化/**Flop Subsets** 1755→25/74/184;D. Shark 啟發式)。新增 **Q23(引擎核心選哪個 CFR 變體)**。判讀:Flop Subsets(廣度)與 bunching(深度)正交可並用;EVPA 限 Tier B。
- 2026-06-04 — batch⑫:論證**硬塞 Robopoker 有損抽象(L2)是死路**(精確×模糊矛盾 / CFR×MCCFR 不相容 / river 抽象 3.02GB+Postgres+120GB / artifacts 如 K3s>K5s)。**收斂結論:否決「Tier A 用抽象做多人」;M2 只取 `rbp-cards`;Q22(bunching-as-prior)基本放棄。** 多人要品質只剩 abstraction-free 的 Tier B,要便宜走近似——對齊 GTO Wizard 放棄抽象的理由。
- 2026-06-04 — **🎯 拍板(D1/D2/D4)**:D1 野心=**分階段先 Tier A+ 再 Tier B**(解 Q15);D2 定位=**兩者都要**(study UI + 接回 pokersolver live,解 Q13);D4 授權=**純自用不分發** → AGPL 多半不觸發、可自由 fork(解 Q8)。**D3 語言/GPU = Rust 引擎 + CUDA C++ kernel(FFI 粗界面)**(解 Q11/Q17;wgpu 排除——你只 NVIDIA + 要 NN)。詳見 [決策摘要.md](./決策摘要.md)。
- 2026-06-04 — **🔎 查證 sweep 完成**(deep-research:6 角度/31 源/149 主張/前 25 條對抗式查核 + Claude 補查 Q3–Q11)。見 [查證結果.md](./查證結果.md)。**Desktop Postflop / Robopoker(13 rbp-crates+Postgres)/ Shark 2.0(24parida,真)/ MCCFVFP(arXiv 2309.03084 NeurIPS'24)/ TexasSolverGPU(確認閉源)/ GTO Wizard / Supremus / flop-subsets / CUDA 12.8=Blackwell** 皆證實。**🔴 修正:Robopoker 實跑 ~1TB RAM、Pluribus 等級零 benchmark → 只能借演算法重寫。** 🟠 剔除未證實:Parallel CFR「47–54ms」、EVPA、4×PioSolver、rust-cuda 對 Blackwell。Q9 查證 sweep 結案。
- 2026-06-05 — **📐 Phase 1(Tier A+)架構設計書完成**:依 D1–D4 + 查證結果,產出單語言 **Rust 引擎 + CUDA C++ equity kernel(粗界面 FFI)** 的模組設計 —— 9 個 `slab-` crate、**DCFR+** 核心(拍板 Q23)、精確 bunching 模組、CPU–GPU 異構 equity 管線、雙消費面(study Tauri / live CLI 進程邊界接回 pokersolver)、M0–M4 里程碑與驗收、Tier B 接縫。後補兩處釐清:**棄牌範圍=牌庫條件化非賽局樹玩家(§1.1/§6.1)**、**bunching 更 GTO 非猜牌的 blocker 類比(§6)**。見 [Phase1-架構設計書.md](./Phase1-架構設計書.md)。**仍不動 code。**
- 2026-06-05 — **🔧 環境 pre-flight**:本機 **CUDA Toolkit 13.1**(≫sm_120 門檻 12.8)+ **RTX 5070 Ti / 16GB / driver 610.47** → GPU equity kernel 地基**確認可行**(架構書 §10 頭號風險解除);**Rust 工具鏈未裝 → M0 前置須裝 rustup**。仍不動 code。
- 2026-06-05 — **🔨 M0 動工完成**:建 Rust workspace(9 個 `slab-` crate)+ `slab-core` 型別(`Card`/`Range`/`Spot`/`Bunching`…,含 1326 組合索引、int16 量化、棄牌範圍=`Option` 非賽局樹玩家);裝 **Rust 1.96 + VS Build Tools 2022(MSVC linker)**、確認 CUDA 13.1。**`cargo build` / `cargo test` 全綠**(`slab-core` 5 測試過,含「型別可表示 HU 後翻 spot」M0 驗收點);其餘 8 crate 空殼待 M1–M4。**正式從發想跨入實作。**
- 2026-06-05 — **📋 改造計畫(M1–M4)完成**:依「讀真實源碼錨定、零幻覺」原則,clone **postflop-solver**(repo 外 `_refs/`,AGPL/D4 純自用不觸發)精讀 CFR(DCFR α1.5/β0.5/γ3.0)、終端 equity(排序強度 2-pass 掃描)、bunching(包含-排除)、建樹/range/eval 全鏈,產出 `改造計畫/{index,M1,M2,M3,M4}.md`。**M1/M2 逐函式機械級**(每步附 postflop-solver `file:line` 錨點 + EV/exploitability 驗收;未逐行讀處標 `gate` 不編造),**M3/M4 結構級+grounding gate**(不編造 CUDA/Tauri)。oracle=postflop-solver(跑 `examples/basic.rs` 取黃金解);多輪追問定 10 項決策。**已驗:M0 `slab-core` 的 card 編碼/combo_index 與源碼一致。**
- 2026-06-05 — **🔎 改造計畫深度審查 + adjudication**:外部審查(`審查備忘.md`,19 findings)→ Claude 逐項裁定。**駁回旗艦 H1**(`combo_index` 與 oracle 等價,審查反例算錯;**已加逐值測試 `combo_index_matches_oracle_formula`,6/6 綠**),修正 M4(GPU/CPU 混淆)、M7(NaN→0 非 i16::MIN);**採納 ~15 項並落地** —— 程式碼(`board` exhaustive/`quant` finite-assert/`range` 注釋/`Cargo` lib-bin 註記/新增 `NOTICES.md`)+ 計畫(M1-A2 API 遷移、M1-E1 折扣映射+測試、M1-D 累加器前處理+GPU 預留、M2-A `atomic_float` 逐字+ordering、M3-G0 baseline+int16 前置、fixture 路徑釘死)。`cargo test` 仍全綠。
- 2026-06-05 — **🔎 改造計畫第二輪審查(R2)+ adjudication**:`審查備忘-R2.md`(14 findings)→ Claude 裁定(**R2 無 false positive、且二次確認 H1 駁回正確**)。**確認兩真硬傷並修**:N-M5(`evaluate_terminal(&SlabGame)` 致 `slab-equity↔slab-cfr` 循環依賴、build 必敗 → 改 **data-only 純函式**、`StrengthItem` 移 `slab-core`)、N-H1(`nlp4` 位元法在 64-bit `usize` 溢位 → 改**型別安全 loop**)。**5 決策點自動選最優**(N-H2 留 debug_assert+release 等價測試、N-H3 `Hand` 收 `Card`、N-M3 `Option<Card>`=NOT_DEALT、N-M2 `index_to_hole` 移植源碼閉式)。**2 框架澄清**(N-M1 `(t-1).max(0)` 為忠實源碼非 off-by-one、N-L3 `hand_strength` 為靜態全表非動態)。NOTICES 補 Robopoker(MIT)。皆為文件層;程式碼未動,`cargo test` 維持綠。
- 2026-06-05 — **🔎 改造計畫第三輪審查(R3)+ adjudication**:`審查備忘-R3.md`(13 findings)→ Claude 裁定(**R3 確認 R2 採納全落地;12 採納、駁回 R3-M1 誤報** —— 源碼 `hand.rs:53-55` 確為 `binary_search`、`HAND_TABLE` 已排序相異,計畫本就對;此為繼 R1-H1 第 2 個被抓到的審查 false positive)。**修兩個 N-M5 延伸一致性問題**:R3-H2(bunching 分派)、R3-M5(GPU 後端切換)皆須在 `slab-cfr::SlabGame::evaluate` 而非 `slab-equity`(否則再成環)。細化:R3-H1(A3=B 編譯前提)、R3-H3(index_to_hole 浮點補正)、R3-M2/M3/M4、R3-L1(架構書 §3 slab-eval 來源改 postflop-solver)/L2/L3/L4/L5。文件層;`cargo test` 維持綠。
- 2026-06-05 — **🔎 改造計畫第四輪審查(R4)+ adjudication**:`審查備忘-R4.md`(13 findings,全採納)→ **本輪首度抓到真‧程式碼問題**:**R4-H1**(`slab-equity` 依賴 `slab-equity-cuda` → M3 CUDA `build.rs` 會把 CUDA 需求**傳染整 workspace**、CI/無卡環境必敗 → **已移除**、改純 data-only,GPU 由 `slab-cfr` 呼叫)、**R4-H3**(`slab-cfr` 帶 M2 才需的 `slab-bunching`、缺 M1 的 `slab-eval` → **已移除 bunching**、C0 加 eval)、**R4-H2/L1**(`slab-eval` description + `slab-equity` lib 頭過時 → 改 postflop-solver / data-only)。計畫補強 R4-M1(`StrengthItem` 步驟)/M2(`Board::mask`)/M3(`MutexLike` 重設計)/M4/M5/L2/L4/L5;**R4-L3 核心對但其 board 例子 `[Js,7h,2d,7s]` 寫錯**——basic spot 真實 board = `Td9d6h`+`Qc`,計畫用正確值。**本輪動 code 4 檔(依賴/描述/lib 頭),`cargo build`+`test` 改後全綠(slab-core 6)。**
- 2026-06-05 — **🔎 R5/R6 審查(commit `b910bdc` 套用)+ Claude 覆核**:R5/R6 findings **全正確、無 false positive**(R6 防禦性覆核 R5)—— R5-H1(GPU 把 global 唯讀表 `hand_strength`/`bunching_arena` per-node 打包 → 塞爆 PCIe;改常駐 + 傳 index)、R5-H2(safe Rust 借用衝突 → `RefCell` 或拆 `TreeTopology`/`GameStorage`)、R6-H1(CPU 遍歷樹 → GPU **不需**載入賽局樹)、R6-M1(int16 純 CPU、GPU 只收 f32 cfreach);R5-M1(cli/ui 補依賴)、R5-L1(`Spot` 籌碼 u32→i32)、R5-L2(清架構書殘留 Robopoker)。**Claude 覆核**:findings 全成立、code 改動 `cargo build/test` 綠;**修 3 殘留**(M1-A4 `card'` 手誤、Phase1 §8/§3 `slab-eval` 授權誤標 Robopoker → postflop-solver **AGPL**、M4 補 R5-M1 依賴註記)。**六輪打磨完成,可進 M1 動工。**

---

## 導覽

- 本資料夾為自足文件,**不**指向主專案 codemap。
- 主專案(同 repo 父層,僅供背景參考、程式碼不互通):`C:\pokersolver\pokersolver\`(本資料夾即位於其下)、`C:\pokersolver\TexasSolver\`。
