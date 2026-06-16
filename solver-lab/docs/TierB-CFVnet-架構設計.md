<!-- ============================================================
     隔離宣告
     solver-lab 是 pokersolver repo 內的獨立平行專案。
     本文件隸屬 solver-lab，不納入主 pokersolver 的
     codemap 同步、changelog 追蹤或任何 CI 管線。
     ============================================================ -->

# Tier B 架構設計書：DDLS 深度受限求解 + CFVnet 反事實價值網路

**版本**：draft-0.5（2026-06-16，M-B0 grounding gate A/B/C/D/G 完成 —— 讀碼 + 讀論文 + 實機量測 + Haiku 對抗驗證）
**狀態**：唯讀設計，零程式碼已寫入
**產出方式**：multi-agent workflow（Sonnet 設計 + Haiku 驗證）產初稿，後經 **Opus ×5 角度重審 + 對抗式覆核**（見下「Opus 重審修正清單」）。draft-0.4 再經 **4 路 Sonnet 文獻掃描（2021–2026 演算法/優化）+ 11 個 Haiku 懷疑者對抗式核實**，存活引用整入 §1.5/§3/§7，未通過核實者剔除或改正（見下「draft-0.4 文獻核實結果」）。9 個核心 file:line 錨點已核對為真；其餘部分錨點與兩個外部論文編號有誤（見重審 H6/M13/M14/L1/L2），已更正。

---

## ⚠️ Opus 重審修正清單（draft-0.2，2026-06-16）

> 本清單由 **Opus ×5 角度審查 + 對抗式覆核** 產出(多角度獨立指向同一批問題 = 強訊號)。**總裁決:NEEDS_REVISION** —— 方向(DDLS + CFVnet)正確且缺陷皆可修,但**中心的 splice/隔離機制目前在型別系統層級不可行、需重新設計**,且兩個基礎論文引用錯誤。動工前(M-B0 之前)須先消化以下 HIGH 項。**draft-0.3 已將結構性修正落進本體各節**:§3.2.1(明確 boundary 判別 + `prev_player` 守衛排除 all-in chance)、§3.2.2(DDLS 改 `slab-cfr` 內 feature 模組 + **完整自我遞迴** + `cfvnet_boundary` chance-summed 契約 + 逐位元相等前提清單)、§3.2.6(re-solving gadget)、§3.2.7(鎖定×DDLS)、§3.5.1(crate 佈局移除 slab-resolve)、§3.5.2(default-members 更正 + clippy 把關)、§3.1.2/§3.1.4/§3.1.5(輸入維度統一 2920 + PBS reach 定義 + 零和投影更正 + is_suit_isomorphic)、§3.6.1(多人≠規模問題)、§1(H3 記憶體收益須來自建樹期街道裁樹)、§3.4.8(H8 推論決定性 × study UI)、兩 arXiv 編號全文更正。**全部 9 條 HIGH 已併入本體。** 剩餘 MEDIUM/LOW(M2/M3/M8/M11/M12/M13/M14/L2/L3,補強性)仍以本清單為準、修法已記於下,待逐節併入。

### HIGH（動工前必修）

- **H1 隔離核心機制型別不可行**:`solve_recursive`(`solver.rs:582`)是模組私有 `fn`、`evaluate_terminal`(`:379`)/`EvalData`(`:299`)/`DiscountParams`(`:43`)為 `pub(crate)`、`Scratch`(`:141`)private;`lib.rs:38-40` 只 re-export `SlabNode`/`CardConfig`/`SlabGame`/`STORAGE_MODEL`。→ 獨立 crate `slab-resolve` **無法呼叫或命名** 這些項。「獨立 crate 代理 + `solver.rs` 零修改 + 跨 crate 直接呼叫私有函式」三者不可兼得。**修**:DDLS 求解器改置於 `slab-cfr` 內的 feature-gate 模組(放棄「獨立 crate」敘事);或在 `solver.rs` 加 *additive* `pub` 介面(=動 oracle-locked 檔、須重跑 26 gate 確認逐位元不變)。§3.2.2/§3.5.1/§4 相關措辭須改寫。
- **H2 代理設計截斷不傳播**:`solve_recursive` 在 `:605/634/645/833` 自我遞迴呼叫自己,絕不回呼 `_ddls` 變體;代理非截斷節點 → 深層 turn-deal chance 永不觸發 NN;flop-initial 根立即代理 → NN 完全不被呼叫,靜默退化成跑全樹(或對未建子樹 panic)。**修**:DDLS 必須是完整自我遞迴函式(每層遞迴呼叫 `ddls` 變體),僅共用無遞迴的葉/regret-matching 輔助。「零邏輯重複」與「截斷可傳播」不可兼得。
- **H3 記憶體主張與「建樹不變」矛盾**:`build_tree_recursive`(`game.rs:2317`)+ `allocate_memory`(`:1071`)在建樹期就把全樹(含所有 chance fanout 子節點)實體展開配置;若「樹建構路徑不變」,turn/river 子樹照建 → 記憶體完全沒省(仍 O(全樹))。**修**:記憶體收益來自**建樹期街道邊界裁樹**(新增建樹路徑、非「不變」),solve 走樹須處理截斷節點無子節點。§1/§3.2 對齊。
- **H4 截斷條件誤判 all-in 跨街自動發牌 chance**:all-in 後自動發 turn 的 chance 節點 `turn.is_none()` 亦成立(`prev_player==PLAYER_CHANCE`,`game.rs:1083-1090`,size=0)→ 截斷條件無法區分,會對 all-in 線注入 NN 近似、破壞 all-in EV。**修**:截斷判斷加 `prev_player∈{0,1}` 守衛;turn-initial river 邊界應寫 `turn.is_some() && river.is_none() && is_chance`。
- **H5 缺 re-solving gadget**:DeepStack/ReBeL 的安全深度受限重解靠 gadget(給對手 opt-out 到既算 CFV 的選項);本設計只「固定範圍從子博弈根重解」= 已知 **unsafe re-solving**,可能比 blueprint 更可剝削、實戰 EV 靜默變差(codebase README.md 自己亦標此風險)。**修**:新增 gadget 章節 + grounding gate,否則僅定位為「近似查詢」非「安全重解」。
- **H6 兩個基礎 arXiv 論文編號標錯(本版已全文更正)**:DeepStack 正確為 **1701.01724**(原誤標 1805.08195 = 另一篇 DDLS 論文)、ReBeL 正確為 **2007.13544**(原誤標 2007.10442 = Zarick《Unlocking Deep CFV Networks》/Supremus)。gate D/M-B1/M-B4 原本會讀到錯文獻。
- **H7 輸入維度三處不一致(本版需後續統一)**:§3.1.2 標 2919 但其分量加總實為 2920;§3.3.1/§3.3.4 用 2917(漏 `position[2]`+`rake_rate[1]`)。NN input 層 / exporter / ONNX 介面是硬契約。**修**:定死單一 schema(全特徵應為 **2920**),三處同號,並加「exporter 產出維度 == 網路 input_dim」assert。
- **H8 NN 推論非決定性 vs study UI 可重現性(完全缺漏)**:study UI 價值建立在「同 spot 每次相同數字」;ONNX CUDA EP 的 cuDNN 演算法選擇/TF32/原子加總會讓同輸入跨次不同 → reload 同手看到不同策略、TB-2/TB-3 容差 gate flaky。**修**:study 模式鎖 CPU EP 或 deterministic cuDNN + 關 TF32、對 (spot,model_hash) 快取 DDLS 解、TB gate 綁固定 EP+seed,並把可重現性列為 M-B1 驗收項。
- **H9「擴多人只是規模問題」自相矛盾**:§3.6.1 稱 flop/多人「只是規模問題」,§3.6.2/§3.6.3/§6 又稱多人=研究級、無收斂保證、時程不可預測。且掩蓋真障礙:>2 人聯合 reach **不可分解**為各家獨立 1326 向量(bunching 只暴露聯合機率查詢即證)。**修**:flop=工程規模、多人=開放研究,分開陳述,MVP 敘事勿並列。

### MEDIUM

- **M1 零和投影理解錯**:非「OOP/IP 逐元素取負」,而是各玩家輸出的 reach 加權平均和為零(per-player 修正,與兩方手數是否等長無關)。§3.1.4 須改寫。
- **M2 fp16 標籤精度吃滿驗收 + 單位不一致**:Y 以 fp16 存(~1e-3)幾乎用光 M-B0「<1e-3」預算;且 `expected_value_per_hand` 回**籌碼**(`solver.rs:2036`)、Y 定義為 ÷pot,L537 直接拿兩者比屬量綱錯。**修**:驗收在 f32 chips 域比較、容差放寬到 fp16 之上。
- **M3 ort/CUDA EP 事實**:ort 是 **2.x**(非設計書 §6 寫的 0.x)、授權是 **MIT OR Apache-2.0**(非僅 Apache);CUDA EP 在 CUDA 13.1/sm_120 很可能需**自編 ONNX Runtime + 對應 cuDNN**,非 `cargo add ort --features cuda` 即得。**修**:§3.4.3 選型改條件句、gate B2 補自編工時、CPU EP 為實際 fallback。
- **M4 cfvnet_boundary 的 chance CFV 規約未定義(~45× 尺度風險)**:真實 chance 語義含 cf 除數(`solver.rs:617`,45/44−dead)+ 跨未發牌子節點求和(`chance_sum_with_iso`)。NN 輸出若沒講清是 per-card 還是 chance-summed、呼叫端是否再乘除 cf,易致 ~45× 靜默偏差且落在 %pot 容差內長期偏。**修**:明定 NN 輸出 = chance-summed per-hand CFV(已含下一張牌期望),呼叫端直接寫入、不再乘除 cf。
- **M5 節點鎖定在 NN 邊界下靜默失效**:鎖定(已隨 study UI 出貨,`solver.rs:660-687`/`925-951`)的價值是把對手偏離假設傳到深處;NN 用雙方 GTO 訓練、不反映鎖定 → 鎖定節點落在截斷邊界下時假設被抹除、UI 無警示。**修**:邊界下不支援鎖定(或條件式 NN)+ UI 硬警示。
- **M6 SolveApi/sealed trait 擋不住 inherent pub 方法**:`solve_iteration`(`:1222`)/`run_iterations`(`:1277`)是 `SlabGame` 的 inherent `pub` 方法,新增不含它的 trait 無法阻止 `game.solve_iteration()`。**修**:降級為 clippy `disallowed-methods` + CI 把關,刪「型別強制」宣稱。
- **M7 `solver.rs:615-617` 不是街道邊界判別器**:它只是進入 chance 分支後選 45/44 除數;求解路徑根本沒用 `river.is_none()` 判別。**修**:寫明確 boundary 判別函式(以 turn/river Option 組合 + prev_player)。
- **M8 gate C 漏看 `expected_values_detail`(`solver.rs:2142`)**:它已對任意導覽節點做五分支 dispatch,是 gate C 想新建能力的現成基礎(僅 layout 需轉換)。**修**:先評估復用、再決定是否真需新 API;據此下修 M-B0 工時。
- **M9 CUDA 傳染**:`slab-nn-export` 呼叫 `solve_gpu_blob`(`gpu_export.rs:335`,內呼 `slab_equity_cuda`)會把 nvcc/CUDA 拉進編譯,與「純 Rust 不傳染」矛盾。**修**:nn-export 改只讀 `.slabsol`(走 `build-library` 二進位產出),或自身 gpu-feature-gate 且不進 default build。
- **M10 PBS reach 定義未定**:X 用 `Range::raw_data()`(1326,含被 board 擋掉的組合)、Y/求解用 board-filtered per-hand(≤1326、逐 board 變長),兩者不同物件;validity_mask 把落差糊掉。**修**:定死 PBS=board-conditioned 正規化 reach,統一 hand indexing 與 pad 規則。**【M-B1 實證 2026-06-16】** 首份訓練集量測坐實此坑的下游後果:reach 用**未正規化** initial_weights + CFV 已 **÷num_combinations**(`expected_value_per_hand` 平均尺度)→ 標籤量級僅 **~±0.01 pot**(20 筆 max\|Y\| avg 0.0083),與 **0.5%-pot 門檻同量級 → 門檻失效**(預測≈0 即達標)。**go/no-go 前必先定案**:① CFV 正規化(reach→機率分佈、或標籤 ×per-spot scale 還原 O(pot)),或 ② 門檻改相對 RMSE(對標籤 std)。資料 exporter 本身內部一致(Y==`evph`÷pot 逐位元驗),純尺度/門檻問題。
- **M11 TB-2/TB-3 量的是截斷博弈內可剝削度 ≠ 真實全樹**:`compute_exploitability` 在當前(已被 NN 近似的)arena 內算,量不到對手針對 NN 邊界誤差的剝削。**修**:標為必要非充分條件,真實品質權威指標收斂到 TB-4(對 Tier A 全樹 oracle 的 H2H)。
- **M12 M-B0 工期樂觀偏誤**:把 cfv_blob layout、任意節點 CFV API、異質批次(`new_batched_spots` 限同結構)等自承 must-fix 壓進「2-4 週」最短里程碑,且 gate G(吞吐實測)排在 M-B0 之後。**修**:gate G 前置為 M-B0 第一步、各開放問題各附悲觀上界。
- **M13 15.2GB VRAM 動機數字錨點誤標**:`game.rs:544-551` 實為 isomorphism 欄位/FP16 門檻,非 VRAM 估算;全 repo 無「15.2」。**修**:標「手算估計」附算式,或引 `gpu_estimate.rs` 跑代表性 spot 取實測。
- **M14 `README.md:96` 錨點誤標**:該行是「## 4. 需求/限制」標題,非 Shark 剪枝論述(實際在 README ~L90 的 DDLS-vs-剪枝段)。**修**:錨點改指實際段落。

### LOW

- **L1** `is_suit_isomorphic`(`range.rs:705`)實為 `pub`(非 §3.1.5 所述 pub(crate)/solver-internal);但「缺 1326→canonical bijection pub API」結論仍成立(它只是 per-suit-pair 布林述詞)。
- **L2** workspace 有兩個 `game.rs`(slab-core 602 行 / slab-cfr 4750 行);錨點未加 crate 前綴易誤核;`lib_build.rs:96` 實為 `spot_key` 非 `SpotConfig.initial_state`。**修**:所有錨點加 crate 前綴。
- **L3** 1326-raw 表示刻意偏離 DeepStack 的 1000-bucket 抽象,標「對齊論文」屬 overstated;應標「刻意偏離,泛化待 M-B1 PoC 驗證」。

### 覆核駁回（REFUTED，不列為缺陷）

- 「§3.5.2 宣稱 default-members 既有 = 事實造假」**駁回**:設計書該 TOML 抬頭已寫「# Cargo.toml workspace 新增段落」,明示為待新增,非宣稱既有。僅保留低度建議:補一條 CI 守門斷言 Tier B crate 不在 default-members、bare `cargo build` 不編 Tier B(防漏設時傳染)。

---

## ✅ draft-0.4 文獻核實結果（2021–2026 演算法/優化掃描 + Haiku 對抗式查證，2026-06-16）

> 在 draft-0.3 之上，以 4 路 Sonnet 工人掃描 2021–2026 的子博弈求解 / 價值網路 / CFR 變體 / 工程實務文獻，再以 11 個 Haiku 懷疑者（refute-mode、強制 WebSearch）對每條載重引用查證。**只有通過核實的項目才整入本體**；以下記錄裁決與必要更正（與上方 Opus 重審清單並列，皆為動工前須知）。

### 通過核實、已整入本體（✅ 相符）

| 引用 | 正確標題 / ID | 整入位置 | 範圍註記 |
|------|---------------|---------|----------|
| ReBeL 架構 | Combining Deep RL and Search...，arXiv **2007.13544**：value/policy net 各 6×1536、GeLU+LayerNorm、input≈2661 | §3.1.3 / §7 | HUNL 全局；Liar's Dice 用 2×256 |
| DEVN（預測 EV 非 CFV） | Wołosiuk, Świechowski, Mańdziuk，**AAAI 2023**（37(4):5303）：CFV = opp_reach × EV，網路只學 EV | §3.1.3 / §7 | 9–15% 精度增益**含 card abstraction** |
| Waugh 同構 + 3-cycle bug | A Fast and Optimal Hand Isomorphism Algorithm（Waugh 2013, CMU；kdub0/hand-isomorphism） | §3.1.5 / §7 | monotone board 的 S3 3-cycle 正/反置換 bug 是 **postflop-solver 已證實真實 bug**（2-cycle forward=inverse 不顯現、3-cycle 會靜默寫錯 combo），強化「加 oracle gate」理由 |
| 深度受限線性誤差 | Value Functions for Depth-Limited Solving，arXiv **1906.06412**（**Kovařík, Seitz, Lisý et al.**；Artif. Intel. 2023）：exploitability ≈ 與 value-net L2 誤差線性正比 | §1.5 / §7 | ⚠️ **非 Brown & Sandholm**（原調研掛名錯，已更正——H6 同型陷阱） |
| HS-DCFR | **Faster Game Solving via Hyperparameter Schedules**，arXiv **2404.09097**（AAAI 2026）：免訓練、~15 行改 DCFR | §7 | 「3.1 數量級」是**對 DDCFR（非 DCFR+）、~17 遊戲平均**；僅測 Leduc/Big Leduc + **HUNL endgame**，**無完整 HUNL 驗證**；HS-DCFR(15)=1.6 數量級 |
| GGSE gadget 精煉 | Equilibrium Refinements Improve Subgame Solving，arXiv **2601.17131**（2026）：以 blueprint 先驗精煉 gadget 均衡 | §3.2.6 / §7 | 「>50% exploitability 下降」屬實，但成本是**溫和的額外迭代**（非「可忽略」）；max-margin 翻轉**僅在有良好 blueprint 時成立**（無先驗時 max-margin 仍勝） |
| Student of Games / GT-CFR | **Student of Games**（非「Player of Games」），arXiv **2112.03178**（Science Advances 2023, Schmid et al.） | §7（參考方向） | GT-CFR 動態長樹，與固定邊界 DDLS 不可混用 |
| DDCFR | Dynamic Discounted CFR，ICLR 2024 Spotlight（OpenReview 6PbvbLyqT6；rpSebastian/DDCFR, MIT） | §7 | ⚠️ **剔除「降 42%」數字**（不可追溯、疑為 AI 摘要捏造；唯一實數為 0.22% 時間開銷） |

### 核實否證 / 必須更正（⛔ 不得照原引用寫入）

- **⛔ ort 2.x 確定性「三行 API」被否證**：`.with_tf32(false)` / `.with_conv_algorithm_search(ConvAlgorithmSearch::Default)` / `.with_skip_layer_norm_strict_mode(true)` **在 ort 2.x Rust API 查無**（僅存在於底層 ONNX Runtime C++）。已查得的 ort CUDA builder 方法為 `.with_device_id()` / `.with_cuda_graph()` / `.with_prefer_nhwc()`。→ §3.4.8 決定性方案**不寫那三行**：study 模式走 **CPU EP（`tract` 純 Rust 或 ort CPU EP，確定性 by construction）**；若要 CUDA EP 決定性，實作前須先查實 ort 2.x 真實 API 名稱。
- **幻覺術語剔除**：arXiv 2506.01242 原文只有「Obscuro」，**無「KLUSS」**（調研捏造）；arXiv 2511.08174 真名為「Deep (Predictive) Discounted CFR」，**非「VR-DeepPDCFR+」**；arXiv 2603.23660 實為 **LLM 撲克推理** benchmark（對打 GTO Wizard AI），非純求解器 benchmark。此三者本就不入本體，僅此記錄勿再誤引。

---

## 🔬 M-B0 Grounding Gate 結果（2026-06-16，讀碼/讀論文/實機量測 + Haiku 對抗驗證）

> M-B0「動工前必做」的 grounding gate A/B/C/D/G 已執行(workflow `wf_a04a4d96`:4 Sonnet 調查 → 4 Haiku 對抗驗證;gate G 主迴圈實機量測)。結論:**沒有任何 gate 否決路線;A/C 把工時下修(現成碼可復用),B/G 完全清掉風險,D 的 zero-sum 公式出現分歧須讀原文定奪。**

| Gate | 問題 | 裁決 | 對抗驗證 | 結果 / 設計決策 |
|------|------|------|----------|----------------|
| **A** | 同構 1326→canonical 雙射 pub API 缺口 | **✅ 已落地** | CONFIRMED | **[本輪實作完成]** 核心雙射已上抽至 `slab-core::suit_iso`(`hand_index_perm_from_combos` + `apply_suit_perm_card` + `invert_perm` + `suit_perm_to_canonical` + `perms4`,SlabGame-free、零新依賴、5 單元測試綠);`slab-cli::lib_suitmap` 改 re-export + 薄 wrapper,既有同構 gate(suit_swap_river_translation 等)**逐位元不變**。原雙射只在 binary crate `slab-cli`(需兩個 `SlabGame`)→ 函式庫 crate 無法用,故上抽。**待定**:CFVnet 要的是「靜態 1326-combo→canonical 查表」還是「board-filtered 動態清單」(決定靜態表 vs 動態介面)。見 §3.1.5。 |
| **B** | chance CFV 截斷語義 / cfvnet_boundary 契約(M4 ~45× 風險) | **RESOLVED** | ✅ CONFIRMED | 逐行確認(`solver.rs:617-619/536-570/637-638`):cf 除數(45/44−dead)**已前置除進 cfreach**、`chance_sum_with_iso` 對所有下一張牌求和(含同構還原)、之後**直接 return 無後補乘除**。→ **NN 輸出 = chance-summed per-hand CFV(reach 已 ÷cf、已加總下一張牌),DDLS 呼叫端直接 memcpy 進 result,禁止再 ×/÷cf 或再求和**。**M4 ~45× 尺度風險清除**。訓練標籤須採自 `cfvalue_recursive(save=true)` 的 chance 節點 result(`:1092` 同語義)。**待定**:`bunching_dead` 影響 cf → 若 NN 要跨 bunching 設定泛化須列為輸入特徵。見 §3.2.2。 |
| **C** | 任意子博弈節點 CFV 查詢能力(M8) | **✅ 已解(無需新碼)** | CONFIRMED | **訓練標籤取自子博弈根**:`expected_value_per_hand`(`solver.rs:2038`)**已回傳根節點 raw per-hand CFV(籌碼、無偏置,E2 oracle 驗到 6 位小數)** = 標籤所需 → **不需** `expected_values_at_node` 去偏置 wrapper(over-scoped)。`expected_values_detail`(`:2142`,加 `pot/2+node_amount+bias`+reweight,`:2220-2242`)是 **study UI 顯示**用,訓練勿走(逆偏置會踩 M2 量綱坑)。turn-deal 邊界 chance-summed 標籤 = 對各 turn-card 子博弈根 CFV 做 chance-sum(gate B),屬 slab-nn-export 產線一步、非 slab-cfr API。見 §3.3.1。 |
| **D** | DeepStack/ReBeL PBS 精確 I/O + zero-sum 公式 | **✅ Q3 已定奪** | WebFetch 直讀原文 | **Q1 DeepStack I/O 確認**:輸入 2001 = 1(pot 比例)+ 2×1000(bucket range),輸出 1000-bucket CFV,7×500 PReLU,flop net 1M / turn net 10M situations。**Q2 ReBeL 確認**:6×1536 GeLU+LayerNorm+Adam,baseline 輸入 ≈2660 = 1+1+1+5+2×1326 —— **與我們 §3.1.2 的 2920 是不同的擴充 schema(多 street/position/SPR/rake),兩者不衝突,不需改 2920**。**Q3 zero-sum 公式已定奪(本輪 WebFetch 直讀 DeepStack 補充材料)= 均勻純量版**:「**Half the actual sum is then subtracted from the two players' CFVs**」確認為 `G_p=Σ_h range_p[h]·v_p[h]`、`error=(G_1+G_2)/2`、兩玩家各 `v_p[h] −= error`(同一純量、**非** reach 加權、**非** per-hand),**推翻** draft-0.3/M1 的 reach 加權版。見 §3.1.4(零和單元測試留 M-B1 實作防呆)。 |
| **G** | DDLS@NextStreet 實際 VRAM(M13 動機數) | **RESOLVED** | — 實機量測 | `slab estimate_gpu`(RTX 5070 Ti,中等寬 range ~167/246 手):**flop 全樹 3-size+allin = 3,822,387 節點 / 14.39 GB**(逼近 16GB,更寬必爆,確認動機並修正 M13 手算「15.2GB」);**單街下注樹(river-initial,零 fanout)= 87 節點 / 0.33 MB**;**turn-initial 2-size = 21,897 / 80 MB**。爆炸 100% 來自 chance fanout(`m *= fanout`,87→3.82M ≈ 44,000×)。**DDLS@NextStreet 每街材料化 ≈ 低 MB → 16GB 餘裕 >150×**。已寫入 §1.5。 |

**M-B0 淨結論**:路線可行性無否決點。**✅ M-B0 收尾完成(2026-06-16)**:① **gate A** slab-core 同構原語已上抽(`slab-core::suit_iso`,5 測試綠、既有同構 gate 逐位元不變);② **gate D Q3** WebFetch 直讀 DeepStack 原文定奪 = **均勻純量版**(零和單元測試留 M-B1);③ **gate C 無需新碼** —— 訓練標籤取自子博弈根、既有 `expected_value_per_hand`(E2 驗證)即足,去偏置 wrapper over-scoped(見上 row C);④ **`cfv_blob` 設計定案** = 每 spot 兩個根 CFV 向量(`expected_value_per_hand(0/1)` ÷pot、pad 1326 + validity_mask),序列化進 .h5(§3.3.4),實作歸 M-B1 的 slab-nn-export。**M-B0 全數收口。** next = **M-B1 River CFVnet PoC**(整條路線 go/no-go,RMSE≤0.5% pot)。

---

## 0. 前言：什麼是 Tier B、什麼不是

### Tier B 是什麼

Tier B 是在 Tier A+（精確 HU 後翻 DCFR+）之上，以可選 opt-in 的方式啟用「深度受限子博弈求解（DDLS）+ 神經網路反事實價值邊界（CFVnet）」的近似路線。其核心收益是：讓「多尺寸大樹」的記憶體需求從 O(全樹節點) 降至 O(截斷街道以上的節點)，使 VRAM 壁壘消失、動作空間反而可以更豐富。

### Tier B 不是什麼

- Tier B **不是** Tier A+ 的替換。兩條路線永遠平行獨立可用。
- Tier B **不保證** 逐位元一致（NN fp32 近似必然與 DCFR+ 確定性算術不同），因此 **必然破壞** 現有 oracle gate 的驗收標準。
- Tier B **不是** 短期可完工的功能。誠實評估：最短 6 個月、最長 18+ 個月，M-B1 CFVnet 擬合品質是整條路線的 go/no-go 點。

---

## 1. 為何走這條路

使用者需求：多尺寸大樹（更豐富的 bet sizing / 更深的籌碼深度），且願意訓練 NN。

現有瓶頸：

- SB vs BB 80% 完整 flop-initial 樹 = 15.2GB VRAM（`game.rs:544-551` 附近估算）
- 達到此 VRAM 的樹需倚賴 M3 強制剪枝（Shark Raise Cap ≤ 3、Force Donk），壓縮了動作空間（`README.md:96`）
- GPU 全-CFR 對完整 turn/flop 子樹仍受 VRAM 限制

Tier B 的解法：DDLS 讓 flop-initial 求解只展開 flop 決策節點，每個 turn-deal chance 節點的整條 river 子樹鏈由 CFVnet 一次前向推論取代，記憶體從 O(全樹) 降至 O(flop 決策層)。同時可丟掉 Shark 剪枝，bet sizing 自由度恢復。

> **待實測 gate**：「flop-only + 1 turn-chance 層」的實際 VRAM 佔用需實機量測（考慮 flop 決策樹複雜度 × 雙方手數 × 多 action 維度），不能僅靠 1/44×1/44 的理論估算。
>
> **draft-0.3 更正(重審 H3 —— 記憶體收益的來源)**:記憶體要真的從 O(全樹) 降到 O(flop 決策層),**收益必須來自建樹期的街道邊界裁樹**,而非求解期截斷。現有 `build_tree_recursive`(`slab-cfr/game.rs`)在建樹期就把整棵樹(含所有 chance fanout 的每張牌子節點)實體展開進 `node_arena`、`allocate_memory` 再逐節點配 storage;若沿用「建樹路徑不變」,turn/river 子樹仍被建滿配滿 → **記憶體完全沒省**。故 Tier B **必須新增建樹路徑**:在 turn-deal(或 river-deal)chance 邊界**停止展開子模板**(不建截斷以下子樹),且 `ddls_recursive` 走樹時對截斷節點**不索引子節點**(改呼 `cfvnet_boundary`)。§3.2.5 凡「樹建構路徑不變」的措辭僅適用「未啟用截斷」的 Tier A+ 路徑;啟用 DDLS 截斷時建樹路徑必然改變(加性、feature-gate)。`15.2GB` 動機數字屬手算估計(非 `game.rs:544` 常數,見重審 M13),真實 flop-only VRAM 待 grounding gate G 實測。

---

## 1.5 記憶體預算與分層策略（draft-0.4 新增，回應 16GB VRAM 目標）

**核心結論：DDLS 截斷一旦落地，16GB VRAM 不再是綁定瓶頸。** 用真實估算公式（`slab-cli/src/gpu_estimate.rs`）可定位記憶體爆點：

- 兩個主導項（`gpu_estimate.rs:152-153`）：`strategy_regrets = 2·4·strat_total`、`scratch = 2·esz·nodes·max_h`，皆隨節點數線性放大。
- 爆點在 `walk()` 的 chance 邊（`gpu_estimate.rs:99-105`）：`walk(child, m * fanout, w)` —— turn-deal 邊把乘數 `m` ×~48、river-deal 邊再 ×~48。所以**完整 flop-initial 全樹** ≈ 8.5M 節點（README 量過）正是被 ~48×48 ≈ 2300 倍乘數撐起來的 → scratch+regret 達**數十 GB**（這正是 `gpu_estimate.rs` 的 OOM 守門 + fp16/int16 路徑〔#47–49〕存在的原因）。

**分層策略 = DDLS 在街道邊界截斷，讓 `m *= fanout` 永不在邊界後觸發。** 兩個工作點（由新增旋鈕 `DdlsConfig.depth_limit: Street` 控制）：

| depth_limit | 材料化的樹 | 主導記憶體（**實機量測 gate G**，RTX 5070 Ti，中等寬 range ~167/246 手） | 塞 16GB？ | 需要的 CFVnet |
|---|---|---|---|---|
| **NextStreet**（DeepStack 連續重解；**對準 16GB 目標選此**） | 單一街道下注樹（實測 87 節點，零 chance fanout）+ turn 邊界 CFVnet 葉（不展開） | **~0.3–1 MB**（單街下注樹實測 0.33 MB）；最深的單街解 turn-initial 2-size 實測 **80 MB** | ✅ 富餘 >150× | river-net + turn-net |
| River（精確解兩街、NN 只墊 river 葉） | flop+turn（保留 turn fanout ×49、移除 river fanout ×48） | ≈ 全 flop 樹 ÷ ~48 → 中等寬數百 MB、極寬數 GB（推算未量） | 多半可塞，極寬可能爆 | river-net |

> **與 H3 一致**：此記憶體收益**必須來自建樹期街道邊界裁樹**（見 §1 H3 更正），非求解期截斷；`ddls_recursive` 對截斷節點不索引子節點、改呼 `cfvnet_boundary`。
>
> **與連續重解一致**：NextStreet 下，study UI 導覽時**任何時刻只握住單一街道子樹**（§3.2.4/§3.2.6 連續重解），故總樹再大、VRAM 佔用都是平的 —— 這正是 GTO Wizard Fast Mode 的記憶體行為。

**因此瓶頸轉移**：塞不進 VRAM 的問題 → 換成 ① CFVnet 訓練成本 ② 每次導覽 re-solve 延遲（§3.4.4） ③ NN 近似誤差 —— 其對 exploitability 的影響約**線性正比於 value-net L2 誤差**（Kovařík, Seitz, Lisý et al., arXiv 1906.06412，已核實；**非 Brown & Sandholm**）。

**記憶體優化群變選配**：Regret-Based Pruning（Brown & Sandholm 2017, arXiv 1609.03234，~10× 記憶體）、int16 arena、fp16 暫態 buffer 在 **NextStreet 模式下不需要**（單街本就塞得下）；僅 `depth_limit=River` 或要拉訓練吞吐時才啟用。注意 RBP 改「哪些節點更新」雖 additive，但剪枝時序會破壞 bit-identical → 須在「相同 prune mask」下另設 oracle（不可直接疊在鎖定 gate 上，見 §7.3）。

> **待 gate G 實測**：上表「數百 MB / 數 GB」為依 `gpu_estimate.rs` 公式 + 8.5M 節點錨點手算的 order-of-magnitude；NextStreet 截斷的精確 flop-only VRAM 須以代表性寬 range spot 實機量測（歸 §5 grounding gate G）。

---

## 2. 架構總圖

```
┌────────────────────────────────────────────────────────────────────────┐
│  資料產線（Tier A+ 解庫，已存在）                                       │
│  SpotConfig → build_library → solve_gpu_blob → .slabsol (strategy_blob) │
│  lib_build.rs:158-199 + gpu_export.rs:335                               │
└────────────────────────┬───────────────────────────────────────────────┘
                         │ 新增 opt-in 步驟（M-B0，不動現有函式）
                         ▼
┌────────────────────────────────────────────────────────────────────────┐
│  CFVnet 訓練資料匯出（slab-nn-export，新增 crate）                      │
│  load_solution_game → finalize → expected_value_per_hand → cfv_blob()  │
│  + PBS 特徵向量化 → .h5 (X_subgame, Y_oop, Y_ip)                       │
└────────────────────────┬───────────────────────────────────────────────┘
                         │ grounding gate C / E（cfv_blob 設計 + 值域驗證）
                         ▼
┌────────────────────────────────────────────────────────────────────────┐
│  CFVnet 訓練（Python / PyTorch，維護者端，一次性重工）                   │
│  → torch.onnx.export → .onnx（分發檔，MIT/Apache-2.0 無 AGPL 傳染）    │
└────────────────────────┬───────────────────────────────────────────────┘
                         │ grounding gate D（論文 PBS I/O 精確形式）
                         ▼
┌────────────────────────────────────────────────────────────────────────┐
│  CFVnet 推論（slab-cfvnet-infer，新增 crate，feature flag 預設 off）    │
│  ONNX Runtime Rust crate (ort) + CUDA EP / CPU EP fallback             │
└────────────────────────┬───────────────────────────────────────────────┘
                         │ DDLS splice（slab-resolve，新增 crate）
                         ▼
┌────────────────────────────────────────────────────────────────────────┐
│  DDLS 求解器（slab-resolve）                                            │
│  ddls_recursive（獨立函式，不動 solve_recursive）                       │
│  chance 邊界截斷 → cfvnet_boundary → result[h]                         │
└────────────────────────┬───────────────────────────────────────────────┘
                         │
                         ▼
┌────────────────────────────────────────────────────────────────────────┐
│  驗收（Tier B 自有 gate 體系，TB-1~TB-4，不混用逐位元 gate）           │
│  TB-1 mock smoke → TB-2 exploitability ≤ 2% pot → TB-3 local BR gap   │
│  → TB-4 H2H EV delta ≤ 5% pot                                          │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 3. 六大維度詳述

### 3.1 CFVnet 輸入/輸出表示設計

#### 3.1.1 設計決策總表

| 維度 | 決策 | 理由摘要 |
|------|------|---------|
| range 表示 | 完整 1326-combo f32 向量，pad 到 1326 + validity_mask | 引擎原生格式（`range.rs:644`）；避免 L2 抽象 artifacts（`決策摘要.md:23`） |
| 花色同構縮維 | **grounding gate A 前暫緩**；API 尚不存在 | `isomorphism_swap_internal`（`game.rs:244`）只產私牌互換清單，未產 `1326 → canonical_id` bijection 表 |
| board 特徵 | 5 × one-hot 52 = 260 維，未發補零 + validity_mask | 複用 `Card::index()`（`card.rs:123`）；保留 suit 資訊 |
| 情境特徵 | street one-hot 3 維、position one-hot 2 維、pot_fraction、SPR、rake_rate | 與 `TreeConfig`（`action_tree.rs:89-146`）直接對應 |
| 輸出 layout | 雙頭分離，各 pad 到 1326 + validity_mask | 對應 `node.cfvalues / cfvalues_ip`（`node.rs:228-238`）既有分離儲存 |
| 輸出正規化 | pot-normalised：CFV / starting_pot | 值域穩定；**grounding gate E** 需實驗驗證 `[-0.5, 0.5]` 假設 |
| 零和投影 | 軟零和投影層，**僅 rake_rate == 0.0 時啟用** | DeepStack/ReBeL PBS 設計（arXiv 1701.01724 §3.1、arXiv 2007.13544 §2）；**grounding gate D** 需讀原文確認精確形式 |

#### 3.1.2 完整輸入向量

```
X = concat(r_oop[1326], r_ip[1326], board[260], street[3], position[2],
           pot_fraction[1], SPR[1], rake_rate[1])
  = 1326 + 1326 + 260 + 3 + 2 + 1 + 1 + 1 = 2920 維 f32
```

> **draft-0.3 更正(重審 H7)**:此維度是 NN input 層 / exporter / ONNX 介面的**硬契約**,原 draft-0.1 三處不一致(§3.1.2 標 2919〔分量實為 2920〕、§3.3.1/§3.3.4 標 2917〔漏 `position[2]`+`rake_rate[1]`〕)。**全文統一為 2920(全特徵)**,§3.3.1 訓練表與 §3.3.4 HDF5 已補 position/rake 兩列。**建議**:加「exporter 產出 X 維度 == 網路 `input_dim`」的 assert,杜絕再漂移。

**PBS reach 的精確定義(重審 M10,動工前定死)**:`r_oop`/`r_ip` 是 **board-conditioned 正規化 reach**(長度 = `private_cards[player].len()`,flop≈1081 / turn≈1035 / river≈990,逐 board 變動),**非** `Range::raw_data()` 的靜態 1326(含被 board 擋掉的組合)。統一規約:一律以 combo_index **pad 到 1326** + `validity_mask[1326]`,X 與 Y 用**同一套 hand indexing**。`validity_mask`(bool)只對 mask=true 位置計 loss。

> **⏳ M10 仍為 M-B2 整合 gating 開放項(2026-06-16,`slab-cfr::ddls` option (b) 審查 `wf_dc3b4d6f` 再確認)**:M-B2 已採 **option (b) river-root 截斷**(邊界=河牌發牌後 river-root 決策節點,對齊 M-B1 exporter;邊界機制 `is_river_root_boundary`/`river_root_pbs`/`cfvnet_river_boundary` + mock-net 走樹 `ddls_walk_eval` 已落地、tier-b off 逐位元非回歸)。但**餵 NN 的 reach 究竟是「river-root 玩家 range(belief,= exporter `initial_weights` 語意)」抑或 chance 節點 ÷44 後的 cfreach**,仍未定死 —— 兩者量級可差 10–100×,傳錯即 OOD。**整合完整 `ddls_recursive` 前必須定案**:正解須是把 range 逐層**傳播/更新**到 river-root(非 cfreach),且與 exporter 訓練側同源。骨架 `ddls_walk_eval` 原樣傳 root reach 僅為**佔位**(字面 root 才正確)。fork #1(邊界位置)/#2(×pot 單位)已定,此 reach 語意是**獨立的第 3 項**。

**待實測 gate**:mask 造成的樣本不均衡(某些範圍有效手數可能僅 20 手 vs 1200 手),訓練採樣策略尚未設計。

#### 3.1.3 輸出向量設計

- OOP 輸出頭：`y_oop[1326]`（pad），附 `mask_oop[1326]`
- IP 輸出頭：`y_ip[1326]`（pad），附 `mask_ip[1326]`
- 訓練標籤提取：`SlabGame::expected_value_per_hand(player)`（`solver.rs:2038`）—— **gate C 已確認(無需新 API)**:訓練標籤取自子博弈**根**,此 API 回根節點 raw CFV(E2 驗證);**不**走 `expected_values_detail`(`:2142`,UI 顯示用、含偏置)。見 §3.3.1
- 正規化：輸出值 = `CFV[h] / starting_pot`

> **draft-0.4 建議（DEVN，Wołosiuk et al., AAAI 2023，已核實）**：可改採 **CFV = opponent_reach × EV** 的分解 —— 網路只輸出 per-hand **EV**，opponent_reach 由輸入（已含 `r_ip`/`r_oop`）解析計算後相乘還原 CFV。好處：移除訓練訊號中的機率加權偏差；原文報 9–15% 相對精度增益（**含 card abstraction**，我們 1326-raw 下增益待 M-B1 ablation 驗）。與 §3.1.4 零和投影、§3.1.6 pot 正規化相容，屬低風險 ablation，不改架構骨幹。

#### 3.1.4 零和投影層（設計草稿）

> **draft-0.3 更正(重審 M1)**:零和投影**不是**「OOP/IP 逐元素取負」。DeepStack 式機制 = 外層網路強制**兩玩家輸出的 reach 加權平均和為零**(per-player reach 加權均值修正,各玩家獨立施作,與兩方 range 是否等長無關)。「兩方手數不同無法逐元素取負」是個不存在的問題。

- 適用條件：`rake_rate == 0.0`(rake > 0 時停用投影,或加 `rake_correction` 偏置,待 grounding gate D 定)
- 機制(**draft-0.5 定稿,gate D Q3 已讀 DeepStack 原文確認 = 均勻純量版**):`G_p = Σ_h range_p[h]·v_p[h]`(玩家**自身** range 加權的賽局價值估計)→ `error = (G_1 + G_2) / 2` → **兩玩家各手 `v_p[h] ← v_p[h] − error`**(同一純量、逐手等量扣除)。range 正規化下 `Σ range_1·v_1 + Σ range_2·v_2 = (G_1+G_2) − 2·error = 0` ✓。
  - **依據(已核實)**:WebFetch 直讀 DeepStack 1701.01724 補充材料「Deep Counterfactual Value Networks」原文 ——「computes a weighted sum using the two players' input ranges... **Half the actual sum is then subtracted from the two players' estimated counterfactual values**」,即**均勻純量**(非 reach 加權、非 per-hand)。**推翻** draft-0.3/M1 的「reach 加權均值」版(與原文不符,作廢)。
  - **注意**:用玩家**自身** range 加權算 G_p,扣除**同一純量** error;勿誤寫成 opponent-reach 加權或 per-hand 修正。

> **實作 sanity gate(M-B1)**:加一個零和性質單元測試 —— 對隨機 v̂ + 正規化 range,套上式後斷言 `|Σ range_1·v_1 + Σ range_2·v_2| < ε`。公式已由原文定稿,此測試僅為實作防呆。
- (附:OOP/IP `private_cards` 長度確可不同,`solver.rs:1548-1549` 各自取 len —— 此事實為真,但與零和投影無關)

#### 3.1.5 花色同構縮維（目前為 grounding gate，尚不可實作）

引擎具備：
- `is_suit_isomorphic`（`slab-core/range.rs:705`，**已是 `pub`**,註解明示供跨 crate 呼叫;但只是 per-suit-pair 布林述詞)
- `CardConfig::isomorphism`（`slab-cfr/game.rs:114`,`pub(crate)`）

**目前缺口(更正,重審 L1)**:真正缺的是「給定 flop + range 輸出 **1326→canonical_id bijection 映射表**」的 pub helper —— `is_suit_isomorphic` 雖 pub 但不是這個。grounding gate A 須補此 bijection API,才能定死 NN 是否能用同構縮輸入空間(與 §3.1.2「一律 pad 到 1326」的決定相容:同構縮維是後續最佳化,非 MVP 前提)。

#### 3.1.6 compress.rs 相容性說明（更正先前版本錯誤）

`encode_signed_slice`（`compress.rs:52`）的 scale 語意是 `abs max`，**不是** pot 除法。pot-normalised CFV 需在送入 encode 前先做前處理（`cfv[h] /= pot`），這是額外步驟，非 encode 機制本身的功能。設計書先前版本宣稱「可直接複用」屬事實錯誤，此處更正。

---

### 3.2 深度受限求解（DDLS）與 NN 邊界值接法

#### 3.2.1 切樹策略

**採用：街道邊界截斷（機會節點邊界），而非任意深度計數器。**

> **draft-0.3 更正(重審 H4/M7)**:① `solver.rs:615-617` **不是**街道邊界判別器 —— 它只是在已進入 chance 分支後選 `45/44` 的未發牌張數除數,求解路徑根本沒用 `river.is_none()` 判別節點型別;**須自寫明確的 boundary 判別函式**(以 `turn`/`river` 的 `Option<Card>` 組合 + `prev_player` 守衛)。② 必須排除 **all-in 跨街自動發牌 chance**(`prev_player==PLAYER_CHANCE`,`game.rs:1083-1090`,size=0):它的 `turn.is_none()` 同樣成立,若不守衛會把它誤判為街道邊界、對 all-in 線注入 NN 近似 → 破壞 all-in EV。

正確的截斷判別(只截「策略性發牌」chance,`prev_player∈{0,1}`):

| 求解類型 | 截斷邊界 | 條件 |
|---------|---------|------|
| flop-initial 求解 | turn-deal chance 節點 | `is_chance && prev_player∈{0,1} && turn.is_none()` |
| turn-initial 求解 | river-deal chance 節點 | `is_chance && prev_player∈{0,1} && turn.is_some() && river.is_none()` |

```rust
// slab-cfr/src/ddls.rs（設計草稿）—— 明確 boundary 判別,取代誤把 cf 除數當邊界
fn is_truncation_boundary(node: &SlabNode, cfg: &DdlsConfig) -> bool {
    if !node.is_chance() { return false; }
    // 排除 all-in 跨街自動發牌鏈(prev_player==PLAYER_CHANCE):非策略性發牌
    if node.prev_player() != 0 && node.prev_player() != 1 { return false; }
    let turn_deal = node.turn.is_none();                    // flop→turn 邊界
    let river_deal = node.turn.is_some() && node.river.is_none(); // turn→river 邊界
    (cfg.truncate_at_turn && turn_deal) || (cfg.truncate_at_river && river_deal)
}
```

訓練資料的 `SpotConfig.initial_state`（`slab-cli/lib_build.rs`,以街道為單位)與此邊界對齊。**grounding gate**：任意深度計數器允許一街內多次重解(ReBeL continual re-solving 特性);本設計只支援街道邊界截斷,若未來需此彈性須改設計。

#### 3.2.2 NN 接點設計（獨立函式，絕不改動現有三函式）

> **draft-0.3 重新設計(重審 H1/H2 —— 原 draft-0.1 此節型別不可行)**:
> - **H1**:原設計把 `solve_recursive_ddls` 放在獨立 crate `slab-resolve` 並「代理至原 `solve_recursive`」。但 `solve_recursive`(`solver.rs:582`)是 slab-cfr **模組私有 `fn`**、`evaluate_terminal`(`:379`)/`EvalData`(`:299`)/`DiscountParams`(`:43`)為 `pub(crate)`、`Scratch`(`:141`)private,`lib.rs:38-40` 只 re-export `SlabNode`/`CardConfig`/`SlabGame`/`STORAGE_MODEL` → **跨 crate 既無法呼叫也無法命名**。故 DDLS 求解器**必須住在 slab-cfr 內**(feature-gate 模組,例如 `slab-cfr/src/ddls.rs`,feature `tier-b`),不是獨立 crate。
> - **H2**:`solve_recursive` 在 `:605/634/645/833` 自我遞迴呼叫**自己**;若 ddls 把非截斷節點「代理回 `solve_recursive`」,該節點以下整棵子樹都走原函式 → 深層 turn-deal chance **永不觸發截斷**,flop-initial 根立即代理 → NN 完全不被呼叫、靜默退化。故 DDLS 必須是**完整自我遞迴**的 `ddls_recursive`(每層遞迴呼叫自己),只共用無遞迴的輔助(`evaluate_terminal`、`regret_matching_into`、chance 除數計算)。

**關鍵原則**:既有 `solve_recursive`/`cfvalue_recursive`/`best_cfv_recursive` **完全不修改**;`ddls_recursive` 是與它們並存於 slab-cfr 的**新加性函式**,以 `#[cfg(feature = "tier-b")]` 隔離(feature off 時不編入 → oracle gate 路徑逐位元不變)。

```rust
// slab-cfr/src/ddls.rs（#[cfg(feature = "tier-b")]；設計草稿,非最終碼）
// 完整自我遞迴 —— 每個內部遞迴呼叫 ddls_recursive 自己,使截斷能傳播到深層。
fn ddls_recursive(
    result: &mut [f32], arena: &[SlabNode], node_idx: usize, player: usize,
    cfreach: &[f32], params: &DiscountParams,
    d: &EvalData,            // 同 crate → 可命名/借用 pub(crate) 型別
    dd: &DdlsData,           // 新增:CfvnetInference 句柄 + DdlsConfig
    scratch: &mut [Scratch],
) {
    let node = &arena[node_idx];
    if node.is_terminal() {                 // 共用既有輔助,行為不變
        evaluate_terminal(result, node, player, cfreach, d);
        return;
    }
    if is_truncation_boundary(node, dd.config) {   // §3.2.1 的明確判別(含 prev_player 守衛)
        cfvnet_boundary(result, node, player, cfreach, dd);  // NN 取代整條子樹
        return;
    }
    // single-action / chance fanout / player / opponent 四分支:
    //   逐字沿用 solve_recursive 的浮點路徑(cf 除數 45/44−dead、par_chunks_mut 加總序、
    //   simd::node_cfv_mac 的 mul-then-add 非 FMA、chance_sum_with_iso 的 f64 代表子加總),
    //   但每處遞迴呼叫的是 ddls_recursive(...) 而非 solve_recursive(...)。
    // ……(此處為走樹骨幹,自成一體,不代理回原函式)
}
```

**逐位元相等驗收(同 crate → 測試可直接比對兩者輸出)**:`DdlsConfig` 兩旗標皆 false 時,`ddls_recursive` 對任意 spot 輸出與 `solve_recursive` `to_bits()` **位元相等**。前提清單(逐字沿用否則破功):chance 除數(`:617` 的 `45/44 − bunching_dead`)、`par_chunks_mut` 平行 + join 後序列加總序、`simd::node_cfv_mac` 的沿 hand 維 mul-then-add(非 FMA)、`chance_sum_with_iso` 的 f64 代表子加總 + 同構 swap 還原。**此測試從「宣稱顯然」降級為 must_fix 驗收項。**

**cfvnet_boundary 輸出契約(重審 M4,~45× 尺度陷阱)**:真實 chance 節點語義 = 把 `cfreach` 先除 `cf`(`:617`)當各子 reach、遞迴後對所有未發牌子節點**求和**(`chance_sum_with_iso`,Σ 非平均)。NN 邊界要等價取代此子樹,其輸出**必須是已對下一張牌取期望(已含 `1/cf` 與跨牌求和)的 chance-summed per-hand CFV**;呼叫端 `cfvnet_boundary` 直接寫入 `result`,**不再乘除 `cf`、不再跨牌求和**,且須與訓練標籤(`expected_value_per_hand` 的歸一基準)**逐位對齊規約**,否則易致 ~44–45× 靜默偏差(且落在 %pot 容差內長期偏)。

**支援型別(放 `slab-nn` crate,僅依賴 `slab-core`;見 §3.5)**:

```rust
pub struct DdlsConfig { pub truncate_at_turn: bool, pub truncate_at_river: bool }

pub trait CfvNet: Sync + Send {                 // Sync → rayon chance fanout 安全
    fn infer(&self, pbs: &PbsFeature) -> [Vec<f32>; 2];  // [oop_cfv, ip_cfv],chance-summed
}
// DdlsData 仿 EvalData 的不相交借用模式,攜帶 &dyn CfvNet 句柄 + DdlsConfig + card/tree config。
```

#### 3.2.3 cfvalues_ip 截斷後的正確性（grounding gate B）

`cfvalue_recursive(save=true)` 在 `solver.rs:1195-1197` 有 `save_cfvalues_ip` 邏輯。若 chance 節點被 NN 截斷，`cfvalues_ip` 的 subgame-root 語義是否仍成立，需讀此段原始碼確認。**此為 must_fix 項目，動工前必做。**

#### 3.2.4 continual re-solving 的精確定義

本設計的「continual re-solving」**僅指**：實際牌局中每到一個新子博弈進入點（例如翻牌後），呼叫一次帶 NN 邊界的 flop-initial 求解，**不等於** ReBeL 的逐步可剝削度重計算。每次重解的頻率為「每局每街一次」，推論含 DCFR+ 迭代，秒級目標需 grounding gate G 實測確認。

> **draft-0.3 補充(重審 H5)**:上述「固定 initial range 從子博弈根重解」**本身是已知的 unsafe re-solving**,可能產生比 blueprint 更可剝削的策略。安全的深度受限重解(DeepStack/ReBeL)靠 **re-solving gadget**(給對手 opt-out 到先前已算 CFV 的選項,CFR-D / max-margin)。見 §3.2.6。

#### 3.2.5 與現有接口的關係

**直接復用（零修改）**：

| 現有接口 | 復用方式 | 來源 |
|---------|---------|------|
| `SlabGame::new / CardConfig / ActionTree` | 樹建構路徑不變 | `game.rs:568` |
| DCFR+ 折扣邏輯 | 截斷邊界以上節點仍走 DCFR+ | `solver.rs:1222` |
| `EvalData` 結構模式 | `DdlsData` 仿此設計 | `solver.rs:299-352` |
| `finalize() / cfvalue_recursive(save=true)` | 訓練資料標籤提取 | `solver.rs:1042` |
| `strategy_blob() / lib-build` 管線 | 訓練資料產線骨幹 | `lib_build.rs:154-199` |
| `Range::raw_data()` | PBS 特徵零拷貝 | `range.rs:644` |

**需新增（加性，不修改現有，全部 `#[cfg(feature = "tier-b")]`）**：`DdlsConfig`、`DdlsData`、`CfvNet` trait(在 slab-nn)、`ddls_recursive`、`cfvalue_recursive_ddls`、`best_cfv_recursive_ddls`、`cfvnet_boundary`、`is_truncation_boundary`、`SlabGame::cfv_blob()`、`PbsFeature` 特徵化函式

#### 3.2.6 安全重解:re-solving gadget(重審 H5,動工前必設計)

深度受限重解的安全性(不比 blueprint 更可剝削)不是 NN 邊界值單獨能保證的,需要 **re-solving gadget**:在子博弈根給對手一個「opt-out 到先前已算的 CFV」的選項(CFR-D / max-margin gadget,Burch et al. 2014『unsafe subgame solving』)。本設計目前缺此機制 → 屬 **must_fix grounding gate**:

- **方案**:子博弈重解時,對手在根節點面對「進入子博弈 vs 取走 blueprint/上一街算得的 CFV」的二選一(gadget 博弈),CFR 對此 augmented game 求解。
- **若不做 gadget**:必須誠實將 Tier B 重解定位為「**近似查詢**」(用於 study 視覺化、非對局決策),不可宣稱是「安全重解」;否則實戰 EV 可能因 unsafe re-solving 靜默變差。
- grounding gate(歸 §5):讀 DeepStack(1701.01724)/ReBeL(2007.13544)的 gadget 構造,確認與本引擎 per-node arena + DCFR+ 的整合形式。

> **draft-0.4 補充（GGSE，Kubíček, Lisý, Sandholm, arXiv 2601.17131，2026，已核實但宣稱經修正）**：gadget 博弈有無數等價 Nash 均衡，選錯會讓全局 exploitability 差逾 50%。GGSE（Gadget Game Sequential Equilibrium）**以 blueprint 當先驗**做均衡精煉，可大幅降低 exploitability。對我們**特別有利**：我們本就有 blueprint（翻前 chart / 粗解），正落在「有良好先驗」的有利區間。**但須誠實標注**：① 成本是「**溫和的額外迭代**」而非原調研所稱「可忽略」；② 「max-margin 翻轉（resolving 勝 max-margin）」**只在有良好 blueprint 時成立**，無先驗時 max-margin 仍勝。→ gadget 設計採 **resolving + blueprint 先驗 + GGSE 均衡選擇**，並把 GGSE 的迭代開銷計入 §3.4.4 延遲預算。

#### 3.2.7 節點鎖定 × DDLS(重審 M5,已上線功能會靜默失效)

節點鎖定(`solver.rs:660-687` / `best_cfv_recursive:925-951`,已隨 study UI 出貨)的價值=把「對手在某節點被鎖成偏離 GTO」的假設傳遞到子樹深處供剝削分析。但 **CFVnet 是以雙方完美 GTO 訓練的**,NN 輸出不知道也無法反映任何鎖定。一旦鎖定節點落在 NN 邊界**之下**(被截斷的 turn/river 子樹),鎖定假設被 NN 直接抹除 → study 工具回報的剝削/EV 與「鎖定意圖」不符,且 UI 無警示 = 靜默誤導。

- **規定**:NN 邊界之下**不支援**節點鎖定(或需訓練「帶鎖定條件輸入」的 NN);求解/UI 層對「鎖定節點位於截斷邊界之下」給**硬性錯誤或警示**,不得靜默回傳無視鎖定的近似值。

---

### 3.3 訓練資料產線

#### 3.3.1 訓練樣本定義

一個樣本 = **(X_subgame, Y_oop, Y_ip)**：

| 欄位 | 內容 | 維度 | 來源 |
|------|------|------|------|
| X_board | 5 張公共牌 one-hot（未發填 0） | 5×52 = 260 | `SpotConfig.flop/turn/river`，`Card.index()` |
| X_street | 街道 one-hot | 3 | `SpotConfig.initial_state` |
| X_pot_ratio | `pot/(pot+2×stack)` | 1 | `SpotConfig.pot/stack` |
| X_spr | `stack/pot` | 1 | `SpotConfig.pot/stack` |
| X_oop_range | OOP reach 向量 | 1326 | `Range::raw_data()`（`range.rs:644`） |
| X_ip_range | IP reach 向量 | 1326 | `Range::raw_data()` |
| X_position | position one-hot（求解視角 OOP/IP） | 2 | 求解視角 |
| X_rake_rate | rake 比例（無 rake=0） | 1 | `SpotConfig` |
| **合計輸入** | | **2920 f32**（與 §3.1.2 統一;補 H7 缺的 position+rake） | |
| Y_oop | 根節點 OOP per-hand CFV（pot-normalised） | ≤1326 f32 | `game.expected_value_per_hand(0)` → ÷pot |
| Y_ip | 根節點 IP per-hand CFV（pot-normalised） | ≤1326 f32 | `game.expected_value_per_hand(1)` → ÷pot |

> **✅ grounding gate C 已解(M-B0,2026-06-16)—— 不需新 API**:Tier B 訓練樣本來自**子博弈根**(每個訓練 spot = `build_game` 重建並求解的子博弈,root 即該 PBS),`expected_value_per_hand(player)`(`solver.rs:2038`)**已回傳根節點 raw per-hand CFV(籌碼、無偏置,E2 oracle 驗到 6 位小數)** = 標籤所需。**毋需** `expected_values_at_node`:`expected_values_detail`(`:2142`)加 `pot/2+node_amount+bias`+reweight 是 **study UI 顯示**用,訓練逆偏置會踩 M2 量綱坑。turn-deal 邊界的 chance-summed 標籤 = 對各 turn-card 子博弈根 CFV 做 chance-sum(cf 除數+同構,gate B / §3.2.2),為 slab-nn-export 產線一步。

**CFV 提取路徑**（事後 CPU 側，純加性 opt-in）：

```
.slabsol → load_solution_game → game.finalize()
         → game.cache_normalized_weights()
         → game.expected_value_per_hand(player)  ← solver.rs:2038
         → cfv[h] / starting_pot                 ← pot-normalised
```

**cfv_blob() API 的複雜度說明（更正先前版本低估）**：

- `cfvalue_recursive(save=true)` 寫的是平均策略下的 CFV；`finalize()` 後節點 `cfvalues` 已存在，但決策節點（`num_actions × num_hands`）與 chance 節點（`num_hands`）格式不同，blob 序列化需明確區分
- `node.rs` 中無 pot 欄位（只有相對 `amount`），pot-normalised 需逐節點記錄 pot，是額外設計點
- **不是「寫個函式匯出就好」**，涉及多個設計點協調

#### 3.3.2 取樣分佈設計

**A. Board 採樣**

1. Flop：直接用 `enumerate_canonical_flops()`（`lib_build.rs:305-325`）產生 1755 個 canonical flop
2. Turn：每個 canonical flop 隨機抽 12 張 turn（分層策略 vs 均勻隨機對泛化的影響為**待實測 gate**）
3. River：每個 (flop, turn) 對再抽 8 張 river
4. 估計板面覆蓋：1755 × 12 × 8 ≈ **168,480 個 (flop,turn,river) 三元組**

**B. Range 採樣（建議 70/30 混合，比例為設計建議非硬規則）**

- **策略 1（70%）—— 真實 GTO 範圍庫**：preflop-chart 查表工具（Task #58 已完成）。**grounding gate**：需確認其輸出格式可直接生成 `SpotConfig.oop_range/ip_range` 字串
- **策略 2（30%）—— Dirichlet 隨機 reach 向量**：`Dir(α=0.5)` 採樣，過濾衝突 board 牌後正規化。**邊界防護**：最少有效手數閾值 > N（具體數值待定），`build_game` 對有效手數過少的行為需驗證（`protocol.rs:368-388`）

**C. Pot/Stack Grid**

固定 15 組：SPR ∈ {0.5, 1, 2, 4, 8} × pot ∈ {50BB, 100BB, 200BB}

**D. 樣本量估算**

| 目標 | 計算 | 樣本數 |
|------|------|--------|
| Turn subgame net | 1755 × 12 turns × 5 ranges × 15 pots × 6 history | ~950 萬 |
| River subgame net | 1755 × 12 × 8 rivers × 5 ranges × 3 pots | ~250 萬 |

#### 3.3.3 GPU 吞吐估算（全為推算，需實測）

> **grounding gate（關鍵）**：以下數字**必須**跑 `p4_bench_turn_flop_gpu_vs_cpu` 取實測毫秒數後才能作為計畫依據。特別注意：`slab-equity-cuda.md` 記錄的 `4.23×`（turn B128）是「turn-e2 純評估情節」，**非「turn 決策節點含完整 river fanout 展開的子博弈吞吐」**，不可混用。

| 步驟 | 推算時間 | 說明 |
|------|---------|------|
| GPU 解算（turn，200 iters，B128） | **待實測** | turn-e2 ≠ turn 子博弈，先前設計混淆兩場景 |
| CFV 事後提取（CPU，per spot） | **待實測**（估計 100-500ms） | 含 load + finalize + tree walk（非 30ms 的樂觀估計） |
| **總估計** | **暫不給出** | 需實測後更新 |

**緩解方案**：先只解 river-only spot（250 萬，tree walk 最淺），驗證端到端 pipeline 後再擴展 turn。

#### 3.3.4 儲存格式

**分兩層儲存**：

- **層一**（現有格式不動）：`.slabsol`（SLABSOI1）+ `index.json`（LibIndex）
- **層二**（新增）：Python-side exporter 寫 HDF5（`.h5`），框架中立

```
dataset.h5（每份 10,000 samples）：
  /X          shape (N, 2920) dtype float32   # = PBS_INPUT_DIM(H7 統一)
  /Y_oop      shape (N, 1326) dtype float16  + validity_mask
  /Y_ip       shape (N, 1326) dtype float16  + validity_mask
  /pot_scale  shape (N,)      dtype float32   # 反正規化
  /meta/spot_key, flop, pot, stack
```

Y 向量以 float16 存（精度 ~1e-3）；大動態範圍 spot 加存 pot_scale 做 per-sample block-float（仿 `compress.rs:52-91`）。

**Train/Val 切分（按 flop 切）**：隨機選 1755 canonical flop 中的 10%（~175 flop）完整保留為 val，避免 data leakage。

#### 3.3.5 bunching 訓練分佈問題（high severity）

若訓練資料全是 non-bunching 的 uniform 牌庫 spot，CFVnet 對 bunching 場景（6-max 翻後）的 CFV 估計是有偏的。**grounding gate M-B3**：需讀 `slab-bunching` crate 公開 API，確認被淨化分佈能否直接作為 CFVnet 輸入；相比 non-bunching，估算額外訓練成本倍數。首個 PoC 可先只做非 bunching 場景，再擴展。

---

### 3.4 訓練/推論框架選型

#### 3.4.1 主路線

- **訓練端**：Python + PyTorch（離線，維護者端）
- **推論端**：ONNX Runtime Rust crate (`ort`) + CUDA EP / CPU EP fallback
- **隔離**：新增 `slab-cfvnet-infer` crate，feature flag `cfvnet` 預設 off

#### 3.4.2 訓練端選型

| 候選 | 結論 |
|------|------|
| Python + PyTorch | **採用**：DeepStack/ReBeL 訓練實作參考、DataLoader/TensorBoard 生態完整 |
| Rust candle | 否決：訓練生態不成熟，無 DDP/DataLoader 等效；grounding gate A4：屆時查 crates.io changelog 重評 |
| Rust burn | 否決：cuDNN 算子覆蓋不完整，工程成熟度風險高 |

訓練是「重、一次性、維護者端做，分發成品」（`README.md:68`）。

#### 3.4.3 推論端選型

| 候選 | 結論 |
|------|------|
| `ort`（ONNX Runtime Rust） | **採用**：Apache-2.0；支援 CUDA EP + CPU EP fallback；batch inference API 符合 CFR boundary call 需求 |
| `tract`（純 CPU Rust） | 否決為主路線：不支援 CUDA EP |
| LibTorch FFI | 否決：體積龐大（~2GB CUDA 版），Windows DLL 部署複雜 |
| TensorRT | 否決：閉源 + 需在目標機器重編 engine，不適合消費級分發 |
| Python 推論子進程 | 否決：IPC 延遲在 CFR 高頻 boundary call 不可接受 |

#### 3.4.4 推論延遲預算（部分為待實測）

- CFVnet 架構：7 層 MLP（**grounding gate D**：需讀 arXiv 1701.01724 確認精確層數/寬度/activation）
- batch size：DDLS lookahead 邊界節點數需實測（**grounding gate C2**）
- **目標**：batch inference < 5ms（CUDA EP），CPU EP < 50ms（**待實測 gate**）
- **注意**：若 turn boundary N=100，CPU EP 50ms × 多次重解 = 可能累積秒級以上，需量化「lookahead 迭代數 × 推論次數/迭代」

**關鍵設計要求**：CFVnet 推論必須 batched（一次 `Session::run([batch, feature_dim])`），不可 N 次單個呼叫。

#### 3.4.5 CUDA EP 與 CPU EP 分發

```
有 GPU 用戶：ort + CUDA EP → ONNX Runtime 自動用 cuDNN 加速
無 GPU 用戶：ort + CPU EP  → 同一 .onnx 檔，純 CPU 運行
```

編譯時區分：`feature = ["cfvnet-gpu-ep"]` vs 預設 CPU EP only。Windows 下 CUDA EP 需要 `onnxruntime_providers_cuda.dll` 與執行檔同目錄。

**grounding gate B2（must_fix）**：需實際 `cargo add ort --features cuda` 在 Windows + CUDA 13.1 + sm_120 環境測試 CUDA EP 可用性，承諾前不可宣稱支援。

#### 3.4.6 授權分析

| 元件 | 授權 | AGPL 傳染 |
|------|------|---------|
| `ort` crate | Apache-2.0 | 無 |
| ONNX Runtime | MIT | 無 |
| PyTorch（訓練端） | BSD-3 | 無 |
| `.onnx` 模型權重 | 數值資料 | **法律灰區**：部分法律意見認為可被視為 AGPL 著作衍生品 |
| NVIDIA cuDNN | NVIDIA 專有 | 若對外分發二進位需確認再分發條款（**grounding gate F2**） |

**重要**：決策摘要 D4「純自用不分發」假設在「對外分發 .onnx」時被打破，會觸發 AGPL §13 網路使用條款。如計劃對外分發，需在設計前期取得法律意見，不能事後補救。

#### 3.4.7 訓練版本管理（must_fix 補充）

設計需明確：

1. 模型版本更新觸發條件（PBS 編碼變化、規則調整等）
2. 長期維護成本估算
3. `.onnx` 版本鎖定與 `slab-cfvnet-infer` 的版本對應方案

#### 3.4.8 推論決定性 × study UI 可重現性（重審 H8，原 draft-0.1 完全缺漏）

現有引擎是 **study 工具**(`slab serve` / `slab-ui`),其價值建立在「同一個 spot 每次打開給**相同**數字」—— Tier A+ 全鏈刻意維持決定性(`solver.rs` 的加總在 join 後序列做、`compute_exploitability`/`expected_value_per_hand` 走 f64 序列加總,逐位元穩定)。Tier B 引入 NN 推論後,這個產品級保證會被打破:

- **非決定性來源**:ONNX Runtime **CUDA EP** 的 cuDNN 演算法選擇、TF32、原子加總,會讓「相同輸入」在不同次執行 / 不同 GPU 上產生不同 CFV → DDLS 重解結果跟著飄 → **study UI reload 同一手會看到不同策略/EV**;TB-2/TB-3 這類容差 gate 也會 **flaky**(同 checkpoint 不同次跑落在容差兩側)。
- **規定(must_fix,M-B1 驗收項)**:
  1. **study 模式強制決定性推論** —— **首選鎖 CPU EP**(`tract` 純 Rust 或 ort CPU EP,確定性 by construction);CUDA EP 路徑的「鎖 deterministic cuDNN + 關 TF32」**API 名稱未經核實**(draft-0.4 Haiku 查證:`.with_tf32` / `.with_conv_algorithm_search` / `.with_skip_layer_norm_strict_mode` 在 ort 2.x Rust 查無,僅存於底層 C++)→ 走 CUDA EP 決定性前須先查實 ort 2.x 真實 API,否則一律退回 CPU EP;
  2. 對同一 `(spot, model_hash)` **快取 DDLS 解**,UI reload 走快取不重算;
  3. **TB-2/TB-3 gate 綁定固定 EP + 固定 seed + 固定 model checkpoint**,並把「可重現性」本身列為 M-B1 驗收項(非事後實作細節)。
- **caveat**:決定性 CPU EP 比 CUDA EP 慢,study 互動延遲與 §3.4.4 的延遲預算需一併量(grounding gate B2/C2)。

---

### 3.5 整合架構與正確性紀律

#### 3.5.1 新 Crate 佈局

> **draft-0.3 重新設計(重審 H1/M9)**:原 draft-0.1 把 DDLS 求解器放在獨立 crate `slab-resolve`,但它需呼叫 slab-cfr 私有的 `solve_recursive` 輔助 / `EvalData` / `Scratch` / `evaluate_terminal`(`lib.rs` 不 re-export)→ 跨 crate 不可行。**改:DDLS 求解器 = slab-cfr 內的 feature-gate 模組 `ddls`(feature `tier-b`),不再有 `slab-resolve` crate。**

| 元件 | 職責 | 形態 / 依賴 |
|-------|------|------|
| `slab-nn`(新 crate) | `CfvNet` trait + `MockCfvNet` + `PbsFeature`/`DdlsConfig` 型別 | 新 crate,**僅依賴 `slab-core`**(純型別/trait,無 CUDA、無 slab-cfr) |
| `slab-cfr::ddls`(新模組) | DDLS 求解器(`ddls_recursive`/`cfvnet_boundary`/`is_truncation_boundary`)+ `cfv_blob()` | **slab-cfr 內 `#[cfg(feature="tier-b")]` 模組**;feature `tier-b = ["dep:slab-nn"]`;可存取私有遞迴輔助 → H1 解決 |
| `slab-nn-export`(新 crate) | 訓練資料產線:solved subgame root → CFV 提取 + PBS 向量化 → 落盤 | **✅ 已建(M-B1)**。**實作較設計初稿更省**:依賴 `slab-core`/`slab-cfr`/`slab-nn`/`slab-tree`,**CPU in-process solve**(非讀 `.slabsol`;核心 `extract_training_pair(&mut SlabGame)`)、輸出 **flat LE-f32 `.bin` + JSON manifest**(非 `.h5`,避 libhdf5 系統依賴)。**仍不連結 GPU**(不開 `gpu` feature → `slab-equity-cuda`/`solve_gpu_blob` 不編入 → **M9 CUDA 傳染仍解決**);**不在 default-members**。 |

**依賴圖增量**(既有 9 crate 與其 oracle 路徑全不變):

```
slab-core（不變）
  ├── [既有 9 crate,全不變;oracle-locked]
  ├── slab-cfr  ── 新增 #[cfg(feature="tier-b")] mod ddls(依賴 slab-nn)
  ├── [NEW crate] slab-nn         （只依賴 slab-core;純 trait/型別）
  └── [NEW crate] slab-nn-export  （已建 M-B1:依賴 slab-core/slab-cfr〔CPU solve〕/slab-nn/slab-tree;無 GPU 連結）
```

**鐵律**:`slab-equity`、`slab-equity-cuda`、以及 slab-cfr 的**既有(非 `ddls`)模組** **不依賴**任何 Tier B 元件;`tier-b` feature off 時 `ddls` 不編入。CUDA 只在訓練資料產線的**離線 GPU 解庫階段**(既有 `build-flop-lib --gpu`)出現,`slab-nn-export` 本身只讀產出的 `.slabsol`。

#### 3.5.2 隔離三層機制

**層 1 — Cargo feature 隔離（編譯時）**

> **draft-0.3 更正(重審 default-members 駁回項)**:真實 `solver-lab/Cargo.toml` **目前沒有 `default-members`** 欄位 → bare `cargo build`/`--workspace` 會編 members 全部。新增 Tier B crate 時**必須同時新增 `default-members`**(圈定既有 9 crate),否則 workspace-wide CI/clippy 會開始編 Tier B(含可能的 CUDA)。這是「**新增一個現況不存在的欄位**」,非沿用既有。

```toml
# Cargo.toml —— 新增 default-members(目前無此欄位)+ 兩個 Tier B crate 進 members
[workspace]
members = [
    # ... 既有 9 個 crate ...
    "crates/slab-nn", "crates/slab-nn-export",   # 注意:無 slab-resolve(DDLS 改 slab-cfr 內模組)
]
default-members = [   # ← 新增:把 bare cargo / --workspace 的預設集圈回既有 9 crate
    "crates/slab-core", "crates/slab-eval", "crates/slab-tree",
    "crates/slab-bunching", "crates/slab-equity", "crates/slab-equity-cuda",
    "crates/slab-cfr", "crates/slab-cli", "crates/slab-ui",
]
# slab-cfr 新增 feature: tier-b = ["dep:slab-nn"](預設 off → ddls 模組不編入)
```

Tier A+ 的 CI oracle gate(`cargo test -p slab-cfr --features gpu`)**不含** `--features tier-b`。**CI 守門(must_fix)**:加一條斷言「Tier B crate 不在 `default-members`、bare `cargo build` 不編 `slab-nn-export`」,防漏設 `default-members` 致傳染。

**層 2 — 型別合約隔離（`CfvNet` trait）**

```rust
// slab-nn/src/lib.rs（設計草稿）
pub trait CfvNet: Send + Sync {
    fn infer(&self, pbs: &PbsFeature) -> [Vec<f32>; 2];
}

pub struct MockCfvNet { pub pot: f32 }
impl CfvNet for MockCfvNet {
    fn infer(&self, pbs: &PbsFeature) -> [Vec<f32>; 2] {
        let n = pbs.range_oop.len();
        let m = pbs.range_ip.len();
        [vec![self.pot * 0.5; n], vec![-self.pot * 0.5; m]]
    }
}
```

`CfvNet` 為 `Send + Sync`（無 `&mut self`）→ rayon 平行安全（**但**：此僅 Rust 型別保證，GPU FFI 全局狀態仍需 grounding gate 驗證）

**層 3 — `ddls` 模組不呼叫 oracle-locked 求解入口**

`slab-cfr::ddls` 模組禁止呼叫:`SlabGame::solve_iteration`(`solver.rs:1222`)/`run_iterations`(`:1277`)/`GpuRiverSolver::run_persistent_wave`。

> **draft-0.3 更正(重審 M6)**:原設計稱可用 `SolveApi` trait 或 sealed trait 做**型別強制**——**不成立**。`solve_iteration`/`run_iterations` 是 `SlabGame` 的 **inherent `pub` 方法**(非 trait 方法);只要 `ddls` 拿到 `&mut SlabGame`(建樹/解邊界以上節點必然要拿)就能直接呼叫,新增不含該方法的 trait 擋不住、sealed 也只能封 trait 方法。真正型別強制須把這些方法改 `pub(crate)`(=動 oracle-locked 的 `SlabGame` 介面、需重評)。
>
> **採用**:此隔離降級為**代碼約定 + clippy `disallowed-methods` lint**(deny list 含上述三入口)+ CI 把關;不宣稱型別強制。`ddls` 走自己的 `ddls_recursive`,本就不需要那些入口。

#### 3.5.3 Tier B 替換接點（程式碼錨點，設計描述非實作指令）

**接點 ①**：`solver.rs:593-595`（`is_terminal` 判斷）對應的邏輯位置。Tier B **不修改** `solve_recursive`，改在 `slab-cfr::ddls`(feature-gate 模組)的 `ddls_recursive` 中走完全獨立、自我遞迴的函式路徑(見 §3.2.2)。

**接點 ②**：`solver.rs:2038`（`expected_value_per_hand`），訓練標籤提取。

#### 3.5.4 Tier B 正確性驗收 Gate 體系

**逐位元一致 gate 不適用於 Tier B**；改用四層漸進式：

| Gate | 工具 | 指標 | 容差 | CI 標籤 |
|------|------|------|------|---------|
| TB-1 mock smoke | `slab-cfr::ddls`(tier-b)+ `MockCfvNet` | 不 panic、維度正確、`truncate=false` 時與 `solve_recursive` 逐位元相等 | 無 / 位元 | `#[test]`(feature tier-b),fast CI 跑 |
| TB-2 exploitability | 與 Tier A+ 同 spot 比較 | `compute_exploitability()` | < 2% pot | `#[ignore]`，需 NN checkpoint |
| TB-3 local BR gap | 特定 turn 子博弈隔離 | `abs(EV_tierA − EV_tierB) / pot` | < 3% pot per-node | `#[ignore]`，需 NN checkpoint |
| TB-4 H2H | Tier B 策略 vs Tier A+ oracle | H2H EV delta | < 5% pot | `#[ignore]`，release gate |

**exploitability 計算的特殊性（verifier concern）**：`compute_exploitability` 使用 `best_cfv_recursive`（`solver.rs:858`），該函式假設終端是確定性的。Tier B 以 NN 邊界值取代終端評估時，exploitability 的計算邏輯本身需適配近似邊界值。gate TB-2 的數值公式需在 M-B2 動工前明確定義（**must_fix**）。

---

### 3.6 範圍切割、里程碑排序與誠實風險評估

#### 3.6.1 最小可行垂直切片（MVP）

**MVP = HU river-then-turn CFVnet 全鏈打通**。

- river 是最淺子博弈，oracle gate 最嚴，ground-truth 品質最高
- turn DDLS 是最直接的 splice 接點
- 全鏈打通後,**擴 flop = 工程規模問題**(同架構、更多街/節點)

> **draft-0.3 更正(重審 H9)**:**擴多人 ≠ 規模問題,是開放研究問題**。原 draft-0.1 把 flop 與多人並列為「只是規模問題」會造成可行性錯覺。多人的真障礙:CFVnet 的 PBS 輸入是 per-hand reach(`r_oop`/`r_ip` 兩個 1326 向量),>2 人時**聯合 reach 無法乾淨分解**為各家獨立向量(`slab-bunching` 只暴露聯合機率查詢即證);這不是把樣本量乘大能解的,且多人無 CFR 收斂保證(見 M-B4)。MVP 敘事不得把兩者並列。

#### 3.6.2 五個里程碑

```
M-B0（訓練資料產線補缺口）
  └─→ M-B1（River CFVnet PoC）── go/no-go 關卡
        └─→ M-B2（Turn DDLS Splice 驗收）
              └─→ M-B3（Flop DDLS + Bunching PBS）
                    └─→ M-B4（多人 6-max，研究級，時程不可預測）

Tier A+（精確 HU）在所有里程碑中持續平行獨立可用，無相依。
```

**M-B0：訓練資料產線補缺口**

目標：不修改任何現有 oracle-locked 路徑，補齊訓練資料產線六個缺口：

1. `cfv_blob()` 序列化 API（需定義：取哪個 CFV、格式、pot-normalised scale 基準）
2. PBS 標準化編碼器（board + range + pot/stack + street 打包成固定維度向量）
3. Reach-weight 多樣化採樣（confirm `new_batched_spots` 同結構限制，異質批次是否可行）
4. `.slabsol → .npy/.h5` exporter
5. GTO preflop-chart API 輸出格式確認
6. 訓練樣本 sanity check（100 個樣本 → CFVnet forward pass 可訓練、Y 值域合理）

驗收：對 100 個 river-initial spot 產出 `(X_spot, y_cfv_oop, y_cfv_ip)` 配對；驗證 `y_cfv_oop` 與 `game.expected_value_per_hand(0)` 逐元素差 < 1e-3。

**M-B1：River CFVnet PoC（研究關卡 / go/no-go 點）**

目標：訓練最小可行 river CFVnet，驗證擬合品質。

關鍵工作：

1. 網路規模：參考 DeepStack（**grounding gate D**：需讀 arXiv 1701.01724 確認精確層數/寬度/activation）
2. PyTorch 訓練 → `torch.onnx.export` → `.onnx` 分發
3. `slab-cfvnet-infer` crate：ONNX Runtime C API 封裝，`Arc<Model>` + 無 `&mut self`
4. 實測 RTX 5070 Ti batch=64 forward pass 延遲

驗收(**2026-06-16 裁決:改 exploitability-based,非裸 RMSE**):
- **主 go/no-go = TB-2(尺度無關)**:把訓練好的 CFVnet 邊界值 splice 進 river DDLS 解,量結果策略對精確 Tier A+ 解的**可剝削度 / local-BR gap ≤ 2% pot**。直接量「夠不夠好」,不受標籤尺度影響。
- **裸 RMSE 降為訓練進度信號**:用**相對 RMSE**(RMSE ÷ 標籤 std,held-out 1000 spot),非絕對 0.5% pot。
- **理由(M-B1 實證 2026-06-16)**:首份訓練集(`data/river_train`,10000 樣本)量測發現 `expected_value_per_hand` **已 ÷num_combinations** → per-hand CFV÷pot 量級僅 **~±0.01 pot**,使原訂「RMSE≤0.5% pot=0.005」門檻與標籤同量級 → 預測≈0 即達標 → **失效**(即 §M10)。

**若 M-B1 未達標(spliced DDLS 可剝削度過高),暫停 Tier B,回歸 Tier A+ 維運,重評網路架構/CFV 正規化後才繼續。**

**M-B2：Turn DDLS Splice 驗收**

目標：插入 opt-in depth_limit 守衛，turn 決策節點的 river 子樹展開替換為 river CFVnet 呼叫。

驗收：20 個 turn-initial HU spot，`abs(EV_tierB − EV_tierA_oracle)` ≤ 1% pot；既有 20 CPU + 6 GPU oracle gate 全數 green（逐位元不變）。

**M-B3：Flop DDLS + Bunching PBS（難度跳升）**

grounding gate M-B3：需讀 `slab-bunching` crate 全 API，確認被淨化分佈能否直接作為 CFVnet 輸入。bunching 訓練成本倍數估算必須在啟動此里程碑前完成。

驗收：10 個 flop-initial HU spot（含 bunching 開啟），splice 近似 EV 誤差 ≤ 2% pot。

**M-B4：多人擴張 6-max（研究級）**

**grounding gate M-B4（must_fix）**：arXiv 2007.13544（ReBeL）的多人擴張章節收斂保證範圍需確認。若無完整收斂保證，M-B4 明示為**研究級、時程不可預測**，不列入工程計畫。

#### 3.6.3 誠實工程量級評估

| 里程碑 | 樂觀 | 悲觀 | 主要卡關點 |
|--------|------|------|-----------|
| M-B0 | 2 週 | 4 週 | cfv_blob layout + exporter 整合 |
| M-B1 | 4 週 | 8 週 | CFVnet 擬合品質（若不達標需重設計） |
| M-B2 | 3 週 | 6 週 | Rust borrowing + Arc<Model> + exploitability gate 定義 |
| M-B3 | 8 週 | 16 週 | bunching PBS 編碼 + 訓練成本爆炸風險 |
| M-B4 | 不可預測 | 12+ 個月 | 多人研究問題，無先例可直接套用 |
| **合計** | **~6 個月** | **18+ 個月** | M-B1 是最大 go/no-go 點 |

---

## 4. 隔離與正確性紀律（專節）

### 絕對禁止（Oracle Gate 保護邊界）

以下檔案/函式屬於 **oracle-locked**，Tier B 任何路徑**不得**以任何形式修改（行號已逐一核對為真）：

| 禁止觸碰 | 位置 | 理由 |
|---------|------|------|
| `evaluate_terminal` | `solver.rs:379` | 20 CPU oracle gate 核心 |
| `solve_recursive` | `solver.rs:582` | 逐位元一致基礎 |
| `best_cfv_recursive` | `solver.rs:858` | BR 計算基礎 |
| `cfvalue_recursive` | `solver.rs:1042` | 全部現有 save 路徑 |
| `river_cfr.cu` 所有已鎖定函式 | `slab-equity-cuda/src/` | 6 GPU oracle gate 核心，最鎖，僅可加性修改 |
| `solve_gpu_blob` / `GpuRiverSolver` | `gpu_export.rs:335` | GPU oracle gate |

### Tier B 是獨立 opt-in，不是現有路徑的分支

- Tier B 功能在**兩個新 crate（`slab-nn`、`slab-nn-export`）+ `slab-cfr` 內 `ddls` feature 模組**中實作（draft-0.3 H1 已移除 `slab-resolve`：DDLS 求解器無法跨 crate 呼叫 slab-cfr 私有項，故置於 slab-cfr 內 feature-gate 模組；見 §3.5.1）
- `slab-cfr` 不引入任何 NN 依賴、不修改任何現有函式簽名
- 整合測試：`DdlsConfig { truncate_at_turn: false, truncate_at_river: false }` 時，`solve_recursive_ddls` 輸出與 `solve_recursive` 輸出 `to_bits()` **位元相等**

### CUDA 傳染控制

| 關注點 | 控制手段 |
|-------|---------|
| `slab-resolve` 依賴 `slab-cfr` 觸發 `gpu` feature | `slab-resolve` 的 `tier-b-gpu` feature 獨立命名，不觸發 `slab-equity-cuda` |
| `river_cfr.cu` oracle 函式被 Tier B 呼叫 | `slab-resolve` 只 import `slab-cfr` 公開型別，不呼叫 `solve_gpu_blob` / `GpuRiverSolver` |
| `slab-nn-export` 用 GPU 解出解作訓練標籤 | 允許呼叫 `solve_gpu_blob` 作訓練資料產線（讀取標籤，非修改路徑） |

---

## 5. Grounding Gate 總清單（動工前必做）

以下每條 gate 必須在對應工作開始前完成，未完成者在設計書中標為「待實測 gate」不得以確定句陳述。

| Gate ID | 需做什麼 | 影響的設計決策 | 相關里程碑 |
|---------|---------|--------------|---------|
| **A** | 讀 `game.rs:114-239` 全部 `isomorphism_swap_internal` 邏輯，確認 `1326 → canonical_id` bijection 的 pub API 是否需要新建；量測代表性 spot 的 canonical combo 數量分佈 | NN 實際輸入維度（pad 到 1326 vs 動態）| M-B0 前 |
| **B** | 讀 `solver.rs:1195-1197`（`save_cfvalues_ip`），確認 chance 節點截斷後 `cfvalues_ip` 語義是否仍正確，需否額外處理 | `cfvalue_recursive_ddls` 截斷分支設計 | M-B0 前 |
| **C** | ✅ **已解**:訓練標籤取自子博弈根,`expected_value_per_hand`(`:2038`)回根 raw CFV(E2 驗證)即足 → **不需** `expected_values_at_node`;`expected_values_detail`(`:2142`)含偏置僅 UI 用 | 標籤 = 根 CFV ÷pot,毋需新 API | ✅ 完成 |
| **D** | 讀 arXiv 1701.01724 §3.1（DeepStack PBS 精確 I/O 維度、zero-sum 投影確切形式）與 arXiv 2007.13544 §2（ReBeL reach-weight 採樣分佈）| PBS 向量格式、zero-sum 投影公式、rake>0 修正方案 | M-B0 前 |
| **E** | 對既有解庫計算 `expected_value_per_hand / pot` 的 P5/P25/P50/P75/P95/max，確認值域假設 | 輸出層激活函式（tanh vs 線性）| M-B1 前 |
| **F** | 對具體 spot（BTN vs BB 對稱、非對稱、多花色混合）跑 `CardConfig::isomorphism`，統計 canonical turn/river 牌數分佈 | board 輸入 padding 策略 | M-B0 前 |
| **G** | 實機跑 `build-flop-lib --gpu --iters 200`，量測：(1) 每 spot GPU 毫秒數（turn-initial，非 turn-e2）；(2) CFV 事後提取每 spot CPU 毫秒數；(3) 估算覆蓋 1755 × N reach-samples 的 GPU-hours | 生產時間規劃可行性 | M-B0 後 |
| **B2** | `cargo add ort --features cuda` 在 Windows + CUDA 13.1 + sm_120 環境測試 CUDA EP 實際可用性 | 推論端框架確認 | M-B1 前 |
| **C2** | 量測 DDLS turn lookahead 的邊界節點數（典型 HU SB vs BB 配置）| batch size 設計、推論延遲預算 | M-B1 前 |
| **F2** | 確認 NVIDIA cuDNN 再分發授權（僅在計劃對外分發二進位時必做）| 分發方案合規性 | 分發前 |
| **M-B3** | 讀 `slab-bunching` crate 全 API，確認被淨化分佈能否直接作為 CFVnet range 輸入；估算額外訓練成本倍數 | M-B3 可行性 | M-B2 完成後 |
| **M-B4** | 讀 arXiv 2007.13544 多人擴張章節，確認收斂保證邊界；查 github.com/facebookresearch/rebel 開源程度（注意：ReBeL 是多遊戲框架，非 hold'em 完整實作） | M-B4 是否為工程或研究級 | M-B3 完成後 |

---

## 6. 誠實風險與工程量級聲明

### 高嚴重性風險

| 風險 | 說明 | 緩解 |
|------|------|------|
| **CFVnet 擬合品質不確定** | NN 是否能在合理規模下擬合 per-hand CFV 高頻訊號，需 M-B1 PoC 驗證才知道 | M-B1 設為 go/no-go 關卡，失敗則暫停整條路線 |
| **訓練資料量與算力** | GTO Wizard AI 宣稱「數十億手」訓練規模（**此數字無公開來源，屬業界傳聞**）；home RTX 5070 Ti 是否足夠，需 grounding gate G 實測後才能評估 | 先做 river-only PoC 縮小規模，確認架構可行性再擴展 |
| **cfv_blob() 缺口複雜度被低估** | 不是「寫個函式匯出就好」——涉及決策/chance 節點格式差異、pot 欄位缺失、pot-normalised scale 多個設計點 | M-B0 專節處理，動工前先讀相關原始碼（gate B/C） |
| **oracle gate 隔離紀律** | `slab-resolve` 依賴 `slab-cfr` 型別，若誤呼叫 `solve_iteration` 則污染；代碼約定非型別系統強制 | 設計 sealed trait 或 `SolveApi` 做型別層級強制（must_fix M2） |
| **bunching 訓練分佈偏移** | non-bunching 訓練集對 6-max 場景泛化無保證；被淨化分佈的 oversampling 成本未知 | M-B3 前先完成 grounding gate M-B3 評估 |
| **AGPL 授權灰區** | 對外分發 `.onnx` 模型可能觸發 AGPL §13；`.onnx` 是否為衍生作品在法律上有爭議 | 對外分發前取得法律意見；目前「純自用」（D4）不觸發 |

### 中嚴重性風險

| 風險 | 說明 |
|------|------|
| DeepStack PBS 精確 I/O 格式 | arXiv 1701.01724 的 value net 輸入**不一定**是 `[OOP_range(1326), IP_range(1326), board, pot]` 的直接拼接，原論文的特徵維度與編碼方式需實際查閱，不可從訓練數據推測 |
| rayon × CFVnet FFI 線程安全 | `Arc<dyn CfvNet>` 的 Rust 型別保證不足以覆蓋 GPU FFI 全局狀態；需 grounding gate C2 實驗確認 ONNX Runtime 在 `par_chunks_mut` 下的行為 |
| 記憶體節省實際值 | 「O(全樹) → O(flop 層)」的估算忽略 flop 層本身複雜度（flop 下注樹分支因素大、雙方各 1326 手）；需 grounding gate G 實測 flop-only VRAM 佔用 |
| `new_batched_spots` 同結構限制 | 異質批次（不同 board）的訓練資料生成目前標記為 P3 未實作；若不可行，逐 spot 串列解算的吞吐損失未量化 |
| ort crate API 穩定性 | `ort` 為 **2.x（rc 階段）**，可能有 breaking change；且確定性/精度控制方法名**未經核實**（見 §3.4.8、上方 draft-0.4 文獻核實）→ 鎖定版本 pin + 實作前查實 API + 以 CPU EP 為決定性 fallback |

### 工程量誠實聲明

- 這是**數月研究 track**，不是單一 feature
- M-B1 CFVnet 擬合品質是整條路線的關鍵 go/no-go 點
- 若 M-B1 失敗(**spliced DDLS 可剝削度過高**;2026-06-16 裁決改 exploitability-based go/no-go,非裸 RMSE —— 見 §6 M-B1 驗收與 §M10),設計書整體需重新評估,不應強行推進 M-B2
- 多人擴張（M-B4）在收斂保證未確認前，定性為研究級問題，時程不可預測
- 所有標有「待實測 gate」的數字（延遲、吞吐、記憶體節省）在 grounding gate 完成前屬推算，不得作為計畫依據

---

## 7. 優點整合矩陣（draft-0.4 新增：哪些可疊、哪些須二選一）

回應「能否集優點於一身」：可以 —— 但只對「不改 CFR 數值」的那半邊。下表把通過核實的優化分成**可疊加**與**強迫選擇**。

### 7.1 可疊加（互不衝突，建議全收）

| 優化 | 出處（已核實） | 整入 | 風險 |
|------|----------------|------|------|
| DDLS 街道邊界截斷 | DeepStack 1701.01724 | §1.5 / §3.2 核心 | 記憶體主收益 |
| 逐街 bootstrapped CFVnet 訓練 | Supremus 2007.10442 / SoG 2112.03178 | §3.3 | 訓練半邊 |
| DEVN：預測 EV 非 CFV | Wołosiuk et al. AAAI 2023 | §3.1.3 | 低，改 loss target |
| ReBeL 網路體 6×1536 GeLU+LayerNorm | 2007.13544 | §3.1（網路體定型） | 低 |
| 零和投影層 | DeepStack 1701.01724 | §3.1.4（已在） | 低 |
| 花色同構 + S3 3-cycle gate | Waugh 2013 / postflop-solver bug | §3.1.5 + 新 gate | 低，純防呆 |
| GGSE gadget 精煉 | 2601.17131（成本/條件已修正） | §3.2.6 | 中，額外迭代 |
| 決定性推論（CPU EP 優先） | §3.4.8（ort CUDA API 待查實） | §3.4.8 | 低 |

### 7.2 強迫選擇（逐軸挑一，不能全要）

| 軸 | 選項 A | 選項 B | 建議 | 為何不能兼得 |
|---|---|---|---|---|
| net 拓樸 | 逐街 net | 單一街道條件 net | **逐街（river+turn）** | bootstrapping 次序清晰 vs 單模型避免跨街干擾，二者擇一 |
| 深度限制 | **NextStreet** | River | **NextStreet**（對準 16GB） | §1.5 兩工作點，記憶體/精度取捨相反 |
| 折扣排程 | DCFR+ 靜態（oracle 鎖定） | HS-DCFR/DDCFR 學習式 | 視需要**另開 feature 路徑** | 學習式改 CFR 數值 → 破 bit-identical，**不可 additive 疊在鎖定 oracle 上** |
| 樹管理 | 固定邊界 DDLS | GT-CFR 動態長樹（SoG） | **DDLS** | GT-CFR 是樹管理重寫，與固定截斷不相容 |
| 取樣 | full-tree DCFR+ | MCCFR 外取樣 | **full-tree** | MCCFR 破 oracle 且收斂更差 |
| net 輸出 | 預測 EV（DEVN） | 預測 CFV | **預測 EV** | 二擇一的輸出參數化 |

### 7.3 鐵律：改數值的優化不能疊在鎖定 oracle 上

任何會改變 CFR 累積/更新數值的優化（HS-DCFR、PDCFR+、DDCFR、RBP 的剪枝時序、MCCFR）**都不能 additive 疊在 bit-identical oracle 路徑上**。它們只能以「**另開 `tier-b` 內的版本化 feature 路徑 + 自己的等價性測試**」並存，絕不修改 20 CPU + 6 GPU 鎖定 gate 所保護的 no-lock 路徑。這條與 §4「絕對禁止」一致。

### 7.4 建議的統一設計（一句話）

**DDLS@NextStreet + 逐街 bootstrapped CFVnet（river→turn）+ DEVN 預測-EV 輸出 + ReBeL 網路體 + 零和投影 + GGSE（resolving+blueprint 先驗）gadget + CPU-EP 決定性推論**；記憶體優化群（RBP/int16/fp16）保留給未來 `depth_limit=River` 模式。此組合下 16GB 富餘，且把 §7.1 可疊項全收。HS-DCFR/DDCFR 若要採，另開版本化路徑驗證，不動鎖定 oracle。

---

*本文件為唯讀設計，不包含任何實作程式碼。所有 file:line 錨點指向既有程式碼，不代表任何檔案已被修改。*
