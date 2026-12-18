# slab-equity — 終端 equity(CPU 純函式)

> 上層導覽:[../../codemap.md](../../codemap.md) | 計畫:[改造計畫/M1.md(D)](../../改造計畫/M1.md)、[M2.md](../../改造計畫/M2.md) | 設計:[Phase1-架構設計書.md §5](../../Phase1-架構設計書.md)
> 狀態:✅ **M1-D 完成**(river 無 rake 的 fold + showdown)+ ✅ **M2-C 完成**(bunching 終端 `inner_product`/`inner_product_cond` + `evaluate_{fold,showdown}_bunching`)。GPU kernel=slab-equity-cuda(M3,對照本 CPU 參考)。

---

## 架構

**職責**:算終端/showdown 節點每手 hero 的反事實值(CFV)= `Σ_villain reach(villain) × equity(hero, villain)`。這是 CFR 終端的數值核心,也是架構書 §5「該 offload 給 GPU 的唯一熱點」的 CPU 參考(M3 GPU kernel 將逐值對照它)。

**設計要點**:
- **data-only 純函式(N-M5 鐵律)**:函式**只吃切片/純量、不吃 `&SlabGame`** → `slab-equity` 僅依賴 `slab-core`、**不依賴 `slab-cfr` 也不依賴 `slab-equity-cuda`**,避免循環依賴與 CUDA 傳染(R4-H1)。由 `slab-cfr::SlabGame::evaluate` 抽欄位後呼叫;GPU/CPU 後端切換也在 slab-cfr 端(M3-D)。
- **near-verbatim port** from oracle `game/evaluation.rs:41-151`(無 rake 路徑);安全版以索引取代 `get_unchecked`。Bunching 內積於 2026-12-18 改為安全固定陣列分塊。
- **去牌包含-排除 + H4 前處理**:先一次掃描對手 cfreach 建 `cfreach_sum` 與各牌阻擋量 `cfreach_minus[64]（僅前 52 槽對應實際牌）`,再逐 hero hand 取 `cfreach_sum − cfreach_minus[c1] − cfreach_minus[c2]`(+ 同手修正)→ **O(N) 而非 O(N²)**。
- **CPU 非 bunching 終端第四輪（2026-12-18）**：Fold 與 showdown 的 blocker 陣列補齊為 64 槽，以 `card.index() & 63` 消除重複邊界檢查（Card 合法索引 0..51），並無條件累加零到達率，去除資料相依分支。原有 f64 累加順序、包含排除、strict weaker/stronger 雙趟掃描、f32 結果保持不變；無新增 unsafe、board cache 或 GPU 改動。全迭代 A/B：Turn 4.451→3.644 s，Flop 7.255→6.974 s，寬範圍 Flop 100 iterations 2.698→2.313 s（各三次中位數，12 threads、native release，完整根查詢結果相同）。預整理手牌與零 reach 提前返回未帶來收益，已撤回。Generic release 單次 Turn 5.747→4.852 s（參考開源 3.475 s），Flop 7.883→7.983 s（參考開源 6.363 s）；自研查詢範圍不同，僅供差距方向參考。
- **showdown 2-pass**:雙方按強度升冪排序(含首尾哨兵);forward pass 收「嚴格較弱對手」算贏額、reverse pass 收「嚴格較強對手」算輸額;哨兵界定指標掃描邊界(R7-ALGO-4 同手索引指向對手陣列空間)。
- **bunching 終端(M2-C)**:`inner_product`(Σ src1·src2,chunk-8 f64 累加 → 對齊 oracle 浮點序)、`inner_product_cond`(Σ src1·src2·z,z 由 `cond[i]`〔對手強度〕與純量 `threshold`〔英雄該手強度〕比較:`<`→less〔win〕/`>`→greater〔lose〕/`==`→equal〔tie〕;逐字 sliceop.rs:179-237)。`evaluate_fold_bunching`(每手 `payoff·inner_product(cfreach, arena_slice)`)、`evaluate_showdown_bunching`(每手 `inner_product_cond(...)`)以 **arena offset 模型**取代 M1 的 cfreach_minus 掃描:`per_hand_offsets[h]==0` → 0.0(手牌被公牌阻擋),否則讀 `bunching_arena[offset..offset+opponent_len]`(權重已內含去牌加權,由 slab-cfr `set_bunching_effect` 建)。
- **CPU bunching 內積優化（2026-12-18）**：先按 `src1.len()` 裁切其他輸入，再用 `as_chunks::<8>()` 與 zip 遍歷定長陣列，尾端用切片 zip。減少熱迴圈重複邊界檢查，保留 f32 乘積、每 lane f64 累加與最終求和順序，無新增 unsafe。
- **驗收**:7 項單測通過，含新增舊索引版逐位元測試（0..64、167、246、1326 長度及 win/lose/tie 條件）；bunching 整體正確性併入 **M2-D**(與 oracle 交叉比對)。

**資料流**:`slab-cfr::SlabGame::evaluate(result, node, player, cfreach)` → 算 amount_win/lose + 歸零 result → 依 `node.player & PLAYER_FOLD_FLAG` 分派 `terminal_fold` 或 `terminal_showdown_norake`(抽 `private_cards`/`valid_indices`/`same_hand_index`/`hand_strength` 傳入)。

---

## 模塊(`crates/slab-equity/src/`)

| 檔案 | 公開 API | 說明 |
|------|---------|------|
| **lib.rs** | `pub use evaluation::{terminal_fold, terminal_showdown_norake, inner_product, inner_product_cond, evaluate_fold_bunching, evaluate_showdown_bunching}` | crate 入口;聲明 data-only、不依賴 slab-equity-cuda。 |
| **evaluation.rs** | M1:`terminal_fold(...)`、`terminal_showdown_norake(...)`。**M2-C bunching**:`inner_product(src1,src2)→f32`、`inner_product_cond(src1,src2,cond,threshold,less,greater,equal)→f32`、`evaluate_fold_bunching(result,payoff,cfreach,per_hand_offsets,bunching_arena,opponent_len)`、`evaluate_showdown_bunching(result,amount_win,amount_lose,amount_tie,cfreach,per_hand_offsets,bunching_arena,opponent_len,opponent_strength,player_strength)` | data-only 純函式(M1 near-verbatim 自 **oracle** evaluation.rs:41-151;M2 自 **oracle** sliceop.rs:150-237 + evaluation.rs:271-322;此處行號指 oracle postflop-solver 版,本 crate 為移植版)。含 2 手算驗收與 `bunching_inner_products_preserve_accumulation_order` 逐位元驗收。兩個內積以固定 8-lane 陣列與尾端 zip 計算。`result` 由呼叫端歸零(M1 showdown pass2 累加;M2 直接覆寫每手)。 |

**Round 4 模組驗證**：`evaluation.rs::tests::terminal_fold_showdown_against_pairwise_oracle` 透過獨立逐對手牌枚舉，核對四種手牌寬度及全零／非零／稀疏／變動 reach 的 fold/showdown CFV，涵蓋同手衝突、單牌 blocker、板面衝突與平手；使用可精確表示的 dyadic 權重直接比較值。92 一般測試及 E2/E3、2 個同構 gate、int16 共 5 個 heavy gate 通過。Bunching 的兩個內積與 GPU 路徑仍維持原版；River/Turn/Flop 三個 bunching 短測完整 JSON 一致。

**待補**:rake 3-pass(若 Phase 1 需 rake;目前 M1/M2 皆無 rake → `amount_tie=0`);GPU kernel 由 `slab-equity-cuda` 在 M3 對照本檔輸出(含 bunching inner_product)。

> 變更同步:函式簽名異動須同步 `slab-cfr::SlabGame::evaluate`(+`evaluate_bunching`)與 `solver.rs::evaluate_terminal`(+`evaluate_terminal_bunching`)的呼叫;changelog 見 [README.md §11](../../README.md)。
