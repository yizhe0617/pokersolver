# solver-lab 改造計畫 — 總綱(index)

> ⚠️ 隔離平行專案,**不**納入主 codemap/changelog 同步規則(見 [../README.md](../README.md))。
> 本計畫把 **M0 骨架(空殼 crate + `slab-core` 型別)改造成可運作的 Phase 1 引擎**。
> **這是計畫,不是 code。** 每一步都標 ✅驗收 與 📌錨點(postflop-solver `file:line`),照著機械執行即可。

---

## 0. 本計畫怎麼讀

- **錨點原則(零幻覺)**:每個演算法步驟都附 📌「移植自 `_refs/postflop-solver/src/<file>:<line>`」。**實作 = 對照該源碼逐段移植到 Rust**,不得憑記憶發明。參考源碼已 clone 於 **repo 外** `C:\pokersolver\_refs\postflop-solver`(MIT-相容?實為 **AGPL**;D4 純自用不觸發;**不**進本 repo)。
- **解析度分級**(依拍板):**[M1](./M1.md)、[M2](./M2.md) = 逐函式機械級**;**[M3](./M3.md)、[M4](./M4.md) = 結構級 + grounding gate**(標「屆時讀 X / 做實驗 Y 才能定」,不編造 CUDA/Tauri 細節)。
- **驗收主指標**:**EV / 可剝削度(exploitability)為主、逐動作頻率為輔**(混合策略在 indifference 節點頻率不唯一,EV 才是硬指標)。

---

## 1. 已拍板決策(本計畫的前提,全部鎖定)

| # | 決策 | 值 |
|---|------|----|
| 範圍 | 計畫涵蓋 | **整個 Phase 1(M1–M4)**,分級解析度 |
| 錨定 | 演算法事實來源 | **讀真實源碼**:postflop-solver(主,Rust,等於我們在重寫它)+ 本機 TexasSolver(次) |
| oracle | 正確性對照 | M1+M2=**postflop-solver**(跑 `examples/basic.rs` 取黃金解);TexasSolver 次驗;M3=自家 CPU 參考;多人=exploitability |
| 指標 | 驗收主指標 | **EV / exploitability 為主,頻率為輔** |
| 街序 | 引擎建構順序 | **river → turn → flop**(river 是 CFR 遞迴 base case) |
| deps | 外部 crate | **最小依賴:std + rayon(平行)+ serde(I/O)** |
| 文件 | 計畫形態 | **committed md,分里程碑**(本資料夾) |
| spot | M1 黃金 spot | **postflop-solver `examples/basic.rs` 的 spot**(附自驗斷言) |
| 表示法 | 樹/儲存實作 | **安全優先:index-based arena + 安全 slice**;unsafe 扁平指標布局留 M3 附近 |
| 優化 | M1 範圍 | **正確核心先行:f32-only、無同構**;int16(L1)+ 花色同構列為 Phase 1 內後續子步驟 |

---

## 2. 架構釐清(對照 postflop-solver,落到我們 9 個 crate)

postflop-solver 是**單一 crate**,內部分:`interface.rs`(Game/GameNode trait)、`solver.rs`(泛型 DCFR 迴圈)、`game/`(具體 `PostFlopGame` = 狀態+儲存+終端評估)、`action_tree.rs`/`bet_size.rs`(建樹)、`range.rs`/`card.rs`/`hand.rs`(表示+評估)、`bunching.rs`。

對應到**我們的 crate**(不新增 crate,沿用 M0 的 9 個):

| postflop-solver | → 我們的家 | 備註 |
|---|---|---|
| `interface.rs`(Game/GameNode trait)| **`slab-core`**(新增 `game` 模組,放 trait)| 解算器契約 |
| `card.rs`/`range.rs`(Card/Range/編碼)| **`slab-core`**(改造既有 `card`/`range`)| ✅ 我們 M0 的 card 編碼與 combo_index **已與源碼一致** |
| `hand.rs`/`hand_table.rs`(評估器)| **`slab-eval`** | near-verbatim port |
| `action_tree.rs`/`bet_size.rs`(建樹)| **`slab-tree`** | TreeConfig/Action/BetSize |
| `solver.rs`(泛型 DCFR)+ `game/`(具體狀態+儲存+Game impl)| **`slab-cfr`** | 我們架構本就把「DCFR 迴圈 + infoset/regret/strategy 儲存」歸 slab-cfr |
| `game/evaluation.rs`(終端 equity)| **`slab-equity`** | CPU 參考;**只吃 data-only 切片、不依賴 `slab-cfr`**(避免 Cargo 循環依賴,N-M5);由 slab-cfr 的 Game::evaluate 抽欄位呼叫 |
| `bunching.rs` + bunching 終端整合 | **`slab-bunching`** + slab-equity | M2 |

> 📌 **唯一新增**:`slab-core` 內新增 `game` 子模組(放 `Game`/`GameNode` trait)+ 共用型別 **`StrengthItem`**(N-M5);`slab-cfr` 需**新增對 `slab-eval` 的依賴**(算 hand_strength 用)。**`slab-equity` 維持只依賴 `slab-core`、不可依賴 `slab-cfr`(否則循環)**。其餘沿用 M0 Cargo 依賴圖。

---

## 3. 里程碑地圖

| 里程碑 | 內容 | 解析度 | 文件 |
|---|---|---|---|
| **M1** | HU 後翻 CFR(bunching OFF、f32、無同構),river→turn→flop,對 postflop-solver 收斂一致 | 逐函式 | [M1.md](./M1.md) |
| **M2** | 精確 bunching(≤4 蓋牌牌庫條件化)+ 終端整合 | 逐函式 | [M2.md](./M2.md) |
| **M3** | GPU equity kernel(CUDA C++/粗界面 FFI),對自家 CPU 參考一致 + 跑分 | 結構+gate | [M3.md](./M3.md) |
| **M4** | live CLI(stdio/JSON 進程邊界)+ study UI(Tauri) | 結構+gate | [M4.md](./M4.md) |

> **L1 優化(int16 壓縮 + 花色同構)**:不在 M1 正確核心內,列為 **M1 之後、M3 之前的明確子步驟**(見 M1.md §M1-X)。

> 🧠 **Tier B 研究線(2026-06-16 啟動,平行於 Phase 1、不屬本改造計畫)**:**DDLS 深度受限求解 + CFVnet 反事實價值網路**(DeepStack/ReBeL 路線),為「多尺寸大樹高擬真」的記憶體解法。里程碑 **M-B0~M-B4**(資料產線補缺 → River CFVnet PoC〔go/no-go〕→ Turn DDLS splice → Flop+bunching → 6-max 研究級),完整設計見 [../docs/TierB-CFVnet-架構設計.md](../docs/TierB-CFVnet-架構設計.md)。**鐵律**:Tier B 是近似路徑,以新 crate(`slab-nn`/`slab-resolve`/`slab-nn-export`)+ feature-gate 隔離,**絕不修改 Phase 1 的 oracle-locked 路徑**(M1–M4 的逐位元 gate 與 `river_cfr.cu` 不動),自有 TB-1~4 驗收體系。

---

## 4. 黃金 oracle 準備(M1/M2 共用,先做一次)

1. `cd C:\pokersolver\_refs\postflop-solver`
2. `cargo run --release --example basic`(本機 Rust 1.96 已裝)→ 擷取輸出(exploitability、`available_actions`、equity/EV、strategy)存成 **golden fixture**,**釘死路徑 `solver-lab/crates/slab-cfr/tests/fixtures/`**(L1;與 M1-H `oracle_basic.rs` 一致,避免 CI 路徑分歧)。
3. `examples/basic.rs` 內**已含自驗斷言**(root `[Check, Bet(120), Bet(216), AllIn(900)]`、IP `[Fold, Call, Raise(300)]`、`ip_cards=250`、`strategy=750`、KsJs strategy=0、`target_exploitability=pot×0.005`)→ 這些直接當第一層 golden。
4. M1 各街道驗收 = 我們引擎對「同一 `CardConfig`+`TreeConfig`」解出的 EV/exploitability 與 golden 在容差內一致。

---

## 5. 全域驗收門檻(數字)

- **exploitability**:我們引擎自報的 exploitability 收斂到 `≤ starting_pot × 0.005`(與 example 同設定)且**與 postflop-solver 同 spot 同迭代數的 exploitability 差 < 1%**。
- **EV(每手)**:`|EV_slab − EV_oracle| < starting_pot × 0.005`(每手),或平均 EV 差 < 0.5% pot。
- **頻率(輔)**:非 indifference 節點動作頻率差 < 2%;indifference 節點不作硬性要求(僅檢查 EV)。
- **手牌評估**:`slab-eval` 通過 7 張牌類別計數測試(straight flush=41584 … high card=23294460,總 C(52,7)=133,784,560)。📌 `hand.rs:134-174`。

---

## 6. 風險 / grounding gate 索引

- M3 CUDA kernel 細節、M4 Tauri 細節 → 各自文件的 **gate** 標記,屆時讀 CUDA Toolkit 文件 / desktop-postflop 源碼 + 做最小實驗才落定。
- `compute_exploitability` / `finalize` 在 postflop-solver `utility.rs`(本計畫尚未逐行讀)→ M1 對應步驟標 **gate:實作前先讀 `utility.rs`**。
- 多人(Tier B)不在 Phase 1;Tier B(DDLS + CFVnet)為平行研究線,架構設計見 [../docs/TierB-CFVnet-架構設計.md](../docs/TierB-CFVnet-架構設計.md)。
