# ReBeL Phase 1 — 1a 實施計畫：throughput 基準 + 單局迴圈骨架

> **性質**:Phase 1 子階段 1a 的**動工計畫**(2026-06-20),承
> [ReBeL-Phase1-design.md §5](./ReBeL-Phase1-design.md#5-階段拆解phase-1-內部) 的
> 「3-5 天 / throughput 基準 + 跑通一局」出口。
> **本檔非權威設計書,設計以 Phase 1 設計書為準;本檔 = 命令清單 + 驗收項**。

---

## 0. 為什麼先 1a

Phase 0 雙重結論(2026-06-19/20):IP corr 全翻正、靜態 harvest 撞 range 牆 → 進 Phase 1
(自我對弈)。Phase 1 設計書工作流第一件事 = **throughput 基準**(若 < 1 PBS/sec 就要砍
樹深 / 接 GPU / 縮範圍)。除此之外**還要先把單局 self-play 骨架立起來**(固定 range、不帶
random-leaf),這是後續 1b/1c/1d 的地基——不能假設 1d 隨機抽 t_leaf 那段能繞過純骨架。

---

## 1. 範圍(嚴格字面)

執行下列三件事,**絕不越界**:

| # | 任務 | 限制 |
|---|------|------|
| **1a-i** | throughput 基準:hands × iters 多組組合,量 PBS/sec | 不優化任何熱路徑,只量 |
| **1a-ii** | 單局 self-play 骨架:固定初始 range,跑「CFR T 次 → 取 σ̄ → 抽樣動作 → belief 更新 → 推進」一圈到底 | **固定 initial_weights,無 random-leaf**(留 1c) |
| **1a-iii** | belief 更新獨立 gate:對「精確展開」沿對弈路徑逐一對照獨立精確解的 belief(看最後策略) | 必須過,不能 sanitize-to-pass |

### 不做清單(嚴格)

- 無 random-leaf、無 t_leaf 快照。
- 無 t_leaf 無偏性 gate(1c)。
- 無 GPU(仍 CPU;GPU 1d 之後或 throughput 不及才考慮)。
- 無多街(僅 river-only)。
- 不改 Phase 0 `ddls_harvest_river_roots` / `phase0_harvest_ondist_river_data`。
- 不改 `train_cfvnet.py`(0 互動 → 1d 之後才接)。

---

## 2. 工項拆解(建議 3-5 天量級)

| day | 上午 | 下午 |
|---|---|---|
| **D1** | 1a-i 基準:3 樹深 × 3 iter 量矩(hands=200/500/1000;iters=100/300/500) | 結果落 `docs/ReBeL-Phase1-1a-throughput.md` |
| **D2** | 1a-ii 骨架:`phase1_selfplay_one_game(rng_seed, fixed_range)` 寫好 | 跑通 1 局、列印 (PBS_root → σ̄ → action → belief → PBS_next) |
| **D3** | 1a-iii belief gate 寫好:獨立精確解核對 | gate 必跑 5 局驗(順面/乾面/單色)才視為過 |
| **D4** | 重跑 1a-i 確認 throughput 不退;匯總量測 + gate 表 | doc `1a-throughput.md` 與 `1a-belief-gate.md` 落定稿 |
| **D5** | (緩衝) | Code review + 對抗審查 |

---

## 3. 驗收項(tier-b gated,無回歸)

### 3.1 1a-i throughput

- 矩: 9 個 spot(`hands ∈ {200, 500, 1000}` × `iters ∈ {100, 300, 500}`)
- 量:`mean PBS/sec over 5 seeds` + `p99` + `wall time`
- GO threshold:**≥ 1 PBS/sec(任一設定)**
- NO-GO 任一(任一項即觸):
  - 任一矩點 < 0.5 PBS/sec
  - p99/mean > 5×(尾延遲都爛)

### 3.2 1a-ii 骨架

- 跑通 1 局(river-only)→ 列印 (PBS_root → 動作歷史 → terminal)鏈
- 動作取樣必須**非決定性**(`rng_seed` 注入,不同 seed → 不同路徑;固定 seed → 逐位元相等重現)
- 骨架唯讀現有 API(SlabGame/run_iterations/expected_value_per_hand);**絕不**改 `solver.rs` 既有函式 body

### 3.3 1a-iii belief gate(**最重要**)

- 對 5 個對弈路徑(每對弈路徑 1-3 decision + 末端 terminal)
- 把路徑上每個 PBS 用獨立精確解建一份 own solver,finalize 求出「精確策略」
- 對照骨架 belief 更新產出的策略(只算 final 位置上的策略,不計中間 harvest)
- GO:**5/5 路徑 final 相對 RMSE ≤ 1e-3**
- NO-GO 任一路徑相對 RMSE > 1e-3 → 立即停,不信 commit、必先修

### 3.4 全程 gate

- `cargo test -p slab-cfr --workspace`(無 tier-b):**100% 非回歸**
- `cargo test -p slab-cfr --features tier-b`:**新增測試全綠**
- `cargo clippy --workspace --all-targets -- -D warnings`:**0 warning**
- 既有 56-pass tier-b(non-tb 3 + onnx 1 + ddls 大量):**逐位元不變**
- Phase 0 harvest 函式:**不動**(`ddls_harvest_river_roots` / `phase0_harvest_ondist_river_data`)

---

## 4. 在不超出本計畫書以外變動範圍的「建議 artifact」

(皆 doc-only, git-able):

| 路徑 | 內容 |
|---|---|
| `docs/ReBeL-Phase1-1a-throughput.md` | 9 矩 throughput 量測結果 |
| `docs/ReBeL-Phase1-1a-belief-gate.md` | belief gate 5 路徑結果 |
| `logs/phase1-1a-*.txt`(可選) | 骨架跑通 1 局的 stdout |

無 `cargo new`、無 crate 新增、無 `--features` flag 變動。

---

## 5. Go/No-Go 出 1a

✅ **進 1b**:throughput gate 過、belief gate 過、骨架跑通 1 局。
❌ **停**:throughput NO-GO → 重新評估(RTX 5070 Ti 預期夠,但若退到 < 0.5 PBS/sec,先想砍 iters / 換 sampler,別動 solver.rs)。
❌ **停**:belief gate NO-GO → 立即修,**不放過**。

---

*（Phase 1 / 1a 動工計畫,2026-06-20,承 Phase 1 設計書 §5 子階段表）*
