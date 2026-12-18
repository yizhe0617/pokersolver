# slab-bunching — 精確 bunching 組合數(三相 inclusion-exclusion)

> 上層導覽:[../../codemap.md](../../codemap.md) | 計畫:[改造計畫/M2.md](../../改造計畫/M2.md) | 設計:[Phase1-架構設計書.md §6](../../Phase1-架構設計書.md)
> 狀態:✅ **M2-A(1-4 家蓋牌)完成**;1-2 家 phase 1/2 單執行緒、3-4 家 phase 1/2 AtomicF64+rayon、**全家數 phase 3 分塊平行**。閉式驗收(1-fold 990/946/903、2-fold 893970/814506/740460、3-fold 733055400/635314680/548680860)+ **3/4-fold oracle 整合**(flop EV ∓0.531029 / ∓0.519000)。4-fold C(49,8)≈3.6GB + `try_reserve` 守衛。

---

## 架構

**職責**:當 HU 後翻局面源自**多人翻前**(有人翻前棄牌),牌堆組成**非均勻**——蓋牌玩家的範圍移除了某些牌。本 crate 為每組「死牌」D(hero+villain[+board])預計算 **w(D) = 蓋牌玩家手牌與 D 不相交的加權組合數**,供 slab-cfr(M2-B/C)取代均勻 `C(n,2)` 分母、修正去牌機率。蓋牌範圍只作**牌庫條件化、非賽局樹玩家** → 產出「修正牌庫的 **HU** 解」。

**移植**:near-verbatim from oracle `src/{atomic_float,bunching}.rs`(AGPL 衍生,見 [NOTICES.md](../../NOTICES.md))。

**索引**:把 52 牌「壓掉 3 張 flop」成 **49 牌域**(`compress_mask`),再用**組合數系統**(`COMB_TABLE[i][n]=C(n,i+1)`)把「k 牌集合」雙向映射到 `0..C(49,k)` 緊湊索引。

**三相(1-fold)**:
1. **phase 1**:`phase1_compress` 把蓋牌範圍壓成 49 域的 **2 牌權重表 T**(C(49,2),跳過 flop 衝突/零權重)。
2. **phase 2**:`sum0=ΣT`、`sum1[c]=Σ_{M∋c}T`、`sum2=T`。
3. **phase 3**:對每組 N(=4/5/6)牌死牌 D,inclusion-exclusion(Mobius 反演):
   `w(D)=max(0, sum0 − Σ_{c∈D}sum1[c] + Σ_{pair⊆D}T[pair])`。

**CPU phase 3 優化（2026-12-18）**：結果表按 colex 索引以 4096 筆分塊，Rayon 平行寫入互不重疊的區塊；區首以 `index_to_mask` 反推，區內以 `next_combination` 推進。1-fold 的死牌集合只需枚舉單張與兩張子集（N=6 時由檢查 63 個非空子集減為直接枚舉 21 個），以 `C(high,2)+low` 取兩張表索引，保留舊版降序、f64 累加與 clamp 順序。2-4 fold 保留通用包含排除公式與累加順序。

**★ phase-3 關鍵陷阱(架構/數學審查 R3)**:`result` 必須**先初始化為 `sum[0][0]`(無約束總權重)baseline** 再做非空子集 inclusion-exclusion;漏掉會差一個 baseline → **靜默全錯**。驗收硬點:
- **1-fold**:均勻範圍非衝突 4/5/6 牌 = **C(45,2)=990 / C(44,2)=946 / C(43,2)=903**。
- **2-fold**:= 兩 disjoint 2 牌手序對數 **C(45,2)·C(43,2)=893970 / 814506 / 740460**。
(`bunching_{1,2}fold_uniform_matches_combinatorics`,ignored release,合計 1.5s。)

**三相(3-4 fold,AtomicF64+rayon 平行路徑)**:1-2 fold phase 1/2 路徑維持原樣,3-4 fold 走 `process_kfold::<K>`(K=2·家數):
1. **phase 1**:左運算元 = 家0×家1 `phase1_combine`→C(49,4);右運算元 K=6 = 家2 compress C(49,2)、K=8 = 家2×家3 →C(49,4)。**`combine_par::<K>`**(平行外積,disjoint 才 `dst[idx(mask1|mask2)].add(f1·f2)`)→ atomic C(49,K) joint。📌 phase1_process::<K> 661-693。
2. **phase 2**:**`phase2_par::<K>`** 平行 zeta(分塊 `next_combination` lockstep + 位元抽取 + 子集 ≤6 atomic 累加)→ atomic `sum[0..6]`。📌 phase2_process 697-752。
3. **phase 3**:`atomic_sum_to_f64` 轉 `Vec<f64>`(**早 drop 大 joint** 釋放 ~3.6GB)→ 重用分塊平行 `phase3`(數學等同 phase3_process)。

**4-fold 記憶體**:joint = C(49,8)≈**3.6GB**;`new()` 以 `Vec::<u64>::try_reserve_exact(COMB_49_8)` 探測(std-only OOM 守衛),不足回 `Err`。**驗收**:3-fold 均勻 = **733055400/635314680/548680860**(∏C(49−N−2i,2))+ 3/4-fold oracle 整合(flop EV ∓0.531029 / ∓0.519000);**對抗式驗證 7 findings 全駁、0 confirmed**(壓縮表外積=範圍外積、cap=K.min(6)=6=oracle、重用 phase3 等同)。

---

## 模塊(`crates/slab-bunching/src/`)

| 檔案 | 公開 API | 說明 |
|------|---------|------|
| **lib.rs** | `pub use data::BunchingData` | crate 入口。 |
| **atomic.rs** | `AtomicF32`/`AtomicF64`(pub(crate)) | lock-free f32/f64(以位元存 AtomicU32/64);`AtomicF64::add` 用 CAS-loop(`fetch_update`,Relaxed)。📌 atomic_float.rs。並發 add 8×50k 精確測試。**`AtomicF64` 為 3-4 fold 平行 joint/sum 表型別**(`store` 僅測試用,`#[allow(dead_code)]`)。 |
| **comb.rs** | `mask_to_index`/`index_to_mask`/`next_combination`/`compress_mask`/`COMB_49_*`(含 `COMB_49_8`) | 組合數系統索引基元 + `COMB_TABLE[8][49]`(支援 k≤8)。📌 bunching.rs:14-183。**round-trip 全驗**(k=2 全 1176、k=4 全 211876)+ C(45,2)=990 已知值。 |
| **data.rs** | `BunchingData::{new, process, is_ready, fold_ranges, flop, result_4cards, result_5cards, result_6cards}` | 三相主體(**1-4 fold**)。`new` 驗證(花色對稱、非空、≤4 家、flop 升冪相異;4 家 `try_reserve` 探 3.6GB)。**1-2 fold**:`phase1_build`→`phase2_subset_sums`→`phase3`(分塊平行;1-fold 專用 `phase3_one_fold`、2-4 fold 通用 `phase3_weight`)。**3-4 fold**:`process_kfold::<K>` → `combine_par::<K>` + `phase2_par::<K>`(AtomicF64+rayon)→ `atomic_sum_to_f64` → 重用 `phase3`。`phase3` ★ 陷阱:**init=sum[0][0] + 偶加奇減 + clamp 0**。 |

**狀態/驗收**:`cargo test -p slab-bunching` **10 測試 + 0 warning**(原 8 項、新增跨區塊 1-4 fold 位元一致測試及高牌索引測試);**3 個 ignored 黃金 gate**(`bunching_{1,2,3}fold_uniform`,`--release -- --ignored`)= 990/946/903、893970/814506/740460、733055400/635314680/548680860。3/4-fold oracle 整合 gate 在 slab-cfr(`m2a_oracle_{3,4}fold_flop_bunching`)。

**待補**:**equity 係數表**(M2-B2 延後,interpreter 讀回端);**M2-B/C/D 已完成**(river/turn/flop-initial bunching 接進 SlabGame,見 [slab-cfr.md](./slab-cfr.md))。

> 變更同步:本 crate 屬 solver-lab 自足 codemap,不連主專案;changelog 見 [README.md §11](../../README.md)。
