# M3 Phase 2 — turn/flop 全 CFR on GPU(短規格,待逐步執行)

> 承 Phase 1(river 全-CFR-on-GPU = GO,見 [Phase 1 規格](./M3-Phase1-river-gpu-cfr-規格.md))。
> **不動已驗證的 CPU 引擎**(留作 oracle/對照);新碼全在 `slab-equity-cuda`。隔離鐵律:僅 `slab-*` + `_refs/` oracle。

---

## 0. 目標 + 為何 Phase 1 模型不夠

**目標**:把 GPU CFR 從 river 推到 **turn / flop**(含 **chance fanout** 與 **花色同構**),並做**真正的速度裁決**(樹夠大才餵飽 GPU)。對 oracle/CPU 容差驗證(GPU float ≠ 逐位元,tol 1e-4 / EV 差 <0.5 籌碼)。

**Phase 1 模型的瓶頸(S8 已證)**:Phase 1 用「一 thread = 一手欄、沿拓樸序**序列**走整棵樹」+ 單 block。river(27 節點)尚可,但:
- **單 block = 1 SM** → S8 量得反慢(占用率/延遲)。turn/flop 樹大(turn 數百~數千節點、flop 數千~上萬),序列走樹的 per-thread 工作爆炸,且仍只 ~250 thread → **嚴重 underutilize**。
- ∴ Phase 2 需**換平行策略**:不再「一 thread 走整棵樹」,改**逐層(BFS wave)同步**,每層平行 `(該層節點 × 手)`,層間 barrier。這需**多 block** → **cooperative-groups `grid.sync()`**(Phase 1 單 block `__syncthreads` 不夠)。

---

## 1. 設計論點:BFS-wave(逐層同步)sweep + 多 block grid.sync

把樹按**深度分層**(root=層 0)。三個 sweep 改為逐層:
- **down-sweep(reach)**:層 0→max,每層平行處理 `(該層所有節點 × opp 手)`;`grid.sync()` 後進下一層(子節點在下一層、依賴上一層)。
- **terminal-reduce**:終端各自獨立 → 一次平行 `(終端 × hero 手)`(可併入 up-sweep 的葉層)。
- **up-sweep(CFV + DCFR+ 更新)**:層 max→0,每層平行 `(該層節點 × hero 手)`;`grid.sync()` 後進上一層。

**平行度**:flop ~上萬節點 × ~250 手 = 數百萬 thread 工作/層 → 餵飽 GPU。層數 = 樹深(flop ~ 9-11 層)→ 每 sweep ~10 次 grid.sync,每迭代 ~30+ grid.sync,持久 kernel 內跑 T 迭代 = **單次 launch**(grid.sync 取代 __syncthreads 當跨 block barrier)。

**節點分層資料**:host 於 init 算每節點 depth + 「按層排序的節點清單 + 層 offset」(`d_level_nodes[]` + `d_level_start[num_levels+1]`),上傳。一個 kernel-wide 索引把 `(層內 idx, hand)` 映射到 `(node_id, hand)`。

**關鍵未知 = grid.sync 在本機 WDDM/Blackwell 是否可行** → **P0 先驗**(不行則 fallback:逐層 launch〔多 block、層間用 launch 邊界當 barrier〕,量 launch 開銷;turn/flop 層數少〔~10〕→ 逐層 launch 僅 ~10 launch/sweep,遠優於 Phase 1 的 8/迭代,可能已足夠)。

---

## 2. chance 節點 + 花色同構(Phase 2 新增,對齊 CPU `solve_recursive`)

river 無 chance;turn/flop 有。對齊 CPU(solver.rs chance 分支 + `chance_sum_with_iso`):
- **down-sweep @ chance**:`child_cfreach = parent_cfreach / cf`(cf = `45`〔turn-deal,river 未發〕/ `44`〔river-deal〕,無 bunching)。**只代表子存在**(同構牌建樹時跳過);代表子各得同一 `cfreach/cf`。
- **up-sweep @ chance**:`node_cfv[h] = Σ_代表子 child_cfv[h]`(f64 累加)**+ 被消去同構牌的貢獻**:取代表子 CFV row → `apply_swap`(依花色排列置換手 index)成被消去牌視角 → 加總 → swap 復原(📌 `chance_sum_with_iso` solver.rs:504-538)。
- **同構表**(SlabGame 已算,上傳):`isomorphism_ref_{turn,river}`(代表 index)、`isomorphism_card_{turn,river}`(被消去牌)、`isomorphism_swap_{turn,river}`(`[花色][player]` → `(u16,u16)` 置換對清單)。`apply_swap` 在 GPU = 對 cfv row 做 index 置換(gather/scatter;置換對數少)。
- **f64 累加**:chance 加總對齊 CPU 的 f64(同 Phase 1 終端)。

**bunching / rake**:Phase 2 仍走無-rake、無-bunching 路徑(對齊 Phase 1);bunching-on-GPU 另案。

---

## 3. 緩衝 / 記憶體

- `d_cfreach[node][opp_hand]`、`d_cfv[node][hero_hand]`:stride = max_h(~250)。flop ~上萬節點 → ~上萬 × 250 × 4B ≈ 10-40MB 每個 → 16GB VRAM 充裕。
- 靜態表 + 拓樸 + **分層清單** + **同構表**:一次上傳常駐。
- 每迭代 0 cudaMemcpy(同 Phase 1)。

---

## 4. 切分步驟(有序、可逐步測;沿用 Phase 1 紀律:實作→編譯→對 CPU/oracle 驗→非回歸→文件)

> 進度:**✅ P0、✅ P1(BFS-wave 多 block grid.sync,river 位元同、架構驗證)** / ⬜ P2–P5。

- ✅ **P0 grid.sync de-risk(2026-06-06,實機 RTX 5070 Ti)**:`cuda/coop_probe.cu` 多 block cooperative kernel(phase1 各 block 寫格 → `grid.sync()` → block0 加總全格,跨 block 依賴 → 沒同步必算錯)+ `cudaLaunchCooperativeKernel` + 占用率 cap(`cudaOccupancyMaxActiveBlocksPerMultiprocessor`)。gate `p0_grid_sync_probe`:**256 blocks 同步正確(sum=32896=256·257/2)→ grid.sync 在本機 WDDM/Blackwell 可行 → Phase 2 持久 kernel 用多 block grid.sync,不需逐層 launch fallback。** 踩坑:`cooperative_groups.h` 經 cccl/libcu++ **要求 ≥C++17** → build.rs 加 `-std=c++17`(對既有 trivial/river_cfr 相容、非回歸全綠)。
- ✅ **P1 BFS-wave 重構(river,多 block,2026-06-06)**:`rcfr_persistent_wave`(cooperative-groups `grid.sync()` 逐層 barrier;單次 launch 跑 N 迭代)+ host 建分層(`d_level_start`,BFS 序=層序)+ FFI `slab_river_run_persistent_wave`(`cudaLaunchCooperativeKernel` + 占用率 cap grid)。把 Phase 1 的 3-sweep body 抽成共用 `rcfr_down_node`/`rcfr_terminal_one`/`rcfr_up_node`(per-launch / 單 block / wave 全共用 → 位元同)。gate `p1_wave_matches_per_launch`(300 迭代對逐迭代 **strategy/regrets max|Δ|=0,位元同**)→ **wave 架構 + grid.sync 在真實 solver kernel 正確**。**速度(S8)**:wave 多 block **302.6µs/it(0.11×)= 比單 block 持久(897.8µs)快 2.9×**(用上多 SM),但仍慢於逐迭代(153.9µs)、CPU(34.4µs)—— **river 每層工作太小、~26 grid.sync/迭代的 barrier 開銷主導**(如預期);wave 的效益在 Phase 2 flop(每層數千節點才攤平 grid.sync)。**架構驗證完成、可擴展、ready for P2 加 chance。**
- **P2 turn(加 chance + 同構)**:**詳細實作計畫見 [docs/M3-Phase2-P2-implementation-plan.md](./M3-Phase2-P2-implementation-plan.md)**(設計 workflow `wf_a9856a9d-219` 產出:grounded map + P2a–P2k 有序步驟 + 5 大風險雙驗 + 4 未決問題)。**關鍵發現**:① e2_oracle_turn 是 **river-deal chance、48 子、無 iso**(4-suit board)、167/250、root 4 動作、cf=44 → 先驗 **chance-fanout-only**;② iso 由 **x2_oracle_turn_river_iso**(22 代表子)驗——**iso-OFF 測無法驗 perm 方向**(自逆偽裝);③ GPU `(player&4)` 已可偵測 chance;④ up-sweep 須 **gather + 預算 permutation(非就地 swap)+ f64**;⑤ 最大非-iso 改動 = **per-(turn,river) 終端表**(48 river + turn-fold,依 node river_card/turn_card 選)。down @ chance `cfreach/cf`(opp 空間)、up @ chance f64 代表和 + iso perm gather(hero 空間 `[suit][pass_player]`)。
- **P3 flop(2 層 chance)**:flop-deal(49)→turn-deal(48)兩層 fanout;同構兩層。測:對 oracle `e3_oracle_flop`(對稱 spot Qh8d3c,EV ∓0.5573)tol。
- **P4 真正速度裁決**:turn/flop GPU(持久或逐層 launch)vs rayon CPU,記倍數。**這才是「全 CFR on GPU 是否值得」的決定性測試**(樹夠大餵飽 GPU);依結果定 Phase 3(整合/多 board 批次)。
- **P5 文件**:changelog/codemap/`docs/codemap/slab-equity-cuda.md`,0 warning,零 CPU 引擎改動。

---

## 5. 前提 / 風險

- **前提**:Phase 1 GO(river 機制成立)+ Phase G toolchain。CPU turn/flop oracle(`e2_oracle_turn` / `e3_oracle_flop`)已就位。
- ~~**最大風險 = grid.sync(WDDM/Blackwell)**~~ → **P0 已驗證可行(256 blocks 同步正確)→ 風險消除、不需 fallback**。
- **次要**:同構 `apply_swap` 在 GPU 的 index 置換正確性(CPU 最高風險區之一;一格錯 → 靜默全錯)→ P2 以 oracle + 單迭代 <1e-4 雙驗。
- **記憶體**:flop 上萬節點 buffer ~數十 MB,VRAM 充裕。
- **數值**:chance/終端 f64 累加對齊 CPU;tol 1e-4 / EV <0.5 籌碼(同 Phase 1 風格)。
- **工作量估**:類似 M1-F+G 合計(~數聚焦工作日),P2/P3 同構最耗。

---

## 6. 執行結果 + 速度裁決(2026-06-07,Phase 2 收束)

**正確性 = GO(全達成)**。P0 grid.sync de-risk → P1 BFS-wave river 位元同 → **P2 turn**(chance fanout `reach/cf` + 花色同構 gather,對 e2_turn oracle EV ∓8.0387、x2-iso 驗 perm 方向 EV ∓2.1094)→ **P3 flop**(2 層 chance turn-deal+river-deal + 兩層同構 + (turn,river)-pair 終端索引泛化,對 mono-flop oracle EV ∓1.2401)。**river+turn+flop 三街全-CFR 皆在 GPU 上解、對 oracle 收斂**;chance/iso kernel 泛型(P3 無 kernel 改動,僅終端表索引泛化)。

**速度裁決 = 單-spot 輸(誠實,修正 §1 的設計預測)**。`p4_bench_turn_flop_gpu_vs_cpu`(GPU BFS-wave vs CPU rayon):

| spot | 手數 | GPU wave | CPU rayon | speedup |
|------|------|----------|-----------|---------|
| turn e2(48-river) | 167/250 | 4921 µs/it | 3133 µs/it | **0.64×** |
| flop narrow-mono | 22/22 | 902 µs/it | 2874 µs/it | 3.19× |
| flop wide-mono | 142/142 | 15543 µs/it | 11208 µs/it | **0.72×** |

**§1 的預測「flop ~9-11 層 → ~30 grid.sync/iter → 餵飽 GPU」被實測否證**:① 現實樹(含下注 raise)層數遠超 9-11(turn-e2/wide-mono ~數十層),每迭代 ~`2·players·tree-depth` ≈ 100-150 個 grid.sync;② WDDM consumer GPU 每個 cooperative-kernel grid.sync ~**100µs**(wide-mono 15.5ms/it ÷ ~150 barriers ≈ 100µs/barrier)→ **grid.sync-barrier-bound,樹越深越輸**。唯一贏的 narrow-mono(3.19×)是 **CPU 在 22 手向量化差**所致、非 GPU 快。CPU rayon(向量化 + 48-way chance 平行)在現實 spot 高效。

**結論(初版,下方 §7 修正)**:單-spot 全-CFR-on-GPU 延遲非 GPU 主場。初判 GPU 勝場 = ① 批次吞吐(barrier 攤銷)② block-per-chance-subtree 減 barrier ③ Linux/TCC 消 barrier 延遲。

---

## 7. P4-B1 批次吞吐實驗(2026-06-07)= §6「barrier-bound」診斷**被否證**(誠實自我更正)

承使用者選「追 GPU 速度→批次吞吐」,實作 wave kernel 的 **batch 維度**(B 個 spot 共用同一組 grid.sync barrier、各層 grid-stride loop ×B + spot 偏移指標;device fn 零改動;`new_batched(u,B)`;B=1 位元同單-spot)。正確性:`p4b1_batched_wave_matches_single` B=4 spot0 vs 單-spot **max|Δ|=0**。

**量測 `p4b1_batched_throughput_bench`(否證 barrier 攤銷假說)**:

| spot | B=1 | B=8/16 | B=32/128 | 吞吐 vs CPU |
|------|-----|--------|----------|-------------|
| turn e2 167/250 | 5311 µs/it/spot | 5306 / 5296 | 5169 | **恆 ~0.66×** |
| flop mono 22/22 | 931 | — / 861 | 823 / 819 | 恆 ~3.5× |

**每-spot 成本對 batch B 幾乎不變**(turn 持平、flop 僅 ~12%)→ 若真 barrier-bound,批次會填滿 barrier 空檔使每-spot 成本**下降**;實測不降 → **kernel 是 compute/memory-bound,非 grid.sync-barrier-bound**。**∴ §6 的「barrier-bound(~100µs/barrier)」診斷為誤**(該 100µs 是把 wide-mono 總時間 ÷ barrier 數的巧合算術,實際 compute 主導)。

**真瓶頸 = GPU 終端 reduce 是 O(N²)**:S3 採「每 hero 手直接枚舉全對手」直接法(當初註「river N≤246 可忽略」),對 turn/flop 數百終端 × N≈250 → ~N× 於 CPU 的 **O(N) 去牌包含-排除**(共享 `minus[]` 掃描)→ GPU compute-bound 而輸。**批次治不了 compute-bound**(已證)。

**phase 遮罩計時(`p4b1_phase_breakdown`,直接定位瓶頸)**:跳某相工作但保留所有 grid.sync,分相計時:

| 相 | turn e2 µs/it | 佔比 | flop mono 佔比 |
|----|---------------|------|----------------|
| barrier/overhead | 48 | 1% | 6% |
| down-sweep | 63 | 1% | 5% |
| up-sweep | 130 | 2% | 16% |
| **TERMINAL reduce** | **6187** | **96%** | **73%** |
| 全(t7) | 6427 | — | — |

→ **終端 reduce 是唯一瓶頸(turn 96%);grid.sync barrier 僅 1%(鐵證非 barrier-bound);CFR 核心(down+up)僅 3%、已遠快於 CPU**(non-terminal ~240µs ≪ CPU 3123µs)。

**修正後的勝場路線**:**B2 = O(N) GPU 終端 kernel**(對齊 CPU incl-excl,需 smem/atomic 共享 per-card `minus[]` 聚合,= S3 當初延後的方案)→ 砍掉佔 96% 的終端 compute。**B2 展望(上修)**:終端砍 ~N×(N≈250)→ 預估 turn-e2 ~300-700µs/it = **比 CPU 快 ~4-10×** = **高信心會贏**(從「勝負不確定」上修);餘風險僅 incl-excl 的 GPU 實作難度(per-card minus[] 的 atomic/smem 平行聚合)。Linux/TCC 與多-board 批次對 compute-bound 助益有限(barrier 僅 1%)。kernel 已備 `phases` 遮罩 + `run_persistent_wave_phases` FFI。
