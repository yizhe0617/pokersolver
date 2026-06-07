# slab-equity-cuda — CUDA C++ kernel + 粗界面 FFI(Phase G 工具鏈 + Phase 1 river 全-CFR-on-GPU)

> 上層導覽:[../../codemap.md](../../codemap.md) | 計畫:[改造計畫/M3.md](../../改造計畫/M3.md) | 規格:[M3-Phase1-river-gpu-cfr-規格.md](../M3-Phase1-river-gpu-cfr-規格.md) | ROI:[M3-GPU-ROI評估.md](../M3-GPU-ROI評估.md)
> 狀態:🟢 **Phase 1 主 go/no-go = GO**(river 全-CFR-on-GPU 對 e2 oracle ≈6 位小數;S1–S8 全綠,實機 RTX 5070 Ti / sm_120 / CUDA 13.1)。🟢 **Phase 2 完成(P0–P5 + B2)= 正確性 GO、turn/flop 速度 GPU 勝 CPU**。P0 grid.sync de-risk、P1 BFS-wave、**P2 turn chance fanout + 花色同構**、**P3 flop 2 層 chance + (turn,river)-pair 終端索引泛化** → **river+turn+flop 三街全-CFR 對 oracle 收斂**(turn ∓8.0387/expl 0.0099、x2-iso ∓2.1094/0.0018、mono-flop ∓1.2401/0.0033)。**P4 速度裁決 + P4-B1 瓶頸定位**:phase breakdown 證終端 reduce 佔 96%、是唯一瓶頸(barrier 僅 1% → 非 barrier-bound;批次治不了 compute-bound);O(N²) 直接法下 turn 輸 0.64×。**B2 = O(N) 平行終端 reduce(去牌 incl-excl)**:fold + showdown **皆全平行**(fold Stage A atomic 散射建 minus;showdown prefSum 平行掃 + per-card atomic 散射 + 每 hero 平行查詢)→ 終端 6066→**705µs**(turn)→ **turn-e2 單-spot 3.64×/批次 B128 4.23×、flop 1.57×/~1.69× = GPU 大幅勝 CPU**。代價:atomic 散射 **非決定性**(oracle 收斂 gate 仍過;wave-vs-per-launch 位元同 gate 改收斂式)。🟢 **B2-大sol 泛化**:`rcfr_showdown_parallel_global`(global scratch + chunked block-wide scan)讓 **>256 手/board 的寬範圍 spot 也全平行**(取代舊 thread-0 序列慢路);gate `b2_wide_river`(100% 範圍 river,M=1081,2000 迭代 expl 0.00019、EV 零和),adversarial review 0 真實缺陷 → **窄/中/寬範圍 showdown 皆全平行**。

---

## 架構

**職責**:GPU 後端。**Phase G** 證 toolchain(nvcc/FFI/cudart 全鏈);**Phase 1** 把 **river-only 完整 DCFR+ 迭代迴圈**搬上 GPU(狀態常駐、每迭代零 PCIe),對**鎖定的 CPU 引擎/oracle 容差驗證**(GPU float ≠ 逐位元,容差 1e-4)。

**鐵律**:**不動已驗證的 CPU 引擎**(`slab-cfr`/`slab-equity` 留作 oracle/對照);GPU 為**平行重實作**。隔離:僅 `slab-*` + repo 外 `_refs/` oracle。`slab-equity`(data-only)**不**依賴本 crate;GPU 選用經 `slab-cfr` 的 `gpu` feature。

**no-CUDA fallback**:`build.rs` 偵測不到 CUDA → 輸出 `cfg(no_cuda)` + 編空 stub(FFI 回 `Err(-1)`),`cargo build --workspace` 在無 GPU 機器仍綠。

### Phase 1 — river 全-CFR-on-GPU(D2 megakernel 的具體化)

**前提**:river-only spot → **0 chance 節點**(無 chance fanout/同構;延後 Phase 2)。節點僅 hero-decision / opp-decision / terminal。

**對齊 CPU `solve_recursive`(非壓縮 f32 路徑)**:把 CFR 遞迴拆成 **3 個拓樸序 sweep**,每 sweep 一 thread = 一個「手欄」(column),拓樸序保證欄內依賴 → 跨 thread 無依賴、**單 sweep 內免 barrier**:

1. **down-sweep**(一 thread = 一 opp 手,拓樸序):opp 節點以 regret-match σ 乘進 reach 下傳、hero 節點 reach 原樣 → 填 `d_cfreach[node_id][opp_hand]`(規格 pitfall #4)。
2. **terminal-reduce**(複用 S3 device fn):讀 `d_cfreach` 行 → 寫 `d_cfv` 行;**直接 O(N) 去牌分類**(與 CPU `terminal_fold`/`terminal_showdown_norake` 的去牌包含-排除**數學等價**:`reach = Σ_{對手手不含 c1/c2} cfreach`;同手項對 (c1,c2) 對手的修正、該手必含 c1 → 去牌跳過自然抵銷;showdown 同手強度相等→兩趟皆排除)。f64 累加器對齊 CPU。無效 hero 手由 cfv 預歸零保持 0。
3. **up-sweep**(一 thread = 一 hero 手,**反拓樸序**):hero 節點 node CFV=Σσ·child + DCFR+ 累積策略(`cum·γ+σ`)/遺憾(`cum·(α|β)+cfv[a]−nodeCFV`,α|β 取舊 cum 符號)更新;opp 節點 node CFV=Σ child(σ 已折進 reach);單動作節點 passthrough 不更新。

**關鍵不變式 / 對齊細節**:
- **regret/strategy 行距 = owner 手數**(opp 節點 H_opp、hero 節點 H_hero),**非** cfreach/cfv 緩衝行距 `max_h`(兩者僅 246-手玩家巧合相等)→ device fn 以 `reg_stride` 區分。
- 兩玩家趟 + 各 sweep **單一(預設)stream 序列**(規格 pitfall #3,嚴禁分流 race)。
- **α/β/γ 由 Rust `DiscountParams`(已驗證 CPU 端)算好傳入**,GPU 不重寫折扣排程。
- 拓樸序 + 終端清單以 host BFS 於 `slab_river_init` 建好上傳(`d_topo`/`d_terminal_ids`)。
- 下載 = **原始累積格式**(`cum=cum·γ+σ`),CPU `compute_exploitability`/`current_ev` 再正規化(規格 pitfall #5)。

**S5 持久 kernel**(`rcfr_persistent`):單次 launch 跑 N 迭代,phase 間 `__syncthreads()` 當 grid-wide barrier。river 246 手 ≤ 256 threads → **1 block 足夠 → 免 cooperative-groups/grid.sync**(避開 WDDM 風險)。複用相同 `_hand`/`_node` device fn → 與逐迭代位元同(`s5_persistent_matches_per_launch`)。**但 S8 量得單 block 版反慢 6×**(1 SM/8 warps:序列化 17 終端、延遲無法隱藏)→ river 結構性太小、持久不救;**多 block cooperative-groups 版留 Phase 2**。

**驗證階梯(對 CPU/oracle)**:S1 SoA 抽取(節點/手數)、S3 終端 <1e-4、S4 1 迭代對 `solve_iteration(0)` <1e-4(+8 迭代 ≈1.2e-6)、**S7 主 gate**:GPU 2000 迭代 → 下載 → 寫回 CPU game → `compute_exploitability` 對 e2 oracle **≈6 位小數**(expl 0.003013、EV ∓7.22658、root 頻率)。

**速度(S8,release、2000 迭代)**:逐迭代 launch ~150µs/it(0.21×)、持久單 block ~894µs/it(0.04×)、CPU rayon ~34µs/it → river GPU 輸 CPU(launch-bound + 樹太小,如規格 §0 預測),不翻轉正確性 GO。

---

## 模塊

### Rust(`crates/slab-equity-cuda/src/`)

| 檔案 | 公開 API | 說明 |
|------|---------|------|
| **lib.rs** | `trivial_vector_add`/`cuda_available`/`coop_grid_sync_probe`(P0 grid.sync 探針,回 `Result<(sum, blocks)>`);`pub use gpu_types::*`、`pub use river_cfr::GpuRiverSolver` | crate 入口 + Phase G/P0 FFI。 |
| **gpu_types.rs** | `GpuNode`/`GpuStrengthItem`(`#[repr(C)]`)、`GpuUploadData` | river 上傳資料的純資料型別(no_cuda 下亦可用);與 `.cu` 端 struct 同佈局。 |
| **river_cfr.rs** | `GpuRiverSolver`(RAII handle);`new`/`new_batched`(P4-B1 複本)/**`new_batched_spots(&[GpuUploadData])`(解庫 P0,per-slot 權重)**/`hand_counts`/`reduce_terminal_test`(S3)/`run_iteration`(S4)/`run_persistent`(S5)/`run_persistent_wave`(P1)/`download_strategy_regrets`/**`download_strategy_regrets_slot(slot)`(解庫 P0)**;診斷 `wave_occupancy()`、`bench_dense_terminal(...)`(M0 dense PoC microbench)、**`dense_terminal_eval(...)`(M1b dense 終端正確性 harness)** | 裝置狀態 RAII(Drop→`slab_river_free`)+ FFI 綁定(`#[repr(C)] SlabRiverInit`);no_cuda → `Err(-1)`。私有 `init_with_weights`(共用樹 + per-slot 串接權重)。 |
| **build.rs** | — | `cc`(cuda)→ `nvcc -arch=sm_120 -O3 -std=c++17 -Xcompiler=/utf-8`,編 `trivial.cu`+`river_cfr.cu`+`coop_probe.cu`、連 cudart;CUDA 偵測失敗 → `cfg(no_cuda)` stub。 |

`SlabGame::extract_gpu_upload_data()`(S1 抽取;P2 加 chance/iso/per-board 終端)在 **`slab-cfr/src/gpu_export.rs`**(`gpu` feature),非本 crate;gate `s1`–`s8`/`p1`/`p2a`/`p2b`(host 形狀)/`p2e`–`p2i`(turn+iso)/`p3a`–`p3c`(flop)/`p4`(速度)/`p4b1`(批次吞吐 + phase breakdown)/`p2f`/`p2h`/`p3b`(wave 收斂)/`b2_wide_river_*`(大sol global showdown 正確性)/`b2_wide_bench_gpu_vs_cpu`(大sol 速度)亦在該處。B2 平行終端由 oracle 收斂 gate(p2g/p2i/p3c/b2_wide_river_convergence)+ p2f/p2h/p3b/b2_wide_river_wave_converges(CI-fast 收斂)驗。

**解庫 dense 終端 R&D(M0→M1,取代 incl-excl 的演算法重設)**:M0 PoC(`bench_dense_terminal_t`/`bench_dense_tpr_t` + `slab_bench_dense_terminal`)證 **thread-per-hero-row + transposed arena `[v][h]` f32 = 非-bunching 5.2× / bunching 2.5×**(f64-acc 災難 ×1/64;warp-per-row 僅 1.3×;同板聚攏 L2 重用 grouped 36ms↔scattered 69ms 關鍵)。**M1b production kernel `dense_terminal_eval_k<Acc>` + FFI `slab_dense_terminal_eval`**:單板 thread-per-hero-row + transposed arena,FOLD=`payoff·Σreach·W`/SHOWDOWN=`Σreach·W·z`(z=win/lose/0 依強度),被阻擋英雄手整列 0→CFV=0。gate(在 `slab-cfr/src/gpu_dense_terminal.rs`)對 CPU `evaluate_*_bunching`:**f64-acc ~1e-7/bit-exact(數學+佈局證明)、f32-acc 3.27e-5(精度成本,遠優於 3e-3)**。M2 將以此 body 取代 `rcfr_terminal_block` 三支 incl-excl(bunching W=arena〔唯一可行法〕+ 非-bunching W=去牌 mask),wave 派工同板聚攏。bunching-OFF 保留 incl-excl 為 B=1 位元同決定性參照。

**M2 Step 1(首度 GPU bunching,river-only)**:`rcfr_dense_bunching_block`(block-cooperative thread-per-hero-row + transposed arena,full-H 空間)接進 wave —— `rcfr_terminal_block` 依 `GpuBunchTables.enabled` 分派(bunching→dense matvec、否則 incl-excl);wave kernel 加 `bt` 參數。上傳:`SlabRiverInit`/`slab_river_init` 加 per-board transposed arena + full-H by-hand strength(CSR by pair,off 長 1327)+ `bunching_num_combinations` + enabled 旗標(僅 enabled 時上傳;停用時 Rust 端空 Vec 懸空指標不解參考)。per-launch/single-block 參照路徑傳 `bunch_disabled()`(永走 incl-excl)。gate `m2_gpu_river_bunching_converges_to_cpu`(在 `slab-cfr/src/gpu_dense_terminal.rs`,#[ignore] release):GPU bunching 收斂到 CPU m2d Nash(expl 0.0022526、EV ∓6.911649、bunching_num_combinations 7297429)。非bunching → enabled=0 → incl-excl **位元同**(p1 B=1 bit-identity + p2g turn oracle 不變)。

**M2 Step 3(flop-initial 全解 = flop-lib 目標)完成**:`gpu_export.rs` chance `cf = base − bunching_num_dead_cards`(對齊 game.rs::chance_factor;`assert!` 防 u8 underflow)。`rcfr_dense_bunching_block` fold 改**三叉**(river→pair arena / turn→`arena_turn[turn_card]`〔CSR by turn card off 53〕/ flop→`arena_flop`〔單表〕);**pair/arena/str 解析移進 showdown 分支**(turn/flop-fold river_card==0xFF 不可進 gpu_card_pair_index → OOB)。`GpuBunchTables`/`SlabRiverInit`/`slab_river_init`/`free` 加 turn/flop arena。gate(gpu_dense_terminal.rs):`p3d`(turn-initial EV ∓7.003312 vs CPU ∓7.003328)、`p3e`(flop-initial EV ∓0.55515 vs ∓0.555152 Δ2.5e-6;三板態 fold + showdown + 2 層 chance + cf 43/42 全覆蓋)+ 非退化(策略差抓 fallback)。設計 + 對抗審查 workflow(wf_2eb7fe92 抓 3 HIGH:off-by-one 0..52、OOB fix、FFI 三層同序)。**剩餘**:Step 2 非bunching dense(valid-set+conflict mask,5.2× 速度);寬範圍 full-H arena 記憶體上限 → compact valid-set(未來);iso+bunching GPU 疊加。

**D 整合(register-block 終端,K=4)完成**:同板同型 ≤K 終端共用同一 arena 矩陣 W → 一次 load 跨 K reach 暫存器重用(GEMM 式)。`gpu_term_key=(turn<<9)|(river<<1)|is_fold`(**is_fold 入鍵必需**:river-fold 與 river-showdown 同板但 W 不同〔fold=純 arena;showdown=arena⊙sign〕,不可同 tile);`slab_river_init` 排序後切 ≤K 連續 tile(不跨鍵邊界)→ `d_tile_start`/`d_tile_count`/`num_tiles`(`Σcount==nt` fail-fast)。device fn **`rcfr_dense_bunching_block_kblock`**(代表節點解析 arena 段/型一次、`acc[K]`、per-k payoff/win-lose scalar、空段守衛、river_card==0xFF 防禦、runtime `k<count` 無哨兵);wave 終端相分派 `bt.enabled && !(phases&8)`→K-block 否則 per-terminal(bunching-dense 或 incl-excl,**非 bunching 位元同舊路徑**);`rcfr_persistent_wave` 加 `tile_start/tile_count/num_tiles` 參數;**`phases` bit3(8)= 驗證用「停用 K-block」開關**(走回 per-terminal dense → gate 逐位元比對 on/off)。**設計 workflow `wf_53bb8828`(4 facet + 4 對抗)→ GO_WITH_FIXES**;**與 per-terminal dense 逐位元相同**(同序累加 + scalar 施加位置對齊 + wave 無 atomic → 決定性 → 可 `==` 驗;gate `d_kblock_bit_identical_to_per_terminal` = 0 diff / 2.5M 值)。**效能**:flop-lib(961K)終端 140.30→88.98 ms/it = **1.58×**、整體 176.99→129.28 = **1.37×**、端到端 **49.76× vs CPU**(K=8 因暫存器壓力反退 1.12× → K=4 出貨)。`DENSE_KBLOCK_K` 一行 `#define` 可調。

### CUDA(`crates/slab-equity-cuda/cuda/`)

| 檔案 | 符號 | 說明 |
|------|------|------|
| **trivial.cu** | `slab_trivial_vector_add` | Phase G 向量加(toolchain 證明)。 |
| **river_cfr.cu** | `slab_river_init`/`free`(生命週期 + host BFS 拓樸/終端清單 + scratch 配置)、`slab_river_reduce_terminal`(S3)、`slab_river_run_iteration`(S4)、`slab_river_run_persistent`(S5)、`slab_river_run_persistent_wave`(P1)、`slab_river_download` | river/turn/flop CFR kernel + FFI。device fn:`rcfr_fold_cfv`/`rcfr_showdown_cfv`(終端 per-hand)、`rcfr_downsweep_hand`/`rcfr_terminal_node`/`rcfr_upsweep_hand`(sweep body,per-launch/持久/wave 共用 → 位元同);薄 kernel `rcfr_downsweep`/`rcfr_terminal`/`rcfr_upsweep` + 持久 `rcfr_persistent` + **多 block grid.sync `rcfr_persistent_wave`(P1)**。**P2 chance**:`rcfr_down_node`/`rcfr_up_node` chance 分支(`reach/cf` + f64 代表和 + 同構 gather);`GpuIsoTables`。**P3 flop**:終端表 `(turn,river)-pair index`(`gpu_card_pair_index`,off 1327)+ flop-fold 單表 `vf`。**P4-B1**:`rcfr_persistent_wave` batch 維度 + `phases` 遮罩(診斷)。**B2 O(N) 終端**:`rcfr_fold_block`(block-cooperative incl-excl)、`rcfr_showdown_seq`(thread-0 序列,決定性參照)、**`rcfr_showdown_parallel`**(smem 全平行:prefSum 掃 + `ShowdownSmem` per-card atomic 散射 + 每 hero 查詢)、**`rcfr_showdown_parallel_global`**(大sol:`GpuShowdownScratch` global 緩衝 + chunked block-wide scan,M>256 走此、不再退序列);`rcfr_terminal_block` 統一入口(wave 用平行 showdown、per-launch/single-block 用序列);wave 終端相改 block-per-(batch,terminal)、傳 per-block global scratch slice。**D register-block**:`gpu_term_key`(turn<<9\|river<<1\|is_fold)切同板同型 ≤K tile(`d_tile_start/d_tile_count/num_tiles`)、device fn `rcfr_dense_bunching_block_kblock`(`DENSE_KBLOCK_K=4`,共用 arena 一次解析、`acc[K]` 跨 K reach 重用、per-k scalar、逐位元等同 per-terminal)、wave bunching 終端相分派 `bt.enabled && !(phases&8)`→K-block(bit3=驗證用停用開關)。`RCFR_MAXA=16`(僅 decision;chance≤48 用 f64);`RCFR_MAX_SD=256`(showdown smem 快路上限,>256 走 global scratch 全平行)。 |

### 已知噪聲

`cc` 內部 compiler-family 偵測探針(`nvcc -E`)印數行 build-script `cargo:warning`(第三方、build-time-only、不影響正確性;**rustc-level 0 warning**)。

---

## Phase 2 進度(turn/flop)

- ✅ **P0** grid.sync de-risk(`coop_probe.cu`,多 block cooperative kernel 於 RTX 5070 Ti/WDDM/Blackwell 可用)。
- ✅ **P1** BFS-wave 多 block `grid.sync()` 持久 kernel(`rcfr_persistent_wave`):平行 `(該層節點×手)`、層間 grid barrier,river 對 per-launch 位元同 → 可擴展大樹基礎。
- ✅ **P2** turn:**chance fanout**(`rcfr_down_node`/`rcfr_up_node` chance 分支)+ **花色同構**(被消去牌 gather perm 還原,等價 CPU `chance_sum_with_iso`)+ **per-board 終端表**。e2_turn(iso-OFF)+ x2(iso-ON,驗 perm 方向)皆對 oracle 收斂。
- ✅ **P3** flop:2 層 chance(turn-deal cf=45 → river-deal cf=44)+ **兩層花色同構**(走既有 chance gather kernel,無 kernel 改動)+ **三板態終端**(flop-fold/turn-fold/river)。唯一改動 = 終端表索引泛化:river/showdown 由 river-card(off 53)改 **(turn,river)-pair index**(`gpu_card_pair_index`,off 1327;統一三板態)+ **flop-fold 單表**(`GpuTermTables.vf`)。mono-flop 對 oracle 收斂(EV ∓1.2401);pair-indexing 對 river/turn/iso 非回歸。
- ✅ **P4** 真正速度裁決(`p4_bench_turn_flop_gpu_vs_cpu`,wave vs CPU rayon):turn-e2 **0.64×**、wide-mono-flop **0.72×**(GPU 輸)、narrow-mono-flop **3.19×**(贏,但因 CPU 22 手向量化差)。**BFS-wave grid.sync-barrier-bound**(~100µs/barrier × ~2·players·tree-depth;wide-mono 15.5ms/it ÷ ~150 barriers)→ 樹越深越輸。
- ✅ **P5** Phase 2 文件同步(本檔 + README changelog + codemap.md + 記憶)。
- ✅ **P4-B1** 批次吞吐 + phase 遮罩計時(`rcfr_persistent_wave` 加 batch 維度 + phases 遮罩、`new_batched`/`run_persistent_wave_phases`、`p4b1_*`):**否證 barrier-bound**(每-spot 成本對 B 幾乎不變)。**`p4b1_phase_breakdown` 鐵證瓶頸**:turn-e2 6427µs/it 中 **終端 reduce 96%**(6187µs)、barrier 1%、down 1%、up 2%;flop-mono 終端 73%。→ 真瓶頸 = **O(N²) 終端 reduce**(S3 直接法),CFR 核心(down+up)僅 3% 已遠快於 CPU。批次治不了 compute-bound。B=1/phases=7 位元同單-spot(非回歸)。
- ✅ **B2 O(N) 平行終端 reduce(去牌 incl-excl)**:**fold + showdown 皆全平行** —— `rcfr_fold_block`(Stage A atomic 散射建 minus[52]+sum、Stage B 每 hero O(1))+ `rcfr_showdown_parallel`(prefSum 平行 inclusive scan + per-card opp 桶 atomic 散射 + 每 hero 平行查詢)。終端 6066→2405(平行 showdown)→**705µs**(再平行 fold)(turn)→ **turn-e2 單-spot 3.64×/批次 B128 4.23×、flop 1.57×/~1.69× = GPU 大幅勝 CPU**。oracle 收斂全過。代價:atomic 散射**非決定性** → wave-vs-per-launch 位元同 gate 改收斂式(p2f/p2h/p3b→wave-converges、p1/p4b1 容差化)。fold parallel 旗標僅 wave 開(`sd!=null`);per-launch/single-block 留 thread-0 決定性參照。設計 workflow `wf_ab97a27e-ca5`。規格 [M3-Phase2-B2-terminal-ON-spec.md](../M3-Phase2-B2-terminal-ON-spec.md)。
- ✅ **B2-大sol 泛化(>256 手/board 也全平行)**:`rcfr_showdown_parallel_global`(`GpuShowdownScratch` 4 個 per-block 偏移的 global 指標 + **chunked block-wide inclusive scan** 支援 M>blockDim;小固定陣列 `cardOff/cardCnt/cardPos[53]`+chunk-total scratch 借 `sd->pref` 續用 smem)**取代** 舊「>256 退 thread-0 序列」慢路。`slab_river_init` 掃 `term_strength_river_off` 算 `sd_cap=max(sol−2)`;`run_wave_impl` 配 `grid×cap`(僅 `sd_cap>256` 才配、否則 nullptr → 窄/中範圍零額外配置)。gate `b2_wide_river_*`(100% 範圍 river,**M=1081 ≫256** → 確走 global 路;CI-fast expl 0.005、release 2000 迭代 expl **0.00019** EV 零和)。**速度 `b2_wide_bench_gpu_vs_cpu`**:wide-turn(1128 手、M=1081、48-river fanout)**GPU 1.56× 勝 CPU**(深樹+寬 showdown 主場;narrow turn smem 快路 3.64× 更高、global 走 global memory 故較低但 >1);wide-river(river-only 小樹)0.14× 輸(無 fanout 餵不飽 SM、樹太小,非 showdown 慢)。adversarial review `wf_a714be93-95f`:3 候選 / **0 真實缺陷**。規格 §7。
- ✅ **解庫管線 P0**(架構 P0→P5 增量,設計 workflow `wf_c7e4b00b-c4b` 定案 = 同-topo co-residency 批次 + per-slot 表):**per-slot `initial_weights`**(B×H 串接、`slab_river_init` 配置、wave root-init 讀 `iw_opp[b*H+h]`)+ **`new_batched_spots(&[GpuUploadData])`**(slot 結構相等 assert + 權重串接)+ **per-slot 下載** `slab_river_download(...,slot)` / `download_strategy_regrets_slot`。gate `lib_p0_per_slot_weights_and_download`(兩 slot 同結構不同權重同 launch 各自收斂 Nash:expl0 0.0076/expl1 0.0095/cross 6.02)。B=1 位元同 + 4 heavy oracle 收斂 gate 全過(wave 路徑不變)。**關鍵**:slab 依範圍過濾手牌 → 不同範圍/board = 不同手集 → 多-board 批次須 per-slot 表(P3 紋理分桶)。非-wave 路徑(run_iteration/run_persistent)只解 slot 0(已記註)。
- ⬜ **解庫 P1–P5(未來)**:P1 等距偏移→前綴和(位元同)、P2 int16 GPU→儲存匯出橋 + 落盤格式、**P3 紋理分桶同尺寸群批次(真正多-board 紅利,turn B128 4.23×/flop B64 ~1.69× 級)**、P4 全異質 co-residency 二分派工、P5 可選常駐佇列 + stream 重疊。顆粒度/spot-set 範圍待使用者拍板。
- ⬜ **其他未來**:Linux/TCC(消 WDDM barrier 延遲,但 P4-B1 已證 barrier 非主因 → 效益有限);多 board 批次(吞吐已證對 compute-bound 無助益,僅省 launch)。
