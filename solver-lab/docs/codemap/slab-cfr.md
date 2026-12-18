# slab-cfr — 引擎核心(遊戲狀態 + DCFR+ 求解)

> 上層導覽:[../../codemap.md](../../codemap.md) | 計畫:[改造計畫/M1.md(C–H)](../../改造計畫/M1.md)、[M2.md](../../改造計畫/M2.md) | 設計:[Phase1-架構設計書.md §4](../../Phase1-架構設計書.md)
> 狀態:✅ **M1-C/D/E/F/G 完成**(DCFR+ 全街求解:river / turn〔1 層 chance〕/ **flop〔2 層 chance〕**)+ ✅ **M2-B/C/D 完成**(bunching 接進 SlabGame,river-initial)+ ✅ **M2-B2 solve 路徑**(turn/flop-initial bunching:`bunching_num_turn/flop` + river 表同構 skip)+ ✅ **equity 係數表 + interpreter equity 讀回**(`bunching_coef_turn/flop` + `equity()`/`cache_normalized_weights`,**root**;完整可導覽見 M4)+ ✅ **M1-X1 配置重用**(scratch pool,flop 解 2.6×)+ ✅ **M1-X2 花色同構**(chance 只建代表花色子 + solver swap 還原;精確不改解、樹縮 ~13×)+ ✅ **M1-X3 rayon 平行**(chance fanout 平行;per-node 儲存改 `CellVec`〔UnsafeCell 內部可變〕→ solver 持 `&[SlabNode]` 共享;5 重 gate 77→22s ≈ 3.4×)+ ✅ **Phase D int16 壓縮儲存**(block-FP,選用模式,容量砍半)+ ✅ **M4-1~4 interpreter 全鏈**(導覽 `back_to_root`/`play`/`apply_history` + 任意節點 `expected_values`/`equity` + 同構導覽〔M4-3 非-bunching / M4-3b bunching〕+ int16 interpreter + chance-node EV)+ ✅ **M3 GPU 上傳抽取**(`gpu_export.rs`,`gpu` feature;GPU 全-CFR 後端見 [slab-equity-cuda.md](./slab-equity-cuda.md))。
> **數值驗收(對 oracle)**:river **逐位元**、turn **1e-4**、flop **5e-6**(對稱 spot)、**bunching river 逐位元**(M2-D)、**bunching turn EV ∓7.003328 / flop EV ∓0.555152**(M2-B2)、**單花 flop 同構 49→23**(M1-X2)、**turn-init river 同構 48→22**、**equity 讀回(非 bunching + bunching flop/turn/mono-flop 的 WMEAN+樣本)對 oracle `game.equity()`<0.005**(`eq_oracle_*`)、**M4 interpreter 全鏈對 oracle gate**(`m4_2`/`m4_3`/`m4_3b`/`m4_4`)。平行結果與單執行緒**逐位元一致**。**全後翻 HU 精確核心 + bunching(river/turn/flop-initial)+ 同構 + 平行 + equity 讀回 + interpreter 全鏈完成**。下一步 = **M3 GPU 全-CFR 已完成(見 slab-equity-cuda.md);剩 M4-B 前端(外部)/ 批次建解庫**。

---

## 2026-12-09 無約束 `TB-2` 口徑、Hero 零到達保底、Exact-Continuation 與 5 局寬範圍 Flop 壓力測試

### 架構

在 [ddls.rs](../../crates/slab-cfr/src/ddls.rs) 修正三項關鍵 DDLS 與 `TB-2` 評測問題，使 Turn/Flop `TB-2` 成為無假 GO 的真實全樹可剝削度指標（鎖定的 `solver.rs` 與 `slab-equity-cuda` 均未改動）：
- **無約束最佳反應口徑**：`resolve_and_measure_tb2` 在完成 `reset_for_resolve` + `run_iterations` + `finalize` 後，先記 `locked_residual`，再暫時 `std::mem::take` 清空 `locked_nodes` / `locked_hand_masks` 呼叫 `compute_exploitability()` 取得真實 `unconstrained` 值後還原鎖狀態（防止 `best_cfv_recursive` 因鎖定節點拒絕英雄偏離而放行假 GO）。
- **Hero 零到達（Zero-Reach）邊界保底資料流**：`ddls_recursive` 於 4 處邊界先經過 `boundary_hero_floored_reach`（對手無未阻擋 reach 則直接回 0；否則維持對手 `r_opp` 不變，對英雄根範圍內未阻擋手施加 `max(eps)` 或在全 0 時暫代 `init_hero`），再以 `(eff_oop, eff_ip)` 同算 `boundary_z_scale` 與 PBS，使 `Z_sub` 對消並給予敗局動作正確負 CFV，消除盲目正遺憾；`ddls_avg_cfv_recursive` 維持 raw reach 以保留 `TB-5` 零和性。
- **Exact-Continuation Flop `TB-2` 驗證流**：以輕量截斷樹 `SlabGame::new_ddls_flop_truncated` 執行 `ddls_run_iterations_flop`，再由 `snapshot_and_splice_flop_strategies` 暫時覆寫所有 Flop 決策節點平均策略進已收斂的完整 `exact` 樹、算無約束 `compute_exploitability()` 後還原原策略——消除冷重解 off-path 偽誤差且加速 ~4×。

### 模塊

- `crates/slab-cfr/src/ddls.rs`：
  - 新增 `pub struct Tb2Exploitability`、`resolve_and_measure_tb2`、`boundary_hero_floored_reach`、`ddls_tb2_locked_resolve_exploitability_detail`、`ddls_tb2_flop_locked_resolve_exploitability_detail`、`snapshot_and_splice_flop_strategies` 與 `pub fn ddls_tb2_flop_exact_continuation_exploitability`。
  - 新增並更新測試：`tb2_flop_turn_boundary_splice_matches_direct_turn_subgame`（3v3 `pot=100, stack=200, 50%` 單邊界誤差 `<= 1e-3`）、`tb2_turn_exact_river_oracle_and_zeronet_control`（`ExactRiverOracle 0.077%` vs `ZeroNet 36.491%`）、`tb2_flop_exact_turn_oracle_matches_full_flop_exploitability`（`ExactTurnOracle 1.995%` vs `ZeroNet 26.552%`），與 5 局真實 `charts.json` 寬範圍壓力測試 `tb2_flop_wide_preflop_onnx_stress`（`--features inference`）。
- `crates/slab-cfr/src/solver.rs`：未改動。
- **實測結果**：
  - 單元測試：`cargo test --release -p slab-cfr --features tier-b --lib` **76 passed, 0 failed, 24 ignored**；`cargo test -p slab-cfr --lib` **46 passed, 0 failed, 20 ignored**。
  - 原 3 局無約束 ONNX（`new_100k` vs `legacy_1m`）：`e3_flop_75` `16.015%` vs `86.813%`、`flop_matched_spr3` `5.277%` (`root_l1=0.02398`) vs `57.437%`、`flop_matched_spr9` `46.183%` vs `184.824%`；River `TB-2`（`cfvnet_p1c_bweighted.onnx`）`35.635% pot`（舊 `locked_res=0.001%`）；Flop `TB-5` 零和維持 `-0.000000 pot`。
  - 5 局真實寬範圍 Flop 壓力測試（`zero_net` / 舊版 `1M` / 新版 `100k`）：`3bp_co_vs_btn_dry` `62.339% / 53.060% / 6.441%`、`3bp_bb_vs_btn_wet` `49.281% / 43.197% / 7.774%`、`srp_bb_vs_utg_spr9` `134.373% / 118.607% / 18.736%`、`srp_bb_vs_co_spr6` `142.275% / 102.800% / 11.987%`、`srp_bb_vs_btn_spr35` `39.622% / 29.834% / 8.956%`（新版皆比舊版低 **3.3×–8.6×**）。

## 2026-12-09 DDLS 邊界 `Z_sub / Z_root` 歸一化修補與 Flop `TB-2` 評測框架

### 架構

修正 [ddls.rs](../../crates/slab-cfr/src/ddls.rs) 中 DDLS 邊界拼接的尺度一致性問題，並建立 Turn-Net 截斷的 Flop `TB-2` 兩段式驗證流（鎖定的 `solver.rs` 與 `slab-equity-cuda` 均未改動）：
- **邊界歸一化資料流**：子局 CFVnet 輸出係依子局有效組合數 `Z_sub = num_combinations(r_oop, r_ip, boundary_board)` 歸一化，而主樹 `slab-cfr` 終端與非邊界子樹則依根局 `Z_root = game.num_combinations`（及 chance 除數 `cf`）歸一化。於全部 4 處邊界回填點套用 `boundary_z_scale = Z_sub / Z_root` 並除以 `cf`，消除低 reach 分支相對 Fold 節點的倍率失真，使 `rsum_spr` 與既有 CFVnet 皆與父樹維持代數等價。
- **Flop `TB-2` 兩段式驗證流**：以 Turn-Net DDLS 求解完整 Flop 博弈樹 → 透過 `lock_flop_decision_nodes` 鎖定所有 Flop 決策節點策略 → 以完整 CPU DCFR+ 重解 Turn/River 子樹並計算整體 exploitability（對照未鎖定精確解下界與 root 策略 L1）。

### 模塊

- `crates/slab-cfr/src/ddls.rs`：
  - 新增 `O(H0 + H1)` 排容組合數計算 `boundary_num_combinations` 與縮放係數 `boundary_z_scale`，套用於 `ddls_river_root_splice`、`ddls_turn_root_splice`、`ddls_recursive`（chance 批次）與 `ddls_avg_cfv_recursive`（chance 批次）；`gather_boundary_cfv_into` / `gather_turn_boundary_cfv_into` 維持不變。
  - 新增 `lock_flop_decision_nodes` 與 `pub fn ddls_tb2_flop_locked_resolve_exploitability`。
  - 新增單元測試 `boundary_num_combinations_matches_bruteforce_disjoint_sum`、`tb2_flop_exact_turn_oracle_matches_full_flop_exploitability`（以即時 Turn Oracle `ExactTurnOracleNet` 驗證 Flop `TB-2` 達 `0.097% pot`），及 `--features inference` 的 `#[ignore] tb2_flop_onnx_locked_resolve_exploitability`；補齊 `#[cfg(feature = "inference")] mod tests` 缺少的 `AtomicBool`、`Mutex` 匯入。
- `crates/slab-cfr/src/solver.rs`：未改動（維持鎖定 CPU oracle）。
- **實測結果**：
  - 單元測試：`cargo test --release -p slab-cfr --features tier-b --lib` **74 passed, 0 failed, 24 ignored**；`cargo test -p slab-cfr --lib` **46 passed, 0 failed, 20 ignored**。
  - Flop `TB-2`（`cfvnet_turn_gpu_v2_100k.onnx` 100k vs `cfvnet_turn.onnx` 1M，Go/No-Go `<= 2.0% pot`）：`e3_flop_75` `0.003%` vs `0.008%`、`flop_matched_spr3` `0.001%` (`root_l1=0.00595`) vs `0.003%` (`root_l1=0.66667`)、`flop_matched_spr9` **`0.310%`** (`NN-gap=0.245%`, `root_l1=0.15660`) vs `0.781%` (`NN-gap=0.717%`, `root_l1=0.37952`)，皆 **GO**。
  - Flop `TB-5`（`e3_flop, iters=1, turn_batch_samples=588`）：新版 `zero_sum_gap_per_pot = -0.000000` vs 舊版 `-0.016513`。
  - River-Net `TB-2` 回歸（`cfvnet_p1c_bweighted.onnx`, `tiny_turn_game`）：`expl_ddls = 0.0004 (0.000% pot), GO`。

## 2026-11-23 solve_iteration_root_cfv

### 架構

`solve_iteration` 原本丟棄 `solve_recursive` 算出的根 CFV;現在由新的 `solve_iteration_root_cfv` 回傳兩玩家根 CFV(當前迭代策略、籌碼單位、player 1 在 player 0 更新後計算),`solve_iteration` 委派並丟棄,更新路徑不變。用途:[slab-nn-export](slab-nn-export.md) 的 `value_avg_probe`(A) 實驗(結果 NO-GO,正式標籤維持平均策略)。

### 模塊

- `solver.rs`:`SlabGame::solve_iteration_root_cfv`(新增)、`SlabGame::solve_iteration`(改委派)。

## 2026-08-03 Stage10 terminal metadata K-tile retired (NO-GO)

### 架構

The temporary Stage10 terminal tile dispatch was removed after one fixed start208 B16/500 pair. Correctness/resource checks passed, but candidate core was slower (`22.1485315 s` versus `21.9929344 s`, `-0.707486764%` improvement), so the candidate is retired. No solver, FFI, ABI, or production kernel change remains.

### 模塊

- `src/gpu_export.rs`: existing upload/tile metadata remains unchanged.
- Evidence: `../../data/stage10_terminal_meta_ktile_20260803/`; status is retired/no-go.

## 2026-08-03 Stage9 lb2_10k_v1 run2000_r3 completed, aggregate NO-GO

### Architecture

No `slab-cfr` solver or kernel source changed. The existing persistent-wave
caller produced the raw 10,000-record output under the locked Stage9 flags;
the exporter-level aggregate gate remained authoritative.

### Modules

- `src/gpu_export.rs`: no code change and no new ABI or buffer path.
- Raw finite, unreachable-zero, fractional, zero-sum, and index checks passed;
  the exporter manifest is still `INCOMPLETE` because `batch_workloads=0`.
- CPU parity remains `DIAGNOSTIC_ONLY`; evidence is
  `../../data/stage9_lb2_10k_v1_20260803/run2000_r3/final-summary.json`.

## 2026-08-03 Stage7 -> Stage9 formal256 zero-code lineage gate PASS

### Architecture

The existing `slab-cfr` GPU batch caller and persistent-wave path were reused
unchanged. Only `SLAB_GPU_UP_NA3_FASTPATH=0` versus Stage9 `=1` differed; no
solver, FFI, ABI, buffer, or synchronization code changed.

### Modules

- `src/gpu_export.rs`: baseline formal256 completed once; existing Stage9 raw
  output was compared offline without a second GPU run.
- All 256 identity records, X/Y, finite, unreachable-zero, and zero-sum gates
  passed. CPU parity remains `DIAGNOSTIC_ONLY` at
  `0.0020538307726383209`; no tolerance changed. Optimizer regression is
  **PASS**; no 10k run.
- Evidence: `../../data/formal_stage7_stage9_lineage_gate_20260803/`.

## 2026-08-03 Record192 per-iteration entry-path state-divergence diagnostic

### Architecture

The diagnostic reused the existing CPU/GPU solver iteration and state
download helpers for record192 checkpoints 1 through 500. Its entry path was
`GpuRiverSolver::run_iteration`; formal256 uses
`solve_gpu_weight_batch_blobs -> run_persistent_wave`. It did not alter solver
behavior, FFI, ABI, synchronization, gates, or tolerances.

### Modules

- `slab-cfr`: the first internal regret hash difference appeared at checkpoint
  1; the first mapped strategy difference appeared at checkpoint 2, flat index
  1241, node 0, owner 0, action 1, hand 426.
- Temporary visibility plumbing was removed after the single exit-0 run.
  Status: **PER_ITERATION_ENTRY_PATH_STATE_DIVERGENCE_DIAGNOSTIC**; no
  production feature was added and this is not formal batch parity.
- r6 checkpoint-8 full-vector diagnostic `y_max_abs` was
  `0.00010634759382810444`; raw `root_y` arrays were not retained, so no max
  index can be independently recomputed. The canonical formal record192 gate
  remains **NO-GO** at `0.0020538307726383209` at flat2178/IP canonical hand852.
- Record192 dynamic shared is `19200 B = 24*800`; old `19320 B` is superseded
  audit lineage, corrected in
  `../../data/formal_record192_state_probe_r6_20260803/dynamic-shared-correction.json`.
- Evidence: `../../data/formal_record192_state_probe_r6_20260803/aggregate-summary.md`.

## 2026-08-03 Record192 state probe r6 identity ready

### Architecture

Only temporary test plumbing was added to expose the existing solver and
discount helper to the retained record192 state probe. No production solver,
FFI, ABI, gate, or tolerance behavior changed.

### Modules

- `slab-cfr`: temporary public visibility is retained until the next probe
  instruction; no test or GPU kernel was run.
- Status: **RECORD192_STATE_PROBE_PRE_RUN_IDENTITY_READY**.
- Evidence: `../../data/formal_record192_state_probe_r6_identity/identity-summary.md`.

## 2026-08-03 Record192 internal-state probe NO-GO

### Architecture

The temporary probe intended to compare CPU and GPU strategy/regret state at
record192 by reusing existing solver and scratch interfaces. It stopped before
solver construction at the resource gate: `140 regs/1 block-SM/grid70`, not
the required `<=128 regs/2 blocks-SM/grid140`.

### Modules

- `slab-cfr`: temporary public plumbing was removed; no solver, FFI, ABI,
  synchronization, gate, or tolerance behavior changed.
- Status: **RECORD192_STATE_PROBE_NO_GO**; no first divergence is available.
- Evidence: `../../data/formal_record192_state_divergence_probe_20260803/gate-summary.md`.

## 2026-08-03 Stage9 formal parity root probe NO-GO

### Architecture

No CFR algorithm or CUDA caller changed. The formal matrix compared the locked
Stage9 generic and NA3 paths on the same start96/start192 workloads, with CPU
replay and existing topology closure retained as independent checks.

### Modules

- `slab-cfr`: A/B outputs stayed bit-exact and all four GPU invocations exited
  0; CPU500 repeats also stayed bit-exact. The unchanged GPU-to-CPU Y gate is
  **NO-GO** at `0.00020676851272583008` and `0.0020538307726383209`, classified
  as shared reference divergence.
- No strategy/regret download, 256/10k batch, or new solver run followed.
- Evidence:
  `../../data/formal_stage9_parity_root_probe_20260803/aggregate-summary.md`.

## 架構

**第五輪 hot/cold 實驗（2026-12-18，未部署）**：同樹 E3 Flop 自研節點為 272 B、開源 64 B；兩種冷欄位延後配置實驗均在部分案例有改善，但 int16 Turn 退步。集中式版本短測 Flop 1.440→1.228 s，Turn 0.736→0.775 s、int16 Turn 0.964→1.062 s。完整測試因未授權遙測端點遭安全攔截，故回退至第四輪正式版；既有 per-node storage 架構不變。

## 2026-08-03 Stage9 formal256 CLI pilot NO-GO

### Architecture

The actual batch CLI reached the CFR/GPU solve path and completed all 16 B16
chunks. The formal parity gate failed, so no completed resume or 10k run was
started and no speed claim is attached.

### Modules

- `slab-cfr`: raw diagnostics remain preserved; no code or solver retry was
  performed.
- Latest batch status: **PILOT_NO_GO**. Evidence:
  `../../data/stage9_batch_cli_ready_20260803/pilot/formal256_20260803_082333/summary.md`.

## 2026-08-03 Stage9 batch CLI ready

### Architecture

The correct release CLI and candidate cubin are ready for the existing batch
caller. The safe parser check did not enter CFR or CUDA execution, so no speed
result is attached to this status.

### Modules

- `slab-cfr`: no solver execution in the identity check.
- Stage9 resource identity remains `126 regs/0 spill/2 blocks/grid140` with
  canonical shared memory; pilot and 10k are still pending.
- Latest batch status: **CLI_READY**.
- Evidence: `../../data/stage9_batch_cli_ready_20260803/summary.md`.

## 2026-08-03 Stage9 batch pilot identity gate

### Architecture

The locked binary/resource and no-solver preflight gates passed, but the
supplied executable was a Rust test harness and did not enter the exporter or
CFR batch caller. No GPU solve, checkpoint, or timing result was produced.

### Modules

- `slab-cfr`: no solver or kernel execution in this pilot attempt.
- Stage9 formal A/B result remains the latest valid performance evidence;
  this pilot is **NOT_RUN/NO-GO**, not a speed result.
- Evidence: `../../data/stage9_batch_pilot_20260803/pilot_20260803_080813/`.

## 2026-08-03 Stage9 formal start208 adaptive result

### Architecture

The existing GPU export/CFR caller and fixed-topology wave path were run with
the locked NA3 A/B binaries in three independent pairs. No caller, FFI, buffer,
ABI, or solver source changed during execution. The adaptive decision is based
on paired core timing, not the embedded legacy probe threshold.

### Modules

- `src/gpu_export.rs`: existing timing/resource and fixed-topology boundaries
  supplied the formal records; all six runs passed correctness and resource
  gates.
- A/B resources stayed `124/126 regs`, `0 spill/912 stack`, `2 blocks/SM`,
  `grid140`, user shared `8752/19320/28072 B`, physical `29096 B`.
- Paired core median improvement was `2.779701%`; Stage9 adaptive speed is
  **GO**. B `126 regs` remains P2; embedded legacy formal-driver speed is
  separately **NO_GO**.
- Evidence: `../../data/formal_start208_stage9_up_na3_fastpath_20260803/formal_r3_20260803_072716/aggregate-summary.md`.

## 2026-08-03 Stage9 na=3 CPU preflight

### Architecture

The static proxy follows the actual two-sided `rcfr_up_node` pass-player
traversal: each decision node's `na` is multiplied by the corresponding hand
count. It is not a weighted visit or runtime timing estimate. OOP/IP/combined
proxy work is `8,380,768/8,380,768/16,761,536`, and the `na=3` proxy share is
`51.018809%`. No `gpu_export`, buffer, FFI, or ABI code changed.

### Modules

- `src/gpu_export.rs`: no Stage9 production histogram code was added or kept.
- `slab-equity-cuda` caller semantics: reference only; no CUDA build or GPU
  execution.
- Evidence: `../../data/formal_start208_stage9_na3_preflight_20260803/histogram.md`.

## 2026-08-03 Stage9 r3 controlled GPU smoke

### Architecture

The existing `slab-cfr` GPU tests exercised both sides of the locked NA3 A/B
build: the wide `M=1081` wave and the small `M<=256` fallback fixture. No FFI,
ABI, buffer, or solver source changed during the run.

### Modules

- `src/gpu_export.rs`: wide exploitability and small strategy/regret smoke
  passed on A/B; A/B shared resource remained equal except the known B `126`
  register P2 exception.
- `slab-nn-export`: fixed-topology X/Y test passed with X bit-exact and Y
  `<=2e-4`.
- Evidence: `../../data/formal_start208_stage9_up_na3_fastpath_20260803/smoke_r3_20260803_071723/summary.md`.

## 2026-08-03 Stage9 up-sweep na=3 fast path pre-smoke

### Architecture

The existing `gpu_export`/FFI and GPU buffer layout are unchanged. Stage9 is
limited to the CUDA up-sweep implementation and its compile/runtime identity;
the CPU contract verifies NA3=0 fallback and NA3=1 source order without a
kernel launch. The CUDA source guard independently defaults NA3 to 0, rejects
invalid values, and requires NA2=1 for NA3=1.

### Modules

- `src/gpu_export.rs`: unchanged caller and resource contract; occupancy
  diagnostic reports `2 blocks/SM`, `grid=140`, and shared
  `8752/19320/28072 B` on both builds.
- `slab-equity-cuda`: NA3 codegen is the sole algorithm selector difference;
  Stage8 direct layout and Stage6 cache path are not present/enabled.
- The preflight was `45.067497%` na=3 decision nodes and `51.018809%`
  unweighted static proxy; prior incidents are superseded and excluded. The
  r3 resource query remained `2 blocks/SM`, `0 spill`, and shared
  `8752/19320/28072 B` on both builds.
- Evidence: `../../data/formal_start208_stage9_up_na3_fastpath_20260803/aggregate-summary.md`.

## 2026-08-03 Stage7 fresh lock restored

### 架構

Fresh native CUDA A/B smoke 重新鎖定 Stage7 UP_NA2=0/1；兩側只差該
selector，Stage8 direct selector 已退休且不在 source/build contract 中。
Executable SHA 差異由 metadata 造成，cubin/SASS 與歷史 Stage7 artifacts
一致。

### 模塊

- `src/gpu_export.rs`：wide、XY、small、topology/board smoke 與 resource
  helper 均通過；沒有啟動 formal speed 或大批 solve。
- Evidence：`../../data/formal_start208_stage8_retirement_20260803/stage7-relock_20260803/gate-summary.md`。

## 2026-08-03 Stage8 retirement

### 架構

Stage8 direct hand producer、GpuUploadData 欄位、resource metadata 與專屬
descriptor contract 已移除；既有 static bucket rank/prefix、Stage7 up-sweep
與前序 GPU data flow 保留。Stage8 adaptive formal 的 correctness/resource
證據不刪除，速度狀態為 **NO-GO / neutral；retired**。

### 模塊

- `src/gpu_export.rs`：移除 direct hand vector、timing/memory fields 與
  Stage8 專屬 descriptor assertions。
- `slab-equity-cuda` upload path：回到 Stage7 rank-only layout，無新增
  buffer/ABI。
- Evidence: `../../data/formal_start208_stage8_direct_bucket_hand_20260803_adaptive_20260803_052340/aggregate-summary.md`。

## 2026-08-03 Stage8 direct bucket-hand isolated adaptive formal

### 架構

鎖定的 r2-final A/B binary 已完成三組 sequential formal pair；六次 run
的 correctness、resource、topology、board 全通過。pair-median core
改善 `0.751143%`；另有 absolute-median-derived `0.866001%`，低於
speed GO 的 `1.0%` 門檻，因此最新狀態為
correctness/resource PASS、speed NO-GO/neutral，未啟動大批 solve。

### 模塊

- `src/gpu_export.rs`：formal X/Y、finite、unreachable-zero、zero-sum、
  timing 與 resource evidence。
- `slab-equity-cuda`：DIRECT=0/1 runtime lookup/fallback formal exercise。
- Evidence：`../../data/formal_start208_stage8_direct_bucket_hand_20260803_adaptive_20260803_052340/aggregate-summary.md`。

## 2026-08-03 Stage8 direct bucket-hand controlled GPU smoke

### 架構

鎖定的 r2-final A/B native CUDA binary 已完成受控 GPU smoke；DIRECT=0/1
之外的 Stage5/Stage7 flags、topology 與 resource 相同。wide M>256、small
M<=256 fallback、descriptor equality、terminal parity 與 zero-sum convergence
皆通過；正式 start208 B16/500 未執行。

### 模塊

- `src/gpu_export.rs`：wide descriptor、small fallback、CPU/GPU parity、
  terminal/convergence 與 occupancy smoke。
- `slab-equity-cuda`：direct bucket-hand lookup 與既有 rank fallback 的
  runtime exercise。
- Evidence：`../../data/formal_start208_stage8_direct_bucket_hand_20260803_r2/smoke_20260803_051240/summary.md`。

## 2026-08-03 Stage8 direct bucket-hand layout r2 P2 pre-smoke

### 架構

`slab-cfr` keeps the existing rank descriptor and producer equality while its
CPU descriptor test checks direct hand indices against existing player hand
counts across all pairs and empty/small-M cases. The r2 resource helper is 2
blocks/SM on both sides, but 126 registers is recorded as a P2 exception, not
Stage7 resource parity; no GPU smoke/formal run was made.

### 模塊

- `src/gpu_export.rs`：producer equality and direct hand-count CPU assertion。
- `slab-equity-cuda` validator/FFI：CUDA bound and pointer-scope correction。
- Evidence：[Stage8 r2 summary](../../data/formal_start208_stage8_direct_bucket_hand_20260803_r2/summary.md)。

## 2026-08-03 Stage8 terminal direct bucket-hand layout (pre-review NO-GO)

### 架構

`slab-cfr` produces the optional `showdown_bucket_hand` companion descriptor
from the existing CSR rank entries. It preserves rank consumers, offsets,
cleanup, and the Stage4/6/7 paths; the current entry is evidence-only because
the fresh persistent-wave build reports 126 registers versus the required
<=124 gate。

### 模塊

- `src/gpu_export.rs`：host descriptor production, size accounting, upload
  contract and CPU CSR equality test。
- `slab-equity-cuda` FFI/CUDA modules: selector-gated pointer/length and device
  validation/lookup contract。
- Evidence：`data/formal_start208_stage8_direct_bucket_hand_20260803_prereview/`。

## 2026-08-03 Stage7 up-sweep na==2 fast path

### 架構

The CFR export path keeps its existing `rcfr_up_node` caller chain and
resource contract. Stage7 is a compile-time default-off specialization for
two-action owner nodes only; its numeric operation order mirrors the original
loop, while chance/terminal/locked/player-mapping and `na!=2` use the prior
logic.

### 模塊

- `gpu_export.rs`: unchanged FFI/resource and formal timing surface; no new
  ABI or buffer is required.
- `river_cfr.cu`: contains the selector-gated two-action up-sweep branch and
  leaves the existing `rcfr_upsweep_hand` and persistent-wave synchronization
  intact.
- Formal preflight: existing topology evidence has node/action totals but no
  persisted action-arity histogram, so `na==2` prevalence is not quantified.
- Reviewer P1 correction keeps the fast branch's original zero-init and
  sig0-then-sig1 `ncfv` accumulation order; pre-P1 artifacts are excluded.
- P1 r2 fresh baseline/candidate smoke passed the shared resource contract,
  wide `M=1081`, and X/Y correctness including X bit-exact; no formal
  production A/B was run. Evidence: `data/formal_start208_stage7_up_na2_fastpath_20260803/r2_p1/`.
- P2 was a formatting-only nn-export assertion cleanup; fresh r3 resource,
  wide, and X/Y smoke passed on both selectors. The subsequent three-pair
  adaptive formal passed all six runtime gates with baseline SHA
  `E7473DD2408A99B3216FC9A6785F28F0115ACC072E98D0244C8B6572FAF1CE93` and
  candidate SHA
  `4A7AAA091AD41F52AB32431EBF34BE5565075618B4E9D599864E4F83046BFADA`.
  Median core improvement `2.890330642%` and median wall improvement
  `2.093166787%` satisfy the adaptive speed GO rule; no large batch was run.
  Evidence: `data/formal_start208_stage7_up_na2_fastpath_20260803_adaptive_20260803/`.

## 2026-08-03 Stage6 cache static bucket offsets formal adaptive result

### Architecture

The CFR export path completed the Stage6 cache selector formal A/B run without
changing the solver algorithm, FFI, buffers, dynamic shared layout, or
numerical ordering. All three pairs used the existing Stage5 resource and
topology contract.

### Modules

- `gpu_export.rs`: reports the unchanged static/dynamic/physical resource
  fields and formal timing metrics.
- `river_cfr.cu`: supplies the cached bucket-offset path under the strict
  selector while preserving the Stage4 fused-off contract.
- Formal result: three valid pairs passed X bit-exact, Y tolerance, finite,
  unreachable-zero, zero-sum, topology, SHA, and resource gates. Core median
  improvement was `0.251407%`; wall median improvement was `0.258210%`, with
  pair spread crossing zero.
- Evidence:
  `data/formal_start208_stage6_cache_bucket_off_20260803_adaptive_20260803/`.

## 2026-08-03 Stage6 r3 fused-off contract correction

### 架構

The CFR test/export harness follows the Stage5 dynamic-shared resource
contract. Cache selector 1 is only paired with fused selector 0, and the
existing M=1081 wide test remains the global-path correctness smoke.

### 模塊

- `gpu_export.rs`: reports active blocks, grid, static/dynamic/total shared
  bytes through the existing occupancy helper.
- R3 evidence:
  `data/formal_start208_stage6_cache_bucket_off_20260803_r3/`.

## 2026-08-03 Stage6 cache static bucket offsets

### Architecture

Stage6 does not change the CFR host/device interface or the numeric
showdown algorithm. The existing static bucket descriptor remains the source
of truth; CUDA only caches its per-pair offsets in the existing shared
cardOff[53] array.

### Modules

- gpu_export: existing m <= u16::MAX contract proves the cached offset
  span fits the existing signed shared slot.
- river_cfr.cu: selector-gated cache load and lookup reuse after the
  existing barrier; Stage4 fused code remains untouched.
- Evidence: data/formal_start208_stage6_cache_bucket_off_20260803/.
- R2 smoke evidence: data/formal_start208_stage6_cache_bucket_off_20260803_r2/;
  both selectors passed descriptor, wide GPU, fixed-topology X/Y, finite,
  zero-sum, and resource checks. Formal start208 production was not run.

## 2026-08-03 Stage5 dynamic shared showdown production isolated GO

### 架構

Stage5 keeps the existing CFR algorithm and host/device interfaces. Only the
strict dynamic-shared candidate changes the global scratch placement; runtime
resource evidence distinguishes user bytes from the CUDA driver reserve.

### 模塊

- gpu_export: preserves the shared-memory contract and resource fields.
- river_cfr: consumes the Stage5 global scratch layout without changing
  numerical order, barriers, or formulas.
- Evidence: data/formal_start208_stage5_dynamic_shared_20260803/.
- Three valid pairs passed; median core improvement is 4.441197% and wall
  improvement is 3.953693%.

## 2026-08-02 Stage5 dynamic shared showdown (build/test only)

### Architecture

The GPU export layer keeps the existing Stage4 hero=1/fused=0 upload and
workspace accounting. It re-exports the checked Stage5 dynamic-shared byte
contract for host tests and formal resource metadata; no new host buffer or
ABI is introduced by the default-off path.

### Modules

- `src/gpu_export.rs`: re-exports `dynamic_shared_showdown_bytes` and retains
  the existing wave/profile resource structures.
- `slab-equity-cuda`: owns the CUDA launch-time layout and byte helper.
- Evidence target: `data/formal_start208_stage5_dynamic_shared_*_20260802/`.

## 2026-08-02 Stage5 P1 dynamic shared preflight/resource correction (build/test only)

### Architecture

GPU memory estimation and diagnostic callers pass their real `sd_cap` to the
CUDA occupancy helper. The typed result carries static/dynamic/total shared
bytes, grid, active blocks, shared limit, and limiter mask without changing
the solver algorithm.

### Modules

- `src/gpu_export.rs`: re-exports and consumes the corrected occupancy result;
  event records preserve separate shared-memory fields.
- Evidence target: `data/formal_start208_stage5_dynamic_shared_*_r2/`.

## 2026-08-02 Stage4 fused card prefix isolated A/B runtime

### Architecture

The formal spot used the existing static hero/card-prefix upload and solve
flow with event profiling off. Baseline and candidate produced matching X/Y
bytes, topology, zero-sum metrics, and resource metadata; timing remains an
isolated one-shot result rather than a production speed claim.

### Modules

- `src/gpu_export.rs`: runtime profile and workspace reporting remained
  unchanged; no additional scratch was introduced.
- Evidence: `data/formal_start208_stage4_fused_card_prefix_20260802/ab_run1-summary.md`.

## 2026-08-02 Stage4 fused card prefix host mirror (build/test only)

### Architecture

The existing static bucket prefix host test now contains a small pure-host
mirror for the old raw-fill-then-prefix operation and the fused direct-load
operation. Both use the existing 52-bucket offsets and f64 accumulation; the
test compares exact `to_bits()` output for empty buckets, ties, base offsets,
and the final card boundary.

### Modules

- `src/gpu_export.rs`: focused numeric equivalence coverage only; no new
  module, buffer, ABI, or runtime path.
- Evidence: `data/formal_start208_stage4_fused_card_prefix_20260802/`.

## 2026-08-02 Stage3 runtime attribution phase/whole/hero (three-run GO)

### Architecture

The phase profile captured waves 223..226 with event-weighted closure; global
profiles captured the selected whole and hero-query components independently.
Correctness gates remain separate from the existing production speed NO_GO.

### Modules

- Phase records retain mean/min/max shares, 140 blocks/buffers, and closure.
- Global records retain total cycles, per-block span, calls, and selector name.
- Evidence: data/formal_start208_stage3_runtime_attribution_20260802/.

## 2026-08-02 Stage3 runtime attribution attempt (stopped at phase gate)

### Architecture

The requested phase-to-global runtime sequence is gated by compile identity,
GPU preflight, and runtime configuration before formal probe execution. The
phase attempt stopped at the launch-bound configuration gate.

### Modules

- No CUDA workload was accepted by the phase harness.
- Whole and hero were not executed after the phase failure.
- Incident evidence is under
  data/formal_start208_stage3_runtime_attribution_20260802/phase/.

## 2026-08-02 Stage3 profile attribution fresh build evidence (GPU not run)

### Architecture

Host-only phase and global profile tests cover the four-wave phase attribution
and global component selector contracts while the three fresh nn-export
harnesses are built independently.

### Modules

- Existing phase/global synthetic tests are recorded per profile target.
- The runtime formal driver remains unexecuted in this build-only gate.
- Evidence is linked from the project codemap under the three Stage3 profile
  directories.

## 2026-08-02 Stage3 r4 three-run aggregate

### Architecture

The host-side experiment records three A/B pairs with both execution orders.
The candidate median is `25.6990641 s` core and `31.805 s` outer wall versus
baseline `29.7004345 s` and `35.582 s`; spread is kept separate from the
median comparison.

### Modules

- `src/gpu_export.rs` remains unchanged during runtime; its existing hero
  bounds bytes and correctness metadata are read from each probe manifest.
- Aggregate JSON, summaries, raw artifacts, and manifests are under the r4
  experiment directory.

## 2026-08-02 Stage3 r4 isolated A-B runtime

### Architecture

The host matched-probe evidence compares the existing Stage2 `1/1/0` path with
hero bounds `1/1/1` without changing the host builder. Both runs passed the
same X/topology/hash and Y tolerance gates; the candidate added the expected
flat `u16` hero-bound bytes only.

### Modules

- `src/gpu_export.rs` evidence reports A host/device hero bytes `0/0` and B
  `454344/454344` per player, with the existing static shared bytes unchanged.
- The isolated timing result is `13.4724%` core and `10.6149%` wall improvement;
  raw artifacts and no-rerun identity are under the r4 data directory.

## 2026-08-02 Stage3 r3 rc995 root correction: empty pair segments

### Architecture

The host contract mirror follows the flat CSR rule used by CUDA: segment
length `0` or `>=2` is accepted and length `1` is rejected. It covers both
empty sides, each one-sided-empty case, malformed segments, nonempty
sentinels, and six-value hero bounds. The production builder and flat layout
are unchanged.

### Modules

- `src/gpu_export.rs`: extends the existing test module with the contract
  mirror; no new test framework or production abstraction.
- r2/r3 runtime incident artifacts are preserved; r4 build/check evidence is
  under `data/formal_start208_stage3_hero_bounds_candidate_20260802_r4/`.
- The r4 harness SHA is
  `56003CE2287318ECE1BFBB528A5405E4E381825B7DE25AAB2F7E721CC8AEA301`; wide,
  linear, empty-contract, and prefix host tests passed.

## 2026-08-02 Stage3 isolated hero bounds A-B run1

### Architecture

The runtime isolation pairs the existing static card-bucket/prefix path with
hero bounds disabled (`1/1/0`) before testing hero bounds enabled (`1/1/1`).
The A run preserved X/topology/hash and Y tolerance gates and reported zero
hero-bounds bytes. The B run stopped before solve output, so this experiment
does not establish an isolated hero timing improvement.

### Modules

- `src/gpu_export.rs` remains the host descriptor owner; no code path was
  changed for this runtime-only experiment.
- Evidence is under `data/formal_start208_stage3_hero_bounds_20260802_r2/`,
  with raw per-side artifacts and the correction-safe summary.

## 2026-08-02 Stage3 incident correction: final bucket boundary

### Architecture

The existing wide static descriptor test now proves that the final pair's
card51 boundary is the last offset (`1326*53-1`) and equals the rank length.
It exercises the existing host builder without adding a test framework or
changing solver behavior.

### Modules

- `src/gpu_export.rs`: minimal assertion added to
  `static_showdown_bucket_descriptor_matches_csr`.
- The CUDA validator correction is owned by `slab-equity-cuda`; no host/GPU
  algorithm was changed.
- Evidence lineage: `data/formal_start208_stage3_hero_bounds_candidate_20260802_r3/`.

## 2026-08-02 Stage3 static hero bounds (GPU not run)

### Architecture

`SlabGame::extract_gpu_upload_data` creates hero bounds only when the compiled
hero flag is enabled. The flat per-player vector is exactly six `u16` values
per existing `term_strength_river` item; each pair's first/last CSR sentinels
remain six zeroes. Values use `partition_point` over the opponent CSR and its
static bucket rank slices, preserving the kernel's player/opponent/card mapping.
The bounds vector is carried through the existing upload object and its memory
lengths are copied into GPU timing/report metadata as L0/L1 host/device bytes.
`GpuMemEstimate::hero_bounds` separately accounts for the new device bytes, so
the existing terminal/other components are not double-counted. The production
builder uses `partition_point`; the host equality test uses an independent
linear first-`>=`/first-`>` reference for ties and empty buckets.

For isolated-A benchmarking, the baseline is Stage2 static/prefix with hero
bounds off (`1/1/0`). The earlier `0/0/0` build is retained as an overall
baseline only and is not comparable as the Stage3 isolated-A baseline.

### Modules

- `src/gpu_export.rs`: CSR-aligned host construction and wide direct-scan test
  covering empty buckets, ties, strict lower/upper bounds, two-card order,
  sentinels, u16 range, and static-off empty data.
- `slab-equity-cuda::GpuUploadData`: flat `hero_bounds` ownership; no new
  offset array or abstraction.
- Evidence: `data/formal_start208_stage3_hero_bounds_20260802/` plus r2
  baseline/candidate fresh release build logs, harness fingerprints, and memory
  accounting output in `data/formal_start208_stage3_hero_bounds_20260802_r2/`.

### 2026-08-02 Stage2 static card-bucket prefix host gate (GPU not run)

#### Architecture

The host upload descriptor remains the Stage1 static card-bucket contract. The
Stage2 host boundary is deliberately small: it compares direct bucket sums
with an inclusive-prefix implementation for empty buckets, ties, strict
below/above bounds, and two hero cards. It does not add a host array or alter
the upload ABI. The wide descriptor fixture still requires `M>256` and checks
CSR rank multiplicity, card membership, sorted bucket strengths, and offsets.

#### Modules

- `src/gpu_export.rs`: contains `static_bucket_prefix_math_matches_direct_scan` and the existing `static_showdown_bucket_descriptor_matches_csr` wide test.
- `slab-equity-cuda::card_bucket_prefix_enabled`: exposes only compile-time capability state for the strict build matrix; no runtime GPU path is invoked by these tests.
- Evidence: `data/formal_start208_stage2_prefix_20260802/` contains baseline prefix-0, static-only prefix-0, candidate prefix-1, rejection, release-check, and diff-check artifacts.

### 2026-08-02 Stage2 sequential A/B run1

#### Architecture

The formal host validation accepted both one-pass runs: X and topology/hash
identity remained exact, and Y was checked with the existing numeric tolerance
instead of an unnecessary bit-exact requirement.

#### Modules

- `src/gpu_export.rs`: supplied the existing resource/correctness boundary used by the formal driver; no code path was changed for the experiment.
- Evidence: `data/formal_start208_stage2_prefix_20260802/ab_run1-summary.md` records finite, unreachable-zero, zero-sum, Y tolerance, and timing results.

### 2026-08-02 Stage2 gate correction (GPU not run)

#### Architecture

Only rustfmt-required formatting was applied to the wide descriptor assertion
and direct-vs-prefix host test. The test logic and Stage2 algorithm remain
unchanged; the remaining rustfmt report is confined to unrelated dirty hunks.

#### Modules

- `src/gpu_export.rs`: rerun `static_bucket_prefix_math_matches_direct_scan` and `static_showdown_bucket_descriptor_matches_csr`; both passed.
- Evidence: `data/formal_start208_stage2_prefix_20260802/gate-correction/` records test output, scoped release check, and harness SHA recheck.

### 2026-07-30 Stage1 static card buckets (GPU not run)

#### 架構

`SlabGame::extract_gpu_upload_data` keeps the existing per-player river strength CSR ordering. When `SLAB_GPU_STATIC_CARD_BUCKETS=1`, it emits 1326 pair records, each with 53 absolute `u32` offsets (`card0..card52/end`) and a `u16` rank list containing each original segment rank exactly twice, once for each private card. No sorting or hero-bound/prefix/scan rewrite is included. Default `0` leaves both vectors empty and leaves the upload and legacy CUDA path unchanged.

#### 模塊

- `src/gpu_export.rs`: builds descriptors using the existing `term_strength_river`, `term_strength_river_off`, and `private_cards`; validates offsets, sentinels, card membership, rank multiplicity/order, and `u16` bounds in `static_showdown_bucket_descriptor_matches_csr`.
- `crates/slab-equity-cuda/src/{gpu_types.rs,river_cfr.rs}`: carries descriptor ownership through the existing upload/init ABI without adding a driver or `main.rs` path.
- The descriptor test uses `wide_river_game()` and requires `max M>256`; static-off baseline asserts both descriptor vectors are empty. Formal parity keeps X/topology bit-exact and uses the existing numeric tolerance for Y; Y bit-exactness is not a gate.
- Evidence: `data/formal_start208_static_buckets_20260730_r1/` records formal baseline/candidate harness paths and SHA-256, invalid fail-close, mode matrix, wide descriptor tests, scoped feature-gpu release check, and `git diff --check`. No GPU was run.

## 2026-07-30 r3 start208 phase canary

### 架構

The existing event-aware profile wrapper supplied four phase records for waves `223..226` and weighted `[down, terminal, up, other]` by each device-event elapsed time. All records and aggregate used `140` blocks and `140` buffer blocks; terminal was the dominant phase/block-time proxy at `0.734492405`. No wall-time critical-path claim is made.

### 模塊

- `src/gpu_export.rs`: phase record validation, closure and independent event-weighted aggregate remained the acceptance boundary.
- Evidence: `data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attr_gpu_probe_20260730_r3/validation-summary-r3.json`, `.md`, `phase-amdahl-proxy.json`, and `device-event-profile-overhead.json`.

## 2026-07-30 phase resource-gate correction

### 架構

The phase attribution host validator remains unchanged by the resource correction. Its synthetic four-wave test uses distinct event elapsed times and shares, validates waves `223..226`, `140` blocks/buffer, enabled state, closure, and the explicitly weighted aggregate. The r2 CUDA resource decision is recorded as `126/0/0`, final `SHARED=9800`, and equivalent to the prior `125` occupancy gate; no GPU was run.

### 模塊

- `src/gpu_export.rs`: mode matrix, four-wave bounds, finite share/closure validation, and event-weighted aggregate test.
- `data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attribution_candidate_20260730_r2/`: non-GPU test transcripts and resource-gate correction lineage; the original stop result remains untouched.

## 2026-07-30 r3 P0 capture-direction correction

### 架構

The `slab-cfr` host profiler and weighted synthetic tests were not changed. The r2 source P0 was in CUDA `run_wave_impl`, where global/phase runtime flags were incorrectly compared for equality with capture-pointer presence. r3 preserves the host mode matrix, four-wave/140-block/closure checks, and the profiled C-entrypoint contract while allowing null normal-wave capture.

### 模塊

- `src/gpu_export.rs`: unchanged mode matrix, four-wave validation, and event-weighted aggregate tests.
- `data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attribution_candidate_20260730_r3/`: source-condition lineage and fresh non-GPU gate evidence.

**M-B2c TB-1-flop (2026-07-22)**: `ddls::tests::tb1_flop_ddls_bit_identical_to_oracle_when_no_truncation` uses a local copy of the existing e3 flop fixture because `game.rs` test helpers are sibling-private. It runs oracle `run_iterations` versus DDLS `ZeroNet` with `truncate_at_turn=false` and `truncate_at_river=false`, then checks node/row shapes and all regret/strategy `to_bits()` values. Q2 recommends forward reach; Q4 starts with full-tree exploitability; Q5 preserves the existing single-net entry point. The dual-network production turn-splice is now implemented by `ddls_run_iterations_flop` and the recursive single/batch APIs.
**M-B2c TB-2 foundation (2026-07-22)**: `ddls.rs` exposes `is_turn_root_boundary` and `turn_root_pbs`, plus turn-card-blocked canonical reach scatter, turn-root pot scaling, and local-hand CFV gather. These helpers are consumed by the dual-network recursive turn-splice path; focused tests independently verify fixed pot `160`, distinct OOP/IP sentinel mapping, and flop/turn/empty-river board slots.
**M-B2c TB-4 PASS (2026-07-22)**: `SlabGame::new_ddls_flop_truncated` adds a DDLS-only builder cutoff; count/build share one turn-boundary predicate, retained boundaries have empty descendants, and full-tree solver/value/exploitability APIs fail fast via O(1) metadata, including direct `solve_iteration` entry. Direct predicate positive/negative coverage protects chance-first semantics. e3 measured `191,844 -> 156` nodes and `32,000,640 -> 10,500` bytes.
**M-B2c TB-5 probe (2026-07-22)**: ignored `tb5_e3_truncated_onnx_profile_probe` loads Turn-Net through `OnnxCfvNet`, runs truncated e3 through `ddls_run_iterations_flop`, and obtains fixed-profile vectors through `ddls_bootstrap_root_cfv_flop`. It records batch calls/samples, finite values, root frequencies, and OOP/IP per-pot values; it is not a production metric/API or true exploitability/NashConv gate.
**Sampler safety (2026-07-23)**: `SlabGame::set_initial_weights` validates every active turn/river suit-isomorphism swap in release builds and rejects non-orbit weights. The GPU batch scalar divisor is safe only as a positive scalar for strategy solving when the downloaded strategy is followed by CPU `set_initial_weights` and true-weight label recomputation; it is not a general per-slot `num_combinations` solution, and other uses must not claim safety.
The same probe's one-batch diagnostic (49 samples per phase) records run/profile reach sum, nonzero, fractional, and positive ranges. At 5 iterations, run reach contains fractional values and profile reach is materially sparser/scaled, so it is a deployment-vs-training distribution diagnostic rather than a production correction.

**職責**:引擎心臟 —— 把 slab-tree 的動作樹 + slab-core 的範圍/牌組成可解的**遊戲狀態**(`SlabGame`/`SlabNode`),並(M1-E)跑 **DCFR+** 迭代求 GTO。

**GPU weight-batch export(2026-07-23)**:gpu_export.rs 的 run_gpu_wave_chunks 統一單筆與 batch 的 WDDM-safe 分塊 launch。SlabGame::solve_gpu_weight_batch_blobs 以同一個 immutable 遊戲結構複製多組 initial_weights，透過 P0 的 new_batched_spots 在同一 wave 解多個 slot，並逐 slot 下載 strategy blob。樹、私牌、終端表與 normalizer 取結構 slot；normalizer 對每個 slot 僅是正 scalar，只有在策略下載後由 CPU 以真實 reach `set_initial_weights` 重算 labels 時才可沿用此策略不變量。它不代表 CUDA per-slot `num_combinations` 已安全；其他直接取用 scalar 的用途仍拒絕宣稱安全。空 batch 回空結果；權重長度不符或 locked strategy 會拒絕，batch 固定 f32 scratch。

**★ 核心架構決定:per-node storage(解 R5-H2 / R7-RUST-2)+ M1-X3 內部可變**
- oracle 用全域 `Vec<u8>` + `*mut u8` raw pointer 管理 strategy/regret;本實作改為**每個 `SlabNode` 自帶 `strategy`/`regrets`/`cfvalues`**。
- **M1 核心(X3 前)**:三欄為 `Vec<f32>`,**零 raw pointer、零 RefCell、零 unsafe、零全域別名**;solver 持 `&mut [SlabNode]`、arena index 逐層遍歷(不持跨節點 `&mut`)。
- **M1-X3(平行)**:三欄改 `CellVec`(`UnsafeCell<Vec<f32>>`)——**受控引入 unsafe 內部可變**(使用者拍板,對齊 oracle 的 `MutexLike`〔本質即 UnsafeCell〕)。solver 改持 **`&[SlabNode]` 共享**,經 `CellVec::as_mut_slice(&self)` 寫入 → chance fanout 不相交子樹可平行(rayon)。**SAFETY 不變量**:任一節點儲存任一時刻至多 1 執行緒存取(每節點唯一遞迴路徑 + 平行只在 chance、各 task 不相交子樹〔建樹 `next_free` 連續預配保證〕+ 雙玩家 pass 序列)。經 **5 維對抗式驗證 workflow 全 sound、0 defect**;`vec_mut(&mut self)` 供 resize/初始化(安全路徑)。
- 取捨:比全域 storage 多些配置;**契合 R7-ALGO-2 per-node int16 scale**(int16=M1-X1 原規劃)。deviation 記於 `storage.rs` / `node.rs::CellVec`。

**範圍**:**river-only**(turn+river 給定、無 chance)+ **turn-initial(M1-F)**(turn 給定、river=None;**river-deal chance 節點按 48 張未發牌展開**,每張綁定 river 複製 river 子樹)。`node_arena` 由 slab-tree `ActionTree` 經 `NodeView` 走訪建(chance 節點 `is_chance()`,抽象樹僅 1 子模板 → build 時 fanout)。G(flop)再加一層 turn-deal chance(49 子)。

**★ 板態感知終端(M1-F/G 關鍵)**:`evaluate_terminal` 依**節點自身的 `node.turn`/`node.river`** 三路選 valid_indices(📌 oracle evaluation.rs:49-55):
- `river=Some` → `(turn,river)` pair 表(`valid_indices_river[pair]`;showdown 用 `hand_strength[pair]`);
- `turn=Some,river=None`(**turn-fold**)→ per-turn 表 `valid_indices_turn[turn.index()]`;
- `turn=None,river=None`(**flop-fold**)→ `valid_indices_flop`。

showdown 恆在 river(turn/flop 終端只會是 fold)。`EvalData` 持**全表**(flop + per-turn + per-pair),終端自解板態 → 無需把 pair 穿線過遞迴。`chance_factor`:turn-deal=45、river-deal=44(`node.turn.is_none()` 判別,3 層自動正確)。

**★ 統一資料準備(M1-G)**:`init_valid_indices_{flop,turn,river}` + `init_hand_strength` 四方法以 `card_config` 的 turn/river 是否給定加**約束**,自適應三板態(river-init 1 格 / turn-init 該 turn 的 48 / flop-init 全 1176),`check_and_init` 無條件呼叫即可。`valid_indices_turn` 外層改以 **turn card index(0..52)** 定址(對齊 oracle base.rs:52)。river-init 結果與舊單格版逐位元相同(E2 不變)。**建樹機制 `build_tree_recursive`/`count_action_nodes_with_board` M1-F 即通用**(`dealing_turn=parent_turn.is_none()`),flop-init 無需改樹碼。

**★ bunching dispatch(M2-B/C river-initial + M2-B2 turn/flop-initial)**:`SlabGame` 加 `bunching_num_combinations:f64`、`bunching_arena:Vec<f32>`、`bunching_strength:Vec<[Vec<u16>;2]>`、`bunching_num_river:[Vec<Vec<usize>>;2]` + **M2-B2** `bunching_num_turn:[Vec<Vec<usize>>;2]`(turn 層 fold,原始 turn card 定址)、`bunching_num_flop:[Vec<usize>;2]`(flop 層 fold)+ `set_bunching_effect(&BunchingData)`(near-verbatim port base.rs:805-1108,三種 initial_state)。終端評估依 **`bunching_num_dead_cards==0`** dispatch:`==0` → M1 路徑(**嚴格等同**,回歸 gate);`>0` → bunching 路徑(`evaluate_bunching`/`evaluate_terminal_bunching` → `slab_equity::evaluate_{fold,showdown}_bunching`)。**fold 終端分街分派**索引表:river-fold→`num_river[pair]`、turn-fold→`num_turn[turn]`、flop-fold→`num_flop`(📌 base.rs:279-285);**showdown 必在 river**(全板)。arena `index 0=dummy 0.0` 哨兵;mask 不含 flop(由 `result_{4,5,6}cards` 內部 `compress_mask` 處理);`bunching_num_combinations`=Σ player0 權重,**分街於第一個權重區塊算**(flop/turn/river-num[0],📌 base.rs:857/916/980,arena 區塊順序對齊 oracle)。**M2-B2 同構整合**:turn/flop-initial 起 river(及 flop-initial 的 turn)chance 存在 → river 表 `possible` 加 `skip_turn_mask` + `iso_card_river[turn花色]` skip(📌 base.rs:926-987),只留代表 (turn,river);river-initial 時同構表全空 → skip 為 no-op(無回歸)。**設計**:oracle 各 initial_state 早回傳前的 `assign_zero_weights` 對 EV/exploitability 皆**嚴格 no-op**(arena 對稱)→ slab 不複製。**範圍**:river/turn/flop-initial **solve 路徑**。

**★ equity 係數表 + interpreter equity 讀回(root)**:`bunching_coef_turn:[Vec<Vec<usize>>;2]`、`bunching_coef_flop:[Vec<usize>;2]`(base.rs:995-1185;`set_bunching_effect_internal` 3-i/3-j 建，寬範圍且 Flop 初始局面依 turn 平行建係數、小範圍及固定 Turn 走序列；每個 turn 的 river 累加序不變)+ `normalized_weights`/`is_normalized_weight_cached`。讀回 API:`cache_normalized_weights`(bunching 用 `bunching_num_*`+arena / 非 bunching 用 `same_hand_index`,base.rs:439-552)、`equity()`(base.rs:602-648)、`equity_internal`(枚舉 board,base.rs:1109-1180)、`equity_internal_bunching`(flop/turn 用係數表、river 用 num,base.rs:1183-1242)。**這些只供讀回、不在 solve 路徑**(solve 終端只用 `bunching_num_*`)。**equity 與 solve 無關**(攤牌權益)。**root only**:`turn_swap/river_swap` 恆 None → 省略 oracle 的 `apply_swap`(對抗式驗證確認當前正確、屬 M4 前置陷阱 → 3 處標 `M4-SWAP` 註解;完整可導覽 interpreter 待 M4)。詳見 [改造計畫/M2.md](../../改造計畫/M2.md)、[審查備忘-架構.md](../../審查備忘-架構.md)。

**★ 花色同構(M1-X2,精確不改解)**:`CardConfig::isomorphism`(near-verbatim port card.rs:247-432)在 `check_and_init` 算出 6 欄(`isomorphism_{ref,card,swap}_{turn,river}`):`suit_isomorphism` 花色等價類(雙方 range `is_suit_isomorphic` + flop/turn rankset 相等)→ 被消去花色的牌對映到代表花色。**建樹**(`build_tree_recursive`/`count_action_nodes_with_board` 經 `chance_skip_mask`)chance 節點**只展開代表花色子**(turn-deal skip=`isomorphism_card_turn`、river-deal skip=`isomorphism_card_river[turn 花色]`)→ 樹大幅縮減(單花 flop turn-deal 49→23);**count 由「乘 N」改「逐代表加總」**(各代表子樹大小可不同,`assert_eq!` 守 count=build)。**solver**(`chance_sum_with_iso`)代表子 f64 加總後,對每個被消去牌取其代表子 CFV、`apply_swap`(花色互換 hand 索引)還原其視角加總、再 swap 復原(📌 solver.rs:198-219 + base.rs:85-101)。同構資料以 ref 接進 `EvalData`;**全空(無同構)時迴圈 0 次 → 與無同構逐位元一致**(river-init/turn-init Qc/flop Qh8d3c 回歸 gate 不動)。`chance_factor`(45/44)不受同構影響。

**資料流**:`SlabGame::new(card_config, tree_config)` → `init_hands`(範圍×board → private_cards/initial_weights)→ `hand_strength`(7 張 `slab_eval::Hand::evaluate` 升冪+哨兵)→ `check_card_config`(num_combinations/valid_indices/same_hand_index)→ **`isomorphism`(M1-X2,6 欄,建樹前)** → `build_node_arena`(走 ActionTree,chance 只建代表花色子)→ `allocate_memory`(per-node Vec resize)。求解(M1-E)在終端呼叫 `evaluate` → dispatch 到 slab-equity(M1-D);chance 分支經 `chance_sum_with_iso` 還原同構牌;bunching 啟用時(M2)`set_bunching_effect` 在 `new()` 後呼叫(只讀 hand_strength/private_cards、寫 bunching 欄)。

**Tier B Phase 1.5b 量測資料流**:`p15_spot_b_fixed_policy_boundary_error_probe` 先精確解 spot B turn 樹取得固定平均策略與 `semi` CFV,再以同一策略讓各 ONNX 網路只替換 river-root 邊界,由 `WeightedBoundaryDiag` 以 root reach 權重輸出 S1、絕對 RMSE、真值標準差、尺度校正與相關性。這只屬測試探針,不改 DDLS 主路徑。

**ONNX probe 路徑流**:ignored inference test 從 `SLAB_CFVNET_ONNX` 取路徑；絕對路徑或測試 CWD 下可讀的相對路徑直接使用，否則 `onnx_path_from_env` 由 `CARGO_MANIFEST_DIR/../..` 回退至 solver-lab 工作根，令 `data/<model>.onnx` 在 Cargo crate 工作目錄下仍可載入。

**Tier B Phase 1c' 真實子賽局資料流**:`ddls.rs` 以平均策略和 acting range 取樣公開 action → `belief_update_action` 更新該方 reach → `SlabGame::new_from_history(card_config, ActionTree, history)` 從原 action tree 的 history subtree 建下一局 → `set_initial_weights` 驗證 reach 並重算 `num_combinations` → 再解與 harvest river-root PBS。`p1c_true_history_harvest` 是 ignored 批量入口，輪替 A 深樹、B 乾窄、C 連張、D 極化乾面的 deep turn pool；D 讓強 made hand 和低 suited bluff/draw 同時成為初始 reach。它接受 `SLAB_P1C_{GAMES,ITERS,STEPS,OUT}`，依實際 pool 長度選 spot，並將樣本寫為既有 `slab-nn-export/v1` `.bin/.json`；terminal、river chance 與 all-in 後沒有 river-root label 都結束該條 episode。正式 A/B/C/D 各 50 條、300-iter、最多三步 run 已產出 152,400 筆（3.163 GiB），record/manifest 一致。`root_bet_amount` 與 `root_prev_action` 讓 interpreter 回 root 後的 call/raise 仍承接既有下注帳；bunching 目前明確拒絕動態換 reach，避免靜默錯用舊表。

**整合史(R7)**:porter 原稿在 slab-cfr 內違規對 slab-tree 私有 `ActionTreeNode` `impl trait`、假設不存在的 `root_node_internal()` → 改為「slab-tree 加公開 `NodeView`,slab-cfr 走訪改用之」。

---

**2026-12-18 CPU Bunching arena 建置**：river 權重表先依原本 player→公牌 pair→hero 手牌順序分配 offset（衝突手 offset=0），預算各段長度並一次擴充 arena。以 `split_at_mut` 拆成互不重疊的 board 輸出段，總值數達 1,000,000 且多個 board 時交由 Rayon scope 平行填寫；小表序列填寫以避開派工開銷。共享唯讀預算手牌 mask，無額外大表副本、無新增 unsafe。turn 係數在 Flop 初始且雙方手牌數乘積達 4096 時按 turn 平行計算，依 turn 順序收集並平坦化；每筆 f64 河牌加總及 f32 轉換保持原本次序。當配置超出可分配 arena 大小時清除部分建置資料並回報錯誤。新測試驗證 rainbow/mono-flop 的 1 與 4 threads 完整 arena 逐位元一致，且逐手核對 river 權重與阻擋。CFR 遞迴核心及 GPU 不修改。

**2026-12-18 CPU CFR 求解核心第三輪（使用者授權修改原鎖定 `solver.rs`）**：在 root 求解、best-response、CFV/finalize 及各 chance worker 將 depth-indexed Scratch 改用 `ScratchLease` 的執行緒本地快取。遞迴前取出所有權，遞迴期間不持 TLS 可變借用；巢狀 task 取得獨立暫存區，回收時每執行緒至多保留兩組、每組容量上限 2 MiB（使用中的 scratch 不受快取上限限制）。Regret Matching 合併正遺憾截斷與逐手分母累加並用 `normalize_rows` 原始除法；平均策略採等長列 zip，未鎖定 f32 DCFR 遺憾更新與 CFV 扣除在同一遍完成；chance 的 f64 聚合改為 action-major 連續走訪，對手 reach 乘法改成等長切片 zip。保留逐手動作加總序、浮點精度、DCFR 係數、節點鎖定語意與壓縮資料格式。未保留較慢的巢狀排程試驗；GPU、DDLS 獨立遞迴與 API 未修改。新增 scratch 巢狀隔離、容量回收與 f32/i16/u16 正規化逐位元測試；Tier B 無截斷 oracle gate 仍通過。

## 模塊(`crates/slab-cfr/src/`)

**實驗紀錄**：`node.rs` / `game.rs` 的 cold descriptor、grouped cold-block 程式已回退；實驗 patch、二進位與測量 JSON 保留於工作根 `report_tmp/`，未部署。預定 cold block lifecycle 及模式切換測試尚未執行。

**M-B2c TB-1-flop**: `ddls::tests::tb1_flop_ddls_bit_identical_to_oracle_when_no_truncation` 是 `ddls.rs` 內的最小 e3 flop 基線，使用 oracle `run_iterations` 與 DDLS `ZeroNet`，明確關閉 turn/river truncation，驗證 node/row 形狀及所有 regrets/strategy 的 `to_bits()` 相等；正式 dual-network turn-splice 已由 `ddls_run_iterations_flop` 與 recursive single/batch APIs 接上。
**M-B2c TB-2 foundation**: `is_turn_root_boundary`、`turn_root_pbs` 與 turn-specific gather/scatter helper 已加入 `ddls.rs`，並由 dual-network recursive turn-splice 使用；測試獨立驗證固定 pot `160`、OOP/IP 不同 sentinel 的 canonical/local mapping、flop/turn board one-hot、river slot zero 與 turn-blocked combos。
**Sampler safety**: `game.rs::set_initial_weights` now owns active orbit validation and cache refresh; `slab-nn-export` uses `forward_sparse_fractional_v2_orbit` with deterministic compatible-hand pruning and a release `1e-5` target zero-sum gate. The prior v1 probe is retained as `INVALID_DO_NOT_TRAIN`.

**GPU batch API 追加**:gpu_export.rs 現除單筆 solve_gpu_blob 與 progress 版本外，提供 solve_gpu_weight_batch_blobs；它是 slab-nn-export 的共同手牌宇宙 batch 後端，不改 CPU DCFR+ 路徑或既有單筆 GPU 解語意。scalar divisor 的安全邊界限定為「正 scalar、下載策略、CPU true-weight label recomputation」流程。

| 檔案 | 公開 API | 說明 |
|------|---------|------|
| **lib.rs** | `pub use node::SlabNode`、`game::{CardConfig,SlabGame}`、`storage::STORAGE_MODEL`、`pub mod compress`、`pub mod simd` | crate 入口。 |
| **compress.rs**(Phase D) | `encode_signed_slice`/`encode_unsigned_slice`/`decode_signed_into`/`decode_unsigned_into`/`slice_absolute_max`/`slice_nonnegative_max` + 常數 | int16/u16 block-FP encode/decode kernel(near-verbatim port oracle `utility.rs:123-228`)。**用 Rust 飽和轉型取代 `to_int_unchecked` → 消陷阱①②(邊界 overflow/符號翻轉)且對有限資料逐位元同 oracle**;無號保留 `trunc+0.49999997`(陷阱②);decoder 乘法式防 scale=0 NaN(陷阱④)。誤差界 ≤ scale/65534(有號)/ scale/131070(無號)。5 單元測試。 |
| **simd.rs**(Spike B,2026-06-15) | `node_cfv_mac(res,strat,cfv,num_actions)`(`res[h]=Σ_a strat·cfv`)/`node_cfv_sum(res,cfv,num_actions)`(`res[h]=Σ_a cfv`)+ 私有 `mac_avx512`/`sum_avx512`(AVX-512 kernel)/`mac_scalar`/`sum_scalar`(fallback + 測試黃金參考) | **顯式 SIMD node-CFV reduction**(`solve_recursive` 兩個逐迭代熱 reduction 改呼叫之)。繞 LLVM 別名牆(`result` 是 `frame.cfv` 同 scratch-pool 子片、證不出不重疊 → 自動向量化失敗退化純量);**沿 hand 維度** register-blocked AVX-512(16-wide,每 tile 在 zmm 累加完整 action 迴圈後 store 一次)、**`vmulps` 後 `vaddps` 非 FMA**、tail 走純量 → 每個 `result[h]` 的 a 加總序不變 → **逐位元等價**(`bit_identity_{mac,sum}` 對隨機輸入斷言 `to_bits()` 相等 + oracle gate)。**`cfg(target_feature="avx512f")` 靜態派發**(target-cpu=native 直呼、非 AVX-512 fallback 純量 → 零 SIGILL);**kernel 無 `#[target_feature]` + `#[inline]`**(關鍵:`#[target_feature]` 禁止內聯 → 每節點數百萬次非內聯呼叫反而 −5% 慢;靠全域特徵 + 內聯才得淨增益)。實測 per-iter −1~3%(reduction 記憶體/快取受限 → 天花板低;真大塊在終端評估 56-62%)。3 單元測試。 |
| **node.rs** | `SlabNode{...,strategy/regrets/cfvalues/**cfvalues_ip**: CellVec, strategy_c/regrets_c/cfvalues_c: CompCell}` + `has_cfvalues_ip()`(M4-2)+ `CellVec`(M1-X3)+ `CompCell<T>`(Phase D)+ `impl GameNode` | 安全版 PostFlopNode(去 raw pointer)。`is_terminal/is_chance` 用 `player` 旗標位元;`play(a)=children.start+a`(arena index)。**M1-X3 `CellVec`**:`UnsafeCell<Vec<f32>>` 內部可變(`as_slice`/`as_mut_slice(&self)`〔unsafe〕/`vec_mut(&mut self)`/`len`),讓 solver 經 `&[SlabNode]` 共享寫入 → chance fanout 平行;附安全不變量(單寫者/節點)。`unsafe impl Send+Sync` 由此不變量正當化。9 trait 測試。**Phase D `CompCell<T>`**:`UnsafeCell<Vec<T>>`(i16/u16)+`UnsafeCell<f32> scale`,**scale 內部可變從 `&self` 寫(解陷阱⑤:hot path 只有 `&SlabNode`)**;三壓縮欄(strategy_c:u16 / regrets_c:i16 / cfvalues_c:i16,獨立非 oracle storage2 aliasing)。 |
| **game.rs** | `CardConfig{range:[Range;2],flop:[Card;3],turn/river:Option<Card>}`、`SlabGame`(+M2 bunching 欄)、`SlabGame::new/hand_strength_for_river/valid_indices_for_river/memory_usage/auto_fp16/set_bunching_effect/reset_bunching_effect/cache_normalized_weights/equity` + 模組常數 **`FP16_HAND_THRESHOLD: usize = 700`** + free fn **`auto_fp16(h0,h1)`**(寬範圍自動 fp16 單一門檻來源;`serve`/`build-lib`/`gpu_estimate` 共用 → 估算與實解 fp16 判定一致)+ `impl Game` | 遊戲狀態 + 建構 + Game 實作 + **interpreter 任意導覽節點 EV/equity 讀回(M4-1 導覽 + M4-2 `cache_normalized_weights`/`equity` 用 `interp_weights`+導覽板;EV 在 solver.rs)**。`evaluate()`(**M1-D 已接**):歸零 result(`MaybeUninit→f32`)後依 `bunching_num_dead_cards==0` dispatch —— M1 路徑算 amount_win/lose 後依 `PLAYER_FOLD_FLAG` 走 `slab_equity::terminal_fold`/`terminal_showdown_norake`;bunching 路徑(M2-C)走 `evaluate_bunching` → `slab_equity::evaluate_{fold,showdown}_bunching`。`chance_factor` = **(45/44) − bunching_num_dead_cards**(M2 參數化;bunching off=45/44)。**M2-B/B2**:`set_bunching_effect`/`reset_bunching_effect`/`set_bunching_effect_internal`(river/turn/flop-initial 三種;`bunching_num_turn/flop` + river 表同構 skip + `push_vec_to_arena_f32`；`fill_bunching_river_rows` 依預先分配的 offset 平行填寬表、turn equity 係數依 turn 分工;turn 未發前的 flop-num 早算 num_combinations)+ 評估端 fold 分街分派。`build_node_arena`/`build_tree_recursive`/`count_action_nodes` 經 `NodeView` 走訪。**M1-X2**:`CardConfig::isomorphism`/`isomorphism_swap_internal`/`isomorphism_internal`(port card.rs:247-432)、`SwapList`/`IsomorphismData` 型別、SlabGame 6 同構欄、`chance_skip_mask` + 建樹/計數 chance 只建代表花色子。4 個結構測試 + **isomorphism 計算 2 測試**(monotone 消 26 / rainbow 無)+ **M2-D `m2d_oracle_river_bunching_cross_validation`** + **M2-B2 `m2b2_oracle_{turn,flop}_bunching_cross_validation`**(turn/flop-init bunching 對 oracle EV/頻率)+ **M1-X2 `x2_oracle_mono_flop_cross_validation`**(單花 flop,turn-deal 49→23 + 對 oracle EV 一致)+ **M2-A `m2a_oracle_{3,4}fold_flop_bunching`** + **equity `equity_flop_nobunch`(非-ignored)/`eq_oracle_{flop,turn,mono_flop}_bunching`**(對 oracle `game.equity()`;ignored release)。**Phase D**:`compression_enabled` 欄 + `set_compression(bool)`(切換並重配置儲存,須 solve 前);`allocate_memory` 依旗標配 f32 或 i16/u16;`memory_usage` 計 2 bytes/元素。gate `int16_matches_f32_within_proven_bounds`(e3 flop T=300,記憶體砍半 + EV/σ 在證明界內)。 |
| **storage.rs** | `pub const STORAGE_MODEL: &str = "per-node-vec-f32-v1"` | 記錄並標識所採儲存模型(per-node)。**Phase D**:int16 壓縮(`CompCell`/`compress.rs`/`compression_enabled`)說明已補入此模組註解(容量砍半、速度 −17%、量化噪聲地板)。 |
| **solver.rs** | **更新**:`DiscountParams`/`nlp4`、`regret_matching_into`/`normalized_strategy_into`(+`Scratch{cfv,strat,denom,acc}`/`tree_depth`/`ScratchLease`/`SCRATCH_CACHE`,**M1-X1 配置重用及 bounded TLS 回收**)、`EvalData`(+M2 bunching 欄 +**M1-X2 6 同構欄**)+`evaluate_terminal`(+`evaluate_terminal_bunching`)、`solve_recursive`(scratch pool 參數)、`SlabGame::solve_iteration`/`run_iterations`。**M1-X2**:`apply_swap`/`chance_iso`/`chance_sum_with_iso`(三個遞迴的 chance 分支收尾改用之:代表子 f64 加總 + 被消去牌 swap 還原,📌 solver.rs:198-219)。**M1-X3 rayon 平行**:`use rayon::prelude::*`;`solve_recursive`/`cfvalue_recursive` 簽名改 `&[SlabNode]` 共享(經 `CellVec::as_mut_slice` 內部可變寫入),三遞迴的 **chance 分支以 `frame.cfv.par_chunks_mut(num_hands)`+各 task 本地 scratch 平行**(不相交子樹,加總在 join 後序列);`solve_iteration`/`finalize`/`expected_value_per_hand` 改持 `&self.node_arena`。**評估/收尾(E1b)**:`normalized_strategy`、`best_cfv_recursive`、`cfvalue_recursive`、`SlabGame::{compute_exploitability, root_average_strategy, expected_value_per_hand, current_ev, finalize, solve, strategy_blob, load_strategy_blob, normalized_strategy_blob, load_translated_strategy_blob}` | **M1-E1 更新引擎**:`solve_recursive` 以 **arena index** 遍歷(terminal/chance/player/opponent 四分支)、**不持跨節點 `&mut`**;終端評估經 `EvalData`(不相交欄位借用)→`evaluate_terminal`→`slab_equity`。DCFR+ 非壓縮更新(cum_strategy·γ+σ;cum_regret·α\|β + cfv − node_cfv)。**第三輪 CPU 優化(2026-12-18)**：Regret Matching/平均策略與未鎖 f32 遺憾更新以列切片 zip、合併掃描，數值序不變；chance 聚合 action-major；`ScratchLease` 取出/回收獨立 pool，避免重複配置。**快取友善重排(2026-06-15)**:三個遞迴(`solve_recursive` per-iter + `best_cfv_recursive` exploitability + `cfvalue_recursive` finalize)的 node-CFV reduction(玩家 Σ_a σ·cfv 點積、對手 Σ_a cfv 純和、best_cfv unlocked 的 max)由 h-outer/a-inner 改 **a-outer/h-inner + 切等長子片**(連續 streaming 取代 column-major stride)→ 實測 solve_recursive per-iter turn −10% / flop −7~14%(快取局部性,**非** SIMD);單一 result[h] 的 a 序不變(max 用 `if v>*r` 保嚴格比較、和/點積保左折序)+ Rust 不融 FMA → **逐位元等價**(全 oracle gate 通過)。best_cfv 鎖定節點的 per-hand 交錯 sum/max 分支保留不動(非熱路徑)。**顯式 SIMD(Spike B,2026-06-15)**:`solve_recursive` 兩個逐迭代熱 reduction(玩家 MAC + 對手和)改呼叫 [`crate::simd`](#) `node_cfv_mac`/`node_cfv_sum`(AVX-512 內聯 kernel 繞別名牆、沿 hand 維度、mul+add 非 FMA → 逐位元等價)→ per-iter −1~3%(turn 3.59→3.48 / flop 988→962 ms);餘三 reduction(best_cfv max+和、cfvalue 點積+和)仍純量(非 per-iter)。增益小因 reduction 記憶體受限;詳見 simd.rs 列與 README 2026-06-15 條目。**M1-E1b 評估/收尾**:`best_cfv_recursive`(player 取 element-wise max、opponent 用**平均策略** `normalized_strategy`,唯讀 arena)→ `compute_exploitability` =(mes₀+mes₁)/2;`cfvalue_recursive`(player 用平均策略 fma、可 `save` 回 cfvalues)→ `current_ev`/`finalize`;`solve` = 早停主迴圈(每 10 迭代重算 exploitability → finalize)。**R7-ALGO-5**:最終解=平均策略(`normalized_strategy(strategy)`,**非** `regret_matching`)。測試:4 單元(nlp4/DiscountParams/regret_matching/normalized_strategy 手算)+ 整合(smoke 30 迭代、exploitability 收斂 300 迭代 151.8→0.07、finalize 填 cfvalues、root 策略為分佈、**E2 對 oracle 逐位元一致**)。**Phase D 壓縮分派**:`EvalData.compression` 旗標;`regret_matching_compressed_into`/`normalized_strategy_compressed_into`(讀 i16/u16,scale 在正規化抵銷)/`avg_strategy_into`(dispatch);player 節點壓縮 DCFR+ 更新(decode→更新→encode_unsigned/signed 回 `*_c` + set_scale,📌 oracle solver.rs:255-299);opponent/best_cfv/cfvalue/finalize 全路徑分派;`root_average_strategy` 壓縮分派。f32 路徑(`else` 分支)結構不變 → 逐位元 gate 保留。**M4 interpreter 導覽 API**(solver.rs):`back_to_root`/`play`/`history`/`apply_history`/`is_terminal_node`/`is_chance_node`/`current_player`/`available_actions`/`current_board`/`current_node_idx`/`total_bet_amount`/`strategy`/`expected_values`/`expected_values_detail`(任意導覽節點逐手 EV;同構導覽 `apply_interp_swap`/`assign_zero_weights`;int16 + chance-node EV 全鏈)。**解庫 blob(非壓縮)**:`strategy_blob`/`load_strategy_blob`(全決策節點累積策略 raw flat ⇄ 注回,node_arena 序)、`normalized_strategy_blob`(同佈局但**正規化機率** ∈[0,1],int16 壓縮存用)、`load_translated_strategy_blob(src,π)`(非-canonical flop 花色置換查表:逐決策節點以 `π[player]` 重排手維度 `dst[a][h]=src[a][π[h]]`;river-initial 樹逐節點對應 → 適用)。 |
| **gpu_export.rs**(`gpu` feature) | `SlabGame::extract_gpu_upload_data() -> GpuUploadData` + **`SlabGame::solve_gpu_blob(iters,fp16)` / `solve_gpu_blob_with_progress(iters,fp16,cb)`**(解庫/serve GPU 求解:wave 校準迭代 → 累積策略 blob = `strategy_blob` 佈局;**自適應分塊 launch ~0.1s/塊 + 塊間讓渡 sleep 15ms + 首塊 1 迭代** = WDDM 防整機/網頁凍結〔讓渡給桌面合成器〕+ TDR 安全 + 逐塊進度回呼;分塊與單 launch 數學等價〔裝置狀態跨 launch 保留、折扣表絕對迭代序切片、讓渡不參與計算〕;有鎖自動上傳鎖定表)+ **`estimate_gpu_mem(fp16,bunching) -> GpuMemEstimate`**(SlabGame 版 GPU VRAM 精確加總,對齊 slab_river_init 配置公式、不跑 extract;為 slab-cli 分析式預估〔gpu_estimate.rs〕的交叉驗證 oracle)+ re-export `cuda_mem_info`/`wave_occupancy`/`GpuNode`(slab-cli 不直接依賴 slab-equity-cuda)(SoA 抽取:節點/手數/strength/per-board 終端表 by (turn,river)-pair/花色同構 iso 表/**M2 bunching transposed arena〔Part 1 compact valid-set + Part 2 int16 + per-arena scale,`build_block_compact`+`quantize`〕 + by-hand strength CSR-by-pair + bunching_num_combinations**)+ 全部 GPU gate(`s1`–`s8` river / `p1` wave / `p2a-i` turn+iso / `p3a-c` flop / `p4`·`p4b1` 速度 / **`b2_wide_river_*`·`b2_wide_bench` 大sol** / `lib_*` 解庫 P0+flop-lib 探針〔含 D `lib_flop_bunching_phase_breakdown` K-block on/off、**`lib_flop_bunching_convergence_curve` 收斂曲線:100 迭代達 0.36% pot、200 達 0.10% → 建庫勿過度迭代(2.5-10× build 槓桿)**、**`lib_flop_arena_int16_quantize_check` int16 量化端到端驗〔1 家 scale=1 bit-identical / 2-3 家 scale>1〕、`lib_flop_buffer_breakdown` 寬範圍記憶體投影〔arena compact+int16 220MB、SB vs BB 80% 15.2GB fit〕、`lib_flop_scratch_value_distribution` Part 3 量 cfreach/cfv 分布〔~20 數量級 → fp16〕、`lib_flop_fp16_scratch_converges` Part 3 主 gate〔深樹 f32 vs fp16:EV Δ6e-5、同收斂平台〕**〕) | **M3 GPU 全-CFR 的 Rust 端**:把 SlabGame 攤平成 GPU 上傳格式(餵 `slab-equity-cuda::GpuRiverSolver`),並含所有 GPU 正確性/速度 gate。**純 Rust 抽取、不改 CPU 引擎**;GPU kernel/規格見 [slab-equity-cuda.md](./slab-equity-cuda.md)。 |
| **gpu_dense_terminal.rs**(`gpu` feature) | `SlabGame::build_bunching_arena_transposed(player,turn,river) -> Vec<f32>`(transposed `arena_t[v*H+h]`,被阻擋英雄手整列 0)+ gate `m1_bunching_transposed_arena_matches_cpu`(transposed matvec 對 CPU `evaluate_*_bunching`:showdown bit-exact / fold ~1e-7)+ `m1b_gpu_dense_terminal_matches_cpu`(GPU kernel `dense_terminal_eval`:f64-acc ~1e-7、f32-acc 3.27e-5)+ **`m2_gpu_river_bunching_converges_to_cpu`**(GPU bunching wave 收斂到 CPU m2d Nash expl 0.0022526/EV ∓6.911649)+ **Step 3 gate `m2_step3_bunching_chance_factor_values`**(cf=base−dead:turn 42/flop 43/42)+ **`p3d_turn_bunching_converges_to_cpu`**(turn-initial EV ∓7.003312)+ **`p3e_flop_bunching_converges_to_cpu`**(flop-initial EV ∓0.55515 vs ∓0.555152 Δ2.5e-6,三板態 fold + showdown + 2 層 chance 全覆蓋)+ **`d_kblock_bit_identical_to_per_terminal`**(D register-block:同 spot K-block on〔phases=7〕vs off〔15〕下載 strategy/regrets **逐位元相同 = 0 diff/2.5M 值** → 比收斂容差強的鐵證)+ **`p3f_flop_2fold_bunching_int16_scale_converges`**(寬範圍 Part 2 int16 **scale≠1** 數值驗:2 家蓋牌 arena max>32767 → scale≈1.42-1.49 → GPU int16 解 → CPU f32 全精度 BR expl=0.0024、零和、非退化 → 量化精度足;1 家 scale=1 路徑已由 m2/p3d/p3e 位元等同證機制正確)+ **`p3g_flop_2fold_int16_arena_fp16_scratch_converges`**(寬範圍 Part 3 × Part 2 交互:int16 arena × fp16 scratch 疊加 → f32 expl 0.0024 vs fp16 0.0046、EV 同、非退化 → 兩有損格式不破壞性疊加)+ helper `gpu_wave_strat_regrets(game,iters,phases)`/`gpu_wave_solve_stats_opt(.,fp16)`/`flop_bunching_game_2fold`;皆 #[ignore] release | **M1+M2 dense 終端**(thread-per-row-transposed,取代 incl-excl):**M1 = transposed arena 佈局 silent-error 防線**(bunching = dense H×V matvec、W=arena 權重、無 incl-excl 形式)。**M2 Step 1 = river GPU bunching、Step 3 = flop-initial 全解**(turn/flop-fold + 2 層 chance + cf−dead;kernel/上傳在 [slab-equity-cuda.md](./slab-equity-cuda.md))+ 共用 `turn/flop_cfg_tree`/`gpu_wave_solve_stats`/`*_game_nobunch`(非退化參考)。**純讀、不改 CPU 引擎**。 |
| **ddls.rs**(`tier-b` feature)🧠 | **邊界機制**:`DdlsConfig{truncate_at_turn,truncate_at_river}`;**主路徑 option (b) river-root 截斷**:`is_river_root_boundary`(river-root 決策節點;終端排除自動處理 H4 all-in)/`river_root_pbs`(5 牌 `Street::River`、acting_position 鏡像 exporter)/`turn_root_pbs`(4 牌 `Street::Turn`)/`cfvnet_river_boundary`(NN→×pot 籌碼單位);`ddls_walk_eval`+`DdlsWalkStats`(mock-net 走樹證截斷不變量)。(2026-12 已移除未採用的 option (a) `is_truncation_boundary`/`boundary_pbs`/`cfvnet_boundary` 死碼。) **M-B2 核心 `ddls_recursive` + driver `ddls_run_iterations`**(2026-06-17):與 `solve_recursive` 並存的完整自我遞迴 DCFR+,**鏡像 oracle 非鎖非壓縮路徑**、**序列 chance**(`chance_sum_with_iso` 固定序 → 與平行逐位元同)、river-root 以 `ddls_river_root_splice`(forward reach `scatter_reach_river_blocked`→1326→NN→gather)取代 river 子樹;**共用 oracle pub(crate) 無遞迴輔助**(`evaluate_terminal`/`regret_matching_into`/`chance_sum_with_iso`/`Scratch`/`SlabGame::eval_data`/`simd::node_cfv_*`)。**§M10 reach 定案**:NN reach = 雙方 forward reach(range×∏σ、未正規化、river 阻擋歸 0);**乘策略傳播(②b 已落地)**:決策節點 acting player(`node.player()`)reach × 純 σ[a]、對手原樣、chance/單動作不變(hero regret-matching 上移到子遞迴前、opponent 於 cfreach 乘入前快照純 σ → 與 oracle 逐位元不衝突)。**④ onnx 接線**(`inference` feature = tier-b + slab-nn/inference):smoke test 真 `OnnxCfvNet` 接 river DDLS 邊界。**⑤ TB-2 權威量測 `ddls_tb2_locked_resolve_exploitability`**(使用者裁決「對精確解的可剝削度」、否決 in-arena M11 量):`ddls_run_iterations`(NN)→ `lock_turn_decision_nodes`(鎖 turn 決策節點到 σ̄_ddls,**不改 strategy** 靠 `overwrite_locked_columns` 讀累積正規化;復用既有 locked-solve、零動 oracle)→ `reset_for_resolve` → `run_iterations`(精確重解 river)→ 全樹 `compute_exploitability`。**Phase 1.5 spot B 根因探針**:`p15_spot_b_dedicated_harvest`(ignored)固定乾窄 spot B flop/range、隨機 turn,輸出 `data/river_train_spotb.{bin,json}`;`data/cfvnet_spotb.{pt,onnx}` best val relative RMSE 0.0190;`p15_spot_b_boundary_error_probe`(ignored,`inference`)只跑 spot B reach-weighted S1;實測 spotB-net avg=1.5218、ondist_650k avg=1.0692,低 val RMSE 未轉成 S1 改善,下一步轉查 PBS/邊界語意或 S1 指標。`#[cfg(feature="tier-b")]` 隔離 → **default 不編 → 44-pass 逐位元非回歸**。**測試**:**TB-1** `tb1_ddls_bit_identical_to_oracle_when_no_truncation`(截斷關 → 32 迭代全節點 **逐位元 == `run_iterations`**)+ **TB-B2 探針** `tb_b2_forward_reach_multiplied_at_river_boundary`(證 ×σ 乘入)+ **lock gate** `tb_b2_lock_turn_nodes_applies`(ZeroNet,證鎖定生效、防假 GO)+ **不對稱 range 回歸** `tb1_asym_ranges_ddls_bit_identical_to_oracle`(OOP=6/IP=多手,無截斷 ddls 逐位元==oracle;防 opponent 分支 num_hands/row_size 混用)+ `#[ignore]` `tb_b2_onnx_net_runs_through_ddls` / `tb_b2_locked_resolve_exploitability` / `p15_spot_b_dedicated_harvest` / `p15_spot_b_boundary_error_probe`(需手動跑)+ 邊界/走樹 = **tier-b 72-pass**;heavy oracle gate 20-pass。**agent-team 審查(wf_7a66ac9e)修 1 CRITICAL(opponent forward-reach `row_size` 越界)+ 4 守門。⚡ ONNX 批次化已落地**:chance 分支收集 river chance 所有 river-root 邊界子 PBS → 一次 `CfvNet::boundary_cfv_batch`(共用 helper `boundary_pbs_scattered`/`gather_boundary_cfv_into`/`river_root_pot`)→ NN 呼叫每 chance 節點 ~44→1;**TB-2 逐位元等價(expl 0.0014/L1 0.42326)、~7.3× 加速(183→25s)**。**TB-2 結果**(tiny_turn_game/cfvnet_1m rmse 0.68):expl_ddls=0.0014(0.001% pot)≤2% → **GO**;root-strat L1=0.42(策略異卻近不可剝削)→ turn 均衡流形平坦、exploitability 才是判準;**必要非充分**(單淺樹+OOD range,定論需多 spot+深樹+TB-4)。**絕不改 locked oracle**(ddls_recursive 不呼叫 solve_recursive;helper 僅升可見性;TB-2 量測全寫 ddls.rs)。 |

**Tier B Phase 1.5b (`ddls.rs`)**:`WeightedBoundaryDiag` 是 E0b/P1.5 共用的 reach-weighted 診斷;既有 `p15_spot_b_boundary_error_probe` 保留模型誘導策略的單網健康檢查,新增 `p15_spot_b_fixed_policy_boundary_error_probe` 作跨網公平比較。固定策略實測 spotB-net S1 avg=`0.1742` 對 ondist_650k=`1.3325`,確認 spot B 缺的是訓練分佈覆蓋,不是 PBS / 邊界尺度 bug。**ONNX probe 路徑**:`onnx_path_from_env` 先採用絕對或 CWD 可讀路徑，否則以 `CARGO_MANIFEST_DIR/../..` 回退到 solver-lab 根；故所有 ignored inference test 可直接接受 `SLAB_CFVNET_ONNX=data/<model>.onnx`。

**Tier B Phase 1c'/1d' (`game.rs` / `solver.rs` / `ddls.rs`)**:`SlabGame::new_from_history` 使用 `ActionTree::current_view` 從完整 `Action` history 的 subtree 建 arena；`set_initial_weights` 檢查非負有限 reach、重算有效私牌組合數並重設導覽快取；`root_bet_amount` / `root_prev_action` 讓 `back_to_root` 與根後第一個 raise 都回到子賽局既有下注語意。`sample_action_by_reach` 依 range 加權平均策略抽公開 action，`p1c_true_history_self_play_rebuilds_subgames` 驗兩步「解→harvest→抽樣→belief→重建」且新根 player/amount 必與父 child 相同，並比對續 raise 的累積下注帳；`p1c_true_history_harvest` 則輪替 A/B/C/D pool 做批量輸出，依 pool 長度選 spot。首輪正式資料集 `data/river_train_p1c_truehistory.{bin,json}` 含 152,400 筆樣本、347 harvest、202 rebuild，其中 B board group 為 30,528 筆（20.03%）；其網路的固定精確 turn 策略 S1=`OOP 0.6544 / IP 0.0145 / avg 0.3345` 未過 `<0.3`。保持 `ddls`／probe／模型與訓練設定不變，將它與 155,760 筆純 B record 混合為 `river_train_p1c_bweighted`（308,160 筆、B=186,288，60.45%）後，`cfvnet_p1c_bweighted.onnx` 的同一 S1=`OOP 0.1620 / IP 0.0125 / avg 0.0872`、corr=`0.987/1.000`，通過 Phase 1 v2 出口；根因確認為 B 訓練權重不足。

**`ddls.rs` Phase 1c' 批量入口**:`deep_turn_spots` 的 D=`Kd8c3h-7s` 明確提供極化初始 range；`p1c_true_history_harvest` 為 `#[ignore]` test，預設 12 個 episode、每局 300 次迭代、最多 3 個 turn 決策步，並以 `spots.len()` 輪替而非固定常數。資料基底預設為 `data/river_train_p1c_truehistory`，可由 `SLAB_P1C_OUT` 改為隔離 smoke 路徑。正式 run 使用 200 episodes（每 spot 50）並產出 152,400 筆、3.163 GiB。每一個有 river-root 的子賽局會寫入 `(PBS[2920], CFV_OOP[1326], CFV_IP[1326])`，無 label 的 all-in 後 subtree 不寫樣本且停止，避免把不具 river 邊界的路徑誤當資料錯誤。

**M1-E 已完成**:
- ✅ `solve_recursive`/`solve_iteration`(**E1** 更新引擎)。
- ✅ `compute_exploitability`(收斂早停)+ `finalize`(平均策略=最終解,R7-ALGO-5)+ `solve` 主迴圈(**E1b**)。
- ✅ `game.rs::evaluate`(**M1-D**):dispatch 到 `slab_equity::{terminal_fold, terminal_showdown_norake}`(見 [slab-equity.md](./slab-equity.md))。
- ✅ **M1-E2 數值驗收**:同一 river spot,slab 與 oracle(postflop-solver,2000 迭代)**逐位元一致** —— exploitability 0.003013、賽局價值 OOP −7.226583 / IP +7.226583(零和)、root 動作 `[Check, Bet(120), AllIn(900)]`、頻率 0.6912/0.3088/0。gate = slab-cfr 整合測試 `e2_oracle_river_cross_validation`;oracle harness = `_refs/postflop-solver/examples/slab_e2_river.rs`(重現指令見測試註解)。

**M1-F/G 已完成**:turn(1 層 chance,48 子)+ flop(2 層 chance:flop-deal 49 子 → turn-deal 48 子)。三級 valid_indices(flop / per-turn / per-pair)+ 板態感知終端 + 統一資料準備。對 oracle:turn 差 1e-4、flop 差 5e-6(對稱 spot Qh8d3c,混合策略 + 2 層 chance showdown)。river-only 仍 bit-exact。

**M2-B/C/D 已完成(river-initial bunching)**:
- ✅ **M2-B** `set_bunching_effect`(`game.rs`):4 欄 + near-verbatim port base.rs:805-993 river 路徑(index-0 dummy、6-card mask 不含 flop、`bunching_num_combinations`=Σ player0 權重)。整合前主体逐段對照 oracle:移除 porter 冗餘欄 `bunching_player_strength`(用同一 `bunching_strength[pair][player]`/`[player^1]`)、證 `assign_zero_weights` 為 EV/exploitability no-op 故不複製。
- ✅ **M2-C** dispatch:`evaluate_terminal`(solver.rs)/`Game::evaluate`(game.rs)依 `bunching_num_dead_cards==0` 分派(degenerate=嚴格等同 M1);bunching 終端純函式在 [slab-equity](./slab-equity.md)。`EvalData` 加 4 bunching 欄(`bunching_dead==0` 時 None/0.0)。
- ✅ **M2-D 對 oracle 逐位元**:同 E2 spot + 1 家蓋牌 → exploitability 0.002252、EV OOP −6.911655 / IP +6.911655、root 頻率 0.696583/0.303417/0、`bunching_num_combinations`=7297429,**6 位小數完全吻合**;對照 M1(−7.226583)EV 改變 0.315 籌碼(非退化)。

**M2-B2 已完成(turn/flop-initial bunching,solve 路徑)**:`set_bunching_effect` 放寬支援三種 initial_state。新增 `bunching_num_turn`(turn 層 fold,port base.rs:871-924)+ `bunching_num_flop`(flop 層 fold,base.rs:834-866)+ river 表 `possible` 併入 **X2 同構 skip**(`skip_turn_mask` + `iso_card_river[turn花色]`,base.rs:926-987)+ `num_combinations` 分街計算點(base.rs:857/916/980)+ `push_vec_to_arena_f32`(逐字 base.rs:1286-1305)。評估端(`evaluate_bunching` / `evaluate_terminal_bunching`)fold 終端**分街分派**(river/turn/flop → num_river/num_turn/num_flop,base.rs:279-285)、showdown 必在 river。**oracle gate**:`m2b2_oracle_turn_bunching`(turn-init EV_OOP ∓7.003328 / expl 0.008253)、`m2b2_oracle_flop_bunching`(flop-init EV_OOP ∓0.555152;對 M1 −0.557303 改變 ~0.00215 籌碼 + root 頻率 0.8266→0.8433 = 非退化);harness `slab_m2b2_{turn,flop}_bunching.rs`。主体逐段移植 + **sonnet 5 維對抗式驗證 workflow(turn-num/flop-num+order/river-iso-skip/eval-dispatch/soundness)→ 0 finding、0 divergence**。

**M1-X2 已完成(花色同構)**:`CardConfig::isomorphism`(port card.rs:247-432,Option<Card> 適配、card_* 存 u8)+ 建樹只建代表花色子(`chance_skip_mask`)+ solver `chance_sum_with_iso`(代表子加總 + 被消去牌 swap 還原)。**精確不改解**:4 個 oracle gate 維持門檻內;新增 `x2_oracle_mono_flop`(單花 flop turn-deal 49→23 + 對 oracle EV ∓1.240092)、`x2_oracle_turn_river_iso`(turn-init river-deal 48→22)。主体直接逐段移植 + 對抗式驗證 workflow(0 bug)。

**M1-X3 已完成(rayon 平行)**:per-node 儲存改 `CellVec`(UnsafeCell 內部可變),solver 持 `&[SlabNode]` 共享;三遞迴(solve/best_cfv/cfvalue)chance fanout 以 `par_chunks_mut`+本地 scratch 平行(不相交子樹)。**結果逐位元不變**(5 重 gate 全綠、16 執行緒壓測同值 = 決定性)、**5 重 gate 77→22s ≈ 3.4×**(疊同構 13×)。**併發/unsafe 健全性對抗式驗證 workflow(5 維 sonnet)全 sound、0 defect**(子樹不相交性有佈局證明)。採納其文件硬化建議(SlabNode/SlabGame unsafe impl 註解、scratch 充足性註)。

**equity 係數表 + interpreter equity 讀回已完成(2026-06-06;narrow:root)**:見上「★ equity 係數表」段。`bunching_coef_turn/flop`(porter 標「近似正確」+isomorphism 分歧段,base.rs:995-1185)+ `equity()`/`cache_normalized_weights`/`equity_internal[_bunching]`。**驗收**:`equity_flop_nobunch`(非-ignored,免 solve)+ `eq_oracle_{flop,turn,mono_flop}_bunching`(coef_flop / coef_turn / **單花 flop 觸發同構 → 驗 coef iso-swap 還原分支**)對 oracle `game.equity()`<0.005。主体逐段移植 + **sonnet 5 維對抗式驗證 → 1 confirmed(root-only apply_swap 省略:當前正確、M4 前置陷阱 → 已加 `M4-SWAP` 註解)+ 4 refuted**。

**M4-1/M4-2/M4-3 已完成(interpreter 導覽 + 任意節點查詢 + 同構導覽)**:
- ✅ **M4-1 導覽骨架**(solver.rs,port interpreter.rs):`SlabGame` 導覽狀態(`action_history`/`node_history`/`interp_weights[2]`/`cfvalues_cache[2]`/導覽板 `interp_turn/river`/同構 swap 欄〔恆 None,M4-3 用〕/`total_bet_amount`)+ `back_to_root`/`play`(player:平均策略乘進 reach + 快取 cfvalues〔壓縮 decode〕+ `update_bet_amount`;chance:發代表牌推進)/`history`/`apply_history`/`is_terminal_node`/`is_chance_node`/`current_player`/`available_actions`/`current_board`/`strategy()`/`total_bet_amount()`/`current_node_idx`。gate `m4_river_navigation_smoke`(非-ignored:`strategy()`@root==`root_average_strategy` + reach 乘進 + apply_history 冪等)。
- ✅ **M4-2 任意節點 EV/equity**(範圍=決策節點完整,使用者拍板):**cfvalues_ip 儲存**(node.rs `cfvalues_ip: CellVec` + `has_cfvalues_ip()`〔prev_action∈{None,Chance}〕;allocate_memory 配 subgame-root 的 IP 手數;cfvalue_recursive 函式末 + 單動作早返 `save_cfvalues_ip`,逐字 oracle utility.rs:553-562 + base.rs:795-798)。**solver.rs `expected_values`/`expected_values_detail`**(逐字 interpreter.rs:661-801):五分支 dispatch(terminal→evaluate_terminal / chance→panic〔延後〕/ cfvalues_ip〔IP 非行動方〕/ current_player→node.cfvalues / else→cfvalues_cache)+ normalizer(num_combinations×chance_factor)+ reweight×(w_raw/w_norm)+ pot/2+amount+bias = 絕對逐手 EV;+ `eval_data()` helper。**game.rs `cache_normalized_weights`/`equity`/`equity_internal[_bunching]` 推廣**:`initial_weights`→`interp_weights`、`card_config`→導覽板;既有 4 root equity gate 加 `back_to_root()`(逐位元等同舊行為)。**gate** `m4_2_oracle_navigation_cross_validation`(**非-ignored**;E2 river spot;root 驗 EV_OOP/EV_IP〔cfvalues_ip〕/equity、導覽 Bet120 後 IP 節點驗 EV_IP/EV_OOP〔cfvalues_cache〕/equity,對 oracle<0.5 籌碼/<0.005 equity)。harness `slab_m4_2_navigation.rs`。主体逐 phase 移植 + **sonnet 5 維對抗式驗證 workflow → 10 findings、0 個 M4-2 範圍真 bug**(假警報「方法在 solver.rs 非 game.rs」refuted;唯一 confirmed = equity_internal_bunching apply_swap 為 M4-3 前瞻 flag,非 M4-2 bug)。**apply_swap 仍延後**:3 處 `M4-SWAP`(cache_normalized_weights/equity/equity_internal_bunching)在彩虹 swap=None 為 no-op,M4-3 補(bunching 路徑 → M4-3b)。
- ✅ **M4-3 同構導覽(非-bunching)**(範圍=非-bunching 同構,使用者拍板):**核心**=arena 代表幀 vs 導覽 actual 幀 → 讀 arena 處 swap、非-bunching equity/cache 用 actual 板重算不 swap。solver.rs:**`apply_interp_swap(&self,slice,player,reverse)`**(逐字 interpreter.rs:1086-1106;turn_swap→`isomorphism_swap_turn[suit][player]`、river_swap→`swap_river[turn_suit][suit][player]`;彩虹 None→no-op)、**`play()` chance 改寫**(逐字 284-369:消去牌→代表子 + turn_swapped_suit 翻 river 牌 + 設 turn_swap/river_swap/turn_swapped_suit;**river 搜尋表用 node.turn〔代表〕、river_swap 用 actual turn**,turn 曾 swap 時兩者不同)、**`assign_zero_weights`**(逐字 1009-1043 非-bunching:board_mask+dead_mask 交集歸零;bunching 路徑 `unimplemented!`→M4-3b);**`expected_values_detail`** 終端 cfreach swap(reverse=true)+ row swap(reverse=false);**`back_to_root`** 末加非-bunching 守衛 `assign_zero_weights()`(對齊 oracle:33,root 冗餘但結構一致,bunching 走守衛跳過)。**gate** `m4_3_oracle_iso_navigation_cross_validation`(ignored release;flop-init monotone Th8h5h,導覽 turn 2d→river 2s〔皆消去〕→showdown,turn+river 雙 swap)對 oracle EV/equity<1 籌碼/<0.01。harness `slab_m4_3_iso_navigation.rs`。主体逐 phase 移植 + **自抓修 1 潛伏 bug**(river 搜尋表 interp_turn→node.turn)+ **sonnet 5 維對抗式驗證 → 4 findings、0 數值 bug**(river 表 refuted〔修正正確〕;唯一 confirmed=back_to_root 缺 assign_zero_weights〔root 冗餘〕已加守衛補齊)。
- ✅ **M4-3b 同構導覽 + bunching**:把 M4-3 swap 機制擴到 bunching。**核心**:arena bunching 表(`bunching_num_*`/`coef_*`/`strength`)是代表幀 → bunching 讀回以 **node.turn/river(代表)** 索引 + reach 經 `apply_interp_swap(.,true)` 轉代表幀算、結果 `(.,false)` 轉回 actual。6 處(逐字 oracle):`apply_interp_swap` 改 `pub(crate)`;`assign_zero_weights` bunching 路徑實作(oracle 1044-1081);`back_to_root` 無條件 `assign_zero_weights`(移除 M4-3 守衛,對齊 oracle:33);`cache_normalized_weights` bunching(node 板 + w_rep swap,510-548);`equity_internal_bunching`(opp_weights swap + node 板,1183-1242);`equity` 結果 swap(633)。**gate** `m4_3b_oracle_bunching_iso_cross_validation`(ignored release;mono_flop + 1 家蓋牌,導覽 turn 2d→river 2s〔皆消去〕,PT 觸發 coef_turn equity、PR 觸發 num_river+strength showdown)對 oracle <1 籌碼/<0.01,非退化(29.87 vs 28.62)。harness `slab_m4_3b_bunching_iso.rs`。**對抗式驗證 → 5 findings、0 真 bug**(4 確認正確;唯一疑點 cache swap player 參數 refuted)。**→ interpreter 同構全鏈完成(非-bunching + bunching)。**
- ✅ **M4-4 int16 interpreter + chance-node EV**:interpreter 最後兩塊。**(A) int16**:node.rs `cfvalues_ip_c: CompCell<i16>`;`save_cfvalues_ip(+compression)` 壓縮 encode;`expected_values_detail` cfvalues_ip 分支壓縮 decode(`scale/I16_MAX_F`,移除 assert);allocate/set_compression/memory_usage 配合。**(B) chance-EV**:`cfvalue_recursive` chance 分支(sum 後)寫 storage-player CFV(oracle utility.rs:442-450,f32 node.cfvalues / 壓縮 cfvalues_c);`expected_values_detail` chance 分支改讀(oracle interpreter.rs:749-756),非-storage 落 cfvalues_cache。**gate**:`m4_4_oracle_chance_ev`(彩虹導覽 chance 節點查 EV vs oracle)+ `m4_4_int16_interpreter_smoke`(E2 壓縮三條 decode 對 f32<4 籌碼)。harness `slab_m4_4_chance_ev.rs`。**對抗式驗證 → 16 findings、1 confirmed**(15 refuted):confirmed = **M4-2 起潛伏 bug**——chance 節點 `prev_action==Chance`(all-in 鏈)`has_cfvalues_ip` 但 allocate 未配 `cfvalues_ip(_c)` → 讀空靜默錯;**修**:allocate chance 分支補配(對齊 oracle base.rs:795)。**→ interpreter 全鏈完成(導覽/任意節點/同構/bunching/int16/chance)。**
- ✅ **M4-4 follow-up:all-in 鏈 chance 節點 IP gate + 兩項結構事實澄清**(僅加測試/註解校正,不動演算法;3 路 sonnet 對抗驗證)。**事實 1(此 IP 查詢實為不可達 dead path)**:flop all-in+call 建出 `chance→chance→terminal` all-in 鏈(river-deal chance `prev_action==Chance`),**但** `is_terminal_node()=node.is_terminal() || node.amount==effective_stack`(solver.rs:1284,逐字 oracle interpreter.rs:81):雙方全下後 amount==effective_stack → 整條鏈**在 interpreter 視為終端、`play` panic、不可導覽** → 該 chance 節點 IP `cfvalues_ip` **無法經 public 導覽查詢(oracle/slab 皆然)**;該 IP 讀分支對「可導覽 subgame-root」(決策節點 prev_action∈{None,Chance})已由 m4_2/m4_3 ROOT/PT_EV_IP 涵蓋。**事實 2(對齊宣稱校正)**:oracle `has_cfvalues_ip`(=`num_elements_ip!=0`)對 **chance 節點恆 false**(`num_elements_ip` 僅 push_actions〔決策節點 base.rs:795-797〕設、push_chances 不設)→ oracle 對 all-in 鏈 chance 節點**不配** cfvalues_ip;slab 述詞 `matches!(prev_action,None|Chance)` 較寬 → 對這些**不可達** chance 節點仍配+寫 = **良性分歧**(finalize-only、求解不用、不可達)。故 M4-4 修正「對齊 base.rs:796」僅對決策節點精確,chance 節點為 slab 特有;若要嚴格對齊可收斂述詞(後端改動、需協定,**已 surface 待決**)。驗收:**(A)** `m4_4_oracle_allin_chain_ip_cross_validation`(SPR 0.75 spot stack45/pot60、bet75%=全下 → OOP shove ~30.4% → reach 足;vs oracle expl 0.000614、ROOT_EV 31.07/31.27、**可導覽 all-in 進入點** EV 55.33/104.23 皆<2 籌碼,進入點 EV 需窮舉 runout → 證 all-in 鏈求解+評估正確)+ **(B)** 同測試 + `..._int16_smoke` 以 **allocate⟺save-guard 一致性不變量**(`cfvalues_ip(_c).len()==if has_cfvalues_ip(){num_ip}else{0}` 且 has 時已寫入)回歸,**修正前 has==true 卻 len==0 → fail**;刻意以「述詞→長度一致性」表述故對述詞收斂穩健。**坑**:初版 SPR 大 spot 使 all-in≈0 reach → 進入點 EV 純噪聲(176.91 vs 207.94,非 bug)→ 改 SPR 0.75 穩定。helper `make_flop_allin_action_tree`、harness `slab_m4_4_allin_chance_ip.rs`。

**節點鎖定已完成(2026-06-12;study UI lock/re-solve,PioSolver-style)**:
- **儲存**:`SlabGame.locked_nodes: Vec<bool>`(空=無鎖定,預設)+ `EvalData.locked: &[bool]`(穿線全部 5 個建構點);鎖定分佈經 `lock_current_node_strategy` **直接寫入 `node.strategy` 累積儲存** → `strategy()`/`finalize`/EV/best-response 所有讀取路徑(per-hand 正規化讀出)自動可見,零額外讀取分支。
- **solve 路徑**(solver.rs):`solve_recursive` 英雄分支鎖定 → `avg_strategy_into` 取當前策略(取代 regret-matching)+ **凍結**遺憾/累積策略更新;對手分支同樣以鎖定分佈乘進 reach;`best_cfv_recursive` 英雄鎖定節點改**鎖定策略加權**(max 禁用)= best-response 不可偏離 → exploitability 為**受限均衡**語意(`solve` 的 target 早停在鎖定下仍有意義)。
- **API**:`lock_current_node_strategy(&[f32])`(當前導覽節點;驗證:非壓縮 v1 / 決策節點 / 長度 / 非負有限 / 每手欄總和>0 → per-hand 正規化寫入)/ `unlock_current_node` / `current_node_locked` / `locked_node_count` / **`reset_for_resolve`**(未鎖決策節點 strategy+regrets 歸零 + `is_solved=false` → 重跑 `solve()` 即鎖定重解;倚賴 `finalize` 不就地正規化的性質)。
- **gate(game.rs tests)**:`lock_allfalse_bit_identical`(`locked_nodes=vec![false;n]` 與空 vec **逐位元一致**〔expl/root 策略/EV bits〕= 鎖定分支純增量、無鎖零行為變)、`lock_freeze_and_constrained_resolve`(鎖 root 100% Bet(120) → 受限重解 expl 109.59→0.0264、root 策略恆=鎖定分佈、IP 對 bet 回應 max_diff=1.0 適應、鎖定後 `strategy()` 立即可見)、`lock_validation_errors`(壓縮/長度/負值/零欄/未鎖 unlock 全拒)。40 測試非回歸。
- **per-hand 部分鎖定(第二輪)**:`locked_hand_masks: BTreeMap<node_idx, Vec<bool>>`(`EvalData.locked_masks` 穿線);`lock_current_node_strategy` **零欄 = 該手不鎖**(繼續訓練,postflop-solver 語意,至少鎖一手);solve 英雄分支改「regret-matching 全節點 → `overwrite_locked_columns` 覆寫鎖定手欄」、**未鎖手照常 DCFR+ 更新**(合併式 `cum·coef+cfv−nodeCFV` 與原兩段式逐元素等價);對手分支同覆寫;best_cfv 鎖定手加權 / 未鎖手 max 混合;`reset_for_resolve` 鎖定節點只歸零未鎖手欄;`current_node_locked_hand_count`(NodeInfo `locked_hands`)。gate `lock_partial_hands_freeze_and_train`。
- **GPU kernel 鎖定(第二輪)**:`locked_strategy_blob()`(`strategy_blob` 同佈局,**未鎖 (node,hand) = -1 哨兵**、鎖定手 = 正規化機率;無鎖 → None)+ `restore_locked_columns`(GPU 對鎖定手**不累積** → 下載 blob 該欄為 0,載回後以此回填);`solve_gpu_blob` 有鎖自動 `upload_locked`。kernel 端(river_cfr.cu)`rcfr_down_node`/`rcfr_up_node` 哨兵分支:σ=鎖定分佈、up 端跳過累積/遺憾更新;穿線全路徑(thin/persistent/wave)。**gate `gpu_locked_resolve_matches_cpu_locked`**(部分鎖定 83/167:GPU vs CPU 受限解 EV 完全一致 −16.863)+ GPU 63 測試非回歸(null 路徑逐位元同)。
- **邊界**:壓縮模式不支援(回 `Err`);單動作 passthrough 節點鎖定旗標無效(策略本就強制,語意無損);unlock 後儲存保留鎖定分佈,`reset_for_resolve` 會一併歸零重訓;GPU 批次(batch>1)各 spot 共用鎖定表(resolve 恆單-spot,lib 批次不上鎖)。消費端:slab-cli protocol `lock`/`unlock`/`resolve(gpu)` + `slab serve`(見 [slab-cli.md](./slab-cli.md))。

**oracle 驗收清單(M1-H,2026-06-06 完成)**:全部 20 個對 oracle gate 的索引見 [docs/oracle-gates.md](../oracle-gates.md)(harness/spot/涵蓋/tol/重現;黃金常數以測試碼為單一事實來源);一鍵重生 [scripts/regen-oracle-goldens.ps1](../../scripts/regen-oracle-goldens.ps1)。

**待補(下里程碑)**:(GPU 鎖定重解與 per-hand 部分鎖定已於第二輪完成 ✅);(待使用者決)收斂 `has_cfvalues_ip` 述詞嚴格對齊 oracle / 剪枝(CPU·即時用)。(int16 **儲存** 已於 Phase D 完成、**M1-H** fixtures 已完成、**M4-B study UI** 已以 `slab serve` + `ui/` 真前端完成 —— 取代原 Tauri+Vue 計畫,見 [slab-cli.md](./slab-cli.md)。)

> 變更同步:儲存模型或 trait 介面異動須同步 slab-core game.rs(trait 定義)與本文「架構」;changelog 見 [README.md §11](../../README.md)。

## 2026-07-23 GPU batch timing boundary

### 架構

`gpu_export.rs` keeps the production batch wrapper unchanged and adds an opt-in timing wrapper. Its stages are host preparation (`extract_gpu_upload_data` and structure/weight clones), `new_batched_spots` init/upload, solve orchestration wall (discount table preparation, adaptive chunk control, synchronous `run_persistent_wave` waves, and scheduled WDDM sleep), and synchronous per-slot download.

### 模塊

`GpuWeightBatchTiming` is only constructed by the profiled caller and is re-exported for `slab-nn-export`; its solve substage sums are checked against orchestration wall using mutually exclusive `discount_prep_wall`, `cuda_wave_call_wall`, `host_sleep_wall`, and `control_wall`. `validate_gpu_host_sleep_ms` accepts only 1..30ms; the profiled runner receives the validated value, while the original unprofiled wave runner uses the unchanged 15ms default when timing is `None`. The production sleep remains 15ms; no CUDA ABI or per-slot divisor changes are involved.

The formal 16-record probe consumes this existing timing boundary with workspace reuse and CUDA events OFF. It reports host preparation, init/upload, orchestration subcomponents, download, and workspace wave count as profile evidence only; no timers are added to the unprofiled production path and no wave launch or calculation order changes.

The short formal probe adds no solver instrumentation: the test-only caller flushes stage heartbeats around the existing profiled batch wrapper. The 4-record run reached the existing B solve timing and timed out before CPU parity; this is diagnostic evidence only.

## v2 fixed-topology batch boundary (2026-07-29)

### 架構

GPU batch solve continues to receive one already-built `SlabGame` topology. The v2 fixed-topology sampler now constructs that game from one accepted board/chart pair union, while per-slot v2 orbit weights remain indexed by the accepted candidate plus slot offset. No solver kernel, numerical path, or GPU data layout is changed.

### 模塊

The sampler contract is implemented in `slab-nn-export`; `slab-cfr` remains the game/tree and GPU solve boundary. Formal B4 compares the resulting topology and union against a same-index single-pair reference, then uses the existing GPU timing and CPU parity gates. Legacy/exact samplers are outside this opt-in branch.

The prior fixed B4 probe reached the GPU boundary and passed CPU/VRAM/process evidence, but its `NO_GO` was caused by a retired `nodes <10737` threshold. Nodes are now diagnostic only. Formal B16 uses the existing GPU boundary plus production-core timing and separately reported Q parity.

The fixed B16/16 run reached the existing GPU boundary and completed A-E with profile status `PROBE_ONLY`. Correctness and Q parity passed; the independent gate is `NO_GO` because production core was `24.1431065s` / `1.5089442s-record`, above the formal limits.
## CUDA Events four-wave profile fallback (2026-07-28)

### Architecture

The GPU batch export path owns an opt-in event profiler. It counts global solver waves and captures four waves from a bounded configured skip (default 223), preserving the existing wave launch and sleep order. The default OFF path does not allocate, record, synchronize, or report CUDA events.

### Modules

- gpu_export.rs: validates event-profile environment values and stores host wave wall, alloc/H2D preparation, CUDA event elapsed time, residual, launch geometry, and resource metadata.
- GpuCudaEventProfiler is profile-only and returns PROFILE_ERROR without changing normal solver errors or production output.

The ON parser accepts bounded non-negative global skip values up to 1,000,000; 223 is only the default, and count remains exactly 4. OFF returns None before event setup.

## 2026-07-30 event-weighted synthetic coverage correction

### Architecture

The phase aggregate remains weighted by each wave's CUDA device-event duration. Test fixtures now vary both durations (`100/200/300/400 ms`) and closed phase shares, so the expected aggregate is `[0.16, 0.22, 0.28, 0.34]` and cannot pass by equal weighting or copying the first wave.

### Modules

- `src/gpu_export.rs`: retains four-wave, `140` block/buffer, enabled, closure, and fail-close checks while asserting the distinct weighted result.

## Global-showdown attribution FFI/profile closure (2026-07-29)

### Architecture

The GPU profile wrapper consumes the existing `GpuWaveEventTiming` C layout and exposes four bounded global-showdown timing records only on the opt-in profile path. It validates `SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN` as `0` or `1`; default/off construction leaves the production solver uninstrumented and does not allocate a profile buffer.

### Modules

- `src/gpu_export.rs`: strict environment validation, four-record bounds, zero-initialized field checks, and conversion to the Rust-facing timing record.
- `slab-equity-cuda/src/river_cfr.rs`: `repr(C)` ABI fields and size assertion consumed by this wrapper.

The targeted test transcript is a real exact test run with `1 passed; 0 failed; 0 ignored`; no GPU execution was performed.

### 2026-07-30 formal start208 consumer wiring

`slab-nn-export` formal start208 reuses `GpuCudaEventProfiler` through the existing `try_solve_gpu_weight_batch_for_export_profiled_with_sleep_and_event_profile` boundary only for compile-time global profile `1` with runtime event mode `on/1`. The event profiler remains responsible for the bounded four-record buffer, zero initialization, and record conversion; the formal JSON layer rejects any result whose attribution count is not exactly four. Compile-time off/0 does not construct the event profiler.

### 2026-07-30 single start208 attribution result (historical pre-correction)

The one executed probe captured exactly four enabled profiler records at waves `223..226`, with finite nonzero global/total cycles, calls, blocks, buffer blocks, and ratios. The prior Amdahl interpretation of `0.010801625` is historical and withdrawn. The raw event/profile evidence and offline validation summary are stored under `data/scratch_global_showdown_attribution_20260729/formal_start208_attr_gpu_probe_20260730/`.

### 2026-07-30 start208 attribution accounting correction

The ratio `sum(span)/sum(total)=0.010801625` is inverse effective parallelism, not a wall-time fraction. The corrected block-time proxy is `0.661276173`, with four-wave proxy values `66.731%`, `65.636%`, `66.378%`, and `65.773%`; its complete-elimination proxy upper bound is `2.9523x`. Because critical-path wall time is not measured, the current classification is `INCONCLUSIVE`; the prior `NOT_ENOUGH` / `1.010920x` decision is withdrawn. Raw artifacts remain unchanged; lineage is recorded beside them. Correction JSON SHA-256: `48CD185CAB8D21B5C428026600CB5207A1FD95B4F359C35816DB98706916C120`.

### 2026-07-30 revalidation

The same exact targeted test was rerun by Luna and passed with `1 passed; 0 failed; 0 ignored`; the fresh transcript and exit record are stored beside the original closure evidence. The Rust wrapper remains default-off, accepts only global profile values `0`/`1`, and caps collection at four records.

## 2026-07-30 wave-phase attribution

### 架構

`GpuCudaEventProfiler` now treats global-showdown and wave-phase attribution as mutually exclusive opt-in modes. Phase mode requires event mode `on`, captures exactly four waves, carries per-block phase shares from the CUDA ABI, and uses the existing device-event elapsed seconds as aggregate weights. Record validation rejects missing blocks, mismatched buffers, non-finite/out-of-range shares, and non-closed `[down, terminal, up, other]` shares with `995`.

### 模塊

`GpuCudaEventWaveRecord` stores phase block/buffer counts, mean/min/max shares, and enabled state. `GpuCudaPhaseAggregate` validates four positive event durations and equal block geometry before returning the weighted aggregate. The synthetic test covers waves `223..226`, `140` blocks/buffer, enable bits, closure, aggregate closure, event-off/phase-on, invalid values, and global/phase mutual exclusion. Production solving still calls the existing profiled wrapper only after the formal gate; no new driver or numerical path exists.
# 2026-08-03 Stage10 up NA4 fastpath retired (NO-GO)

## Architecture

The temporary owner na==4 up-sweep specialization was removed after strict
state comparison found 3 differing strategy/regret streams and 55 bytes. No
solver, FFI, ABI, or generic NA2/NA3 path remains changed by this retirement.

## Modules

- src/solver.rs and src/gpu_export.rs: no production NA4 state path remains;
existing solver callers are unchanged.
The preliminary one-pair core screen was `+0.65016224%`, but strict
strategy/regret state comparison failed, so NA4 is retired/NO-GO and no
three-pair run was performed.
- Evidence: ../../data/stage10_up_na4_fastpath_20260803/state_bitexact_probe/.
