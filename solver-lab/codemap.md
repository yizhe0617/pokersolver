# codemap — solver-lab(自足導覽)

## 2026-12-18 CPU node hot/cold experiment (round 5; reverted)

### Architecture

Measured same-tree node and memory differences against the open-source reference (272 vs 64 bytes per node in the original layout). Tested lazy individual compression descriptors and one grouped compression-only cold block. Grouped version improved the short narrow Flop fixture, but the compressed Turn fixture regressed. Neither design is deployed; complete validation was interrupted by a telemetry security block. The round 4 source and executable were restored.

### Modules

- [slab-cfr](docs/codemap/slab-cfr.md): experiments affected [node.rs](crates/slab-cfr/src/node.rs) and [game.rs](crates/slab-cfr/src/game.rs). Experimental patches, benchmark JSON and binaries retained in workspace `report_tmp/`; existing per-node f32/int16 storage is unchanged.

## 2026-12-18 CPU terminal optimization (round 4)

### Architecture

The non-bunching CPU terminal path retains inclusion-exclusion fold and ordered two-pass showdown; a local 64-slot blocker array and branchless zero-reach accumulation avoid card-index bounds checks and data-dependent zero branches without changing precision, sorted order, or GPU/bunching interfaces. No extra per-board cache or unsafe code.

### Modules

- [slab-equity](docs/codemap/slab-equity.md): [evaluation.rs](crates/slab-equity/src/evaluation.rs) updates `terminal_fold` and `terminal_showdown_norake`; the independent `terminal_fold_showdown_against_pairwise_oracle` checks exact dyadic CFVs over dense/sparse ranges, ties, blockers and invalid board hands. Native release A/B (12 threads, 3 runs each): Turn 4.451→3.644 s, Flop 7.255→6.974 s, wide Flop (100 iterations) 2.698→2.313 s, all root query outputs identical. 92 ordinary tests and 5 heavy gates passed. Generic single-run reference comparison: Turn 5.747→4.852 s vs reference 3.475 s; Flop 7.883→7.983 s vs reference 6.363 s (different CLI query scope).

## 2026-12-10 ReBeL Flop-trajectory Turn collector (`export_flop_traj`) & Round 1 retrain

### Architecture

Added opt-in `flop-traj` feature and pipelined binary [export_flop_traj.rs](crates/slab-nn-export/src/bin/export_flop_traj.rs) to collect real post-Flop Turn boundary PBSs by running truncated Flop DDLS (`SlabGame::new_ddls_flop_truncated` + per-worker `OnnxCfvNet`) across `charts.json` matchups (excluding all 24 suit permutations of the 8 benchmark Flops), applying stratified action-line sampling, exact `ddls.rs` 3-way hero-floor mixing (`50% raw / 25% OOP / 25% IP`), and 4-card board suit symmetrization (`symmetrize_turn_weights_by_board`), then solving Turn subgames on `GpuV2Executor` (`255 iters`, WDDM-safe `chunk_ms=120, yield_ms=16`, atomic `--resume`) over an `mpsc` pipeline. See [slab-nn-export](docs/codemap/slab-nn-export.md).

### Modules

- [slab-nn-export](docs/codemap/slab-nn-export.md): added `flop-traj` feature in `Cargo.toml` and `src/bin/export_flop_traj.rs` (no-CUDA `cargo check` passed; **4/4** unit tests passed in `0.01s`).
- Datasets: `data/turn_val_flop_traj_5k.{bin,json}` (`714.62s`, `7.26 rec/s`, `test_flop_leaks=0`) and `data/turn_train_flop_traj_100k.{bin,json}` (`12662.75s`, `7.92 rec/s`, `unreach_max=0.0`, **`zs_max=5.160e-5`, `0/100k > 1e-4`**, `test_flop_leaks=0`, `min_nz>=120: 41.21%`).
- Round 1 models (`cfvnet_turn_rebel_r1.{pt,onnx}`, `9m56s`, `3.10e-6` parity; `cfvnet_turn_rebel_r1_ft.{pt,onnx}`, `2m5s`, `2.74e-6` parity): beat `v3_500k_hf` across ALL 3 `eval_cfvnet.py` val shards (`flop_traj_5k`: `0.1762/0.1495 -> 0.1294/0.1087`; `v3_5k`: `0.1181/0.1435 -> 0.1141/0.1402`; `v2_5k`: `0.1462/0.1710 -> 0.1405/0.1649`); passed `TB-5` zero-sum (`0.000000` / `-0.000000 pot`); hit new bests on 4/5 wide `charts.json` Flop `TB-2` spots (`3bp_bb_vs_btn_wet` **`2.849%`**, `3bp_co_vs_btn_dry` **`4.135%`**, `srp_bb_vs_btn_spr35` **`4.261%`**, `srp_bb_vs_utg_spr9` **`6.936%`**, `srp_bb_vs_co_spr6` `8.397%`) and `e3_flop_75` **`6.425%`** (`flop_matched_spr3` `10.962%`, `flop_matched_spr9` `12.053%`).

## 2026-12-10 Root-cause fix (`board_spr` + `--hero-floor-aug`) & `cfvnet_turn_v3_500k_hf` verification

### Architecture

Diagnosed the `v3_500k` mid-SPR Flop `TB-2` regression via `ablation_100k` controls and `eps`-sweep probing: `rmax_p = r_p / max(r_p)` inside `--rich-inputs` collapsed folded hands (`eps=1e-5` under `ddls.rs` `boundary_hero_floored_reach`) toward the unsupervised `r=0` zero output. Added `--input-mode board_spr` (keeping `log1p(spr)` + 52-card `board_set`, omitting `rmax`), `init_input_mode`, and `--hero-floor-aug` (`apply_hero_floor_aug`) in [train_cfvnet.py](crates/slab-nn-export/python/train_cfvnet.py) while preserving legacy checkpoints and the `[batch, 2920] -> [batch, 2652]` ONNX contract. See [slab-nn-export](docs/codemap/slab-nn-export.md).

### Modules

- [slab-nn-export](docs/codemap/slab-nn-export.md): upgraded `python/train_cfvnet.py` (`--input-mode`, `init_input_mode`, `apply_hero_floor_aug`, `--hero-floor-{aug,weight,drop-frac}`) & `python/test_train_cfvnet.py` (**39/39** Python unit tests passed in `17.501s`); trained `data/cfvnet_turn_v3_500k_hf.{pt,onnx}` (`500k`, `17m36s` on RTX 5070 Ti, ONNX real-row parity `2.38e-6`).
- `eval_cfvnet.py` (`CPUExecutionProvider`): `v3_500k_hf` set best marks on both validation shards — `v3_5k` `v_rel=0.1181 / ev_rel=0.1435 / raw_y_rel=0.0722` (`min_nz>=120 ev_rel=0.0756`) and `v2_5k` `0.1462 / 0.1710` (`min_nz>=120 ev_rel=0.0581`, `zs_y_max <= 1.52e-7`, `unreach_max=0.0`).
- Flop `TB-5` zero-sum (`v3_500k_hf`): `-0.000000 pot`. Flop `TB-2` unconstrained: beat all predecessors across all 5 `charts.json` wide spots (`3bp_co_vs_btn_dry` **`4.451%`**, `3bp_bb_vs_btn_wet` **`3.583%`**, `srp_bb_vs_utg_spr9` **`8.113%`**, `srp_bb_vs_co_spr6` **`8.160%`**, `srp_bb_vs_btn_spr35` **`4.957%`**) plus `e3_flop_75` **`7.582%`** & `flop_matched_spr9` **`11.060%`** (`flop_matched_spr3` improved `14.039%->10.061%`, vs `new_100k 5.277%`).

## 2026-12-10 Turn `v3` 400k GPU export, `500k` ResNet training & full Flop `TB-2` / `TB-5` audit

### Architecture

Added opt-in `SLAB_GPU_V2_ZS_TOL` (`parse_gpu_v2_zs_tol`) in [main.rs](crates/slab-nn-export/src/main.rs) (keeping default `1e-4` / BF16 `1e-3` and `ExportProgress` schema unchanged so `SLAB_EXPORT_RESUME=1` resumed seamlessly from `268,800` after a rare `gap=4.656e-4` high-SPR wide-spot FP32 tail) to complete `data/turn_train_flop_v3_400k.{bin,json}` (`400,000` continuous post-Flop spots) and train `500k` `cfvnet_turn_v3_500k.{pt,onnx}` (`ResNet w=2048 d=4 + rsum_ev + zero-sum-head + rich-inputs + 576× augment-sym + MSE`) plus pure-`v3` fine-tune `cfvnet_turn_v3_500k_ft.{pt,onnx}`. See [slab-nn-export](docs/codemap/slab-nn-export.md).

### Modules

- [slab-nn-export](docs/codemap/slab-nn-export.md): `parse_gpu_v2_zs_tol` & warning gate in `src/main.rs` (**5/5** bin tests + no-CUDA `cargo check` passed); `turn_train_flop_v3_400k` completed cleanly (`400k` spots, `~15.3 rec/s` combined, `unreach_max=0.0`, `zs_max=6.347e-4`, `zs_p999=3.913e-6`, `3/400k > 1e-4`, `pos_w < 1.0 = 100%`).
- `eval_cfvnet.py` (`CPUExecutionProvider`): `v3_500k` cut Turn `v_rel`/`ev_rel` to **`0.1374 / 0.1640`** on `v3_5k` (`min_nz>=120 ev_rel=0.0816`, vs `new_100k` `0.2629 / 0.3128`) and **`0.1763 / 0.2051`** on `v2_5k` (`zs_y_max <= 2.27e-7`).
- Flop `TB-5` zero-sum (`v3_500k`): `-0.000000 pot`. Flop `TB-2` unconstrained stress: wide/high-SPR spots dropped sharply (`srp_bb_vs_utg_spr9` `18.736%->11.892%`, `srp_bb_vs_co_spr6` `11.987%->7.833%` `ft`, `srp_bb_vs_btn_spr35` `8.956%->5.686%`, `flop_matched_spr9` `46.183%->16.354%`, `e3_flop_75` `16.015%->9.463%`), while medium-SPR spots stayed `5.7%–14.1%` (`3bp_bb_vs_btn_wet` `7.774%->13.052%`, `flop_matched_spr3` `5.277%->14.039%`), still above `2.0% GO`.

## 2026-12-09 Standalone CPU ONNX batch evaluator (`eval_cfvnet.py`)

### Architecture

Added [eval_cfvnet.py](crates/slab-nn-export/python/eval_cfvnet.py) and [test_eval_cfvnet.py](crates/slab-nn-export/python/test_eval_cfvnet.py) under `crates/slab-nn-export/python/` (initially drafted by local `Qwen4-35B-A3B` via `run_local_subagent`, then reviewed, cleaned of dead placeholders, and fixed by the main agent without touching `train_cfvnet.py` or Rust crates). Strictly enforces `CPUExecutionProvider`, streams `np.memmap` shards via `StreamingEvaluator` in `float64`, explicitly releases Windows mmap handles, and fails closed on invalid manifests/dims/NaN outputs. See [slab-nn-export](docs/codemap/slab-nn-export.md).

### Modules

- [slab-nn-export](docs/codemap/slab-nn-export.md): added `python/eval_cfvnet.py` (`StreamingEvaluator`, `eval_pair`, `parse_models`/`parse_vals`, SPR & `min_nz` bucketing, `--limit`, `--json-out`) and `python/test_eval_cfvnet.py`; **4/4** `test_eval_cfvnet.py` and **32/32** `test_train_cfvnet.py` passed on CPU, and real ONNX CPU eval (`new_100k`, `ablation_100k` across `v2_5k`, `v3_5k`) matched 4-decimal ground truth identically.

## 2026-12-09 Turn `v3` continuous post-Flop sampler, CFVnet ResNet / `rsum_ev` / symmetry augmentation & 5k canary ablation

### Architecture

Upgraded [slab-nn-export](docs/codemap/slab-nn-export.md) on both data generation and training without altering the `[batch, 2920] -> [batch, 2652]` ONNX contract or legacy defaults: (1) added opt-in `SLAB_REACH_MODE=forward_flop_continuous_v3` and `SLAB_VARSPR_MODE=flop_aligned` in `crates/slab-nn-export/src/{lib.rs,main.rs}` to eliminate the 500-hand cap, 95% binary weights, and `SPR < 1` skew of `v2_orbit`; and (2) upgraded `python/train_cfvnet.py` with opt-in `--target-mode rsum_ev` (avoiding `1 + spr` gradient shrinkage at high SPR), Pre-LN `--arch resnet`, `--rich-inputs`, `--loss-fn huber`, `--warmup-epochs`, `--augment-sym` (`24×` suit perm × `24×` Turn board-slot perm = `576×`), and multi-shard `--val-frac 1.0`.

### Modules

- [slab-nn-export](docs/codemap/slab-nn-export.md): added `REACH_MODE_FORWARD_FLOP_CONTINUOUS_V3` (`forward_flop_continuous_weights_v3`, `apply_forward_flop_continuous_v3`), `SLAB_VARSPR_MODE=flop_aligned` (`varspr_tree_config_with_mode`, `ExportProgress.varspr_mode`), and unit tests (`forward_flop_continuous_v3_preserves_orbits_and_covers_wide_continuous_weights`, `varspr_flop_aligned_distribution_and_progress_compatibility`); **5/5** bin tests and **32/32** `test_train_cfvnet.py` tests passed.
- 5k `v3` GPU canary (`data/turn_val_flop_v3_5k.{bin,json}`): **`347.151s`** (**`14.403 rec/s`** on RTX 5070 Ti WDDM), `unreach_max=0.0`, `zs_max=6.528e-6`, `min_nz>=120` `8.20%`, `max_nz>500` `3.72%`, `pos_w < 1.0` `100%`.
- 100k ablation (`cfvnet_turn_v2_100k_ablation.onnx`, trained only on `v2_100k`) vs `new_100k`: `v2_5k` `v_rel 0.2950->0.2676`, `ev_rel 0.3446->0.3038`; unseen `v3_5k` `v_rel 0.2629->0.2218`, `ev_rel 0.3128->0.2612`, `raw_y_rel 0.4103->0.1557`; Flop `TB-2` `srp_bb_vs_utg_spr9` `18.736%->14.644%`, `3bp_co_vs_btn_dry` `6.441%->7.785%`.

## 2026-12-09 Unconstrained `TB-2` fix, hero zero-reach floor, exact-continuation & 5-spot wide Flop stress benchmark

### Architecture

Fixed three subtle evaluation/DDLS bugs in [ddls.rs](crates/slab-cfr/src/ddls.rs) uncovered while testing wide real preflop chart ranges (while keeping `solver.rs` and `slab-equity-cuda` untouched): (1) temporarily clearing `locked_nodes` / `locked_hand_masks` via `std::mem::take` before `compute_exploitability()` (`resolve_and_measure_tb2`), exposing prior fake-GO results on `ZeroNet` and legacy nets; (2) adding `boundary_hero_floored_reach` on `ddls_recursive` boundaries so hero zero-reach hands still receive opponent-conditioned CFVs without altering `ddls_avg_cfv_recursive` zero-sum probes; and (3) adding `ddls_tb2_flop_exact_continuation_exploitability` (solving Flop DDLS on a truncated arena and splicing Flop strategies into a solved full game) to eliminate cold-resolve unsafe-subgame-resolving artifacts (~4× faster, single-tree peak memory). See [slab-cfr](docs/codemap/slab-cfr.md).

### Modules

- [slab-cfr](docs/codemap/slab-cfr.md): added `Tb2Exploitability`, `boundary_hero_floored_reach`, `ddls_tb2_{locked,flop_locked}_resolve_exploitability_detail`, `ddls_tb2_flop_exact_continuation_exploitability`, unit gates (`tb2_flop_turn_boundary_splice_matches_direct_turn_subgame`, `tb2_turn_exact_river_oracle_and_zeronet_control`, updated `tb2_flop_exact_turn_oracle_matches_full_flop_exploitability`), and 5-spot `charts.json` stress test `tb2_flop_wide_preflop_onnx_stress`; **76/76** `tier-b` and **46/46** default unit tests passed (0 warnings).
- True unconstrained ONNX results: Turn `ExactRiverOracle` `0.077%` vs `ZeroNet` `36.491%`; Flop `ExactTurnOracle` `1.995%` vs `ZeroNet` `26.552%`. On 5 real wide preflop spots (`139×128` to `576×606` hands, SPR `3.5–9.0`), `new_100k` achieves **`6.441%–18.736% pot`** vs legacy `1m` **`29.834%–118.607% pot`** (and `zero_net` **`39.622%–142.275% pot`**), cutting exploitability **3.3×–8.6×** while Flop `TB-5` zero-sum stays `-0.000000 pot`.

## 2026-12-09 DDLS boundary `Z_sub / Z_root` scaling fix & Flop `TB-2` / `TB-5` Turn-Net evaluation

### Architecture

Fixed a boundary-normalization bug in [ddls.rs](crates/slab-cfr/src/ddls.rs) where subgame CFVnet predictions (normalized by subgame `Z_sub`) were spliced back into the parent `slab-cfr` tree (normalized by `Z_root = game.num_combinations` and chance `1 / cf`) without multiplying by `Z_sub / Z_root`, which previously inflated low-reach Bet/Call branches relative to Fold. Added `O(H0 + H1)` inclusion-exclusion combination counting (`boundary_num_combinations`, `boundary_z_scale`) across all 4 boundary splice sites, plus a Turn-Net Flop `TB-2` locked-resolve exploitability evaluator (`ddls_tb2_flop_locked_resolve_exploitability`, keeping locked `solver.rs` untouched). See [slab-cfr](docs/codemap/slab-cfr.md).

### Modules

- [slab-cfr](docs/codemap/slab-cfr.md): added `boundary_num_combinations`, `boundary_z_scale`, `lock_flop_decision_nodes`, `ddls_tb2_flop_locked_resolve_exploitability`, `ExactTurnOracleNet` proof test (`0.097% pot`), ONNX `tb2_flop_onnx_locked_resolve_exploitability`, and fixed `AtomicBool`/`Mutex` test imports (`--features inference`); **74/74** `tier-b` and **46/46** default unit tests passed.
- Head-to-head ONNX eval (`cfvnet_turn_gpu_v2_100k.onnx` 100k vs legacy `cfvnet_turn.onnx` 1M): all 3 Flop `TB-2` spots **GO** (`0.003% / 0.001% / 0.310%` vs `0.008% / 0.003% / 0.781%` pot), Flop `TB-5` zero-sum gap `-0.000000` vs `-0.016513` pot, River `TB-2` (`cfvnet_p1c_bweighted.onnx`) `0.000%` pot **GO**.

## 2026-12-09 `slab-gpu-v2` cross-GPU 3-layer auto-detection & auto-tuning

### Architecture

Replaced the hardcoded `sm_120` / 4 GiB / 48 KiB / WDDM defaults in `slab-gpu-v2` with a 3-layer cross-GPU pipeline: (1) cross-platform CUDA Toolkit discovery + `SLAB_CUDA_ARCH` (`auto`/`multi`/explicit `-gencode` + PTX + `sm_75` BF16 guard) in `build.rs` & `v2_types.cuh`, (2) runtime CUDA device attribute/VRAM querying (`slab_gpu_v2_query_device`, dynamic `optin_limit` for shared memory, `GpuV2Config::auto_for_device` distinguishing WDDM display GPUs vs headless/TCC), and (3) an opt-in 3-bucket micro-benchmark auto-tuner with local JSON cache (`autotune_or_load` in `autotune.rs`), wired into `slab-nn-export` (`SLAB_GPU_V2_{AUTOTUNE,MAX_VRAM_MB}`) and benchmarks. See [slab-gpu-v2](docs/codemap/slab-gpu-v2.md) and [slab-nn-export](docs/codemap/slab-nn-export.md).

### Modules

- [slab-gpu-v2](docs/codemap/slab-gpu-v2.md): auto CUDA/arch `build.rs`, `GpuV2DeviceInfo` (`200B` C ABI) & `__CUDA_ARCH__ >= 800` guard, `slab_gpu_v2_query_device` & dynamic `optin_limit`, `GpuV2Config::auto_for_device`, `autotune.rs`, and `bench_v2.rs` (`--autotune`); **10/10** unit tests passed and `SLAB_CUDA_ARCH=75,86,89,120` compiled cleanly with **0/144 ptxas spills**.
- [slab-nn-export](docs/codemap/slab-nn-export.md): `src/main.rs` (`auto_for_device`, `SLAB_GPU_V2_MAX_VRAM_MB`, `SLAB_GPU_V2_AUTOTUNE`) & `src/bin/bench_gpu_v2.rs` (`--autotune`, `--bench-spots 0` guard); RTX 5070 Ti live `--autotune` gate passed (`100` Turn `rel_RMSE=0.002260`, `400` VARSPR `0/400 > 1e-4`).

## 2026-12-09 Turn CFVnet `--target-mode rsum_spr` & `--zero-sum-head` scale-invariant upgrade

### Architecture

Upgraded [train_cfvnet.py](crates/slab-nn-export/python/train_cfvnet.py) with opt-in `--target-mode rsum_spr` and `--zero-sum-head` (plus `--weight-decay`, `--cosine-lr`, `--grad-clip`) while keeping default `--target-mode raw` and the Rust ONNX `[batch, 2920] -> [batch, 2652]` contract intact. Under sparse fractional v2-orbit data, raw `y = CFV / pot` scales as `1 / rsum_p` (up to `|y| = 379.9`), hijacking MSE; `rsum_spr` normalizes reach inputs inside `CfvNet`, trains in bounded scale-invariant space `v_p = y_p * rsum_p / (1 + spr)`, projects zero-sum in FP32 `v`-space, and bakes inverse scaling + unreachable zeroing back into ONNX (`opset 17`). See [slab-nn-export](docs/codemap/slab-nn-export.md).

### Modules

- [slab-nn-export](docs/codemap/slab-nn-export.md): added `raw_to_v_np`, `raw_to_v_torch`, `streaming_rsum_spr_stats`, `CfvNet._forward_rsum_spr_v`, checkpoint metadata `target_mode`/`zero_sum_head` validation, and 4 unit tests in [test_train_cfvnet.py](crates/slab-nn-export/python/test_train_cfvnet.py) (**28/28 passed**).
- 100k+5k Turn retraining (`cfvnet_turn_gpu_v2_100k.{pt,onnx}`): 5,000-row ONNX CPU EP eval vs legacy `cfvnet_turn.onnx`: `v_reach_rel` `0.7799 -> 0.2950`, `EV_reach_rel` `0.7711 -> 0.3446`, `raw_y_reach_rel` `0.9998 -> 0.2526`, `unreach_max` `4.13e-2 -> 0.00`, `zs_y_max` `3.42e-1 -> 1.46e-7`, 16-row scale-invariance max diff `4.11e-7`.

## 2026-12-09 GPU v2 Step 2：FP64 final eval, symmetry/div precision fix & PDCFR+ empirical benchmark

### Architecture

Split `multispot_eval_fp64_kernel` out of the hot training kernel `multispot_cfr_kernel` (`96 regs`, `0` spills across all 36 `sm_120` kernel variants), switched action probability normalization from `p * (1.0f / denom)` to exact IEEE `p / denom` with FP64 `NODE_FLAG_CHANCE` accumulation (fixing suit-symmetry breaks on `iso_len > 0` spots at `alpha=0`), promoted `SpotDescV2::num_combinations` to `f64` (216B ABI), and added opt-in `AlgoV2::{PdcfrPlus, PdcfrPlusReach}` (`SLAB_GPU_V2_{ALGO,ALPHA,GAMMA}`). Fixed-SPR `zero_sum` dropped from `1.54e-4` (3/1200) to `5.672e-6` (`0/1200`) at `19.14 rec/s` e2e (`VARSPR=1`: `41.13 rec/s` e2e, `7.928e-7`, `0/1200`); `DCFR+ 255` stays default after `PDCFR+` trailed on 63–255 iters. See [slab-gpu-v2](docs/codemap/slab-gpu-v2.md) and [slab-nn-export](docs/codemap/slab-nn-export.md).

### Modules

- [slab-gpu-v2](docs/codemap/slab-gpu-v2.md): separated `multispot_eval_fp64_kernel`, templated `fold/showdown` accumulators (`float`/`double`), fixed `p / denom` + FP64 chance sum, added `AlgoV2::{PdcfrPlus, PdcfrPlusReach}` + `discount_table_pdcfr_plus` + 7/7 unit tests.
- [slab-nn-export](docs/codemap/slab-nn-export.md): wired `SLAB_GPU_V2_{ALGO,ALPHA,GAMMA}` into `src/main.rs` and added `spot_p50/p95`, `--algo/--alpha/--gamma/--sweep-pdcfr/--oracle-varspr` to `src/bin/bench_gpu_v2.rs`.

## 2026-12-09 GPU v2 multi-spot compact CFR engine (`slab-gpu-v2`, Step 1)

### Architecture

Added independent crate `crates/slab-gpu-v2` (excluded from workspace `default-members`) and optional `gpu-v2` feature in `slab-nn-export` (`SLAB_EXPORT_BACKEND=gpu-v2`). Compacting fractional Turn ranges down to positive-weight hands shrinks average hand counts from ~821 to ~60 and runs 1-block-per-spot FP32 DCFR+ (`sm_120`, zero FP64, zero `grid.sync()`, warp-per-terminal zero-atomic fold/showdown, adaptive `target_chunk_ms=120` + `yield_ms=16` WDDM TDR protection) with direct GPU root CFV output. See [slab-gpu-v2](docs/codemap/slab-gpu-v2.md) and [slab-nn-export](docs/codemap/slab-nn-export.md).

### Modules

- [slab-gpu-v2](docs/codemap/slab-gpu-v2.md): CUDA C++17 engine (`cuda/{v2_types.cuh,fold_fp32.cuh,showdown_fp32.cuh,multispot_cfr.cu}`), Rust FFI (`src/ffi.rs`), spot compactor/packer (`src/pack.rs`), 3-bucket LPT `GpuV2Executor` (`src/lib.rs`), and synthetic bench (`src/bin/bench_v2.rs`).
- [slab-nn-export](docs/codemap/slab-nn-export.md): added optional `gpu-v2` feature, `SLAB_EXPORT_BACKEND=gpu-v2` driver path in `src/main.rs` (supporting Turn/River, `SLAB_VARSPR`, `SLAB_REACH_MODE`, resume), and formal Turn accuracy/throughput gate binary `src/bin/bench_gpu_v2.rs`.
- `Cargo.toml`: registered `crates/slab-gpu-v2` workspace member & dependency.

## 2026-12-09 cleanup of dead option(a) DDLS code and obsolete example probes

### Architecture

Removed obsolete example binaries (`crates/slab-cfr/examples/*`, `crates/slab-nn-export/examples/value_avg_probe.rs`, and root `examples/tree_shape.rs`) plus the unused option(a) chance-node boundary functions (`is_truncation_boundary`, `boundary_pbs`, `cfvnet_boundary`) from `ddls.rs`. `turn_root_pbs` now constructs the 4-card Turn PBS directly via `slab_nn::pbs_features`. Production DDLS option(b), locked CPU oracle (`solver.rs`), and GPU kernels (`river_cfr.cu`) are unchanged.

### Modules

- `crates/slab-cfr/src/ddls.rs`: inlined Turn PBS build into `turn_root_pbs`; removed `is_truncation_boundary`, `boundary_pbs`, `cfvnet_boundary`, and option(a)-only unit tests; updated `public_pbs_rejects_mismatched_canonical_reach` to test `river_root_pbs`.
- Deleted `examples/tree_shape.rs`, `crates/slab-cfr/examples/*`, and `crates/slab-nn-export/examples/value_avg_probe.rs`.

## 2026-11-23 turn export default = 255 iterations

### Architecture

The exporter picks its default iteration count by street: turn 255, river 800 (explicit iters unchanged). GPU production gets a new candidate mode `lb2_10k_it255_v1`, a copy of the frozen `lb2_10k_v1` contract with 255 iterations, its own audit schema, and an audit file beside the output prefix. `lb2_10k_v1` stays at 2000 for replay.

### Modules

- `crates/slab-nn-export/src/main.rs`: `TURN_DEFAULT_ITERS`, `RIVER_DEFAULT_ITERS`, `CandidateRunSpec::ten_k_it255`, candidate dispatch, audit path by mode.

## 2026-11-23 turn label 255-iteration validation (label gate PASS)

### Architecture

Paired production exports (1200 records, same seed, X bit-equal) show 255-iteration turn labels at reachable rel-RMSE `0.0051` vs 2000 iterations (p95 `0.0049`; tail from degenerate 1–14-hand ranges). CPU export is 8.1× faster at 255; GPU 5.5×. GPU and CPU share the same DCFR+ schedule and give the same error. The exporter binary's CPU build had gpu-only imports outside the `gpu` cfg; they are now gated.

### Modules

- `crates/slab-nn-export/src/main.rs`: `chart_range_union`, `seeded_turn_range_pair` imports moved under `#[cfg(feature = "gpu")]`.
- `data/iter255_validation/run.sh`: paired 255/2000 export; `compare.py`: trainer-metric label comparison.

## 2026-11-23 (A) value-averaging label probe (NO-GO)

### Architecture

`slab-cfr` exposes `SlabGame::solve_iteration_root_cfv`, which returns the per-iteration root CFVs that `solve_iteration` already computed; `solve_iteration` delegates and discards them. `slab-nn-export/examples/value_avg_probe.rs` uses it to compare iterate-CFV averages against the average-strategy label. Iterate averaging lost at every checkpoint, so production labels stay on the average strategy.

### Modules

- `crates/slab-cfr/src/solver.rs`: `solve_iteration_root_cfv` (new), `solve_iteration` (delegates; behavior unchanged).
- `crates/slab-nn-export/examples/value_avg_probe.rs`: research probe, writes `data/value_avg_probe/summary.{txt,json}`.

## 2026-08-03 Stage10 terminal metadata K-tile retired (NO-GO)

### Architecture

The temporary selector and its CUDA/build/report/test plumbing were removed after one fixed start208 B16/500 pair. Correctness/resource gates passed, but candidate core was `22.1485315 s` versus baseline `21.9929344 s` (`-0.707486764%` improvement), below the required `>=0.5%` gate. No production selector remains.

### Modules

- Production source scan has no Stage10 selector/dead code; Stage1-9 behavior remains intact.
- Evidence: `data/stage10_terminal_meta_ktile_20260803/`; prior dense/bunching evidence is `NO_VALID_MICROBENCH`.

## 2026-08-03 Stage9 batch workload row capture fix (host-only, prereview)

### Architecture

`slab-nn-export/src/main.rs` appends one `CandidateBatchRow` after each
actual GPU B16 batch for both formal and non-formal runs. The row gate uses
the ceiling of target divided by batch size and validates the expected record
count per row, including a partial tail. Formal-only cross-batch coverage and
extra checks remain conditional on formal mode.

### Modules

- `slab-nn-export`: `candidate_batch_row_count` and its host test cover
  `10000/16 = 625`, `256/16 = 16`, and a one-record partial final batch.
- No solver, CUDA, FFI, ABI, or speed-gate behavior changed.
- Existing `data/stage9_lb2_10k_v1_20260803/run2000_r3/` remains historical
  **NO-GO** with zero batch rows; only a future run can verify the repaired
  625-row evidence.
- Build/test evidence: `data/stage9_batch_workload_gate_fix_20260803/`.

## 2026-08-03 fractional reach eligibility host-only correction

### Architecture

`slab-nn-export/src/main.rs` applies one record-level eligibility rule to
formal256 and `lb2_10k_v1`: at least one of the two player reach vectors
must contain `0 < weight < 1`; a record with both players pure is rejected.
Active/finite validation and per-player fractional counters remain in place.
No generator, solver, CUDA, FFI, ABI, or accepted-index behavior changed.

### Modules

- `slab-nn-export`: `fractional_player_count` and its host table test cover
  pure-plus-fractional acceptance and both-pure rejection.
- CPU parity remains `DIAGNOSTIC_ONLY / NO_GO` at
  `0.0020538307726383209`; no tolerance changed.
- Resource accounting is separated as runtime user
  `8752 static + 19320 dynamic = 28072 B` versus cubin physical
  `9776 static + 19320 dynamic = 29096 B`, with `1024 B` driver reserve.
- Evidence: `data/stage9_fractional_reach_gate_fix_20260803/`.

## 2026-08-03 Stage9 lb2_10k_v1 run2000_r3 completed, aggregate NO-GO

### Architecture

The existing `slab-nn-export` CLI completed the single 10,000-record run with
the locked Stage9 flags and checkpointed 256-record chunks. No Rust, CUDA, FFI,
ABI, generator, or tolerance change was made. Raw layout and structural gates
passed, but the existing non-formal aggregate gate rejected the run because
`batch_workloads=0` rather than the required 625 entries; the manifest remains
`INCOMPLETE`.

### Modules

- `slab-nn-export`: records and progress reached `10000/10000`; CPU parity is
  `DIAGNOSTIC_ONLY`, not a relaxed PASS.
- `slab-equity-cuda`: locked cubin/resource identity was retained.
- `slab-cfr`: no solver or kernel source changed.
- Evidence: `data/stage9_lb2_10k_v1_20260803/run2000_r3/final-summary.json`.

## 2026-08-03 Stage7 -> Stage9 formal256 zero-code lineage gate PASS

### Architecture

The isolated Stage7 baseline reused the existing formal256 command, seed,
fixed-topology sampler, GPU batch path, and output layout. Only
`SLAB_GPU_UP_NA3_FASTPATH=0` differed from Stage9 `=1`; no Rust/CUDA source
changed. Existing Stage9 raw output was reused rather than rerun.

### Modules

- `slab-nn-export`: baseline CLI SHA
  `E5C756B60CF3BA54606B2AA0C1F7064BCAA263CDE4BCF602723D5D15E0B2B4CA`;
  Stage9 CLI SHA `22AA4DE42E9DC9BE1ADD4DAF110AA01F978FC111025FB68357A6267A8756CAED`.
- `slab-equity-cuda`: baseline cubin
  `94B64D3396640BF0FB2AF321FDD68EA60BB8740569158EFE8E1C7D01A282B7F3`;
  resource `124 regs/0 spill/912 stack`, `2 blocks-SM/grid140`.
- All 256 identity records, X/Y, finite, unreachable-zero, and zero-sum gates
  passed. CPU parity is `DIAGNOSTIC_ONLY` at
  `0.0020538307726383209`; optimizer regression is **PASS**. No 10k run.
- Evidence: `data/formal_stage7_stage9_lineage_gate_20260803/`.

## 2026-08-03 Record192 per-iteration entry-path state-divergence diagnostic

### Architecture

The locked r6 temporary probe reused the existing record192 tree, upload,
iteration, state-download, and scratch helpers. Its entry path was
`GpuRiverSolver::run_iteration`; formal256 uses
`solve_gpu_weight_batch_blobs -> run_persistent_wave`. It ran once with the
locked Stage9 candidate identity and did not add production behavior.

### Modules

- `slab-nn-export`, `slab-cfr`, and `slab-equity-cuda`: first internal regret
  hash divergence at checkpoint 1; first mapped strategy divergence at
  checkpoint 2, flat index 1241, node 0, owner 0, action 1, hand 426.
- Temporary test and visibility plumbing were removed with `apply_patch`.
  Status: **PER_ITERATION_ENTRY_PATH_STATE_DIVERGENCE_DIAGNOSTIC**; this is
  diagnostic evidence, not formal batch parity.
- r6 checkpoint-8 full-vector diagnostic `y_max_abs` was
  `0.00010634759382810444`; raw `root_y` arrays were not retained, so no max
  index can be independently recomputed. The canonical formal record192 gate
  remains **NO-GO** at `0.0020538307726383209` at flat2178/IP canonical hand852.
- Record192 dynamic shared is `19200 B = 24*800`; old `19320 B` text is
  superseded audit lineage, corrected in
  `data/formal_record192_state_probe_r6_20260803/dynamic-shared-correction.json`.
- Evidence: `data/formal_record192_state_probe_r6_20260803/aggregate-summary.md`.

## 2026-08-03 Record192 state probe r6 identity ready

### Architecture

The locked Stage9 compile environment was reapplied in a fresh r6 target. The
plain harness and the retained temporary host-side state probe both embed the
exact candidate cubin; no runtime probe was started.

### Modules

- `slab-nn-export`, `slab-cfr`, and `slab-equity-cuda`: identity is ready at
  `126 regs/912 stack/9776 shared`; temporary test plumbing remains pending
  the next run instruction and does not alter production behavior.
- Status: **RECORD192_STATE_PROBE_PRE_RUN_IDENTITY_READY**.
- Evidence: `data/formal_record192_state_probe_r6_identity/identity-summary.md`.

## 2026-08-03 Record192 internal-state probe NO-GO

### Architecture

The temporary record192 CPU/GPU state probe reused the existing formal tree,
upload, solver, state-download, and scratch helpers. It stopped at resource
preflight because the queried topology reported `140 regs/1 block-SM/grid70`
instead of the required `<=128 regs/2 blocks-SM/grid140`.

### Modules

- `slab-nn-export`, `slab-cfr`, and `slab-equity-cuda`: temporary probe code
  and cross-crate plumbing were removed; source SHA evidence matches the
  pre-probe state and no production code changed.
- Status: **RECORD192_STATE_PROBE_NO_GO**; no first divergence is available.
- Evidence: `data/formal_record192_state_divergence_probe_20260803/gate-summary.md`.

## 2026-08-03 Stage9 formal parity root probe NO-GO

### Architecture

The locked Stage9 A/B harnesses ran once at starts 96 and 192 through the
existing formal probe helper. A/B raw X and Y stayed bit-exact and fresh CPU500
repeats stayed bit-exact. The unchanged GPU-to-CPU `2e-4` gate failed; no code,
rebuild, 256, or 10k run was performed.

### Modules

- `slab-nn-export`: A SHA
  `432D05F3116B53B3B787A73CD2398BE003A87522E1DC8B914F0FECBDF797D8BF`; B SHA
  `4F6E337ED5FD78ABD215F008D2B7D2F0C62CA292E814688612B90D43AF86CF2B`.
- `slab-equity-cuda` / `slab-cfr`: all four GPU runs exited 0 with structural
  gates preserved. The classification is shared GPU/CPU reference divergence,
  not NA3 output divergence.
- Latest status: **PARITY_PROBE_NO_GO**. Evidence:
  `data/formal_stage9_parity_root_probe_20260803/aggregate-summary.md`.

## 2026-08-03 Stage9 formal256 CLI pilot NO-GO

### Architecture

The correct release CLI completed all 16 checkpoint chunks and wrote the full
256-record diagnostic artifact, but the formal CPU-parity gate failed. The
batch path is therefore stopped before completed resume or 10k production.

### Modules

- `slab-nn-export`: manifest `CANARY_NO_GO`; parity failures were recorded at
  records 96 and 192, with raw checkpoint/audit lineage preserved.
- `slab-equity-cuda` / `slab-cfr`: no source change; no retry or additional
  solver run was started.
- Latest status: **PILOT_NO_GO**. Evidence:
  `data/stage9_batch_cli_ready_20260803/pilot/formal256_20260803_082333/summary.md`.

## 2026-08-03 Stage9 batch CLI ready

### Architecture

The fresh `slab-nn-export` release binary is now distinct from the lib test
harness. Its no-argument parse check reached the CLI usage path and stopped
before any GPU solve; the candidate cubin/resource identity matches Stage9.

### Modules

- `slab-nn-export`: CLI SHA is
  `22AA4DE42E9DC9BE1ADD4DAF110AA01F978FC111025FB68357A6267A8756CAED`.
- `slab-equity-cuda` / `slab-cfr`: cubin is locked at
  `0241105A028A9405F88A3FDBA543F6B1B5B05CE769A5EFE0B1DEFC3A0F73FE5A` and
  `126 regs/0 spill/2 blocks/grid140`; no solver ran.
- Latest status: **CLI_READY**; pilot and 10k remain unrun.
- Evidence: `data/stage9_batch_cli_ready_20260803/summary.md`.

## 2026-08-03 Stage9 batch pilot identity gate

### Architecture

The batch preflight validated the locked Stage9 candidate SHA, compile flags,
resource contract, and no-solver process gate. The requested path under
`target/.../release/deps` is a Rust test harness rather than the exporter CLI,
so the pilot stopped before GPU solve or checkpoint creation.

### Modules

- `slab-nn-export`: no exporter output or completed-resume result was produced;
  no rebuild was attempted.
- `slab-equity-cuda` / `slab-cfr`: no new kernel or solver execution occurred.
- Evidence: `data/stage9_batch_pilot_20260803/`.

## 2026-08-03 Stage9 formal start208 adaptive result

### Architecture

The locked Stage9 NA3 A/B binaries ran the existing formal start208
fixed-topology path three times in the prescribed orders. No additional source
or ABI change was made during formal execution. The adaptive decision uses
paired core timing; the embedded historical formal-driver speed gate is
reported separately.

### Modules

- `slab-equity-cuda`: resource stayed `2 blocks/SM`, `grid140`, user shared
  `8752/19320/28072 B`, physical `29096 B`.
- `slab-nn-export`: six runs passed X bit-exact, Y `<=2e-4`, finite,
  unreachable-zero, zero-sum, topology/board, and identity gates.
- A/B were `124/126 regs`, `0 spill/912 stack`; B `126 regs` remains the
  documented P2 exception. Paired core median was `2.779701%`; Stage9
  adaptive speed is **GO**, while legacy embedded formal-driver speed remains
  **NO_GO**.
- Formal evidence: `data/formal_start208_stage9_up_na3_fastpath_20260803/formal_r3_20260803_072716/aggregate-summary.md`.

## 2026-08-03 Stage9 r3 controlled GPU smoke

### Architecture

The locked Stage9 A/B binaries exercised the existing wide, small/fallback,
and fixed-topology label paths. Only `UP_NA3_FASTPATH` differed; no source or
ABI change was made during the smoke.

### Modules

- `slab-equity-cuda`: wide `M=1081` wave and small fallback smoke passed.
- `slab-nn-export`: X bit-exact, Y `<=2e-4`, zero-sum/topology assertions
  passed on both binaries.
- Resource stayed A/B `2 blocks/SM`, `grid140`, shared user
  `8752/19320/28072 B`; B `126 regs` remains a P2 exception.
- Evidence: `data/formal_start208_stage9_up_na3_fastpath_20260803/smoke_r3_20260803_071723/summary.md`.

## 2026-08-03 Stage9 up-sweep na=3 fast path pre-smoke

### Architecture

Stage9 adds a strict default-off NA3 selector beside the existing Stage7 NA2
branch. Candidate compilation requires NA2=1; only `rcfr_up_node` na=3 owner
nodes are specialized. Generic na!=2/3, chance, terminal, locked, player, and
grid synchronization paths remain in place. No FFI, buffer, shared-memory, or
ABI change was made. `river_cfr.cu` also defaults NA3 to 0 and rejects invalid
values or NA3 without NA2 for direct nvcc.

### Modules

- `crates/slab-equity-cuda/build.rs`, `src/lib.rs`, and `cuda/river_cfr.cu`:
  mirrored selector plumbing, public compile constant, and same-order three
  action expansion.
- `crates/slab-nn-export/build.rs` and `src/lib.rs`: compile/runtime metadata,
  dependency validation, and source contract tests.
- Preflight context: `na=3` was `45.067497%` of decision nodes and
  `51.018809%` of the unweighted static proxy; prior build/extraction incidents
  are superseded and excluded. r3 A/B SHA are
  `432D05F3116B53B3B787A73CD2398BE003A87522E1DC8B914F0FECBDF797D8BF` and
  `4F6E337ED5FD78ABD215F008D2B7D2F0C62CA292E814688612B90D43AF86CF2B`.
- Evidence: `data/formal_start208_stage9_up_na3_fastpath_20260803/aggregate-summary.md`.

## 2026-08-03 Stage9 na=3 CPU preflight

### Architecture

The formal start208 fixed-topology sampler was traversed once through the
existing `game.node_arena` API. The temporary histogram test was removed after
the CPU run; production selectors, FFI, CUDA, ABI, and solver paths are
unchanged. The measured `na=3` decision share is `45.067497%`, and the
unweighted static `rcfr_up_node` work proxy share is `51.018809%`.

### Modules

- `crates/slab-nn-export`: temporary CPU-only histogram test added for the
  preflight and removed after evidence capture; source hash is unchanged.
- `crates/slab-cfr` and `crates/slab-equity-cuda`: no production changes; the
  proxy follows the existing two pass-player `rcfr_up_node` semantics.
- Evidence: `data/formal_start208_stage9_na3_preflight_20260803/histogram.md`.

## 2026-08-03 Stage7 fresh lock restored

### Architecture

After Stage8 retirement, fresh native CUDA A/B relock smoke restored the
Stage7 source lock. STATIC/PREFIX/HERO remain enabled, FUSED/DYNAMIC/CACHE are
0/1/0, and only `UP_NA2_FASTPATH` differs between A=0 and B=1. Fresh
executable SHA differences are metadata-only because cubin/SASS match the
historical Stage7 artifacts.

### Modules

- `crates/slab-equity-cuda`: wave resource and CUDA kernel identity locked at
  124 regs, 912 stack, 8752/19320/28072 B user shared, 29096 B physical.
- `crates/slab-cfr` and `crates/slab-nn-export`: smoke harnesses and contract
  metadata retain the Stage7 selector boundary; Stage8 direct selector is
  absent.
- Evidence: `data/formal_start208_stage8_retirement_20260803/stage7-relock_20260803/gate-summary.md`.

## 2026-08-03 Stage8 retirement

### Architecture

Stage8 direct bucket-hand source, ABI, upload path, validator, and card-prep
branch were removed after the adaptive speed result was NO-GO/neutral. Stage7
`UP_NA2_FASTPATH` and all earlier optimization paths remain the active source
baseline. Stage8 data evidence remains linked for audit lineage.

### Modules

- `crates/slab-equity-cuda`: Stage8 selector/state/FFI/CUDA additions removed;
  Stage7 selectors remain.
- `crates/slab-cfr` and `crates/slab-nn-export`: Stage8 producer, metadata, and
  contract tests removed; existing Stage1-7 contracts remain.
- Evidence: `data/formal_start208_stage8_direct_bucket_hand_20260803_adaptive_20260803_052340/aggregate-summary.md`.

## 2026-08-03 Stage8 direct bucket-hand isolated adaptive formal

### Architecture

The locked r2-final DIRECT=0/1 binaries completed three sequential adaptive
formal pairs. Correctness, topology, board, and resource gates passed on all
six runs. Pair-median core improvement was `0.751143%`; the separate
absolute-median-derived value was `0.866001%`, below the `1.0%` speed-GO
threshold. Production large-batch solving remains disabled.

### Modules

- `crates/slab-equity-cuda`: identical Stage5/Stage7 resource fingerprint and
  direct selector exercise across all six formal runs.
- `crates/slab-cfr/src/gpu_export.rs` and `crates/slab-nn-export/src/lib.rs`:
  X/Y, finite, unreachable-zero, zero-sum, topology, and timing evidence.
- Evidence: `data/formal_start208_stage8_direct_bucket_hand_20260803_adaptive_20260803_052340/aggregate-summary.md`.

## 2026-08-03 Stage8 direct bucket-hand controlled GPU smoke

### Architecture

The locked r2-final A/B binaries passed controlled GPU smoke with the direct
bucket-hand selector as the only difference. Wide M>256 and small M<=256
paths both passed existing correctness tests; production start208 B16/500 was
not run. The resource fingerprint stayed `8752/19320/28072 B` user shared,
`29096 B` physical, `126 regs`, `0 spill`, `2 blocks/SM`, and `grid=140`.

### Modules

- `crates/slab-equity-cuda/cuda/river_cfr.cu`: exercised direct lookup and
  rank fallback through the existing wave smoke paths.
- `crates/slab-cfr/src/gpu_export.rs` and `crates/slab-nn-export/src/lib.rs`:
  locked A/B identity, descriptor, parity, and convergence smoke.
- Evidence: `data/formal_start208_stage8_direct_bucket_hand_20260803_r2/smoke_20260803_051240/summary.md`.

## 2026-08-03 Stage8 direct bucket-hand layout r2 P2 pre-smoke

### Architecture

The r2 correction keeps the Stage8 direct-hand companion layout and producer
equality unchanged while closing the validator and M=0 pointer-contract gaps.
The fresh A/B resource fingerprint is identical, but the persistent wave is
126 registers, so this is a P2 exception/pre-smoke record and not Stage7
resource parity or reviewer GO.

### Modules

- `crates/slab-equity-cuda/cuda/river_cfr.cu`: hand-count bound before direct
  equality and M>256-only direct pointer formation.
- `crates/slab-equity-cuda/src/river_cfr.rs`: scoped rustfmt cleanup only for
  the Stage8 direct descriptor hunk.
- `crates/slab-cfr/src/gpu_export.rs` and `crates/slab-nn-export/src/lib.rs`:
  existing CPU descriptor/source contracts cover all-pair, empty, small-M,
  overflow, mismatch, and hand-index bounds.
- Evidence: `data/formal_start208_stage8_direct_bucket_hand_20260803_r2/summary.md`.

## 2026-08-03 Stage8 terminal direct bucket-hand layout (pre-review NO-GO)

### Architecture

Stage8 adds a strict default-off direct-hand companion layout for the existing
static bucket rank descriptor. The selector is isolated to the M>256 static
card-prep path; selector 0 keeps the prior rank-only buffer contract. This
entry records build/contract evidence only: the fresh persistent wave is at
126 registers, above the <=124 review gate, so no reviewer GO is claimed.

### Modules

- `crates/slab-equity-cuda/build.rs`, `src/gpu_types.rs`, `src/river_cfr.rs`,
  and `cuda/river_cfr.cu`: compile selector, upload/free/validation contract,
  and direct-hand CUDA lookup.
- `crates/slab-cfr/src/gpu_export.rs`: producer descriptor and memory/timing
  metadata; existing rank consumers remain unchanged.
- `crates/slab-nn-export/build.rs` and `src/lib.rs`: mirrored metadata and
  CPU/source contract tests.
- Evidence: `data/formal_start208_stage8_direct_bucket_hand_20260803_prereview/`.

## 2026-08-03 Stage7 up-sweep na==2 fast path (implementation)

### Architecture

Stage7 adds a strict default-off selector around the existing `rcfr_up_node`
up-sweep. When enabled, only `na==2` owner decision nodes use the explicitly
expanded two-action sequence; selector 0, other node kinds, synchronization,
data layout, and FFI remain unchanged.

### Modules

- `crates/slab-equity-cuda/build.rs` and `cuda/river_cfr.cu`: parse, compile,
  and execute `SLAB_GPU_UP_NA2_FASTPATH` without a new caller or barrier.
- `crates/slab-nn-export/build.rs` and `src/lib.rs`: mirror compile/runtime
  metadata and source contract checks.
- `crates/slab-equity-cuda/src/lib.rs`: exposes the compile capability mirror.
- Existing formal topology records expose node/action totals but no stored
  `na` histogram, so no direct production `na==2` ratio is claimed.
- Reviewer P1 correction requires the fast branch to initialize `ncfv` at
  `0.0f` and accumulate sig0 then sig1 exactly as the original loop; pre-P1
  harness/evidence is superseded.
- P1 r2 smoke rebuilt both selectors: baseline SHA
  `01B91E22EF6C3CD683F3477627296B8DC36DF0B0DD2B767911C26ABF8AEAA691`,
  candidate SHA
  `5171CF8B879E9FCFE2BB1F233DDEF3D2EECE76E2199A656D93AD64EC79882E57`.
  Resource, wide, and fixed-topology X/Y smoke passed; formal production was
  intentionally not run. Evidence: `data/formal_start208_stage7_up_na2_fastpath_20260803/r2_p1/`.
- P2 cleared the Stage7 assertion formatting hunk only. Fresh r3 SHA changed,
  so both resource and correctness smoke suites were rerun and passed. The
  subsequent three-pair adaptive formal passed all six runtime gates: baseline
  SHA `E7473DD2408A99B3216FC9A6785F28F0115ACC072E98D0244C8B6572FAF1CE93`,
  candidate SHA `4A7AAA091AD41F52AB32431EBF34BE5565075618B4E9D599864E4F83046BFADA`;
  median core improvement `2.890330642%`, median wall improvement
  `2.093166787%`, adaptive speed GO. No large batch was run. Evidence:
  `data/formal_start208_stage7_up_na2_fastpath_20260803_adaptive_20260803/`.

## 2026-08-03 Stage6 cache static bucket offsets formal adaptive result

### Architecture

The Stage6 strict cache selector has completed the formal isolated adaptive
run on the existing Stage5 dynamic-shared layout. The run keeps the source and
all resource flags identical between A and B; only `CACHE_BUCKET_OFF` changes.
The cached-offset path remains correctness-equivalent, while the measured
median speed difference is within the pair spread and is not a robust speedup
claim.

### Modules

- `slab-equity-cuda`: owns the unchanged CUDA cache selector and resource
  contract.
- `slab-cfr`: carries the existing formal timing, topology, and resource
  evidence fields.
- `slab-nn-export`: runs the sequential adaptive A/B formal driver and checks
  identity, X/Y correctness, and topology.
- Formal result: three valid pairs; core median `23.889585 -> 23.8295248 s`
  (`0.251407%`), wall median `29.4579139 -> 29.3818507 s` (`0.258210%`).
- Evidence:
  `data/formal_start208_stage6_cache_bucket_off_20260803_adaptive_20260803/`.

## 2026-08-03 Stage6 r3 fused-off contract correction

### Architecture

The dynamic-shared Stage6 isolated A/B keeps the existing Stage5 dynamic
shared layout and changes only the cached-offset selector. Cache selector 1 is
strictly incompatible with fused card prefix, because the fused path does not
populate `ShowdownSmem.cardOff[53]`.

### Modules

- `crates/slab-equity-cuda/build.rs` and `crates/slab-nn-export/build.rs`:
  fail closed on cache-plus-fused opt-in.
- `crates/slab-nn-export/src/lib.rs`: source/selector contract test retains
  the fused-off requirement.
- R3 evidence: `data/formal_start208_stage6_cache_bucket_off_20260803_r3/`;
  dynamic shared resource is `8752/19320/28072` user static/dynamic/total,
  plus 1024-byte driver reserve to physical 29096.

## 2026-08-03 Stage6 cache static bucket offsets

### Architecture

Stage6 is a strict default-off selector layered on static card buckets and
card prefix. In the global M>256 path with fused card prefix disabled, the
first 53 threads copy the existing per-pair bucket offsets into
ShowdownSmem.cardOff[53] before the already-required raw-fill barrier.
Prefix and hero queries reuse those cached offsets; selector 0 keeps the
Stage5 source path.

### Modules

- crates/slab-equity-cuda/build.rs: parses the selector, publishes cfg,
  and fails closed for opt-in CUDA failures.
- crates/slab-equity-cuda/cuda/river_cfr.cu: loads and consumes the
  existing shared cardOff array without changing ABI, scratch, sync, or
  formulas.
- crates/slab-nn-export/build.rs and src/lib.rs: mirror compile/runtime
  metadata and formal validation.
- Host contract: existing m <= u16::MAX proves the offset-to-int range.
- Evidence: data/formal_start208_stage6_cache_bucket_off_20260803/.
- R2 evidence and minimal selector0/1 GPU correctness/resource smoke:
  data/formal_start208_stage6_cache_bucket_off_20260803_r2/. Formal production
  start208 was intentionally not run; selector0/1 harnesses are
  `B57001F42C69AA1DA425169F19A2966C714E1B7CE8AF52301C0F13C07F021E98` and
  `384DE9AE9376DB0BBE8BE06035D184EF9BB1F72C506092470C27301E8CF8C4C0`.

## 2026-08-03 Stage5 dynamic shared showdown production isolated GO

### Architecture

The Stage5 candidate is a strict opt-in for the existing static-card-bucket,
card-prefix, hero-bounds path. For global M>256, dynamic shared storage
holds pref[sd_cap] and cardCfr[2*sd_cap]; default-off and fused-off
paths retain their existing global scratch. The actual runtime resource
contract records user bytes separately from the 1024-byte driver reserve.

### Modules

- crates/slab-equity-cuda: owns the dynamic shared layout and occupancy/
  launch resource contract.
- crates/slab-cfr: carries the host-side shared-memory/resource fields.
- crates/slab-nn-export: validates identity, correctness, and formal
  runtime evidence.
- Evidence: data/formal_start208_stage5_dynamic_shared_20260803/.
- Result: three valid pairs; median core 24.155628 -> 23.0828289 s
  (4.441197%), median wall 29.830695 -> 28.651281 s (3.953693%).

## 2026-08-02 Stage5 dynamic shared showdown (build/test only)

### Architecture

Stage5 is a strict opt-in layered on static card buckets and card prefix. With
hero bounds enabled and fused card prefix disabled, only global `M>256` uses
the aligned dynamic shared layout `pref[sd_cap]` followed by
`cardCfr[2*sd_cap]`; default-off and Stage4 paths retain global scratch.
The checked `24*sd_cap` byte value is shared by capacity validation,
occupancy, and cooperative launch.

### Modules

- `slab-equity-cuda`: parses capability flags, owns the CUDA layout/helper,
  and publishes the compile capability.
- `slab-cfr`: re-exports the host byte contract and carries wave resource data.
- `slab-nn-export`: validates compile/runtime identity and reports expected,
  actual, and static-plus-dynamic shared bytes.
- Evidence target: `data/formal_start208_stage5_dynamic_shared_*_20260802/`.

## 2026-08-02 Stage5 P1 dynamic shared preflight/resource correction (build/test only)

### Architecture

The exported occupancy helper now accepts the state-derived `sd_cap` and
shares the CUDA dynamic-byte calculation with launch. Runtime resource data
keeps static, dynamic, total, grid, active-block, shared-limit, and limiter
values separate; total shared memory is checked against block and SM limits.

### Modules

- `slab-equity-cuda`: owns the corrected CUDA helper, FFI outputs, and runtime
  profile fields.
- `slab-cfr`: exposes the typed occupancy result and passes actual `sd_cap`.
- `slab-nn-export`: records actual preflight/resource values.
- Evidence target: `data/formal_start208_stage5_dynamic_shared_*_r2/`.

The preflight query is intentionally after sampled-game construction so its
`sd_cap` is state-derived.

## 2026-08-03 Stage5 r2 A-B runtime gate stop

### Architecture

The locked A baseline was executed once with the existing formal driver. The
correctness and topology path passed, but the actual CUDA preflight helper
reported static/dynamic/total shared bytes `8744/0/8744` instead of the locked
`9768/0/9768`; the sequential gate therefore stopped before candidate B.

### Modules

- `slab-nn-export`: owns the preserved A command, environment, heartbeat,
  probe, and correctness evidence.
- Evidence: `data/formal_start208_stage5_dynamic_shared_20260802/ab_run1_*`.
- The r1 and r2 build evidence is retained; no code or GPU rerun was made.

## 2026-08-02 Stage4 fused card prefix isolated A/B runtime

### Architecture

The one-shot isolated runtime compares the existing static/prefix/hero path
against the `M>256` fused card-prefix path using matched start-208/B16 formal
inputs. Compile/runtime selector identity, topology, X/Y correctness, and
resource gates are kept separate from the existing production speed threshold.

### Modules

- `slab-nn-export` owns formal probe setup, compile/runtime metadata, hashes,
  correctness, and timing summary.
- `slab-equity-cuda` supplies fused=0/1 CUDA binaries and resource metadata.
- `slab-cfr` supplies the static hero/card-prefix execution path.
- Evidence: `data/formal_start208_stage4_fused_card_prefix_20260802/`;
  candidate was slower in this isolated one-shot.

## 2026-08-02 Stage4 fused card prefix (build/test only)

### Architecture

Stage4 adds a strict compile-time fused-card-prefix capability. With static
card buckets and card prefix enabled, only `M>256` uses the fused CUDA load
and f64 inclusive-prefix loop; `M<=256` and all default/Stage3 paths retain
the prior raw-fill/prefix sequence. Build metadata and formal runtime gates
must agree with the compile flag.

### Modules

- `slab-equity-cuda`: parses the flag, exports capability metadata, and owns
  the fused CUDA bucket-prefix kernel path.
- `slab-cfr`: host numeric mirror compares raw-then-prefix and fused results
  bit-exactly across empty/tie/base-offset/52-bucket cases.
- `slab-nn-export`: mirrors compile/runtime metadata and dependency checks.
- Evidence: `data/formal_start208_stage4_fused_card_prefix_20260802/`.

## 2026-08-02 Stage3 runtime attribution phase/whole/hero (three-run GO)

### Architecture

The corrected runtime sequence uses explicit per-profile environment gates,
preflight, matched harness identity, and one-shot formal execution. The
aggregate keeps phase shares, global selector totals, and local f values
separate.

### Modules

- slab-nn-export owns formal probe artifacts, correctness, topology, and
  selector metadata.
- slab-cfr owns phase/global record validation and event aggregation.
- slab-equity-cuda supplies the CUDA event/resource observations.
- Evidence: data/formal_start208_stage3_runtime_attribution_20260802/;
  aggregate.md labels cross-build values as proxies.

## 2026-08-02 Stage3 runtime attribution attempt (stopped at phase gate)

### Architecture

The runtime attribution sequence is fail-closed and sequential. This attempt
stopped at the phase harness before GPU work when the actual process
environment omitted the required LB2 variable.

### Modules

- Phase evidence preserves matched SHA, preflight, command/env, stdout/stderr,
  exit, wall, postflight, and incident summary.
- Whole and hero were intentionally not run after the phase gate failed.
- Evidence: data/formal_start208_stage3_runtime_attribution_20260802/phase/.

## 2026-08-02 Stage3 profile attribution fresh build evidence (GPU not run)

### Architecture

Three independent release targets capture Stage3 phase attribution, global
whole, and global hero-query compile identities. The build evidence keeps the
compile-time selector/profile metadata separate from runtime artifacts.

### Modules

- slab-nn-export: records harness SHA, selector/phase metadata, host-only
  tests, and scoped release checks.
- slab-equity-cuda: records native CUDA ptxas/resource gates with no GPU
  invocation.
- slab-cfr: records phase/global profile test coverage.
- Evidence: the three data/formal_start208_stage3_*_20260802 directories.

## 2026-08-02 Stage3 r4 three-run aggregate

### Architecture

The r4 evidence now contains three matched A/B pairs with reversed order for
round2 and round3. Each side ran exactly once; aggregate medians, pair deltas,
spreads, and the separate formal speed-threshold note are correction-safe.

### Modules

- [slab-nn-export](docs/codemap/slab-nn-export.md): stores all six raw probe
  and heartbeat artifacts plus per-side identity/exit/wall evidence.
- [slab-cfr](docs/codemap/slab-cfr.md): records the three-run timing median and
  hero-bound resource comparison.
- Evidence: `data/formal_start208_stage3_hero_bounds_20260802_r4/`; median
  candidate improvement `13.4724%` core and `10.6149%` wall.

## 2026-08-02 Stage3 r4 isolated A-B runtime

### Architecture

The isolated runtime compares the fresh Stage2 static/prefix baseline (`1/1/0`)
with the corrected hero-bounds candidate (`1/1/1`) in one sequential A-to-B
pair. Correctness, topology/hash, Y tolerance, and resource gates passed; the
formal speed threshold is recorded separately from correctness.

### Modules

- [slab-equity-cuda](docs/codemap/slab-equity-cuda.md): records the compiled
  hero-bounds resource identity and runtime selector state.
- [slab-cfr](docs/codemap/slab-cfr.md): owns the host/device hero-bound byte
  evidence and isolated timing comparison.
- [slab-nn-export](docs/codemap/slab-nn-export.md): owns the exact matched
  formal probe, raw artifacts, heartbeat, and correctness gates.
- Evidence: `data/formal_start208_stage3_hero_bounds_20260802_r4/`; A/B core
  improvement `13.4724%`, wall improvement `10.6149%`.

## 2026-08-02 Stage3 r3 rc995 root correction: empty pair segments

### Architecture

The hero-bounds init contract now accepts empty pair segments exactly as the
host flat CSR builder does: `0` or `>=2` entries, with only `1` rejected.
Empty hero/opponent pairs produce zero counts; the existing opponent bucket
offset and rank validation remains strict. No ABI, flat layout, synchronization,
or kernel arithmetic changed.

### Modules

- [slab-equity-cuda](docs/codemap/slab-equity-cuda.md): conditionalized the
  shared pair strength/sentinel/bounds validation.
- [slab-cfr](docs/codemap/slab-cfr.md): added the existing host contract mirror
  cases for empty, malformed, sentinel, and bound conditions.
- Evidence: r2/r3 incident artifacts are immutable; fresh r4 build/check
  evidence is under `data/formal_start208_stage3_hero_bounds_candidate_20260802_r4/`.
- r4 harness `56003CE2287318ECE1BFBB528A5405E4E381825B7DE25AAB2F7E721CC8AEA301`
  is native CUDA with ptxas `124/0` registers/spills, cfg `1/1/1`, profiles
  `0/0`, and LB2 `2`; all host/scoped/source/diff gates passed and GPU was not
  invoked.

## 2026-08-02 Stage3 isolated hero bounds A-B run1

### Architecture

The isolated comparison uses the fresh Stage2 static/prefix baseline (`1/1/0`)
before the hero-bounds candidate (`1/1/1`). The baseline completed the formal
correctness/resource path; the candidate stopped at heartbeat stage A before a
solve report. This evidence is therefore a gate record, not a hero speedup
result.

### Modules

- [slab-cfr](docs/codemap/slab-cfr.md): records the Stage3 runtime experiment
  boundary and the preserved host/device hero-bounds metadata.
- [slab-nn-export](docs/codemap/slab-nn-export.md): owns the formal matched
  probe, identity, correctness, and stop-state evidence.
- Evidence: `data/formal_start208_stage3_hero_bounds_20260802_r2/`.

## 2026-08-02 Stage3 r3 isolated A-B runtime

### Architecture

The corrected r3 candidate was exercised once after the `1/1/0` Stage2
baseline. A passed the formal correctness/resource gates; B reached the
compiled hero-bounds path but fail-closed with CUDA `rc=995` before solve
output. The run is an incident gate record, not a hero performance result.

### Modules

- [slab-equity-cuda](docs/codemap/slab-equity-cuda.md): records the init
  validation stop state for the r3 candidate.
- [slab-nn-export](docs/codemap/slab-nn-export.md): owns matched-probe
  heartbeat, raw artifact, exit, and timing evidence.
- Evidence: `data/formal_start208_stage3_hero_bounds_20260802_r3/`.

## 2026-08-02 Stage3 incident correction: final bucket boundary

### Architecture

The static descriptor remains `1326 * 53` offsets: 53 boundaries represent 52
card buckets per pair. CUDA init validation now shares the correct `card < 52`
iteration with the kernel/host descriptor paths, so the last valid offset is
`1326*53-1`; no `off[card+1]` is read beyond the allocation.

### Modules

- [slab-equity-cuda](docs/codemap/slab-equity-cuda.md): corrected the shared
  hero-bounds init validator only; no solver algorithm changed.
- [slab-cfr](docs/codemap/slab-cfr.md): extended the existing wide descriptor
  test with the final pair/card51 boundary assertion.
- Evidence: original r2 failed artifacts are immutable; r3 lineage/build data
  is under `data/formal_start208_stage3_hero_bounds_candidate_20260802_r3/`.

## 2026-08-02 Stage3 static hero bounds (GPU not run)

### Architecture

Stage3 extends the Stage1 static descriptor with an opt-in flat `u16` hero
bounds array aligned to the existing river-strength CSR. Host construction uses
`partition_point` over the opponent CSR and static card buckets; CUDA consumes
the six values directly only in the existing `M>256` static+prefix global path.
CUDA init validates opponent-relative limits, CSR segment/final safety, strength
order, and every static bucket rank before upload. `GpuMemEstimate` reports the
new hero device bytes separately; host tests use an independent linear reference.
The default, hero0, small-M, synchronization, arithmetic, and existing FFI
fields remain unchanged; the new init fields are append-only and strict.

Stage3 isolated-A comparison uses the fresh Stage2 `1/1/0` baseline. The older
`0/0/0` harness is overall-only and is not a valid isolated-A baseline.

### Modules

- [slab-equity-cuda](docs/codemap/slab-equity-cuda.md): compile gate, public
  capability, append-only upload pointers/lengths, device ownership, and CUDA
  hero lookup fast path.
- [slab-cfr](docs/codemap/slab-cfr.md): host CSR-aligned bounds construction,
  direct equality/sentinel/u16 tests, and L0/L1 memory timing metadata.
- [slab-nn-export](docs/codemap/slab-nn-export.md): compile/runtime metadata,
  formal fail-close validation, and serialized bounds memory evidence.
- Evidence: `data/formal_start208_stage3_hero_bounds_20260802/`, the r2
  correction evidence under `data/formal_start208_stage3_hero_bounds_20260802_r2/`.

## 2026-08-02 Stage2 global component selector runtime (four one-pass runs)

### Architecture

The four compile-selected global timing builds were exercised sequentially in
the order `whole -> overall_prefix -> card_prep -> hero_query`, exactly once
each. Runtime output remains profile-only and preserves solver correctness,
topology, ABI, buffers, and resource gates. `span` is each block's first-to-
last cycle interval; only total cycles per call is directly compared across
selectors. Effective parallelism and block-time `f` remain selector-local.

### Modules

- [slab-equity-cuda](docs/codemap/slab-equity-cuda.md): owns the compiled
  component timing intervals and unchanged `122/0/2` resource identity.
- [slab-nn-export](docs/codemap/slab-nn-export.md): owns compile/runtime
  selector evidence, correctness/resource gates, raw probe records, and
  aggregate formulas.
- Evidence: `data/formal_start208_stage2_global_component_20260802/`,
  especially `gate-check.json`, `aggregate-metrics.json`, and
  `aggregate-summary.md`.

## 2026-08-02 Stage2 global component selector (GPU not run)

### Architecture

The global attribution timer has a strict compile-time selector with `whole`
as the default and three component intervals. CUDA emits the numeric selector
define; Rust embeds the selector name/code and rejects runtime mismatch or a
non-whole selector without the compiled global profile. The CUDA path reuses
the existing block counter and barrier boundaries, preserving FFI/ABI/buffers,
numeric formulas, and synchronization.

### Modules

- [slab-equity-cuda](docs/codemap/slab-equity-cuda.md): owns strict selector
  parsing, numeric CUDA define, component timing boundaries, and resource
  contract.
- [slab-nn-export](docs/codemap/slab-nn-export.md): owns compile metadata,
  runtime fail-close validation, selector-labelled JSON/report fields, and
  host selector matrix.
- Evidence: `data/formal_start208_stage2_global_component_*_20260802/` and
  `data/stage2_global_component_build_gates_20260802/`.

## 2026-08-02 Stage2 global attribution runtime

### Architecture

The existing formal matched-probe driver was run once with global showdown
event attribution enabled and wave phase attribution disabled. Four event
records cover waves 223 through 226. The runtime remains profile-only and does
not alter solver output, ABI, topology construction, or training eligibility.
The correction-safe aggregate keeps raw total/span cycles and computes
effective parallelism, the 140-block-time proxy, and the Amdahl proxy with
separate formulas; the terminal comparison is explicitly a separate proxy.

### Modules

- [slab-nn-export](docs/codemap/slab-nn-export.md): owns the exact harness
  command, formal probe closure, correctness, topology, resource, raw JSON,
  and correction-safe aggregate evidence.
- [slab-equity-cuda](docs/codemap/slab-equity-cuda.md): owns the compiled
  global attribution path and its `122 registers / 0 spill / 2 blocks-SM`
  resource identity.
- Evidence: [global attribution evidence](data/formal_start208_stage2_global_attribution_20260802/),
  [raw summary](data/formal_start208_stage2_global_attribution_20260802/runtime-raw-summary.json),
  and [correction-safe summary](data/formal_start208_stage2_global_attribution_20260802/runtime-correction-safe-summary.md).

## 2026-08-02 Stage2 sequential A/B rounds 2 and 3

### Architecture

The locked Stage2 static-plus-prefix candidate was measured in two additional
one-pass sequential rounds. Round2 used candidate-to-baseline order and round3
used baseline-to-candidate order. The runtime, harness identity, correctness
contract, and resource contract remained unchanged from run1.

### Modules

- [slab-nn-export](docs/codemap/slab-nn-export.md): owns the formal harness command, runtime environment, timing, and probe artifacts.
- [slab-equity-cuda](docs/codemap/slab-equity-cuda.md): owns the static/prefix compile identity and resource gates.
- Evidence: [round2/round3 summary](data/formal_start208_stage2_prefix_20260802/ab_run2-run3-summary.md), [aggregate](data/formal_start208_stage2_prefix_20260802/ab_aggregate-summary.md), and [artifact manifest](data/formal_start208_stage2_prefix_20260802/artifact-manifest.md).

## 2026-08-02 Stage2 phase attribution runtime

### Architecture

The phase-profile build was exercised once through the existing formal matched
probe. Event capture covered waves 223 through 226 with four phase records per
capture. The runtime remains profile-only: no solver algorithm, ABI, data
layout, or production correctness rule changed.

### Modules

- [slab-nn-export](docs/codemap/slab-nn-export.md): owns the exact runtime command, event skip/count, report, and probe artifacts.
- [slab-equity-cuda](docs/codemap/slab-equity-cuda.md): owns phase instrumentation, block buffers, CUDA resource identity, and the existing prefix/scratch path.
- Evidence: [phase attribution summary](data/formal_start208_stage2_phase_attribution_20260802/phase-attribution-summary.md), [metrics](data/formal_start208_stage2_phase_attribution_20260802/phase-attribution-metrics.json), and [runtime postflight](data/formal_start208_stage2_phase_attribution_20260802/runtime-postflight.md).

## 2026-08-02 Stage2 static card-bucket inclusive prefix (GPU not run)

### Architecture

`SLAB_GPU_CARD_BUCKET_PREFIX=0` is the default and leaves the Stage1 prefix-0
path unchanged. The strict prefix opt-in requires static card buckets and is
compiled into both Rust and CUDA; opt-in compilation failures fail closed. In
the existing `M>256` global showdown path, the completed static `cardCfr`
bucket segments are converted in place to f64 inclusive prefixes by 52 card
threads after the existing fill barrier. Hero card exclusions use two binary
bound searches over the existing bucket ranks and preserve the existing
overall prefix, two-card subtraction, tie, small-`M`, and numeric semantics.

### Modules

- [slab-equity-cuda](docs/codemap/slab-equity-cuda.md): owns strict flag parsing, CUDA macro validation, prefix scan, and hero bucket lookup.
- [slab-cfr](docs/codemap/slab-cfr.md): owns the host direct-vs-prefix numeric test and the wide static descriptor test.
- Evidence: [Stage2 prefix formal evidence](data/formal_start208_stage2_prefix_20260802/summary.md) contains the valid/rejected build matrix, harness SHA-256, ptxas gate, scratch contract, host tests, and no-GPU boundary.

### 2026-08-02 Stage2 sequential A/B run1

#### Architecture

The approved Stage2 prefix path was measured once sequentially against its
static-off baseline. The existing formal matched-probe driver was used without
changing data layout or correctness policy: X/topology/hash comparisons remain
bit-exact, while Y uses the existing finite/unreachable-zero/zero-sum and
`2e-4` tolerance gates.

#### Modules

- [slab-nn-export](docs/codemap/slab-nn-export.md): owns the formal driver command, runtime environment, and probe artifacts.
- [slab-equity-cuda](docs/codemap/slab-equity-cuda.md): owns static/prefix compile identity and resource evidence.
- Evidence: [Stage2 A/B run1](data/formal_start208_stage2_prefix_20260802/ab_run1-summary.md) records the one-pass baseline/candidate result and Stage1 comparison.

### 2026-08-02 Stage2 gate correction (GPU not run)

#### Architecture

The correction is limited to formatting of the Stage2-adjacent Rust hunks and
the `build.rs` compile-failure comment. Compile behavior, prefix data layout,
and CUDA arithmetic are unchanged. Opt-in CUDA failure remains fail-closed;
default-off failure remains eligible for `no_cuda` fallback.

#### Modules

- [slab-equity-cuda](docs/codemap/slab-equity-cuda.md): records strict invalid-static, prefix, and fake-nvcc rejection gates.
- [slab-cfr](docs/codemap/slab-cfr.md): records rerun numeric and wide descriptor host gates.
- Evidence: [gate correction](data/formal_start208_stage2_prefix_20260802/gate-correction/summary.md).

## 2026-08-02 Stage1 static card buckets sequential A/B run1

The first formal GPU A/B was executed once per fresh harness at start208, records/batch `16`, iterations `500`, fixed topology, LB2 `2`, and profile/event modes off. Baseline core/wall were `41.8504025/48.5500906 s`; static-bucket candidate was `44.4368584/50.550875 s`, a `6.1802%` core regression and `4.1211%` wall regression. Correctness passed: X and topology/workload hashes were bit-exact, finite/unreachable/zero-sum checks passed, and candidate Y stayed inside the existing tolerance. Classification: `NO_GO` for speed; the opt-in remains unadopted.

Artifacts: [Stage1 A/B run1](data/stage1_static_card_buckets_20260730/ab_run1-summary.md), [baseline](data/stage1_static_card_buckets_20260730/ab_run1_baseline/), and [candidate](data/stage1_static_card_buckets_20260730/ab_run1_candidate/). The baseline runtime initially used the driver's default prefix; its raw artifacts were copied byte-for-byte to the requested prefix and the correction is recorded beside them. No source code changed.

## 2026-07-30 Stage1 formal r1 correction gate (GPU not run)

The minimum review correction removes only the duplicate legacy global `cardCnt` clear after the existing 1208 clear/1215 barrier; static `0` retains the old path. The descriptor property test uses `wide_river_game()` and requires `M>256`, while baseline requires empty descriptors. Candidate init fail-closes with `995` if the final fixed `bucket_off` value differs from `bucket_rank_len`.

Formal r1 evidence is under [Stage1 formal evidence](data/formal_start208_static_buckets_20260730_r1/): baseline harness SHA-256 `53BEAB1F534B4A325DEEB70BE418B709671D0561C472F3CE6760B158600F399C`, candidate harness SHA-256 `B70A93176CC4E64697FC0B6233A85D048C2D77951AC333CB175EC909C65B646`, candidate ptxas `124/0/0`, baseline `125/0/0`, LB2=`2`, no `no_cuda`. X/topology parity remains bit-exact; Y uses the existing numeric tolerance. The full workspace failure is the unrelated dirty source/bin no-GPU feature `E0432`; it remains unfixed.

## 2026-07-30 Stage1 static card buckets (GPU not run)

Stage1 is an opt-in static descriptor for the `M>256` global showdown path. `slab-cfr/src/gpu_export.rs` preserves each player's existing CSR strength order and builds 1326 pair records of 53 absolute `u32` card-bucket offsets plus `u16` CSR ranks. `slab-equity-cuda/src/river_cfr.rs` appends the descriptor pointers/lengths to the existing C ABI; `cuda/river_cfr.cu` uploads and frees them, fills `cardCfr` by rank, and leaves the small-`M` path and numeric work unchanged. Default-off allocates no descriptors and retains the legacy 30-word scratch layout; candidate global scratch is 24 words per `grid*sd_cap` slot.

`SLAB_GPU_STATIC_CARD_BUCKETS` accepts only `0` or `1`; opt-in CUDA build failures fail closed. The descriptor CSR test checks two appearances per rank, card membership, nondecreasing bucket strength, offsets/sentinels, and `u16` bounds. Fresh baseline/candidate/invalid build transcripts, harness hashes, ptxas resources, mode tests, and checks are in [Stage1 evidence](data/stage1_static_card_buckets_20260730/). Candidate ptxas is `124/0/0` and the final candidate harness SHA-256 is `7C74537497721336ABDF3060D215C42B27245A5A0BA9723674CE17EF9C791967`. No GPU was run.

Ownership: [slab-equity-cuda](docs/codemap/slab-equity-cuda.md) owns the CUDA/FFI descriptor lifetime; [slab-cfr](docs/codemap/slab-cfr.md) owns host extraction and descriptor correctness tests.

## 2026-07-30 r3 start208 phase attribution canary

The single approved phase-only GPU canary used the r3 `slab-nn-export` harness (SHA-256 `91DE3AC0646AFED838D1F294C5ED913ADA1C243DA6B792B3D654C23AEDC7839A`) with global profile off, phase profile on, event mode on, LB2=2, and four captured waves `223..226`. Terminal was dominant at `0.734492405` in the event-weighted phase/block-time proxy; this is not a wall-time fraction and remains `INCONCLUSIVE` for wall-time attribution. The raw run, validation, artifact hashes, and postflight evidence are under [r3 phase canary evidence](data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attr_gpu_probe_20260730_r3/).

Module ownership: [slab-equity-cuda](docs/codemap/slab-equity-cuda.md) supplies the phase capture; [slab-cfr](docs/codemap/slab-cfr.md) validates four records and event-weighted aggregation; [slab-nn-export](docs/codemap/slab-nn-export.md) owns the formal driver and JSON artifact export. The canary preserved r2 X/Y/topology/invariants and reviewed `126/0/0`, `SHARED=9800`, `grid=140`, `LB2=2` evidence.

## 2026-07-30 r3 P0 capture-direction correction

The r2 resource gate was `GO`, but its source gate was `NO-GO`: `run_wave_impl` still used the global/phase equivalence guards `*_profile_enabled != (profile != nullptr)`. r3 changes only those capture guards so `profile==nullptr` is legal in every compile profile build and collects nothing; non-null output fails closed only when the requested corresponding feature is not compiled. The profiled C entrypoint, kernel null guards, ABI, synchronization, and numerical path remain unchanged. Old/new source conditions are preserved in [r3 lineage](data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attribution_candidate_20260730_r3/p0-condition-lineage-prepatch.md). No GPU was run.

## 2026-07-30 phase attribution null-capture/build fail-close correction

The phase attribution fix separates compile-time ABI availability from runtime per-wave capture. With compile-time global or phase profiling enabled, the normal unprofiled wave passes null capture pointers and the CUDA kernel performs no attribution initialization, clock capture, or output; only the profiled C entrypoint requires a non-null output and returns `995` otherwise. Opt-in CUDA build failures in `slab-equity-cuda/build.rs` now fail closed, while default-off retains `no_cuda` fallback. The four-wave synthetic aggregate uses distinct event weights and phase shares, expected `[0.16, 0.22, 0.28, 0.34]`.

The retained untracked package bridge `crates/slab-nn-export/build.rs` is part of the formal mode wiring and is listed in the [slab-nn-export module map](docs/codemap/slab-nn-export.md). Fresh-build evidence is isolated under `data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attribution_candidate_20260730_r2/` and is GPU-free.

## 2026-07-30 phase resource-gate correction

The preserved r2 stop result is historical lineage only. The corrected candidate gate is phase `1`, global `0`, LB2 `2`, harness SHA `3A38C7583CD2EDB90CA1986753489F574382E848F694B74B14F37FD2ABA5E051`, ptxas `126/0/0`, final image `SHARED=9800`, and equivalent to the prior `125`/`32768 regs-block`/`2 blocks-SM` gate. Profile opt-in without CUDA fails closed; default-off alone retains `no_cuda`. See [resource-gate correction](data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attribution_candidate_20260730_r2/resource-gate-correction.md), [JSON lineage](data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attribution_candidate_20260730_r2/resource-gate-correction.json), and [JSON SHA](data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attribution_candidate_20260730_r2/resource-gate-correction.sha256.txt). No GPU was run.

## 2026-07-30 formal start208 attribution accounting correction

The original start208 raw artifacts are unchanged. `0.010801625` is the valid inverse effective parallelism ratio `sum(span)/sum(total)`, not a wall-time critical-path fraction. The corrected block-time proxy is `sum(total)/(140*sum(span)) = 0.661276173`; waves `223..226` are `66.731%`, `65.636%`, `66.378%`, and `65.773%`, with a proxy complete-elimination upper bound of `2.9523x`. Because the denominator is not wall time, the latest attribution classification is `INCONCLUSIVE`; the prior `NOT_ENOUGH` / `1.010920x` decision is withdrawn.

Correction lineage: [start208 attribution correction](data/scratch_global_showdown_attribution_20260729/formal_start208_attr_gpu_probe_20260730/start208_attr_block_time_correction.json), [correction note](data/scratch_global_showdown_attribution_20260729/formal_start208_attr_gpu_probe_20260730/start208_attr_block_time_correction.md), and [correction SHA](data/scratch_global_showdown_attribution_20260729/formal_start208_attr_gpu_probe_20260730/start208_attr_block_time_correction.sha256.txt). Correction JSON SHA-256 is `48CD185CAB8D21B5C428026600CB5207A1FD95B4F359C35816DB98706916C120`. The separate formal speed gate remains `NO_GO` at `2.59539915s/record`.

## 2026-07-30 formal start208 GPU attribution probe (historical pre-correction)

The reviewed LB2/profile=1 test harness ran the formal start208 B16/500 attribution probe exactly once. It captured four enabled records at waves `223..226`, matched the r2 start208 source/topology/X/Y invariants, and produced a `PROBE_ONLY` artifact. The prior weighted-ratio Amdahl interpretation is historical and withdrawn; use the correction lineage above for the current classification.

Evidence and the offline validation summary are under [formal start208 attribution](data/scratch_global_showdown_attribution_20260729/formal_start208_attr_gpu_probe_20260730/). No source code was changed and the probe was not rerun.

## 2026-07-30 formal start208 global-showdown driver wiring

The formal start208 test-only driver now has a package-local compile-time bridge in `crates/slab-nn-export/build.rs`. When global attribution is compiled in, the driver fail-closes unless runtime event mode is `on` and runtime global attribution is `1`; it then reuses the existing profiled event-aware batch wrapper and serializes exactly four global timing records. Compile-time off/0 preserves the existing event-off and profiled-without-events path. No new driver, CUDA ABI, kernel, or GPU execution was added.

Mode-matrix and four-record evidence, build transcripts, candidate SHA, and the raw nvcc/ptxas probe are under [the isolated attribution evidence](data/scratch_global_showdown_attribution_20260729/). Module maps: [slab-equity-cuda](docs/codemap/slab-equity-cuda.md), [slab-cfr](docs/codemap/slab-cfr.md), [slab-nn-export](docs/codemap/slab-nn-export.md).

## 2026-07-30 global-showdown attribution revalidation

The existing CUDA-to-C-ABI-to-Rust-to-export wiring was revalidated without source-logic changes or GPU execution. The exact targeted profile test, workspace release check, and `git diff --check` all passed; fresh transcripts are recorded under [the isolated attribution evidence](data/scratch_global_showdown_attribution_20260729/). The candidate executable SHA and ptxas resource evidence remain unchanged.

Module maps: [slab-equity-cuda](docs/codemap/slab-equity-cuda.md), [slab-cfr](docs/codemap/slab-cfr.md), [slab-nn-export](docs/codemap/slab-nn-export.md).

## 2026-07-29 global-showdown attribution build/test closure

The opt-in `SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN` path is wired from the CUDA kernel through the C/Rust ABI, `slab-cfr` profile wrapper, and `slab-nn-export` JSON export. Default builds do not allocate or export the profile buffer. The isolated candidate build and strict invalid-env rejection evidence are recorded in `data/scratch_global_showdown_attribution_20260729/`; no GPU/probe ran in this closure. The export's weighted ratio expression is compile-checked without changing its calculation.

Module maps: [slab-equity-cuda](docs/codemap/slab-equity-cuda.md), [slab-cfr](docs/codemap/slab-cfr.md), [slab-nn-export](docs/codemap/slab-nn-export.md).

## 2026-07-29 record192 GPU2000 correctness probe

The ignored `slab-nn-export` probe replays r2 global record192 with the fixed `[47,65]` topology, reuses the census CPU2000 Y artifact, and solves only the GPU B16/2000 path. It persists a full input snapshot, raw GPU Y, reachable-only comparison metrics, CUDA resource/VRAM evidence, heartbeat, manifest, and hashes. The result is `PROBE_ONLY` and trainer-ineligible; it does not alter production iterations or data.

Module map: [slab-nn-export](docs/codemap/slab-nn-export.md), [slab-equity-cuda](docs/codemap/slab-equity-cuda.md).

The derived classification correction is `WORSENED_STILL_DIVERGENT`: GPU2000-vs-CPU2000 is worse than GPU500-vs-CPU2000 on both RMSE (`1.16919555x`) and max (`1.50052275x`), and strict `max_abs <= 2e-4` fails. Raw Y remains unchanged; lineage is in `data/scratch_gpu_record192_gpu2000_20260729/record192_gpu2000.classification_correction.json`.

## 2026-07-29 formal fixed-topology B8/500 probe

The only B8 run used the formal 68-chart fixed sampler at global records `48..55`, pair `[8,0]`, union `954/954`, nodes/action `7838/7837`, and `sd_cap=771`. All eight candidate X/weight inputs matched the r2 B16 rows bit-exactly; GPU Y also matched those rows exactly. The derived production core is `15.9609937s` (`1.9951242s/record`) after excluding CPU parity Q `4.0677009s`; the original `20.0286946s` is retained only as raw-report lineage. The result remains `B8_NO_GO` against `0.55s/record`. Evidence remains `PROBE_ONLY` and trainer-ineligible; see `record48_b8_500.core_correction.json`.

## 2026-07-29 cursor96 serial-showdown-only diagnostic

`slab-equity-cuda/build.rs` now has the strict opt-in `SLAB_GPU_SHOWDOWN_SERIAL=1` compile gate. The existing persistent-wave terminal wrapper alone can select `rcfr_showdown_seq`; per-launch, single-block persistent, legacy, and default-off wave paths stay unchanged. The diagnostic uses an isolated LB2 target and does not generate production artifacts.

## 2026-07-29 nvcc FMAD-off diagnostic

`slab-equity-cuda/build.rs` supports the opt-in `SLAB_GPU_NVCC_FMAD=false` flag, isolated by `CARGO_TARGET_DIR`; default builds remain unchanged. The cursor96 diagnostic reuses the formal probe and compares only nvcc FMAD behavior.

## 2026-07-29 cursor96 convergence evidence

The formal audit probe has an opt-in same-topology/input convergence diagnostic that records CPU/GPU 500/1000/2000 rows and deterministic 500 repeats; it does not alter formal production iterations or the `2e-4` threshold.

## 2026-07-29 cursor96 exact-board evidence

Formal probe workload evidence includes exact flop/turn card indices alongside board and topology hashes; computation and gates are unchanged.

## 2026-07-29 cursor96 probe evidence correction

CPU parity audit now reports the aggregate zero-sum gap used by the existing `1e-5` validation contract. The ignored CUDA test must be invoked with `--ignored`; a non-ignored launch is only a harness check.

## 2026-07-29 cursor96 formal probe evidence

`slab-nn-export` 的 audit-only formal probe 支援 bounded `SLAB_GPU_FORMAL_PROBE_START_INDEX`，可重捕 global cursor96 的固定拓撲 batch；C parity 或 D validation failure 仍 flush 並完成 D/E partial audit。報告保留 2e-4 fidelity gate、reachable-only 誤差、cursor/schedule、action count 與 per-player fractional evidence。模組細節見 [slab-nn-export](./docs/codemap/slab-nn-export.md)。

> **隔離鐵律**:solver-lab 與 `pokersolver` / `TexasSolver` 程式碼**不互通**;本 codemap **自成一體、不指向也不被主專案 `codemap.md` 指向**(AGENTS.md §3/§5 的主專案同步規則不套用本資料夾)。

## 2026-07-29 formal 256 canary aggregate observability

## 2026-07-29 record192 CPU cross-iteration fidelity probe

`slab-nn-export` has a CPU-only `PROBE_ONLY` test that replays r2 record192, verifies the fixed pair/topology/X input, runs CPU500 and CPU2000 once, and writes raw Y plus reachable-only comparison metrics. It does not call the GPU solver or alter production contracts. Details: [slab-nn-export](./docs/codemap/slab-nn-export.md).
The probe consumes the fixed sampler's `(game, pair, slot_weights)` contract and the existing owned-value percentile helper; this is test-only observability.

## 2026-07-29 r2 16-topology CPU fidelity census

Aggregate metrics now use absolute-delta argmax and report complete GPU500-vs-CPU500, CPU500-vs-CPU2000, and GPU500-vs-CPU2000 RMSE/relative-RMSE/max/index/value groups. A focused test covers negative-delta selection and field completeness; the update is offline evidence-only.
`slab-nn-export` now has one looped CPU-only census over r2 global records `0,16,...,240`. It validates deterministic board/chart/topology/reach against the existing heartbeat, reuses record192 only after raw/config/hash validation, and atomically checkpoints each CPU500/CPU2000 Y pair plus explicit manifest/progress. Aggregate reachable metrics compare GPU500-vs-CPU500, CPU500-vs-CPU2000, and GPU500-vs-CPU2000 without adding a threshold. Details: [slab-nn-export](./docs/codemap/slab-nn-export.md).
The test-only implementation keeps all census state local to the probe and has no production-driver effect.
The approved record192 summary is parsed after removing only an optional UTF-8 BOM; its independent source/config/topology/raw-hash checks remain mandatory.
Hexadecimal source SHA casing is normalized only at comparison time; the digest value is not relaxed.
The census now shares strict BOM-aware JSON and 64-hex SHA validation helpers, with a focused regression test; reused record192 reports are normalized with explicit raw-Y file metadata for aggregation.
The reuse normalization also carries validated heartbeat board/topology/node/action/sd-cap/union fields into the aggregate-facing report.
The same normalization runs for an existing record192 checkpoint before aggregate traversal, making interrupted finalize resumable without recomputation.
Legacy record192 board-filtered counts are filled from the replayed game while pre-board union counts remain heartbeat-validated fields.
Aggregate JSON is replaceable-atomic for interrupted-finalize resume; immutable per-record artifacts remain no-overwrite.
Its formal replay uses the same 50%/all-in, 100/900 tree as the r2 artifact; source X hashes and topology hashes are independently asserted.
Union and SD-cap assertions include the global record in failure evidence.
The union fields use the single-pair range union; board-filtered game hand counts are separate evidence fields.
Replay X uses the same canonical PBS feature construction as `extract_training_pair`; raw reach is only an intermediate input.
Manifest/progress updates use replaceable temporary state files; per-record raw Y and JSON remain no-overwrite atomic artifacts.
An interrupted checkpoint can recover only the fixed record filename triple after validation; unrelated stale files are ignored.

`slab-nn-export/src/main.rs` formal canary mode now uses B16 checkpoint boundaries, durable per-batch JSONL heartbeats, aggregate parity metrics, and atomic `CANARY_GO`/`CANARY_NO_GO` finalization. The 10k and non-formal paths retain their existing chunk and gate behavior. Module details: [slab-nn-export](./docs/codemap/slab-nn-export.md).

## 2026-07-29 formal fixed-topology 256-record canary

The `slab-nn-export` CLI now has a separate `formal_fixed_topology_canary256_v1` candidate mode. It uses the shared formal-chart fixed-topology sampler and production GPU driver, checkpoints atomically under its own prefix, records all 16 batch workloads and one CPU parity row per batch, and can only commit `CANARY_GO`; the existing 10k `VALID` path and old specialized canary are unchanged. See [slab-nn-export codemap](./docs/codemap/slab-nn-export.md).

The formal and 10k fractional gate is record-level: one of the two player reach vectors must contain a value strictly between zero and one; a record with both players pure is rejected. The generator and solver are unchanged.

The sole completed `_r3` attempt generated the expected 256-record binary but failed paired CPU Y at record 96 (`2.0676851e-4` versus `2e-4`), so its manifest is `INCOMPLETE` and no formal canary was committed.

## 2026-07-29 LB2 10k candidate generation

The `slab-nn-export` CLI now has an opt-in `SLAB_EXPORT_CANDIDATE=lb2_10k_v1` production-driver path for the fixed B16/LB2/1ms/v2-orbit 10k candidate. It reuses the existing sampler, topology/game build, GPU batch solve/download, CPU label extraction, validation, and writer. Candidate-only state is guarded by config-hashed atomic checkpoints, a log audit, fixed 40-record CPU parity, and final full-bin gates; the default CLI remains unchanged. Module details: [slab-nn-export](./docs/codemap/slab-nn-export.md) and [slab-equity-cuda](./docs/codemap/slab-equity-cuda.md).

The 2026-07-29 launch was stopped before the first checkpoint after the formal turn tree exceeded the hard throughput gate (`2.90006521484375 sec/record` lower bound versus `0.55`). Its manifest is `INCOMPLETE`; no formal dataset/model was touched.
> 設計層藍圖見 [Phase1-架構設計書.md](./Phase1-架構設計書.md);逐里程碑改造計畫見 [改造計畫/index.md](./改造計畫/index.md);決策/查證/審查見 [決策摘要.md](./決策摘要.md)、[查證結果.md](./查證結果.md)、[審查備忘-R7.md](./審查備忘-R7.md)、[審查備忘-架構.md](./審查備忘-架構.md)。
> 🧠 **Tier B 研究線(2026-06-16;平行於 Phase 1。設計書 draft-0.5、M-B0 全完成、M-B1 Rust 端全備、M-B2 option (b) river-root 邊界主路徑落地)**:DDLS + CFVnet 架構設計見 [docs/TierB-CFVnet-架構設計.md](./docs/TierB-CFVnet-架構設計.md)。**已建**:**`slab-nn`**(`CfvNet` 介面 + 2920 PBS 特徵化 + `OnnxCfvNet` ort/CPU-EP 推論後端〔`inference` feature〕)、**`slab-nn-export`**(資料產線 + 隨機子博弈取樣器〔`sample_river_game_seeded` per-index 決定性〕+ **rayon 跨 spot 平行生成**〔~N核×〕+ `solve_for_export`〔CPU / `gpu` feature 走 `solve_gpu_blob`,opt-in〕+ PyTorch 訓練骨架 `python/train_cfvnet.py`〔**memmap 串流 → 支援 >RAM 資料集、1M=22GB 不 OOM**〕;⚠️**資料量瓶頸坐實:val 相對 RMSE 10k=1.0〔均值預測器〕→ 300k=0.85 → 1M=0.68〔random-range、200ep、未收斂〕→ **in-dist 1M=0.107〔接 charts.json 真範圍、同超參、6.4× 改善;`data/cfvnet_1m_indist.{pt,onnx}`〕**,64 筆可完美記憶證 X→Y 可學;`data/cfvnet_1m.{pt,onnx}`)、**`slab-cfr::ddls`**(`tier-b` feature。**主路徑 option (b) river-root 截斷**〔用戶拍板〕:`is_river_root_boundary`〔river-root 決策節點;終端排除自動處理 H4〕/`river_root_pbs`〔5 牌 `Street::River`、acting_position 鏡像 exporter〕/`cfvnet_river_boundary`〔NN→×pot 籌碼單位〕/`ddls_walk_eval`+`DdlsWalkStats`〔mock-net 走樹,證截斷不變量,**非 DCFR+**〕;參考 option (a) chance-node 版 `is_truncation_boundary`/`boundary_pbs`/`cfvnet_boundary` 保留未採;**`ddls_recursive` + driver `ddls_run_iterations` 已落地**〔鏡像 oracle 非鎖非壓縮路徑、序列 chance、river-root splice;共用 pub(crate) 無遞迴輔助〕,**TB-1 逐位元 gate PASS**〔截斷關 → 32 迭代全節點 regrets+strategy == `run_iterations`〕;**§M10 reach 已定案**〔NN reach = 雙方 forward reach、未正規化、river 阻擋歸 0〕;**forward-reach 乘策略傳播〔②b 已落地〕**〔決策節點 acting player(`node.player()`)reach × 純 σ[a]、對手原樣、chance/單動作不變;hero regret-matching 上移、opponent 快照純 σ;**TB-B2 探針 gate** 捕捉邊界 PBS reach 證 ×σ 已乘入〕;**④ onnx 接線已落地**〔slab-cfr `inference` feature = tier-b + slab-nn/inference,opt-in;smoke test 真 `OnnxCfvNet` 載入接 river DDLS 邊界〕;**⑤ TB-2 權威量測已落地 = GO**〔`ddls_tb2_locked_resolve_exploitability`:鎖 σ̄_ddls turn + 精確重解 river + 全樹 `compute_exploitability`,復用既有 locked-solve 路徑零動 oracle;tiny_turn_game **expl_ddls=0.0014(random-range)/0.0005(in-dist)(0.001% pot)≤2% → GO**,root-strat L1=0.42/0.536 證 turn 均衡流形平坦、exploitability 才是判準;**必要非充分** —— TB-2 在單淺樹**已飽和**(RMSE 0.68 與 0.107 兩網路皆 GO 且貼量測地板、無法區分網路品質);OOD 已由 in-dist 消除,定論仍須多 spot + 深樹 + TB-4 H2H〕);**Phase 1.5 spot B 根因探針**已補(`p15_spot_b_dedicated_harvest`,ignored;固定乾窄 spot B + 隨機 turn,輸出 `data/river_train_spotb.{bin,json}`;`data/cfvnet_spotb.{pt,onnx}` best val relative RMSE 0.0190;`p15_spot_b_boundary_error_probe` 手動量 spot B reach-weighted S1,結果 spotB-net avg=1.5218 反高於 ondist_650k avg=1.0692 → 轉查 PBS/邊界語意或 S1 指標)。**`slab-nn`/`slab-nn-export` 不在 `default-members`、`tier-b`/`inference` 預設 off → bare `cargo build` 不編、不傳染**;**go/no-go = TB-2 可剝削度(非裸 RMSE,2026-06-16 裁決)**;自有 TB-1~4 驗收;**絕不修改本 codemap 所列任何 oracle-locked 路徑**(tier-b off 實測 44-pass 非回歸;tier-b on 53-pass;heavy oracle gate 20-pass)。
> **2026-07-15 Tier B Phase 1.5b**:`ddls.rs` 新增同權重 `WeightedBoundaryDiag` 與 `p15_spot_b_fixed_policy_boundary_error_probe`;固定精確 turn 策略後,spotB-net S1 avg=`0.1742` 明顯優於 ondist_650k=`1.3325`。原本讓各網自行導出策略的 S1 不可跨網比較;根因定為訓練分佈覆蓋不足,下一步進 Phase 1c' 的乾窄/極化 range self-play。
> **2026-07-15 Tier B Phase 1c' 正式資料完成**:`deep_turn_spots` 現含 A 深樹、B 乾窄、C 連張與 D 極化乾面（強 made hand + 低 suited bluff/draw）；`p1c_true_history_harvest` 依實際 pool 長度輪替，逐步做精確解→harvest→公開動作取樣→belief→`new_from_history` 真子賽局重建。正式 run 為 A/B/C/D 各 50 條、300 iters、最多 3 步，輸出 `data/river_train_p1c_truehistory.{bin,json}`：152,400 筆 `slab-nn-export/v1` 樣本、3.163 GiB、347 harvest、202 rebuild，manifest/record 對齊且首尾 record 無非有限值。下一關是重訓與 1d' 評估。
> **2026-07-15 Tier B Phase 1d' 首輪結果**:`cfvnet_p1c_truehistory` 以 200 epoch/GPU 常駐/AMP 訓練，最佳 val relative RMSE=`0.0397`、ONNX-vs-best-PyTorch=`7.17e-08`；固定精確 turn 策略的 spot B S1=`OOP 0.6544 / IP 0.0145 / avg 0.3345`，尚未過 `<0.3`。正式資料的 B board group 僅 30,528 筆(20.03%)，相對純 B 專網的 155,760 筆不足；既有專網在同一 probe 重現 avg=`0.1742`，故下一個控制變因是 B 加權混合資料，不是改 probe 或盲加 epoch。
> **2026-07-15 Tier B Phase 1d' B 加權 PASS／Phase 1 v2 出口**:`river_train_p1c_bweighted` 串流混合正式 A/B/C/D 152,400 筆與純 B 155,760 筆，得 308,160 筆（B=186,288，60.45%）；固定模型與訓練設定重訓後，`cfvnet_p1c_bweighted` 的最佳 val relative RMSE=`0.0316`、ONNX-vs-best-PyTorch=`6.52e-08`。同一固定策略 probe S1=`OOP 0.1620 / IP 0.0125 / avg 0.0872`，通過 `<0.3`；診斷 `corr=0.987/1.000`。B 權重是充分的最小修正，Phase 1 v2 可前進 Phase 2 多街 self-play。
> **2026-07-15 ONNX ignored probe 路徑**:`ddls.rs::onnx_path_from_env` 先尊重絕對／CWD 相對路徑，否則把 `SLAB_CFVNET_ONNX=data/...` 回退解析到 solver-lab 工作根；所有 ONNX ignored probes 均可直接使用文件中的工作區相對模型路徑。
> **2026-07-15 Tier B CFVnet 匯出一致性**:`python/train_cfvnet.py` 每次驗證改善仍保存最佳 `.pt`；ONNX 匯出前先回載該 checkpoint，使 ONNX-vs-PyTorch check 與後續 1d' 均使用同一個最佳 validation 模型。
>
> 本檔為**程式碼導覽**(crate/檔案/職責),反映**實際已實作的碼**(M1 核心 river/turn/flop + M1-X 優化 + M2 精確 bunching + M4 interpreter 全鏈 + M3 GPU 全-CFR);模組細節見 `docs/codemap/<crate>.md`。

> **2026-07-15 Tier B Phase 2 路線裁決／M-B2a**:以 `cfvnet_p1c_bweighted.onnx` 跑 `e0b_bootstrap_river_net_boundary_error`，A/B/C/D 深 turn spot 的 reach-weighted S1=`11.0126/0.2554/2.6083/1.7328`；僅 B 過 `<0.3`，故 river-net bootstrap turn labels 為 **NO-GO**，改採 exact oracle。R3 的 E2 標準 turn 解(167/250 hands、48 runouts、2,000 iters)實測 `7.61s`，低於 `<30s` 門檻；本機為 12 個邏輯處理器，1M labels 的理想滿載平行下限約 `176 CPU 小時`。Q6 已定案為部署對齊 `50%, a`、無 donk、pot=`100`、stack=`900` 雙尺寸樹；`slab-nn-export` 已有 `sample_turn_game_{,seeded_}indist`、`SLAB_EXPORT_STREET=turn` 與 `SLAB_EXPORT_RESUME=1` 路徑，要求 `spots + charts.json` 以守住 in-dist，checkpoint 每 256 筆同步資料、驗證設定並可安全續跑。turn smoke 的 4-card/Turn one-hot/record 對齊均 PASS；正式 1M 批次 `data/turn_train_p2_exact_50a` 已啟動。

> **2026-07-15 Tier B Phase 2 GPU weight-batch**:slab-nn-export 已把 slab-equity-cuda P0 的 per-slot reach 批次接到 exact turn exporter。SLAB_EXPORT_GPU_BATCH=N 先抽該 batch 的真實 charts range pair，再以這些 range 的 batch-local 聯集配同 board 共用 GPU 結構，slot 回 CPU 重算真實 CFV，checkpoint 會驗 gpu_batch 且舊 progress 預設 0。CUDA label gate 通過；隨機 batch-local Q6 為 B2=27.23、B4=32.77 秒/筆，但固定同 topology 控制 probe 為 B1=5.573、B2=5.459、B4=5.475 秒/筆，確認主因是 range 聯集擴張、P0 batch 本身僅約 2% 增益。故不投一般 topology 分桶，1M CPU 正式批次保持原路徑，GPU batch 保留為正確性實驗入口。

> **2026-07-22 Tier B M-B2b 多 shard trainer ready**:`python/train_cfvnet.py` 現以 `ShardedMemmap` 把多個唯讀 memmap 映射成 cumulative global-index 空間，不合併正式 bins；batch gather 在各 shard 內依 local index 排序讀取後還原 batch 位置，保留 out-of-core I/O 局部性。`--data` 向後相容單 prefix，多 prefix 必須以 `--val-data` 指定 exact shard。manifest 契約早期驗證、比例 `--limit`、跨 shard stats/batch/split 與 checkpoint provenance 已接通；validation 只來自 CPU 2,000-iteration shard，rel-RMSE 使用該 exact shard 的 label std。正式 CPU/GPU shards `79,726+920,274=1,000,000` 筆全量 QA PASS；22 組重複輸入依裁決不 grouping。GPU smoke 128 steps PASS，train MSE `0.787173→0.747057`、exact-val rel-RMSE `0.9591→0.9557`、ONNX-vs-PyTorch=`1.05e-09`；尚未執行正式長訓或通過 `≤0.15` gate。模組細節見 [docs/codemap/slab-nn-export.md](./docs/codemap/slab-nn-export.md)。
> **2026-07-22 reachable renorm inactive-channel fix**:`streaming_reachable_label_stats` 以 per-channel active mask 計 current mean/std；整體 active count=0 fail，部分 inactive 合法。`--renorm-init-current` 下 active channel 僅做 `1e-8` epsilon floor，inactive channel 保留 init checkpoint mean/std；checkpoint metadata 記錄 active/inactive channel count 與 fallback 語意。Python contract tests `24/24` PASS。模組細節見 [docs/codemap/slab-nn-export.md](./docs/codemap/slab-nn-export.md)。
> **2026-07-23 masked P2 closeout**:replayed both masked checkpoints on the seed-0 7,972-row formal exact validation split. The 20e checkpoint is dense/reachable rel `4.5200253/2.9127580`; the lr2e5-e3 checkpoint is `0.9618527/0.6410711`; baseline is `0.0812722/0.0622733`. Both are NO-GO and not adopted. Machine-readable replay artifacts and short logs are linked from [docs/codemap/slab-nn-export.md](./docs/codemap/slab-nn-export.md); no e3 solver was run.
> **2026-07-23 v2 fixed-topology GPU microbatch**:舊 `12.522x` 只代表含 upload/download/CPU extraction、但以預建 sampler/topology/game 起跑的 solve-loop 對外部硬編 CPU 參考，非 production speedup；正式裁決改由 256-record B16 paired canary 的全端到端 matched timing。GPU driver 的 bounded refill/retry 回傳 accepted candidate/next cursor，chunk 與 resume 以實際 cursor 推進且不重複 accepted seed/index；未來 v2 canary Manifest 頂層/environment reach mode 必須一致，paired evidence 保存 X/GPU-Y/CPU-Y/topology hashes。scalar divisor 僅在 positive scalar + GPU strategy download + CPU true-weight label recomputation 條件下沿用，未宣稱一般 per-slot 安全。
> **2026-07-23 testability correction**:cursor integration regression 位於 `crates/slab-nn-export/src/main.rs` test module，直接呼叫 production `commit_export_chunk`、v2 retry、checkpoint writer/parser，覆蓋 main-layer chunk commit 與 simulated resume；Manifest contract test 與 ignored canary runner 共用 `build_v2_canary_manifest`，不再手工重建 JSON self-oracle。
> **2026-07-23 CPU multiprocess microbenchmark**:新增 scratch-only `crates/slab-nn-export/src/bin/cpu_multiprocess_bench_worker.rs` 與 PowerShell orchestration，讀既有 NO_GO canary 前四個 B16 batches 的 64 筆 deterministic X，分別啟動 1/2/4/8 個 process，各三次；timer 包含 launch 到 worker exit，worker 包含 load/reconstruct/build/CPU solve/extract/validate/write/flush/sync，並以 X/Y hash、RAM/page-read 指標與 median gate 裁決，不產生 VALID dataset。
> **2026-07-23 CPU multiprocess 中止處理**:runner 新增 P1 `600s` 硬上限；後續 run 使用 `min(600s, 2x completed P1 median wall)`，timeout 會依已追蹤 PID 清理 worker，且中止 sweep 以 `INCOMPLETE` artifact 收尾。此次保留 P1 完成輸出與 P2 部分 binary，未重啟整套測量。
> **2026-07-23 CPU multiprocess median 修正**:三次 run 的 odd-count median 明確取排序後中間元素，避免 PowerShell `[int]` 四捨五入把 index `1.5` 取成末項。
> **2026-07-23 v2 B16 paired canary NO-GO**: 256/256 records、16/16 batches、每批 16 slots、16 distinct topology hashes、X bitwise unique；QA zero-sum max `7.0231058e-8`、GPU/CPU X bit-exact、Y max `7.6331198e-5` 均 PASS。全端到端 GPU `208.492725s`、同 16 筆 CPU paired `29.822150s`，matched speedup=`2.288590x<8x`，manifest=`NO_GO`，保留 `data/turn_train_forward_v2_gpu_canary256.{bin,json,log}`，禁止放大生成。

---

## 一句話架構

> **2026-07-22 Tier B M-B2b PASS**: formal Turn-Net training completed: `1,000,000` records, batch `512`, `200` epochs, `74m25s`, exact-val relative RMSE `0.08127224`; PT/ONNX fixed-sample parity max abs diff `2.6426e-08`; Python tests `4/4` PASS. Artifacts: [`data/cfvnet_turn.pt`](data/cfvnet_turn.pt), [`data/cfvnet_turn.onnx`](data/cfvnet_turn.onnx). **Next: M-B2c DDLS Turn-Splice integration.**
> 2026-07-22 sampler safety: valid opt-in is `forward_sparse_fractional_v2_orbit`; `SlabGame::set_initial_weights` rejects non-orbit weights under active suit isomorphism. The retained v1 1k probe is `INVALID_DO_NOT_TRAIN`; GPU per-slot `num_combinations` remains pending Rust/CUDA layout work.
> 2026-07-22 manifest validity: completed exports write `status=VALID`; legacy manifests without status remain compatible, while non-VALID statuses fail before training. The completed v2 1k probe sidecar was synchronized without regenerating its binary.

> **2026-07-22 M-B2c TB-1-flop baseline PASS**: `ddls::tests::tb1_flop_ddls_bit_identical_to_oracle_when_no_truncation` reuses the e3 flop shape locally because `game.rs` fixtures are private to a sibling test module. Oracle `run_iterations` and DDLS `ZeroNet` with both truncations explicitly false matched node/row shapes and every regret/strategy `to_bits()` value at 16 iterations. Q2=forward reach; Q4=full-tree first; Q5=preserve existing single-net API. Production turn-splice not started.
> **2026-07-22 M-B2c TB-2 foundation**: `ddls.rs` adds reusable `is_turn_root_boundary`, `turn_root_pbs`, turn-card-blocked canonical reach scatter, turn-root pot scaling, and local-hand CFV gather. Focused tests independently verify fixed pot `160`, distinct OOP/IP sentinel CFV mapping, and all board slots; `ddls_recursive`, `ddls_avg_cfv_recursive`, public run APIs, and tree building remain unchanged.
> **2026-07-22 M-B2c TB-4 PASS**: added the minimal DDLS flop build-time turn-boundary cutoff with O(1) metadata, count/build shared predicate, and fail-fast full-tree API guards. `solve_iteration` is guarded at entry; direct predicate positive/negative coverage is included. e3: `191,844 -> 156` nodes and `32,000,640 -> 10,500` bytes.
> **2026-07-22 M-B2c TB-5 probe**: added ignored inference-only `tb5_e3_truncated_onnx_profile_probe`; it reports Turn-Net batch counts/samples and fixed-profile OOP/IP values on truncated e3. It is a wiring/finite smoke, not exploitability/NashConv and does not satisfy the conceptual 2% gate.
> **TB-5 reach diagnostic**: the probe captures only the first 49-sample run/profile batches. At 5 iterations, run reach is fractional (`OOP sum 5.5..7.5`, `IP 5.5..7.5`) and profile reach is sparse/scale-shifted (`OOP 0.191345..1.032324`, `IP 4.504058..7.504058`), unlike the exact shard's 0/1 initial reach.

`Rust 引擎(slab-core 型別 → slab-tree 建樹 → slab-cfr DCFR+ 迭代,終端 equity 由 slab-equity[CPU]/slab-equity-cuda[GPU] 算)`;消費面 slab-cli(live)/ slab-ui(study)。Tier A+:HU 精確 + 精確 bunching(slab-bunching)+ GPU equity,**不訓神經網路**。

## Crate 依賴圖(workspace 9 crate)

```
slab-core ──┬─→ slab-eval ─┐
            ├─→ slab-tree   ├─→ slab-cfr ──→ slab-cli
            ├─→ slab-equity ┤        │
            ├─→ slab-bunching┘       └────→ slab-ui
            └─→ slab-equity-cuda(GPU,FFI;由 slab-cfr 在 M3 經 use_gpu 旗標選用)
```
- 鐵律(R4-H1/R7-ARCH):**slab-equity 為 data-only 純函式、不依賴 slab-equity-cuda**(避免 CUDA 傳染整 workspace);GPU 後端切換在 `slab-cfr::SlabGame::evaluate`。

## 貢獻邊界(前端 vs 後端)

- **前端區(可自由改)**:`ui/`(study UI 真前端,`slab serve` 供檔)+ `slab-ui/`(風格規格 design/;交接文件見 [crates/slab-ui/M4B-前端交接.md](./crates/slab-ui/M4B-前端交接.md))。
- **後端區(鎖定,最嚴謹才動刀)**:`slab-core/eval/tree/bunching/equity/cfr` + 接口 `slab-cli`。前端與後端唯一介面 = **slab-cli JSON 契約**(視為不可變 API)。
- **後端改動協定**:對 oracle 錨點逐函式移植 → oracle 數值 gate → 多方對抗式驗證(0 confirmed)→ 0 warning + 非回歸。理由:解算器「排列錯一格 → 靜默算錯整個解」,門檻必須極高。詳見前端交接文件 §1-2 與 README changelog 的里程碑紀律。

## 狀態總表(2026-06-07)= M1 核心(river/turn/flop 對 oracle)+ M1-X 優化(同構/rayon/配置重用/int16)+ M2 精確 bunching(1-4 fold + 三街 solve + equity 讀回)+ M4 interpreter 全鏈(導覽/同構/bunching/int16/chance)+ **M3 GPU 全-CFR(Phase 1/2 + B2 O(N) 終端 + 大sol global showdown)**

| crate | 職責 | 狀態 | 模組文件 |
|-------|------|------|---------|
| **slab-core** | 引擎共用型別(牌/範圍/動作/Game trait/量化/spot) | ✅ M1-A(+M1-X2 `Range::is_suit_isomorphic`) | [docs/codemap/slab-core.md](./docs/codemap/slab-core.md) |
| **slab-eval** | 手牌強度評估(7 取 5 位元法 + 4824 查表) | ✅ M1-A1 | [docs/codemap/slab-eval.md](./docs/codemap/slab-eval.md) |
| **slab-tree** | 下注尺寸語言 + 賽局動作樹建構 | ✅ M1-B | [docs/codemap/slab-tree.md](./docs/codemap/slab-tree.md) |
| **slab-cfr** | 引擎核心:遊戲狀態(SlabGame/SlabNode)+ DCFR+ 求解 + interpreter equity 讀回(root) | ✅ M1-C/D/E/F/**G**(river/turn/**flop**,2 層 chance)+ **M1-X1/X2/X3**(配置重用 / 花色同構 / rayon 3.4×；CPU 核心第三輪：執行緒本地 ScratchLease + regret/策略/CFV 連續掃描)+ **M2-B/B2 bunching 整合**(river/turn/flop-initial solve,`bunching_num_*` + 同構 skip；寬表 river arena 與 turn equity 係數平行建置)+ **equity 係數表**(`bunching_coef_turn/flop`)+ **M4-1/M4-2/M4-3 interpreter 任意導覽節點 + 同構導覽**(`back_to_root`/`play`/`apply_history`/`strategy`/`expected_values`/`equity` 用 `interp_weights`+導覽板 + `cfvalues_ip`/`cfvalues_ip_c` + `apply_interp_swap`/`assign_zero_weights`〔同構導覽 **M4-3 非-bunching + M4-3b bunching**〕+ **M4-4 int16 interpreter(壓縮 decode)+ chance-node EV(`cfvalues_chance`)**;**interpreter 全鏈**對 oracle gate 通過)|→ **對 oracle:river 逐位元、turn 1e-4、flop 5e-6、同構 49→23 / 48→22、bunching EV(turn ∓7.003328 / flop ∓0.555152)、equity(WMEAN/樣本)皆一致** | [docs/codemap/slab-cfr.md](./docs/codemap/slab-cfr.md) |
| **slab-equity** | 終端 equity CPU 純函式(fold/showdown 2-pass; bunching 固定 8-lane 內積) | ✅ M1-D/M2-C | [docs/codemap/slab-equity.md](./docs/codemap/slab-equity.md) |
| **slab-bunching** | 精確 bunching 組合數(三相 inclusion-exclusion) | ✅ **M2-A 1-4 fold**(1-2 phase 1/2 單執行緒;3-4 phase 1/2 AtomicF64+rayon;全家數 phase 3 分塊平行、1-fold 只枚舉有效子集,4-fold C(49,8)≈3.6GB + try_reserve 守衛;3-fold 黃金 + 3/4-fold oracle 整合驗收) | [docs/codemap/slab-bunching.md](./docs/codemap/slab-bunching.md) |
| slab-equity-cuda | CUDA C++ equity/CFR kernel + 粗界面 FFI | 🟢 **Phase 1 完成(S1–S8)= 正確性 GO**(Phase G toolchain;**river 全-CFR-on-GPU:3 拓樸序 sweep〔down-sweep reach/terminal-reduce/up-sweep DCFR+〕+ S5 單 block 持久 kernel + S7 對 e2 oracle ≈6 位小數〔expl 0.003013、EV ∓7.22658〕**,皆實機 RTX 5070 Ti)。**速度(S8)**:river GPU 輸 CPU(逐迭代 0.21× launch-bound、單 block 持久 0.04×、樹太小如預期)→ 不翻轉 GO。🟢 **Phase 2 完成(P0–P5)**:P0 grid.sync de-risk、P1 BFS-wave、**P2 turn chance fanout + 花色同構**、**P3 flop 2 層 chance + (turn,river)-pair 終端索引泛化** → **river+turn+flop 三街全-CFR 對 oracle 收斂**(turn ∓8.0387、x2-iso ∓2.1094、mono-flop ∓1.2401)。**P4 速度裁決**:現實 turn/flop **GPU 輸 CPU**(turn-e2 0.64×、wide-mono-flop 0.72×)。**P4-B1 批次實驗 + phase breakdown** 定位:終端 reduce 佔 96%、是唯一瓶頸(barrier 僅 1%;O(N²) 直接法下 turn 輸 0.64×)。**B2 = O(N) 平行終端 reduce(去牌 incl-excl)**:fold + showdown **皆全平行**(atomic 散射建 minus + prefSum 掃 + 每 hero 平行查詢)→ 終端 6066→**705µs**(turn)→ **turn-e2 單-spot 3.64×/批次 B128 4.23×、flop 1.57×/~1.69× = GPU 全-CFR 大幅勝 CPU**(oracle 收斂全過;代價 = atomic 散射非決定性,位元同 gate 改收斂式)。**B2-大sol 泛化**:`rcfr_showdown_parallel_global`(global scratch + chunked block-wide scan)讓 **>256 手/board 寬範圍 spot 也全平行**(取代 thread-0 序列慢路);gate `b2_wide_river`(100% 範圍 river,M=1081,2000 迭代 expl 0.00019、EV 零和)、adversarial review 0 真實缺陷 → 窄/中/寬範圍 showdown 皆全平行。**速度(`b2_wide_bench`)**:寬範圍 wide-turn(1128 手、M=1081)**GPU 1.56× 勝**(深樹+寬 showdown 主場);wide-river(river-only 小樹)0.14× 輸(樹太小、非 showdown 慢)。**正確性 GO、turn/flop 速度 GPU 大勝(批次愈大愈明顯,建解庫主場)**。**解庫管線 P0**(架構 P0→P5 增量,設計 workflow 定案):per-slot 權重 + per-slot 下載(`new_batched_spots`/`download_strategy_regrets_slot`)= 批次解多 spot 地基(gate `lib_p0_per_slot_weights_and_download`,兩 slot 各自收斂 Nash);**關鍵**:slab 依範圍過濾手牌 → 多-board/多-範圍批次須 per-slot 表(P3 紋理分桶,真正紅利)。 | (見 [模塊](./docs/codemap/slab-equity-cuda.md) + [規格](./docs/M3-Phase1-river-gpu-cfr-規格.md) + [改造計畫/M3.md](./改造計畫/M3.md) + [ROI 評估](./docs/M3-GPU-ROI評估.md)) |
| **slab-cli** | live 介面(stdio/JSON)+ **study UI HTTP bridge(`slab serve`)** | ✅ **M4-A**(常駐重用引擎;JSON 契約 solve/navigate/node/strategy/values;子進程 oracle gate;catch_unwind 韌性;隔離鐵律守)+ ✅ **節點鎖定協定**(lock/unlock/resolve;slab-cfr 鎖定 API;**per-hand 部分鎖定**〔零欄=不鎖〕+ **GPU kernel 鎖定重解**〔resolve gpu 旗標〕)+ ✅ **`slab serve`**(serve.rs:引擎執行緒 + 背景解算進度 atomics + 靜態檔/preflop 端點;解算中同步指令拒 409)+ 解庫(build-lib/lookup-flop/1755 canonical)+ preflop chart 查表 | [docs/codemap/slab-cli.md](./docs/codemap/slab-cli.md) |
| **slab-nn** 🧠 | **Tier B**:CFVnet 推論介面(`CfvNet` trait + `CfvOutput`)+ PBS 特徵向量化(2920 維硬契約) | 🟢 **M-B1 起步**:`pbs_features`(`pbs.rs`,2920 維 = 雙方 1326 reach + board 5×52 + street/position/pot_frac/spr/rake)+ `CfvNet`/`CfvOutput`(`lib.rs`)+ **`OnnxCfvNet`(`onnx.rs`,opt-in `inference` feature:ort ONNX/CPU EP 推論)**;**預設只依賴 slab-core**、8 測試綠、clippy 0(含 `--features inference --all-targets`);**不在 default-members**(bare build 不編);`inference` 預設 off → 不編 ort,`--features inference` build 已過(ort v2.0.0-rc.10,API context7 核實) | [docs/codemap/slab-nn.md](./docs/codemap/slab-nn.md) |
| **slab-nn-export** 🧠 | **Tier B**:CFVnet 訓練資料產線(solved subgame root → 訓練樣本 → 落盤) | 🟢 **M-B1**:`extract_training_pair(&mut SlabGame)`(X=`pbs_features` 2920 維、reach 經 `combo_index` scatter 到 1326;Y=`expected_value_per_hand`÷pot scatter 到 1326〔gate C raw root CFV〕)+ flat LE-f32 `.bin`(`RECORD_FLOATS`=5572/筆)+ serde JSON manifest;單 spot(canonical E2)/多 spot(**rayon 跨 spot 平行**〔`sample_river_game_seeded` per-index 決定性〕)、**`gpu` feature**(opt-in，單筆走 `solve_gpu_blob`+`load_strategy_blob`;`SLAB_EXPORT_GPU_BATCH=N` 可做同牌面共同宇宙的 per-slot reach batch，現為效能未過的實驗入口)、`python/train_cfvnet.py`(**memmap 串流訓練器** → >RAM 不 OOM);**1M 訓練集(22GB)→ CFVnet val 相對 RMSE:random-range 0.68(`cfvnet_1m`)、in-dist 0.107(`cfvnet_1m_indist`,接 charts.json 真範圍、6.4× 改善、TB-2 複量 GO)**。依賴 slab-core/cfr/nn/tree、16 常規測試綠 + 2 CUDA ignored batch gates、clippy 0(default+gpu);**不在 default-members** | [docs/codemap/slab-nn-export.md](./docs/codemap/slab-nn-export.md) |
| slab-ui | study UI 風格規格(design/) | ✅ **真前端已交付(2026-06-12)**:實作落 **`ui/`**(vanilla 三檔,token 對齊 style-spec "felt & brass";座位圖選位→OOP/IP、52 牌 picker、13×13 策略/EV/EQ、runout 選牌、**節點鎖定/重解**、preflop 9 人桌分頁;第二輪加 **GTOW 逐層動作列 + Pio 可展開賽局樹 + 鎖定選格〔per-hand〕+ 翻前情境/碼深換算 + bunching checkbox/donk chips**;後續輪加 **翻前行動建構器 → GTOW 卡片式動作列〔直選位置=前位自動棄、點卡回溯改線〕+ bunching 13×13 拖曳塗選 + 重新開始檢視同步 + GPU 解算分塊讓渡防網頁凍結**;e2e + sonnet 審查團驗證)經 `slab serve` 供檔 —— 取代原 Tauri+Vue 計畫;本 crate `design/` 仍為風格唯一來源,src 為 M0 佔位 | [docs/codemap/slab-ui.md](./docs/codemap/slab-ui.md) |

## 建置/測試現況

- `cargo build --workspace` **0 warning**;`cargo test --workspace`(無 gpu feature)**143 非-ignored 測試綠**(slab-core 63 + slab-tree 16 + slab-cfr **37**〔含 M4-1~4 interpreter〕 + slab-equity 6 + slab-equity-cuda 2 + slab-eval 1 + slab-bunching 8 + **slab-cli 6**〔4 unit + 2 子進程 driver gate〕 + slab-ui 2 + doctest 2)+ **24 個 ignored heavy oracle/golden gate**(slab-eval 133M;slab-cfr `e2_oracle_turn`/`e3_oracle_flop`/`m2d_oracle_river_bunching`/`x2_oracle_mono_flop`/`x2_oracle_turn_river_iso`/`m2b2_oracle_turn_bunching`/`m2b2_oracle_flop_bunching`/`m2a_oracle_3fold_flop_bunching`/`m2a_oracle_4fold_flop_bunching`/`eq_oracle_flop_bunching`/`eq_oracle_turn_bunching`/`eq_oracle_mono_flop_bunching`/**interpreter `m4_2`/`m4_3`/`m4_3b`/`m4_4`〔chance_ev + int16 smoke〕**/**`m4_4_oracle_allin_chain_ip`〔all-in 鏈 oracle 數值 + cfvalues_ip 結構回歸〕/`m4_4_allin_chain_cfvalues_ip_int16`**;slab-bunching `bunching_{1,2,3}fold_uniform`)。
- **GPU 後端(`cargo test -p slab-cfr --features gpu`)**:slab-cfr 37→**54 非-ignored**(+17 GPU gate:river S1–S8 / p1 wave / p2a-b·p3a host+single-iter / p4b1 批次一致 / **`b2_wide_river_wave_converges` 大sol 收斂**)、ignored 20→**29**(+turn/iso/flop oracle 收斂 `p2g`/`p2i`/`p3c`、**`b2_wide_river_convergence_global_showdown`·`b2_wide_bench_gpu_vs_cpu` 大sol**、`p4`/`p4b1` 速度 bench)。GPU kernel/規格詳見 [slab-equity-cuda.md](./docs/codemap/slab-equity-cuda.md)。
- **架構審查(2026-06-05)**:M1 核心交叉瓶頸審查完成,修真 bug(allocate_memory all-in 跨街下溢)+ 優化路線圖(配置重用→同構→rayon→int16),見 [審查備忘-架構.md](./審查備忘-架構.md)。river/turn 可生產;**flop 實用化路線全數落地:✅ M1-X2 花色同構(turn-deal 49→23 / river-deal 48→22)+ ✅ M1-X3 rayon 平行(CellVec 內部可變,5 重 gate 77→22s ≈ 3.4×,結果逐位元不變、對抗式驗證 0 defect)**。flop 真實範圍 = 同構 13× × 平行 → 已具實用基礎(剩 int16 延 M3)。**✅ M2-B2 solve 路徑 bunching(2026-06-06)**:turn/flop-initial 接上精確 bunching(`bunching_num_turn/flop` + river 表同構 skip),2 條新 oracle gate(turn EV ∓7.003328 / flop ∓0.555152)+ 5 維對抗式驗證 0 finding;equity 係數表(interpreter 讀回端)延後。
- 另:heavy gate 以 `cargo test -p <crate> --release -- --ignored` 跑,皆綠。
- **oracle 驗收清單(M1-H)**:全部 20 個對 oracle 數值 gate 的索引(harness / spot / 涵蓋 / tol / 重現)見 [docs/oracle-gates.md](./docs/oracle-gates.md);黃金常數仍以**測試碼為單一事實來源**(清單只索引、不複製數字)。一鍵重生黃金值:[scripts/regen-oracle-goldens.ps1](./scripts/regen-oracle-goldens.ps1)(跑 `_refs` harness 印輸出)。
- **M3 GPU ROI 評估(2026-06-06)**:見 [docs/M3-GPU-ROI評估.md](./docs/M3-GPU-ROI評估.md)。實測終端 equity 僅佔 solve ~40-46%(Amdahl 天花板 ~2×)+ PCIe-bound 風險 + 現有 rayon 已 3.4× → **計畫中的 equity-FFI-offload 對單 spot 低 ROI、建議暫緩**(GPU 高價值用法 = 全 CFR on GPU / 多 board 批次,另案)。M3 動工與否待拍板。
- **數值驗收三重通過(M1 核心)**:① **river**:slab vs oracle(2000 迭代)**逐位元一致**。② **turn**(1 層 chance):賽局價值差 **1e-4**。③ **flop**(2 層 chance + 混合策略 + check-down showdown):對稱 spot Qh8d3c,slab −0.557298 vs oracle −0.557303(**差 5e-6**)、root 混合頻率 0.8267/0.1733 差 ~8e-5(`e3_oracle_flop_cross_validation`,ignored)。oracle harness = `_refs/postflop-solver/examples/slab_e{2_river,2_turn,3_flop}.rs`。**全後翻 HU 精確核心(bunching off)完成** → 下一步 M1-H(oracle fixtures)/ M1-X(壓縮·同構·rayon)→ **M2 bunching**。
- clippy:**`cargo clippy --workspace --all-targets` 0 warning(含 `--features gpu`)**。風格債已清(2026-06-07):機械可修者逐一修正(clone-on-copy / map_or / manual-strip / range-contains / is_multiple_of / bool-comparison / Default-field 等);已驗證引擎的**刻意風格**以 crate-level `#![allow]` + 理由註記保留(numeric index loop `needless_range_loop`、多參數熱函式 `too_many_arguments`、oracle 黃金常數全精度 `excessive_precision`、測試 setup `field_reassign`、防禦性 `.expect` `unnecessary_unwrap`、pedantic doc `doc_lazy_continuation`、查表常數 `large_const_arrays`、協定 enum `large_enum_variant`)。**全 bit-exact/oracle gate 通過 → 確認 0 行為變更**(e2 river 逐位元 + heavy 20 gate + bunching 1/2/3-fold goldens)。

## 核心設計決策(影響全域,詳見模組文件)

- **per-node storage**(slab-cfr):SlabNode 自帶 `strategy/regrets/cfvalues`,**非全域 storage+offset**。M1 核心為 `Vec<f32>`(零 raw pointer/RefCell/unsafe/全域別名,解 R5-H2/R7-RUST-2);**M1-X3 平行化**改為 `CellVec`(`UnsafeCell` 內部可變,**受控引入 unsafe**、對齊 oracle MutexLike)→ solver 持 `&[SlabNode]` 共享、chance fanout 平行;安全靠「單寫者/節點」不變量(每節點唯一路徑 + 不相交子樹 + 雙 pass 序列),經對抗式驗證 0 defect。契合 R7-ALGO-2 per-node int16 scale(int16 壓縮延 M3)。
- **牌編碼**:`Card.index() = rank*4 + suit`(0..51),與 oracle postflop-solver 完全一致 → 對照無轉換層(已逐值驗 `combo_index`)。
- **移植授權**:slab-eval 為 postflop-solver `hand.rs`+`hand_table.rs` 的 **near-verbatim port → AGPL 衍生作品**;其餘 crate 以「借演算法、單語言重寫」為原則(見 [NOTICES.md](./NOTICES.md))。
## 2026-07-22 trainer init

`crates/slab-nn-export/python/train_cfvnet.py` now supports `--init CHECKPOINT`: checkpoint model/schema/normalization are loaded, architecture takes precedence over conflicting CLI width/depth, and optimizer/epoch restart semantics are recorded explicitly.
## 2026-07-22 trainer --init review fixes

`train_cfvnet.py` uses checkpoint `effective_architecture` for chained init, keeps checkpoint normalization buffers, recomputes current-data metric denominators, validates the non-reach schema contract, and records source/target reach semantics separately.

## 2026-07-22 trainer reachable fine-tune

`train_cfvnet.py` adds opt-in reachable loss (`--loss-mode reachable`) and current-data init renormalization (`--renorm-init-current`). The default dense loss and ordinary `--init` path remain compatible. Active OOP/IP masks use the two 1326 reach halves; validation records dense and reachable metrics, best selection follows the selected loss mode, and final-head reparameterization preserves pre-fine-tune CFV forward values. Module details: [docs/codemap/slab-nn-export.md](./docs/codemap/slab-nn-export.md).

Masked target-v2 acceptance: 900/100, 20 epochs, batch 128, CUDA AMP completed; best reachable rel `1.0015` versus baseline `0.9996`, while old formal exact 7,972 rel regressed to dense/reachable `4.5200/2.9128` from `0.0813/0.0623`. PT/ONNX parity, dynamic batch, and finite checks passed, but the checkpoint is NO-GO and not adopted.

## 2026-07-23 CPU multiprocess benchmark continuation

Scratch-only P2/P4/P8 continuation, with completed P1 baseline reuse, disjoint shard checks, X-keyed Y bit-exact comparison, per-worker/per-run progress, 240-second process-tree timeout cleanup, and Windows paging/process counter reporting: [CPU multiprocess benchmark module](./docs/codemap/cpu-multiprocess-benchmark.md).
## 2026-07-23 GPU B16 stage profile

- [GPU B16/B32 stage profile](./docs/codemap/gpu-b16-stage-profile.md): optional scratch-only A, split-B orchestration, C, D metadata/serialization, and E production full-wall timing, true profile-off guard, post-rename bin/Q preparation, explicit baseline SHA/sleep preflight before GPU spawn, callback-created explicit run-root plumbing for candidate runs, validated B16/B32 sleep parameters, caller-locked baselines, parameter-derived sleep-only/batch-only comparison metadata, generic 1..30ms fail-closed sleep bounds, complete-bin/per-record parity, topology-map overlap gate, runner/System safety evidence, 100ms full-card VRAM guard, raw hashes, and sequential aggregation; the existing B32 artifact remains performance NO_GO and is not fully matched batch attribution; the B16/sleep1 candidate completed as CANDIDATE_GO, with B64 and other sleep values excluded from this task.
  Windows System no-match event queries are clean empty evidence; actual query failures remain unknown and force candidate NO_GO.
GPU B16/B32 profile P2 boundaries and module map: [GPU B16 stage profile](docs/codemap/gpu-b16-stage-profile.md).

## 2026-07-23 CUDA solver-lifetime workspace reuse

The GPU path has an OFF-by-default `SLAB_GPU_REUSE_WAVE_WORKSPACE` switch. When enabled, each `GpuRiverSolver` owns lazy grow-only wave buffers for discount data and the `sd_cap > 256` showdown scratch; buffers are refreshed/overwritten per wave and are never shared globally. The CUDA FFI exposes only the minimum setter and read-only stats contract. See [slab-equity-cuda](docs/codemap/slab-equity-cuda.md), [slab-nn-export](docs/codemap/slab-nn-export.md), and [GPU B16 stage profile](docs/codemap/gpu-b16-stage-profile.md).

The B16/sleep1ms workspace candidate is `NO_GO` only because its performance gates required a 3% improvement: median `41.6499727s`, `0.6507808234375s/record`, CUDA wave-call `0.63912932135416667s/record`; correctness and safety gates passed. The default remains OFF.
## 2026-07-28 CUDA Events profile fallback

The NCU fallback is an OFF-by-default, profile-only CUDA Events path. Fixed B16/sleep1ms/workspace-OFF runs used three topologies and 48 records, with four global waves after skip 223 and a 180-second hard limit. The ON artifact captured waves 223-226 in topology 1 with sd_cap 240, not the required third-topology large-showdown branch, so the result is INCONCLUSIVE. OFF/ON bin and hash parity passed. Details: docs/codemap/gpu-b16-stage-profile.md, docs/codemap/slab-equity-cuda.md, docs/codemap/slab-cfr.md, and docs/codemap/slab-nn-export.md.

The CUDA event skip guard is now configurable and fail-closed: bounded non-negative values through 1,000,000 are accepted when ON, 223 remains the default, COUNT remains 4, and OFF creates no events.

## 2026-07-28 rcfr_persistent_wave launch-bounds A/B

Architecture: `build.rs` validates the opt-in `SLAB_GPU_LAUNCH_BOUNDS_MIN_BLOCKS` value (`0` or `2`) and passes the define only for the isolated candidate target. `river_cfr.cu` applies the macro directly to `rcfr_persistent_wave`; value `0` leaves the original declaration, while value `2` selects `__launch_bounds__(256, 2)`. No kernel copy or compute/data-layout change exists.

Modules: [slab-equity-cuda](docs/codemap/slab-equity-cuda.md) owns the compile-time CUDA annotation and resource evidence; [slab-nn-export](docs/codemap/slab-nn-export.md) owns the fixed B16 candidate runner and parity/safety gates. The scratch-only candidate is `CANDIDATE_GO`; default is disabled and formal generation remains untouched.

## 2026-07-29 LB2 production 256-record canary

The existing production `gpu_v2_paired_canary256_b16` driver now accepts the opt-in `SLAB_GPU_V2_CANARY_PREFIX`, reads the existing validated `SLAB_GPU_HOST_SLEEP_MS`, enables its complete A-E production timer for the canary path, and emits `CANARY_GO` only when the full production timer is at most `0.55 sec/record`; slow candidates emit `NO_GO`. The standard prefix/default path remains unchanged. This is a scratch-only LB2 run with no formal dataset/model writes.

The completed isolated rerun is `CANARY_GO`: production `123.6343058s` / `0.48294650703125 sec/record`, 256 unique records across 16 full B16 batches and 16 distinct topologies, paired Y max `7.6331198e-5`, VRAM peak `1815 MiB`, and clean TDR evidence. See [canary result](data/scratch_gpu_lb2_canary256_20260729_rerun/result.json).

## 2026-07-29 formal-driver matched 16-record probe

`slab-nn-export` now contains one ignored, opt-in formal-driver matched probe for the isolated LB2/B16/1ms/v2-orbit workload. It reuses the existing chart loader, sampler, GPU batch timing, CPU parity, validation, and manifest writer; it emits `PROBE_ONLY` manifest plus profile evidence and never produces a trainer-readable dataset. See [slab-nn-export](docs/codemap/slab-nn-export.md), [slab-cfr](docs/codemap/slab-cfr.md), and [slab-equity-cuda](docs/codemap/slab-equity-cuda.md).

## 2026-07-29 formal probe observability and 4-record short probe

The ignored formal probe now accepts only records=batch `4` or `16` and flushes JSONL heartbeat records at preflight and stages A-E; timeout/failure evidence is appended by the test/launcher. The unique 4-record direct executable run passed LB2 resource preflight and stage A, completed stage B GPU solve in `45.04351s`, then hit the 60-second hard timeout before CPU parity. It is `NO_GO`, has no output prefix, and does not evaluate the 0.55 gate. Details: [slab-nn-export](docs/codemap/slab-nn-export.md), [slab-cfr](docs/codemap/slab-cfr.md), and [slab-equity-cuda](docs/codemap/slab-equity-cuda.md).

## 2026-07-29 v2 fixed-topology batch QA

`crates/slab-nn-export/src/lib.rs` owns the validated, default-OFF `SLAB_GPU_V2_FIXED_TOPOLOGY` switch and fixed sampler: one accepted candidate selects one board and chart pair, one single-pair union builds the topology, and slot offsets only vary v2 reach weights. Existing retry/cursor/resume boundaries remain the owner of underfill semantics. Formal metadata records selected pair, repeated slot chart hashes, board/topology/union hashes, weight hashes, and output X hashes. See [slab-nn-export](docs/codemap/slab-nn-export.md) and [slab-cfr](docs/codemap/slab-cfr.md).

The historical B4 probe used an obsolete `nodes <10737` gate; that threshold is retired. Nodes remain recorded for diagnostics only. The formal B16 gate uses topology/reference equality, 16 unique v2/X hashes, production core A+B+C+D+E timing, and separately reported Q parity.

The B16 formal artifact is always `PROBE_ONLY` and trainer-ineligible; its independent formal gate is recorded as `PASS` or `NO_GO`. The fixed contract is documented in [slab-nn-export](docs/codemap/slab-nn-export.md) and [slab-cfr](docs/codemap/slab-cfr.md).

The fixed B16/16 probe completed A-E with status `PROBE_ONLY`; topology/correctness/VRAM/process gates passed, while production core was `24.1431065s` / `1.5089442s-record`, so the independent formal gate is `NO_GO`. Evidence: `data/scratch_gpu_formal_probe16_fixed_topology_20260729_r2/`.

> **2026-07-29 fixed-topology B4 convergence probe**: the formal probe accepts only `SLAB_GPU_FORMAL_PROBE_ITERS=500`, `1000`, or `2000` (default `2000`), with production unchanged. B4 locks the existing B4/2000 reference binary SHA `7f044e5dc49b3c1f7a45314a4bafb69bf3c2ed7cac6d07bbab9541d5abdfa64a`, validates config/correctness before GPU, and reports reachable-Y RMSE/relative-RMSE/max/p50/p95 plus candidate/reference production-core and GPU wall. Strategy/regret is not captured; status remains `PROBE_ONLY` and trainer rejection remains active.

The only B4/1000 run completed A-E in `4.8421778s`: fidelity passed (`max_abs=1.7743558e-5`, `relRMSE=4.2770415e-5`, X bit-exact), production core improved about `50.11%` versus the locked B4/2000 reference, but the independent gate remains `NO_GO` because `0.7656215s/record` exceeds `0.55`. Evidence is under `data/scratch_gpu_formal_probe4_fixed_topology_conv1000_20260729/`.

The only B4/500 run completed A-E in `2.4472401s` with fidelity and speed gates `PASS`: `max_abs=3.4131110e-5`, `relRMSE=1.3993080e-4`, production core `1.5513339s` / `0.3878335s-record`, GPU wall `1.5443791s`. Evidence is under `data/scratch_gpu_formal_probe4_fixed_topology_conv500_20260729/`; status remains `PROBE_ONLY`.

## 2026-07-30 phase attribution implementation (no GPU execution)

The existing formal event-profile driver now resolves `Off`, `Global`, or `Phase`. `SLAB_GPU_PROFILE_WAVE_PHASES=1` is compile-time opt-in only; runtime event mode must be `on`, runtime phase must be `1`, global must be `0`, and exactly four records are accepted. Compile-time default/off preserves the existing event-off path.

The phase data flow is `rcfr_persistent_wave` existing `grid.sync` boundaries -> shared short-lived clock64 accumulators -> one zero-initialized 32-byte record per block -> host same-clock-domain shares `[down,terminal,up,other]` -> `slab-cfr` record validation -> event-time weighted aggregate -> formal JSON. No new synchronization, numerical work, driver, or `main.rs` change was introduced. See [slab-equity-cuda](docs/codemap/slab-equity-cuda.md), [slab-cfr](docs/codemap/slab-cfr.md), and [slab-nn-export](docs/codemap/slab-nn-export.md).

Build/test evidence is [formal_start208_phase_attribution_build_20260730](data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attribution_build_20260730/). Candidate SHA is recorded in `candidate.harness.txt`; ptxas remains unverified because the local nvcc host compiler probe could not find `cl.exe`.
# 2026-08-03 Stage10 up NA4 fastpath retired (NO-GO)

## Architecture

The temporary NA4 owner up-sweep selector and its CUDA/build/report/test
plumbing were removed after strict state comparison. Fresh NA4=0 versus
NA4=1 single-slot and B16/500 runs differed in 3 little-endian streams by 55
bytes. Stage1-9 behavior remains intact. The earlier one-pair speed screen
measured preliminary core improvement `+0.65016224%`, but strict state
bit-exact failure keeps the candidate retired/NO-GO; no three-pair run was
performed.

## Modules

- slab-equity-cuda: NA4 macro guard and na==4 CUDA branch removed.
- slab-nn-export: NA4 metadata and contract test removed; temporary probe
  removal restored the pre-probe lib.rs SHA before the NA4 cleanup, and no
  temporary probe symbol remains.
- Evidence: data/stage10_up_na4_fastpath_20260803/state_bitexact_probe/.
