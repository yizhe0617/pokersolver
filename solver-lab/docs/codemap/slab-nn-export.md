# slab-nn-export — Tier B CFVnet 訓練資料產線

> 上層導覽:[../../codemap.md](../../codemap.md) | 設計層:[TierB-CFVnet-架構設計.md](../TierB-CFVnet-架構設計.md)(draft-0.5)
> 狀態:🟢 **M-B1**。把**已解子博弈**的 root 轉成 NN 訓練樣本並落盤(純 Rust;CPU `solve` 或 opt-in `gpu` feature `solve_gpu_blob`)+ **rayon 跨 spot 平行生成** + **memmap 串流訓練器**(`python/train_cfvnet.py`)。**1M 訓練集(22GB)→ CFVnet val 相對 RMSE:random-range 0.68 → in-dist 0.107**(資料量瓶頸坐實:random-range 10k 1.0 → 300k 0.85 → 1M 0.68;**改 in-dist range〔接 charts.json 真範圍〕同超參 1M=0.107、6.4× 改善、TB-2 複量 GO**)。
> 2026-07-15:首輪正式真 history A/B/C/D 資料 `river_train_p1c_truehistory` 訓出 `cfvnet_p1c_truehistory.{pt,onnx}`；最佳 val relative RMSE=`0.0397`、ONNX-vs-best-PyTorch=`7.17e-08`，但 spot B 固定策略 S1=`0.3345` 未過 `<0.3`。受控 B 加權資料 `river_train_p1c_bweighted`（308,160 筆、B=60.45%）訓出 `cfvnet_p1c_bweighted.{pt,onnx}`，最佳 val relative RMSE=`0.0316`、ONNX-vs-best-PyTorch=`6.52e-08`、S1=`0.0872`；**Phase 1 v2 出口 PASS**。
> 🔒 **隔離**:依賴 `slab-core`/`slab-cfr`/`slab-nn`/`slab-tree`;**不在 workspace `default-members`** → bare `cargo build` / `cargo test` 不編此 crate(僅 `-p slab-nn-export` 或 `--workspace`)。

---

## 2026-12-10 ReBeL Flop 軌跡 Turn 採集器（`export_flop_traj`）與 Round 1 重訓驗收

### 架構

於 [Cargo.toml](../../crates/slab-nn-export/Cargo.toml) 新增 opt-in feature `flop-traj = ["gpu-v2", "slab-cfr/tier-b", "slab-nn/inference"]` 與獨立執行檔 [src/bin/export_flop_traj.rs](../../crates/slab-nn-export/src/bin/export_flop_traj.rs)（完全不影響無 CUDA/無 ORT 的預設 `slab-nn-export` 建置），打通「Flop 自博弈軌跡採集 → GPU 精解 → ReBeL Round 1 重訓」閉環：
1. **防洩漏抽樣＋Flop DDLS 走樹**：`build_excluded_test_flops` 預先展開 8 局測試 Flop 的 `24×` 花色置換（共 156 組）全數排除；由 `charts.json`（含 `<=160` combos 窄範圍 20% 加權抽樣）建置 `SlabGame::new_ddls_flop_truncated`，8 個 Rayon worker 各自持有獨立 `OnnxCfvNet`（無鎖競爭），按 `70% 48 iters / 30% 16 iters` 執行 `ddls_run_iterations_flop`。
2. **分層軌跡萃取＋Hero-Floor 混合＋同構對稱化**：`collect_flop_turn_boundaries` 走樹累積雙方 forward reach（15% 機率混入 `0.10` 均勻探索噪聲）並萃取所有有效 `TurnChanceLine`；每局 Flop 跨線均勻分層採樣 16 筆、套用 3 路混合（`50% raw / 25% OOP hero-floor / 25% IP hero-floor`，精確對齊 `ddls.rs::boundary_hero_floored_reach`）與 `symmetrize_turn_weights_by_board`（沿 4 牌板同構花色軌道平均化，確保 `slab-gpu-v2` 精確同構）。
3. **CPU/GPU 雙緩衝管線＋原子續跑**：主執行緒以 `mpsc::sync_channel(1)` 接收 CPU 備妥的 packed Turn batch，送入 `GpuV2Executor::solve_packed_spots`（`DCFR+ 255 iters`、WDDM 安全預設、`--resume` 截尾續跑），逐 chunk `sync_data` 後原子寫回 `.progress.json` 與 `VALID` manifest（`reach_mode = "flop_trajectory_rebel_v1"`）。

### 模塊

- `Cargo.toml` & `src/bin/export_flop_traj.rs`：新增 `build_excluded_test_flops`、`sample_flop_game`、`collect_flop_turn_boundaries`、`floor_hero_1326`、`symmetrize_turn_weights_by_board`、`prepare_flop_chunk` 與 4 項單元測試（**4/4 通過**，`0.01s`；無 CUDA `cargo check` 通過）。
- **資料產出與全量稽核**：
  - `data/turn_val_flop_traj_5k.{bin,json}`：`714.62s`（`7.26 rec/s`），`unreach_max=0.0`, `zs_p999=2.744e-6`, `zs_max=1.871e-4`（`1/5000 > 1e-4`）, `test_flop_leaks=0`。
  - `data/turn_train_flop_traj_100k.{bin,json}`：`12662.75s`（`7.92 rec/s`），`FINITE=OK`, `unreach_max=0.0`, `zs_p99=8.089e-7`, `zs_p999=4.615e-6`, **`zs_max=5.160e-5`（`0/100,000 > 1e-4`）**, `SPR` p50 `1.33`, `min_nz` p50 `109`（`min_nz>=120: 41.21%`）, `pos_w < 1e-2: 24.19%`, `test_flop_leaks=0`。
- **Round 1 重訓與基準驗證（`cfvnet_turn_rebel_r1` & `cfvnet_turn_rebel_r1_ft`）**：
  - `eval_cfvnet.py`（`CPUExecutionProvider`，3 組驗證集全數創新低）：`turn_val_flop_traj_5k` **`v_rel=0.1294 / ev_rel=0.1087`**（`ft`，較 `v3_500k_hf` `0.1762 / 0.1495` 大降）、`turn_val_flop_v3_5k` **`0.1141 / 0.1402`**（`r1`）、`turn_val_gpu_v2_5k` **`0.1405 / 0.1649`**（`ft`，`min_nz>=120 ev_rel=0.0530`）。
  - `TB-5` 零和：`rebel_r1` `0.000000` / `rebel_r1_ft` `-0.000001`（`-0.000000 pot`，通過）。
  - 8 局無約束 Flop `TB-2`：5 局 `charts.json` 寬範圍 4/5 創下新低（`3bp_co_vs_btn_dry` **`4.135%`**, `3bp_bb_vs_btn_wet` **`2.849%`**, `srp_bb_vs_utg_spr9` **`6.936%`**, `srp_bb_vs_btn_spr35` **`4.261%`**, `srp_bb_vs_co_spr6` `8.397%`）；原 3 局 `e3_flop_75` **`6.425%`**, `flop_matched_spr3` `10.962%`, `flop_matched_spr9` `12.053%`。

## 2026-12-10 根因修補 `--input-mode board_spr` / `apply_hero_floor_aug` 與 `cfvnet_turn_v3_500k_hf` 驗收

### 架構

透過 `ablation_100k` 對照測試與 `ddls.rs` `boundary_hero_floored_reach` 的 `eps` 掃描確認：`--rich-inputs` 中的峰值歸一化特徵 `rmax_p = r_p / max(r_p)` 會把被壓低至 `1e-5` 的英雄保底手牌推進未受 `reachable` loss 監督的 `r=0 / rmax=0` 零值死區，導致中 SPR Flop `TB-2` 退化。遂於 [python/train_cfvnet.py](../../crates/slab-nn-export/python/train_cfvnet.py) 實作兩項無副作用 opt-in 機制（維持既有 checkpoint 與 `[batch, 2920] -> [batch, 2652]` ONNX 合約不變）：
1. `--input-mode board_spr`（預設仍為 `basic`，`--rich-inputs` 自動對應 `rich` 並禁止與 `board_spr` 混用）：在 `CfvNet._build_normalized_inputs` 僅追加 `log1p(spr)` 與 unordered 52-card `board_set`（`+53` 維），完全移除 `rmax0/rmax1`；`init_input_mode` 與 `build_checkpoint_metadata` 驗證 `--init` 一致性。
2. `apply_hero_floor_aug`（`--hero-floor-aug` / `--hero-floor-weight` / `--hero-floor-drop-frac`）：訓練前向僅對輸入 `xb` 將每側 `<= 4%` 活躍手牌（僅當該側活躍手數 `>= 16` 且擾動不超過 `15%`）降至 `max(1e-4 * mean(r), 1e-7)`，但 `tb` 與 `reachable_output_mask` 仍取自未擾動 `(xb, yb)`，並於 `reachable` loss 對擾動手施加倍率權重（預設 `4.0`）。

### 模塊

- `python/train_cfvnet.py`：新增 `apply_hero_floor_aug`、`CfvNet(..., input_mode=...)`、`init_input_mode` 與 CLI 旗標 `--input-mode`、`--hero-floor-{aug,weight,drop-frac}`。
- `python/test_train_cfvnet.py`：新增 `test_input_mode_board_spr_omits_rmax_zero_sum_and_onnx_parity`、`test_apply_hero_floor_aug_preserves_mask_and_ddls_scale`、`test_cli_board_spr_and_hero_floor_aug_smoke_train_and_init_resume`；連同 `test_eval_cfvnet.py` 全套 **39/39 通過**（`17.501s`）。
- **重訓與全套實測（`data/cfvnet_turn_v3_500k_hf.{pt,onnx}`，RTX 5070 Ti `17m36s`）**：
  - `eval_cfvnet.py`（`CPUExecutionProvider`）：`turn_val_flop_v3_5k` 達 **`v_rel=0.1181 / ev_rel=0.1435 / raw_y_rel=0.0722`**（`min_nz>=120 ev_rel=0.0756`、`zs_y_max=1.35e-7`），`turn_val_gpu_v2_5k` 達 **`v_rel=0.1462 / ev_rel=0.1710`**（`min_nz>=120 ev_rel=0.0581`、`zs_y_max=1.52e-7`）。
  - `TB-5` 零和（`tb5_e3_truncated_onnx_profile_probe`）：`zero_sum_gap = -0.000002`（`-0.000000 pot`，通過）。
  - **8 局無約束 Flop `TB-2`**（5 局 `charts.json` 寬範圍全面刷新最佳：`3bp_co_vs_btn_dry` **`4.451%`**, `3bp_bb_vs_btn_wet` **`3.583%`**, `srp_bb_vs_utg_spr9` **`8.113%`**, `srp_bb_vs_co_spr6` **`8.160%`**, `srp_bb_vs_btn_spr35` **`4.957%`**；原 3 局 `e3_flop_75` **`7.582%`**, `flop_matched_spr9` **`11.060%`**, `flop_matched_spr3` `10.061%`）。

## 2026-12-10 Turn `v3` 400k GPU 擴產、`SLAB_GPU_V2_ZS_TOL` 與 `500k` ResNet 重訓及全套 Flop `TB-2` 實測

### 架構

於 [src/main.rs](../../crates/slab-nn-export/src/main.rs) 新增 opt-in `SLAB_GPU_V2_ZS_TOL`（`parse_gpu_v2_zs_tol`，預設值完全不變且不改 `ExportProgress` schema），解決寬範圍（`600+` 手）高 SPR（`12.0`）局在未歸一化 `validate_zero_sum_target` 的萬分之一概率 FP32 尾端中斷問題，進而完成 `400,000` 筆 `forward_flop_continuous_v3` GPU 擴產（`turn_train_flop_v3_400k`），並於 RTX 5070 Ti 完成 `500k` `ResNet + rsum_ev + rich-inputs + 576× augment-sym + MSE` 重訓（`cfvnet_turn_v3_500k`）與純 `v3` 微調（`cfvnet_turn_v3_500k_ft`）。

### 模塊

- `src/main.rs`：新增 `parse_gpu_v2_zs_tol` 與 `zs_tol > 1e-4` 單行 `WARN` 記錄（`--features gpu-v2 --bin slab-nn-export` **5/5 通過**，無 CUDA `cargo check` 通過）；以 `SLAB_EXPORT_RESUME=1 SLAB_GPU_V2_ZS_TOL=2e-3` 由 `268,800` 無縫續跑至 `400,000`（全檔 400k 筆 `unreach_max=0.0`, `zs_max=6.347e-4`, `zs_p999=3.913e-6`, 僅 `3/400k > 1e-4`, `pos_w < 1.0 = 100%`）。
- **模型評測結果**：
  - `eval_cfvnet.py`（`CPUExecutionProvider`）：`v3_500k` 於 `v3_5k` 達 **`v_rel=0.1374 / ev_rel=0.1640 / raw_y_rel=0.0929`**（`min_nz>=120 ev_rel=0.0816`, `zs_y_max=2.27e-7`），於 `v2_5k` 達 **`0.1763 / 0.2051`**；`v3_500k_ft` 於 `v3_5k` 達 `0.1382 / 0.1641 / raw_y_rel=0.0621`。
  - **Flop DDLS `TB-5` / `TB-2`**：`TB-5` 零和 `-0.000000 pot`；5 局寬範圍 `TB-2` 中，高 SPR 與極寬局明顯改善（`srp_bb_vs_utg_spr9` `18.736%->11.892%`, `srp_bb_vs_co_spr6` `11.987%->7.833%`, `srp_bb_vs_btn_spr35` `8.956%->5.686%`），但中 SPR 局仍為 `7.1%–14.1%`（`3bp_bb_vs_btn_wet` `13.052%`, `flop_matched_spr3` `14.039%` vs `new_100k` `5.277%`），顯示靜態 Turn EV RMSE 減半後，Flop DDLS 仍受其他架構或邊界特徵因子牽制（見後續規劃分析）。

## 2026-12-09 獨立 CPU ONNX 批次評測工具 `eval_cfvnet.py`（本機 Qwen4 委派實測＋審查修補）

### 架構

於 `python/` 新增獨立的 CPU-only ONNX 批次評測 CLI [python/eval_cfvnet.py](../../crates/slab-nn-export/python/eval_cfvnet.py) 與測試 [python/test_eval_cfvnet.py](../../crates/slab-nn-export/python/test_eval_cfvnet.py)（不改動 [python/train_cfvnet.py](../../crates/slab-nn-export/python/train_cfvnet.py) 或 Rust 端）。固定以 `onnxruntime` `CPUExecutionProvider` 推論，複用 `read_manifest` / `open_memmap` 惰性映射並於完成後主動 `close_memmap`，在 `StreamingEvaluator` 中以 `float64` 串流累積整體及 `SPR`、`min_nz` 分桶指標，任何設定或數值異常皆 fail-closed 中止。本機 `Qwen4-35B-A3B` 於第一次委派因輪數上限先產出含死碼與多處累積錯誤的第一版，經主代理完整審查修補與補寫測試後定版。

### 模塊

- `python/eval_cfvnet.py`：`parse_models`、`parse_vals`（自動去 `.bin/.json` 再取預設名稱）、`check_onnx_dims`、`StreamingEvaluator`（`v_rel`、`ev_rel`、`raw_y_rel`、`unreach_max`、`zs_y_{max,p99}`、`spot_ev_rmse_{p50,p95}` 與 `SPR`/`min_nz` 分桶）、`eval_pair`、`print_dataset_table`、`main`（支援 `--batch`、`--limit`、`--json-out`）。
- `python/test_eval_cfvnet.py`：`EvalCfvnetMathTest` 與 `EvalCfvnetCliTest`（**4/4 通過**，`2.565s`），連同 `test_train_cfvnet.py`（**32/32 通過**，`13.193s`）全綠；實測 `new_100k` 與 `ablation_100k` 於 `v2_5k`、`v3_5k` 與先前記錄 4 位小數完全吻合。

## 2026-12-09 Turn `v3` 連續寬範圍取樣器、`flop_aligned` SPR 與 CFVnet ResNet / `rsum_ev` / 對稱增強升級 ＋ 5k 金絲雀與 100k 消融

### 架構

在不更動既有預設（`initial_weights_v1`、`VARSPR default`、`raw`/`mlp`/`mse`）與 ONNX `[batch, 2920] -> [batch, 2652]` 合約的前提下，從資料分佈與神經網路訓練兩端補齊寬範圍 Flop DDLS 的 OOD 與梯度縮放缺陷：
1. **Exporter `v3` 資料分佈**（[src/lib.rs](../../crates/slab-nn-export/src/lib.rs)、[src/main.rs](../../crates/slab-nn-export/src/main.rs)）：`forward_flop_continuous_weights_v3`（`SLAB_REACH_MODE=forward_flop_continuous_v3`）以 `build_orbit_components` / `prune_incompatible_orbits` 保持 100% 河牌花色同構，移除 500 手上限並在 5 個 post-Flop 區間產生全連續權重（含 `1e-4` log-uniform 英雄保底尾部）；`SLAB_VARSPR_MODE=flop_aligned` 按 `20% [0.25,1) / 45% [1,4) / 35% [4,12]` 分佈籌碼深度。
2. **Trainer 表徵與正則升級**（[python/train_cfvnet.py](../../crates/slab-nn-export/python/train_cfvnet.py)）：新增 `--target-mode rsum_ev`（以 `ev = y * rsum` 訓練，避免 `1 + spr` 把高 SPR 標籤壓縮 `4.4×`）、Pre-LN `ResBlock`（`--arch resnet`）、`--rich-inputs`（追加 `r_p / max(r_p)`、`log1p(spr)` 與 52-card board set）、`--loss-fn huber`、`--warmup-epochs`、`--augment-sym`（GPU 上即時做 `24×` 花色置換 × `24×` Turn 牌面 slot 置換 = `576×` 等價增強）及多 shard `--val-frac 1.0`。

### 模塊

- `src/lib.rs`：新增 `REACH_MODE_FORWARD_FLOP_CONTINUOUS_V3`、`build_orbit_components`、`prune_incompatible_orbits`、`sample_v3_component_weight`、`forward_flop_continuous_weights_v3`、`apply_forward_flop_continuous_v3` 及測試 `forward_flop_continuous_v3_preserves_orbits_and_covers_wide_continuous_weights`（`--features gpu,gpu-v2 --lib` 通過）；原 `v2_orbit` 位元不變。
- `src/main.rs`：新增 `VARSPR_MODE_DEFAULT` / `VARSPR_MODE_FLOP_ALIGNED`、`parse_varspr_mode`、`varspr_tree_config_with_mode`、`is_sparse_masked_reach_mode`、`apply_reach_mode_to_game`、`ExportProgress::with_varspr_mode` 及測試 `varspr_flop_aligned_distribution_and_progress_compatibility`（`--features gpu-v2 --bin slab-nn-export` **5/5 通過**；無 CUDA `cargo check` 通過）。
- `python/train_cfvnet.py` & `python/test_train_cfvnet.py`：新增 `raw_to_ev_{np,torch}`、`streaming_rsum_ev_stats`、`build_poker_sym_tables`、`augment_pbs_batch`、`ResBlock`、`init_arch_variant` 與 `ResNetRsumEvAndSymmetryTest`（全套 **32/32 通過**，`12.426s`）。
- **實測基準**：
  - `turn_val_flop_v3_5k`（5,000 筆 GPU v2 `gpu-v2` 匯出）：耗時 `347.151s`（**`14.403 rec/s`**），`unreach_max=0.0`, `zs_max=6.528e-06`, `min_nz>=120` `8.20%`, `max_nz>500` `3.72%`, `SPR [0,1)/[1,4)/[4,12.5)` = `19.62%/45.36%/35.02%`, `pos_w < 1.0` `100%`（`<0.05` `15.43%`）。
  - `cfvnet_turn_v2_100k_ablation.{pt,onnx}`（舊 100k 資料、`4m43s`）：`v2_5k` `v_rel 0.2950->0.2676`, `ev_rel 0.3446->0.3038`, `min_nz>=120 ev_rel 0.2101->0.1331`；`v3_5k` `v_rel 0.2629->0.2218`, `ev_rel 0.3128->0.2612`, `raw_y_rel 0.4103->0.1557`；Flop `TB-2` 兩局探針：`srp_bb_vs_utg_spr9` `18.736%->14.644%`、`3bp_co_vs_btn_dry` `6.441%->7.785%`。

## 2026-12-09 接入 `slab-gpu-v2` 跨顯卡自動調校與 VRAM/WDDM 自配置

### 架構

[src/main.rs](../../crates/slab-nn-export/src/main.rs) 與 [src/bin/bench_gpu_v2.rs](../../crates/slab-nn-export/src/bin/bench_gpu_v2.rs) 在建立 `GpuV2Executor` 後改以 `GpuV2Config::auto_for_device(exec.device_info())` 作為預設組態（自動依本機顯卡與 WDDM/TCC 決定 VRAM 上限、分塊毫秒、讓步與 3 桶上限），僅於使用者明確設定環境變數／CLI 旗標時才覆寫，並提供 opt-in 微基準快取調校。

### 模塊

- `src/main.rs`：啟動印出 `GPU_V2_DEVICE` 摘要；`SLAB_GPU_V2_{CHUNK_MS,YIELD_MS}` 改為僅在設定時覆寫 `auto_for_device`；新增 `SLAB_GPU_V2_MAX_VRAM_MB`（`>= 256`）與 `SLAB_GPU_V2_AUTOTUNE`（`0/1/auto/refresh`）；於 `cc_major < 8` 拒絕開啟 `SLAB_GPU_V2_BF16=1`。無 CUDA `cargo check -p slab-nn-export --bin slab-nn-export` 維持通過。
- `src/bin/bench_gpu_v2.rs`：新增 `--autotune` / `--autotune-refresh`、印出 `GPU_V2_DEVICE` / `GPU_V2_AUTOTUNE` / `GPU_V2_CONFIG`、支援 `--chunk-ms`/`--yield-ms` 覆寫與 `--bench-spots 0` 安全跳過吞吐段。RTX 5070 Ti 實機 `--acc-spots 100 --oracle-spots 0 --bench-spots 400 --varspr-only --autotune` 通過。

## 2026-12-09 Turn CFVnet `--target-mode rsum_spr` 與 `--zero-sum-head` 尺度不變訓練升級

### 架構

[python/train_cfvnet.py](../../crates/slab-nn-export/python/train_cfvnet.py) 新增 opt-in `--target-mode rsum_spr`、`--zero-sum-head` 與 `--weight-decay`/`--cosine-lr`/`--grad-clip`（預設維持 `raw`，完全相容既有流程），並維持 ONNX `[batch, 2920] -> [batch, 2652]`（輸出 `CFV / pot`）不變以供 `slab-nn` `ort` 推論。針對 `forward_sparse_fractional_v2_orbit` 因極低 `rsum_p` 導致原始 `y` 出現極端離群值（100k 訓練集 `max |y| = 379.9`）的問題，`rsum_spr` 在模型前端將 `r_0, r_1` 正規化為 `r_p / clamp_min(rsum_p, 1e-8)` 才輸入 MLP，並將訓練目標與驗證切換至嚴格尺度不變空間 `v_p = y_p * rsum_p / (1 + spr)`（在 100k+5k 中收斂於 `[-1.06, +1.06]`、`v_reach_std = 0.2294`），配合均勻標量 `y_std = v_reach_train_std`（避免 576 個零活躍通道的 `1e-8` 除數爆炸）；若開啟 `--zero-sum-head`，在 FP32 `v` 空間施加精確歸一化零和投影；`forward(raw=False)` 與 ONNX (`opset 17`) 匯出自動乘回 `(1 + spr) / rsum_p` 並遮罩不可達手 (`r_p == 0 -> 0.0`) 與全零輸入 (`0.0`)。

### 模塊

- `python/train_cfvnet.py`：新增 `raw_to_v_np`、`raw_to_v_torch`、`streaming_rsum_spr_stats`、`CfvNet._forward_rsum_spr_v`，以及 CLI 旗標 `--target-mode`、`--zero-sum-head`、`--weight-decay`、`--cosine-lr`、`--grad-clip`；checkpoint `normalization` 記錄 `target_mode` 與 `zero_sum_head`，`--init` 時若模式不符立即報錯；ONNX 匯出額外驗證最多 8 筆真實 validation 列的一致性。
- `python/test_train_cfvnet.py`：新增 `RsumSprTargetModeTest`（4 項測試：尺度不變性與零和、ONNX `opset 17` 數值一致與尺度不變、CPU CLI 端到端冒煙、`--init` 模式不匹配拒絕）；`python -m unittest discover ...` **28/28 通過**（`8.625s`）。
- **100k+5k Turn 模型重訓與 5,000 筆 ONNX (`CPUExecutionProvider`) 獨立評測**：
  - 資料：`turn_train_gpu_v2_100k`（100,000 筆）+ `turn_val_gpu_v2_5k`（5,000 筆），產出 `data/cfvnet_turn_gpu_v2_100k.{pt,onnx}`（未覆寫既有 `data/cfvnet_turn.{pt,onnx}`）。
  - 指標對比（`cfvnet_turn.onnx` → `cfvnet_turn_gpu_v2_100k.onnx`）：
    - `v-space reach_rel`：`0.7799` → **`0.2950`**（spot `p50=0.0542, p95=0.1568`）
    - `EV-space reach_rel`：`0.7711`（raw 100k 為 `4.5618`）→ **`0.3446`**（spot `p50=0.1276, p95=0.3721`）
    - `raw-y reach_rel`：`0.9998` → **`0.2526`**
    - `unreach_max`：`4.13e-02` → **`0.00e+00`**；`zs_y_max`：`3.42e-01` → **`1.46e-07`**；`zs_v_max`：`1.84e-01` → **`6.54e-08`**；16 筆真實列 `r0*0.01, r1*100` 尺度不變誤差 `4.11e-07`。

## 2026-12-09 GPU v2 Step 2：opt-in 算法選擇器 (`SLAB_GPU_V2_{ALGO,ALPHA,GAMMA}`) 與 100/1200 局重測

### 架構

[src/main.rs](../../crates/slab-nn-export/src/main.rs) 在 `SLAB_EXPORT_BACKEND=gpu-v2` 路徑新增 `SLAB_GPU_V2_ALGO`（預設 `"dcfr+"`，選用 `"pdcfr+"`/`"pdcfr+reach"`）、`SLAB_GPU_V2_ALPHA`（預設 `2.3`）與 `SLAB_GPU_V2_GAMMA`（預設 `5.0`），並拒絕在 PDCFR+ 下開啟 BF16。配合 `slab-gpu-v2` Step 2 的 FP64 末輪評估與除數/對稱修正，1200 局正式 Turn 基準與 64 局端到端煙霧匯出均達成 `0/1200` 零和越界與更佳吞吐。

### 模塊

- `src/main.rs`：新增 `SLAB_GPU_V2_{ALGO,ALPHA,GAMMA}` 環境變數解析與檢查（維持 `SLAB_GPU_V2_ALGO="dcfr+"`、255 迭代預設）；64 局 `VARSPR=1` Turn 煙霧匯出驗證通過（`schema=slab-nn-export/v1`, `status=VALID`, `num_samples=64`, `shape=(64, 5572)`, `unreach=(0.0, 0.0)`, `zero_sum_max=2.814e-7`）；`cargo check -p slab-nn-export --bin slab-nn-export` 無 CUDA 建置通過。
- `src/bin/bench_gpu_v2.rs`：新增 `spot_p50_rel_rmse` / `spot_p95_rel_rmse`、`--algo`/`--alpha`/`--gamma`/`--sweep-pdcfr`/`--oracle-varspr`；Step 2 重測結果如下（均採 WDDM 安全 `--chunk-ms 120 --yield-ms 16`）：
  - 100 局對 CPU 255（`DCFR+ 255`）：`rel_RMSE=0.002260, spot_p50=0.000980, spot_p95=0.004135, p50=2e-6, p95=2.7e-5, zero_sum_max=1.325e-6`。
  - 100 局對 CPU 2000 Oracle：`GPU DCFR+ 255` `rel_RMSE=0.047362, spot_p50=0.003349, spot_p95=0.015341, zs_max=1.33e-6`（`CPU DCFR+ 255` 為 `0.046684 / 0.003401 / 0.020219`）；`GPU pdcfr+(2.3,5.0) 127` 為 `0.148680 / 0.024417 / 0.078868`，證實 63–255 迭代區間 `DCFR+` 明顯優於 `PDCFR+`。
  - 1200 局吞吐與零和（`DCFR+ 255`）：固定 `SPR=9.0` 達 `19.14 rec/s` e2e / `23.47 rec/s` active（`zero_sum max=5.672e-6`, `0/1200 > 1e-4`）；`VARSPR=1` 達 `41.13 rec/s` e2e / `51.75 rec/s` active（`zero_sum max=7.928e-7`, `0/1200 > 1e-4`）。見 [slab-gpu-v2.md](./slab-gpu-v2.md)。

## 2026-12-09 整合 opt-in `gpu-v2` 後端 (`SLAB_EXPORT_BACKEND=gpu-v2`) 與 `bench_gpu_v2`

### 架構

於 [Cargo.toml](../../crates/slab-nn-export/Cargo.toml) 新增選用 feature `gpu-v2 = ["dep:slab-gpu-v2"]`（預設 off，不破壞無 CUDA 建置）。設定 `SLAB_EXPORT_BACKEND=gpu-v2` 時，[src/main.rs](../../crates/slab-nn-export/src/main.rs) 在 Rayon 取樣與 `forward_sparse_fractional_v2_orbit` 後即時壓縮為僅含正權重手牌的緊湊子賽局（`compact_game_from_weights` + `pack_spot`），並以 `GpuV2Executor::solve_packed_spots` 批次求解、直接寫回 `slab-nn-export/v1` `.bin`/`.json`（支援 `turn`/`river`、`SLAB_VARSPR=0/1`、`SLAB_GPU_V2_CHUNK_MS`、`SLAB_GPU_V2_YIELD_MS`、`SLAB_GPU_V2_BF16` 與續跑 checkpoint）。另新增正式 Turn 基準與 oracle 精度測試執行檔 [src/bin/bench_gpu_v2.rs](../../crates/slab-nn-export/src/bin/bench_gpu_v2.rs)。

### 模塊

- `Cargo.toml`：新增 optional `slab-gpu-v2` 依賴、`gpu-v2` feature 與 `[[bin]] name = "bench_gpu_v2"`（`required-features = ["gpu-v2"]`）。
- `src/main.rs`：新增 `SLAB_EXPORT_BACKEND=gpu-v2` 分派、`CHUNK_GPU_V2=512` 批次壓縮/求解/零和驗證與單一 E2 smoke 路徑；預設 `cargo check -p slab-nn-export --bin slab-nn-export` 維持無 CUDA 編過。
- `src/bin/bench_gpu_v2.rs`：載入 `preflop_charts/charts.json`，量測 300 筆正式 Turn `forward_sparse_fractional_v2_orbit` 對 CPU 255（`rel_RMSE=0.001580, p50=3e-6, p95=3.4e-5`）、48 筆對 CPU 2000 oracle，以及 1200 筆吞吐（`VARSPR=1`：`active_gpu=47.51 rec/s, e2e=36.67 rec/s, max_zs=6.357e-5`；固定 SPR=9.0：`active_gpu=20.38 rec/s, e2e=15.27 rec/s, max_zs=1.540e-4`）。見 [slab-gpu-v2.md](./slab-gpu-v2.md)。

## 2026-12-09 清理過時探針碼

### 架構

移除已定案 NO-GO 的研究探針 `examples/value_avg_probe.rs`（以及對應測試資料夾 `data/value_avg_probe`）；正式訓練資料匯出器 `src/main.rs` 與 `src/lib.rs` 不變。

### 模塊

- 刪除 `examples/value_avg_probe.rs`（原 `slab-cfr` 內的 `solve_iteration_root_cfv` 保留不動）。

## 2026-11-23 turn 預設 255 迭代 + `lb2_10k_it255_v1` 正式模式

### 架構

CLI 省略 iters 時依街道取預設:turn `255`、river `800`,啟動印 `ITERS <n>`。GPU 正式產線新增 `SLAB_EXPORT_CANDIDATE=lb2_10k_it255_v1`,參數同 `lb2_10k_v1` 只改 iters=255 與稽核 schema;稽核檔路徑:`lb2_10k_v1` 維持舊固定路徑,其他模式一律 `{out_prefix}.audit.json`。

### 模塊

- `src/main.rs`:`TURN_DEFAULT_ITERS`/`RIVER_DEFAULT_ITERS` 常數;`CandidateRunSpec::ten_k_it255()`(`..Self::ten_k()` 繼承其餘欄位);`main` 先判街道再定 iters 預設;candidate 分派加新模式;`run_candidate` 稽核路徑改依 mode。
- 用法(10k 正式,GPU 建置):`SLAB_EXPORT_CANDIDATE=lb2_10k_it255_v1 SLAB_EXPORT_STREET=turn SLAB_REACH_MODE=forward_sparse_fractional_v2_orbit SLAB_EXPORT_GPU_BATCH=16 SLAB_EXPORT_RESUME=1 SLAB_GPU_HOST_SLEEP_MS=1 SLAB_GPU_LAUNCH_BOUNDS_MIN_BLOCKS=2 slab-nn-export <out_prefix> 255 10000 20260723 preflop_charts/charts.json`。

## 2026-11-23 255 迭代 turn 標籤驗證(標籤關卡 PASS)+ CPU 建置 import 修正

### 架構

正式匯出器 CLI `<out_prefix> [iters] [spots] [seed] [charts]` 不改碼,以 iters=255 與 2000 成對匯出 1200 筆(同 seed、X 逐位元相同)。255 對 2000 的 reachable rel-RMSE `0.0051`、p95 `0.0049`,誤差集中在退化範圍紀錄。CPU 8.1×、GPU 5.5× 加速;GPU/CPU 誤差一致。

### 模塊

- `src/main.rs`:`chart_range_union`、`seeded_turn_range_pair` 只在 gpu 路徑 `run_candidate` 使用,import 移入 `#[cfg(feature = "gpu")]` 區塊;修 CPU 建置 E0432。
- `data/iter255_validation/run.sh`(solver-lab 根):成對匯出並寫 `timing.txt`;`compare.py`:`python -I compare.py <low_prefix> <ref_prefix>`,輸出 trainer 口徑 rel-RMSE、signed bias、單筆分位數與門檻布林。

## 2026-11-23 value_avg_probe example (A) NO-GO

### 架構

研究用 example,不進正式產線。對 N 筆正式分佈 turn 紀錄跑高迭代參考解,再逐迭代記錄根 CFV,於檢查點比較 E1 平均策略(現行標籤)、E2 γ 加權迭代 CFV、E3 後半均勻、E4 末次迭代。口徑同 trainer reachable rel-RMSE。128 筆結果:E2/E3 每個 T 都比 E1 差 → NO-GO;E1 在 255 迭代 rel-RMSE `0.0033`。

### 模塊

- `examples/value_avg_probe.rs`:`run_record`(參考解 + 逐迭代估計量)、`gamma_t`/`nlp4`(複製 DiscountParams 公式,`self_check` 把關)、`main`(rayon 跨紀錄平行、表格與 JSON 輸出)。用法:`cargo run --release -p slab-nn-export --example value_avg_probe -- [records] [ref_iters] [seed]`(solver-lab 根目錄)。

## 2026-08-03 Stage10 terminal metadata K-tile retired (NO-GO)

### 架構

The temporary nn-export selector/report/test plumbing was removed after the fixed start208 B16/500 pair. Correctness/resource checks passed, but candidate core was `22.1485315 s` versus baseline `21.9929344 s` (`-0.707486764%` improvement), so the `>=0.5%` speed gate is NO-GO. No production selector remains.

### 模塊

- `build.rs` and `src/lib.rs`: Stage10 additions removed; existing Stage1-9 metadata paths remain.
- Evidence: `../../data/stage10_terminal_meta_ktile_20260803/`; prior dense/bunching microbench is `NO_VALID_MICROBENCH`.

## 2026-08-03 Stage9 batch workload row capture fix (host-only, prereview)

### Architecture

The exporter now stores one `CandidateBatchRow` for every actual B16 batch in
formal and non-formal modes. The final batch gate expects
`(target - 1) / batch + 1` for nonzero targets and validates each row's
record count, including a partial tail. Formal-only cross-batch coverage and
extra checks retain their existing scope.

### Modules

- `src/main.rs`: host-only row capture and `candidate_batch_row_count` test;
  no solver/CUDA/FFI/ABI or speed-gate change.
- Expected evidence is `625` rows for a future `10000/B16` run and `16` rows
  for formal256. The prior `run2000_r3` remains **NO-GO** with zero rows and
  is not backfilled.
- Native build/test evidence:
  `../../data/stage9_batch_workload_gate_fix_20260803/`; final dlink cubin
  SHA `0241105A028A9405F88A3FDBA543F6B1B5B05CE769A5EFE0B1DEFC3A0F73FE5A`,
  persistent resource `126 regs/0 spill/912 stack`, physical shared `9776 B`.

## 2026-08-03 Stage9 lb2_10k_v1 run2000_r3 completed, aggregate NO-GO

### Architecture

The release CLI ran the locked Stage9 non-formal 10k path once, using
256-record checkpoints and the existing record-level fractional eligibility
rule. Raw binary/layout and structural validation completed, but the existing
aggregate gate required 625 `batch_workloads` and observed zero, so the output
manifest remains `INCOMPLETE`.

### Modules

- `src/main.rs`: no code change; `records_written=10000`, `next_index=10000`,
  and the CLI final gate is **NO-GO** for the batch-workload condition.
- CPU parity remains `DIAGNOSTIC_ONLY`; no tolerance was changed.
- Evidence: `../../data/stage9_lb2_10k_v1_20260803/run2000_r3/final-summary.json`.

## 2026-08-03 Stage7 -> Stage9 formal256 zero-code lineage gate PASS

### Architecture

The release CLI baseline reused the existing formal256 seed, fixed-topology
sampler, B16 contract, and 5572-f32 output layout. It used an isolated target
with only `SLAB_GPU_UP_NA3_FASTPATH=0`; existing Stage9 raw output was reused
and not rerun. No exporter/Rust/CUDA production code changed.

### Modules

- `src/main.rs`: one baseline run completed 256 records and exited 0.
- Offline verifier: accepted indices 0..255, identity hashes, X and Y were
  bit-exact; finite, unreachable-zero, and zero-sum passed.
- CPU parity is `DIAGNOSTIC_ONLY`, not PASS or relaxed; both sides max
  `0.0020538307726383209`. Optimizer regression is **PASS**; no 10k run.
- Evidence: `../../data/formal_stage7_stage9_lineage_gate_20260803/`.

## 2026-08-03 Stage9 formal256 CLI pilot NO-GO

### Architecture

The correct `slab-nn-export` CLI ran the full formal256 exporter path with
atomic progress/audit checkpoints. It wrote 256 records but finalized
`CANARY_NO_GO` after CPU parity failures; completed resume and 10k were not
started.

### Modules

- `src/main.rs`: no source change; the existing candidate driver stopped at its
  aggregate parity gate as designed.
- Diagnostic core/wall were `176.1071353/212.1235984 s`; no production ETA is
  claimed from this failed pilot.
- Latest status: **PILOT_NO_GO**. Evidence:
  `../../data/stage9_batch_cli_ready_20260803/pilot/formal256_20260803_082333/summary.md`.

## 2026-08-03 Stage9 batch CLI ready

### Architecture

The correct `slab-nn-export` release bin is built separately from the
`slab_nn_export` lib test harness. Its safe no-argument parse check printed CLI
usage and exited before solve; the formal256 and 10k callers are ready but
unrun.

### Modules

- `src/main.rs:1923`: release CLI entry; SHA
  `22AA4DE42E9DC9BE1ADD4DAF110AA01F978FC111025FB68357A6267A8756CAED`.
- Candidate cubin/resource identity matches Stage9; no exporter records or
  checkpoint were produced.
- Latest batch status: **CLI_READY**.
- Evidence: `../../data/stage9_batch_cli_ready_20260803/summary.md`.

## 2026-08-03 Stage9 batch pilot identity gate

### Architecture

The batch preflight passed SHA/compile/resource identity and found no solver
process. The supplied `release\deps\slab_nn_export-55bd...exe` is the ignored
test harness, not the `slab-nn-export` CLI, so no exporter records,
checkpoint, or resume result exists. No rebuild was attempted.

### Modules

- `src/main.rs`: the existing `SLAB_EXPORT_CANDIDATE` caller was not reached by
  this test harness invocation.
- No production source or export API changed; pilot status is
  **NOT_RUN/NO-GO**.
- Evidence: `../../data/stage9_batch_pilot_20260803/pilot_20260803_080813/`.

## 2026-08-03 Stage9 formal start208 adaptive result

### Architecture

The existing ignored formal-driver test ran the locked A/B release harnesses
for three pairs at start208/B16/500. Runtime selector metadata matched the
compile selector on every run; no source or ABI changed during execution.
Paired core timing is the adaptive speed metric, while the embedded historical
formal-driver speed threshold remains separately reported.

### Modules

- `src/lib.rs`: formal reports supplied X/Y, finite, unreachable-zero,
  zero-sum, topology/board, resource, and selector evidence for all six runs.
- A/B identity remained the full locked SHA pair; A/B resources were
  `124/126 regs`, `0 spill/912 stack`, `2 blocks/SM`, `grid140`, and
  `8752/19320/28072 B` user shared with physical `29096 B`.
- Paired core improvements were `3.069494%`, `2.779701%`, `2.305288%`;
  median `2.779701%`. Stage9 adaptive speed is **GO**; the B `126 regs` P2
  exception and legacy embedded formal-driver **NO_GO** remain explicit.
- Evidence: `../../data/formal_start208_stage9_up_na3_fastpath_20260803/formal_r3_20260803_072716/aggregate-summary.md`.

## 2026-08-03 Stage9 na=3 CPU preflight

### Architecture

The existing `formal_test_tree_config()`, fixed-topology sampler, and
`game.node_arena` were used for one CPU-only action-arity histogram. The
temporary test was removed after evidence capture and the source SHA is
unchanged; no permanent test, selector, FFI, CUDA, or ABI change remains.
The formal topology is `10737/10736` nodes/actions with hand counts `821/821`
and charts `[47,48]`.

### Modules

- `src/lib.rs`: temporarily hosted the histogram test and is restored to its
  prior source; existing export/test APIs are unchanged.
- `build.rs`: no Stage9 build contract; the feature-gated retry's `nvcc`
  detector observation is recorded as an incident, with no `.cu` compile.
- Evidence: `../../data/formal_start208_stage9_na3_preflight_20260803/histogram.json`
  and `histogram.md`.

## 2026-08-03 Stage9 r3 controlled GPU smoke

### Architecture

The locked A/B export harnesses ran the existing fixed-topology label path with
only the NA3 selector changed. X bit-exact, Y `<=2e-4`, zero-sum and topology
assertions passed; no formal start208 run was started.

### Modules

- `src/lib.rs`: `tests::gpu_v2_fixed_topology_matches_cpu_labels` passed on A/B;
  wide and small/fallback coverage came from the matching `slab-cfr` runners.
- A/B full harness SHA and raw logs are stored under the smoke directory.
- Evidence: `../../data/formal_start208_stage9_up_na3_fastpath_20260803/smoke_r3_20260803_071723/summary.md`.

## 2026-08-03 Stage9 up-sweep na=3 fast path pre-smoke

### Architecture

`slab-nn-export` mirrors the strict NA3 selector, emits compile metadata, and
fails closed when NA3 is enabled without Stage7 NA2. The release A/B harnesses
share STATIC/PREFIX/HERO/DYNAMIC and all production flags; only NA3 differs.
The fresh r3 harnesses are A
`432D05F3116B53B3B787A73CD2398BE003A87522E1DC8B914F0FECBDF797D8BF` and B
`4F6E337ED5FD78ABD215F008D2B7D2F0C62CA292E814688612B90D43AF86CF2B`.

### Modules

- `build.rs` and `src/lib.rs`: rerun metadata, runtime identity validation,
  invalid/dependency contracts, and ordered ncfv source assertions.
- Preflight context: `na=3` was `45.067497%` of decision nodes and
  `51.018809%` of the unweighted static proxy; superseded build incidents are
  excluded. No GPU kernel or formal run was performed.
- Evidence: `../../data/formal_start208_stage9_up_na3_fastpath_20260803/aggregate-summary.json`.

## 2026-08-03 Stage7 fresh lock restored

### Architecture

The fresh native CUDA A/B smoke harnesses restore the Stage7 compile boundary:
only `UP_NA2_FASTPATH` differs, with Stage8 direct selector content absent.
Executable SHA differences are metadata-only; CUDA cubin/SASS match the
historical Stage7 artifacts.

### Modules

- `build.rs` and `src/lib.rs`: Stage7 selector flags and compile metadata are
  locked for A=0/B=1; no Stage8 direct metadata remains.
- Evidence: `../../data/formal_start208_stage8_retirement_20260803/stage7-relock_20260803/gate-summary.md`.

## 2026-08-03 Stage8 retirement

### 架構

Stage8 direct bucket-hand 的 compile/runtime metadata、formal report fields
與專屬 negative/source contract test 已移除；nn-export 恢復只記錄既有
Stage1-7 selectors。Stage8 correctness/resource lineage 保留，但速度決策
為 **NO-GO / neutral；retired**。

### 模塊

- `build.rs`：移除 Stage8 selector mirror，保留既有 build contract。
- `src/lib.rs`：移除 Stage8 metadata/validator/test，保留 Stage7
  `UP_NA2_FASTPATH` contract。
- Evidence: `../../data/formal_start208_stage8_direct_bucket_hand_20260803_adaptive_20260803_052340/aggregate-summary.md`。

## 2026-08-03 Stage8 direct bucket-hand isolated adaptive formal

### Architecture

The r2-final A/B harnesses ran three sequential pairs with only the strict
direct selector differing. Formal reports passed X/Y and resource gates, but
the pair-median core improvement was `0.751143%`; the separate
absolute-median-derived value was `0.866001%`, below the speed-GO gate. Formal
correctness is retained without a production speed claim.

### Modules

- `build.rs` and `src/lib.rs`: locked compile metadata, flags, and SHA lineage.
- Formal probe artifacts: six command/env/log/heartbeat/report sets under the
  isolated adaptive evidence directory.
- Evidence: `../../data/formal_start208_stage8_direct_bucket_hand_20260803_adaptive_20260803_052340/aggregate-summary.md`.

## 2026-08-03 Stage8 direct bucket-hand controlled GPU smoke

### Architecture

The r2-final A/B harness identities are locked and native CUDA. Their compile
and runtime flags are identical except for `SLAB_GPU_DIRECT_BUCKET_HAND=0/1`.
The existing export-side descriptor and parity smoke passed; no production
start208 B16/500 or formal run was started.

### Modules

- `build.rs` and `src/lib.rs`: locked selector metadata and harness identity.
- `slab-cfr::gpu_export`: exercised wide direct descriptor and small fallback
  correctness through the existing GPU smoke tests.
- Evidence: `../../data/formal_start208_stage8_direct_bucket_hand_20260803_r2/smoke_20260803_051240/summary.md`.

## 2026-08-03 Stage8 direct bucket-hand layout r2 P2 pre-smoke

### 架構

The r2 nn-export contract test mirrors the corrected CUDA source contract and
keeps selector 0/default behavior unchanged. Both final no-run A/B harnesses
passed CPU contracts; 126 registers remains a P2 exception and no GPU smoke or
formal GO is claimed.

### 模塊

- `src/lib.rs`：direct source contract assertions for hand-count bounds,
  mismatch, overflow, and M>256 pointer scope。
- `build.rs`：unchanged strict selector mirror。
- Evidence：[Stage8 r2 summary](../../data/formal_start208_stage8_direct_bucket_hand_20260803_r2/summary.md)。

## 2026-08-03 Stage8 terminal direct bucket-hand layout (pre-review NO-GO)

### 架構

`slab-nn-export` mirrors the strict direct-hand compile selector and records
the host/source contract. The selector changes no FFI ABI or formal runtime
path for selector 0. Fresh A/B builds and CPU contract checks passed, but the
persistent-wave ptxas resource is 126 registers, above the <=124 review gate.

### 模塊

- `build.rs`：strict 0/1 parser, dependency fail-close, cfg and compile
  metadata。
- `src/lib.rs`：compile/runtime metadata and direct-layout source contract test。
- Evidence：`data/formal_start208_stage8_direct_bucket_hand_20260803_prereview/`。

## 2026-08-03 Stage7 up-sweep na==2 fast path

### 架構

The export crate mirrors the strict default-off
`SLAB_GPU_UP_NA2_FASTPATH=0|1` build capability. Compile cfg/env metadata is
validated against the runtime value before the formal driver proceeds, so an
invalid or mismatched selector fails closed while default builds remain
unchanged.

### 模塊

- `build.rs`: rerun-if-env, strict parser, cfg, and numeric compile metadata.
- `src/lib.rs`: formal report fields, runtime validator, and source contract
  test for the two-action expansion and required arithmetic order.
- The selector adds no FFI or device buffer contract and does not alter the
  Stage4/Stage6 metadata paths.
- Reviewer P1 correction is covered by the source contract: the fast branch
  uses the original zero-init and sig0-then-sig1 accumulation order. Earlier
  pre-P1 evidence is superseded.
- P1 r2 fresh A/B harnesses passed resource, wide, and fixed-topology X/Y
  smoke with X bit-exact and Y within `2e-4`; formal production was not run.
  Evidence: `data/formal_start208_stage7_up_na2_fastpath_20260803/r2_p1/`.
- P2 cleaned only the Stage7 assertion formatting hunk; the changed r3
  harnesses were rebuilt and their resource/wide/X-Y smoke all passed.
- The following three-pair adaptive formal used the same locked harnesses:
  baseline SHA `E7473DD2408A99B3216FC9A6785F28F0115ACC072E98D0244C8B6572FAF1CE93`,
  candidate SHA `4A7AAA091AD41F52AB32431EBF34BE5565075618B4E9D599864E4F83046BFADA`.
  All six runs passed identity, resource, X/Y, finite, unreachable-zero,
  zero-sum, topology, and exit gates. Median core improvement `2.890330642%`
  makes the adaptive speed result GO; no large batch was run. Evidence:
  `data/formal_start208_stage7_up_na2_fastpath_20260803_adaptive_20260803/`.

## 2026-08-03 Stage6 cache static bucket offsets formal adaptive result

### Architecture

The formal export driver promoted the Stage6 r3 selector from reviewer-ready
smoke to a three-pair isolated result. It kept all production start208 B16/500
parameters and compile/resource flags fixed, changing only cache selector 0/1.

### Modules

- `src/lib.rs`: validates the existing compile/runtime identity, X/Y parity,
  finite/unreachable-zero/zero-sum, topology, and resource fields.
- Formal harness: baseline SHA
  `144952F8CBB7A8A38D8C78F16AE8E9F0CDE5FF04B6BF3FD783B695D7CFCC1DBB`;
  candidate SHA
  `3267192FEE2BD001465526B0888802DB5D21C1070321EF5D1C6DA927EEB98C20`.
- Result: all three pairs passed; core median `23.889585 -> 23.8295248 s`
  and wall median `29.4579139 -> 29.3818507 s`. The spread crosses zero,
  so no robust speedup claim is made.
- Evidence:
  `data/formal_start208_stage6_cache_bucket_off_20260803_adaptive_20260803/`.

## 2026-08-03 Stage6 r3 fused-off contract correction

### Architecture

The Stage6 dynamic-shared A/B build keeps `STATIC=1`, `PREFIX=1`, `HERO=1`,
`FUSED=0`, and `DYNAMIC_SHARED_SHOWDOWN=1`. Cache selector 1 is explicitly
fused-off: the fused path does not fill `cardOff[53]`, so the build validator
rejects cache plus fused rather than trusting runtime metadata.

### 模塊

- `build.rs`: mirrors the CUDA validator and rejects cache/fused conflict.
- `src/lib.rs`: source contract covers the fused-off dependency alongside the
  existing selector and offset checks.
- R3 evidence:
  `data/formal_start208_stage6_cache_bucket_off_20260803_r3/`; both A/B pass
  resource and correctness smoke. Formal start208 production was not run.

## 2026-08-03 Stage6 cache static bucket offsets

### Architecture

The formal driver mirrors the Stage6 compile selector in its runtime
validation and evidence fields. Selector 1 is accepted only when static
card buckets and card prefix are enabled; selector 0 is the default path.

### Modules

- build.rs: emits rerun metadata, cfg, and the numeric compile selector.
- src/lib.rs: fail-close validation and formal report fields.
- Host/source contract test: covers selector matrix, CUDA source needles,
  and the existing offset range proof.
- Fresh evidence: data/formal_start208_stage6_cache_bucket_off_20260803/.
  Baseline and candidate harness SHA/resource fingerprints are in each
  profile directory.
- R2 evidence: data/formal_start208_stage6_cache_bucket_off_20260803_r2/.
  Both selector binaries passed fixed-topology X/Y correctness, finite,
  zero-sum, descriptor, and resource smoke checks; formal start208 production
  was intentionally not run.

## 2026-08-03 Stage5 dynamic shared showdown production isolated GO

### 架構

The formal driver records Stage5 compile/runtime identity, correctness fields,
and the separate user versus physical shared-memory resource values. The
candidate remains a strict opt-in and is compared only through the three
valid isolated pairs.

### 模塊

- Formal preflight/report: validates static/dynamic/total shared bytes and
  driver reserve.
- Formal aggregation: median core 24.155628 -> 23.0828289 s and wall
  29.830695 -> 28.651281 s.
- Evidence: data/formal_start208_stage5_dynamic_shared_20260803/.

## 2026-08-02 Stage5 dynamic shared showdown (build/test only)

### Architecture

The formal driver mirrors the strict dynamic-shared compile capability and
runtime environment, while keeping Stage5 hero=1 and fused=0. Its resource
metadata records expected and actual launch dynamic bytes, static-plus-dynamic
bytes, and the existing grid/active-block fields. The default-off report
remains unchanged in behavior.

### Modules

- `build.rs`: emits cfg and numeric compile metadata with static/prefix
  dependency and no-CUDA fail-close behavior.
- `src/lib.rs`: validates the capability and reports the Stage5 shared-memory
  contract; host tests cover 805/19320, 48 KiB fail-close, layout, and flags.
- Evidence targets: `data/formal_start208_stage5_dynamic_shared_*_20260802/`.

## 2026-08-02 Stage5 P1 dynamic shared preflight/resource correction (build/test only)

### Architecture

Formal preflight obtains actual occupancy/resource values from the CUDA helper
using the constructed game's `sd_cap`; reports no longer equate actual bytes
with an environment-derived contract. Runtime reports separate static,
dynamic, total shared bytes and the actual grid/limit metadata.

### Modules

- `src/lib.rs`: passes `sd_cap`, records actual preflight/resource values, and
  extends the source/host contract checks.
- Evidence target: `data/formal_start208_stage5_dynamic_shared_*_r2/`.

The preflight block follows sampled-game construction and therefore queries
the actual state-derived `sd_cap`.

## 2026-08-03 Stage5 r2 A-B runtime gate stop

### Architecture

The A formal probe completed once with correctness and topology passing. Its
actual helper resource report was static/dynamic/total `8744/0/8744`, which
did not match the locked `9768/0/9768` baseline identity; candidate B was not
run.

### Modules

- `src/lib.rs`: preserved the command, environment, heartbeat, probe, and
  postflight evidence for the stopped A run.
- Evidence: `data/formal_start208_stage5_dynamic_shared_20260802/ab_run1_*`.

## 2026-08-02 Stage4 fused card prefix isolated A/B runtime

### Architecture

The formal driver validated compile/runtime fused metadata, `whole` selector,
start 208/B16/500 iteration inputs, fixed topology, finite/unreachable-zero,
zero-sum, CPU parity, and artifact hashes before reporting timing. Both
profiles passed correctness; the candidate was slower than the isolated
baseline and the Stage3 median.

### Modules

- `src/lib.rs`: formal probe report retains fused compile/runtime fields and
  separates correctness from the existing speed-threshold status.
- Evidence: `data/formal_start208_stage4_fused_card_prefix_20260802/ab_run1-summary.json`.

## 2026-08-02 Stage4 fused card prefix metadata (build/test only)

### Architecture

`build.rs` mirrors the strict fused-card-prefix flag, its static/prefix
dependency, rerun behavior, and compile numeric metadata. The formal driver
checks the compiled selector against runtime environment values and fails
closed on invalid or mismatched opt-in state.

### Modules

- `build.rs`: parses `SLAB_GPU_FUSED_CARD_PREFIX` and emits cfg/env metadata.
- `src/lib.rs`: records compile/runtime fused metadata in formal reports and
  covers default/dependency/invalid cases in host tests.
- Evidence: `data/formal_start208_stage4_fused_card_prefix_20260802/`.

## 2026-08-02 Stage3 runtime attribution phase/whole/hero (three-run GO)

### Architecture

The formal driver ran the phase, global whole, and global hero-query builds
sequentially with compile/runtime selector identity and complete environment
validation. Each run has independent raw probe and postflight evidence.

### Modules

- phase_r2 stores four-wave phase shares and correctness artifacts.
- whole and hero store selector-specific cycles/calls and resource metadata.
- aggregate.md and aggregate.json keep span/f local and mark cross-build
  total-per-call comparisons as proxies.

## 2026-08-02 Stage3 runtime attribution attempt (stopped at phase gate)

### Architecture

The formal runtime driver rejected the phase invocation before GPU or probe
artifact work because the required launch-bound environment was absent from
the actual process.

### Modules

- The preserved phase evidence contains the matched harness identity and the
  fail-close stderr showing the LB2 gate.
- No whole or hero runtime artifacts exist because the sequence stopped.

## 2026-08-02 Stage3 profile attribution fresh build evidence (GPU not run)

### Architecture

The export crate builds three isolated Stage3 release harnesses with the
compile-time static bucket, prefix, hero-bound, phase, and global selector
settings requested by the experiment. Each target has independent identity and
gate evidence; no formal GPU test is included.

### Modules

- src/lib.rs: contains the minimal Stage3 rustfmt correction and selector,
  profile-mode, and hero-bound host matrices.
- data/formal_start208_stage3_*_20260802/: stores command/env, build logs,
  harness fingerprint, test exits, scoped check, related rustfmt, and diff
  evidence.

## 2026-08-02 Stage3 r4 three-run aggregate

### Architecture

Round2 and round3 reuse the locked r4 matched formal harnesses and env, with
fresh artifact prefixes and no retries. The aggregate preserves command/env,
native exit, wall, heartbeat, raw probe, postflight, and manifest evidence for
all six runs.

### Modules

- The aggregate gate requires every run to pass identity, correctness,
  topology/X/raw hash, Y tolerance, and resource checks.
- The existing per-probe `8.8 s` production threshold remains a separate
  diagnostic `NO_GO`; it does not invalidate the isolated comparison.
- Evidence: `data/formal_start208_stage3_hero_bounds_20260802_r4/`.

## 2026-08-02 Stage3 r4 isolated A-B runtime

### Architecture

The formal driver ran the locked A-to-B sequence exactly once per side with
start `208`, B16, records16, iters500, turn, and the fixed topology/reach
settings. Both emitted complete heartbeat, raw, command, environment, exit,
wall, and manifest evidence.

### Modules

- Correctness gates passed for both harnesses: X hashes and topology matched,
  Y was finite with exact unreachable zeros and max absolute error
  `0.00009930133819580078`.
- B core/wall improved `13.4724%` / `10.6149%` versus A; formal speed `NO_GO`
  remains only the existing `8.8 s` threshold.
- Evidence: `data/formal_start208_stage3_hero_bounds_20260802_r4/`.

## 2026-08-02 Stage3 r3 rc995 root correction: empty pair segments

### Architecture

The formal candidate lineage records the shared CUDA validator correction and
keeps the prior r2/r3 runtime evidence immutable. This turn is build/test only;
the r4 candidate is checked with static buckets, prefix, and hero bounds
enabled, with profiles disabled and no GPU run.

### Modules

- The existing formal harness and targeted host checks provide the r4 identity,
  native-CUDA, resource, dependency, empty-contract, and diff evidence.
- Evidence: `data/formal_start208_stage3_hero_bounds_candidate_20260802_r4/`.
- The fresh harness SHA is
  `56003CE2287318ECE1BFBB528A5405E4E381825B7DE25AAB2F7E721CC8AEA301`;
  release build and the static hero-bounds dependency matrix passed, with no
  GPU runtime.

## 2026-08-02 Stage3 isolated hero bounds A-B run1

### Architecture

The locked runtime sequence used the fresh Stage2 `1/1/0` harness as A and the
hero-bounds `1/1/1` harness as B. A completed the matched formal probe with
correctness and resource gates. B reached heartbeat stage A but produced no
solve report; the runner stopped without a retry, so no candidate correctness
or speed claim is recorded.

### Modules

- The matched formal driver emitted per-side command/env/stdout/stderr,
  heartbeat, raw artifact, exit, wall, and postflight evidence.
- `ab_run1-summary.md` and `ab_run1-gate-check.json` are the correction-safe
  summary and gate record under the Stage3 r2 evidence directory.

## 2026-08-02 Stage3 r3 isolated A-B runtime

### Architecture

The formal matched-probe ran the Stage2 `1/1/0` baseline and corrected r3
`1/1/1` candidate exactly once. The candidate passed preflight identity and
topology setup, then failed closed with `rc=995` before producing a solve
report. Candidate correctness and hero speedup are intentionally unreported.

### Modules

- Per-side command/env/stdout/stderr, native exit, wall, heartbeat, and raw
  artifact state are under `data/formal_start208_stage3_hero_bounds_20260802_r3/`.
- `ab_run1-gate-summary.md` contains the correction-safe A comparison and the
  B stop reason.

## 2026-08-02 Stage3 incident correction: final bucket boundary

### Architecture

The nn-export formal build keeps the original r2 failed candidate evidence
immutable and points to a fresh r3 candidate build after the shared CUDA init
validator was corrected. Runtime is intentionally not part of this evidence.

### Modules

- The formal harness identity/fingerprint and non-GPU checks are recorded under
  `data/formal_start208_stage3_hero_bounds_candidate_20260802_r3/`.
- The incident lineage records the original r2 candidate SHA and heartbeat
  without copying over or rewriting its artifacts.

## 2026-08-02 Stage3 static hero bounds (GPU not run)

### Architecture

The nn-export build script mirrors the strict static bucket/prefix/hero flag
matrix and emits the compiled hero metadata. The formal driver validates the
compiled cfg/env identity and dependencies before any runtime path. Serialized
timing metadata records `hero_bounds_len` as L0/L1 and separate host/device
byte counts, so future formal reports can prove the upload contract without
trusting a runtime-only opt-in.

The isolated-A baseline is a fresh Stage2 `1/1/0` build. The former `0/0/0`
build remains an overall baseline only; it is not used for Stage3 isolation.

### Modules

- `build.rs`: rerun-if-env, strict values, dependency gate, and compile cfg/env.
- `src/lib.rs`: formal runtime fail-close, report metadata, and dependency
  matrix test.
- Evidence: `data/formal_start208_stage3_hero_bounds_20260802/` contains the
  original gate set; r2 review-correction evidence is in
  `data/formal_start208_stage3_hero_bounds_20260802_r2/`, including fresh
  baseline/candidate identity, memory bytes, targeted tests, and invalid/
  dependency/no-CUDA gates. No GPU runtime was run.

## 2026-08-02 Stage2 global component selector (GPU not run)

### Architecture

The formal driver embeds the compiled global component selector name and
numeric code from `build.rs`. It validates the compiled identity against the
runtime selector and requires global profiling for non-whole selectors before
the formal path proceeds. JSON and report metadata expose both identities and
retain the legacy global timing field names with selected-component semantics;
cross-selector totals, spans, and factors are not additive.

### Modules

- `build.rs`: strict selector matrix, rerun-if-env, Rust compile metadata, and
  global-profile dependency gate.
- `src/lib.rs`: compile/runtime selector validation, selector-labelled profile
  JSON/report metadata, and host matrix test.
- Evidence: four fresh release `--no-run` harness fingerprints under
  `data/formal_start208_stage2_global_component_{whole,overall_prefix,card_prep,hero_query}_20260802/`;
  rejection logs under `data/stage2_global_component_build_gates_20260802/`.

### 2026-08-02 Stage2 global component selector runtime

#### Architecture

The formal matched-probe harness ran the four compile-matching selectors once
in strict sequence. Each report carried selector name/code, four waves,
140/140 block and buffer counts, 118272 calls per wave, correctness gates, and
resource identity. The aggregate keeps total/call comparable while treating
span and `f` as selector-local; the component-sum residual is labelled a
cross-run proxy.

#### Modules

- Per-selector directories contain `command.cmd`, `env.txt`, preflight and
  postflight snapshots, stdout/stderr, exit/wall files, and raw `probe.*`.
- `gate-check.json` records all identity/correctness/resource decisions;
  `aggregate-metrics.json` and `aggregate-summary.md` contain the formulas and
  residual correction-safe summary.
- Evidence root: `data/formal_start208_stage2_global_component_20260802/`.

### 2026-08-02 Stage2 global attribution runtime

#### Architecture

The fresh Stage2 global-attribution harness reused the existing formal
matched-probe driver with static card buckets and card-bucket prefix enabled,
global showdown profiling enabled, wave phase profiling disabled, and CUDA
event mode on. It captured waves `223..226` with four records and preserved the
existing A-E closure, X/Y correctness, topology, resource, and PROBE_ONLY
contracts. No solver algorithm, ABI, host metadata, or training artifact path
was changed.

#### Modules

- `runtime-command.txt` and `runtime-env.txt`: the single exact executable
  invocation and locked runtime environment.
- `probe.probe.json`, `probe.heartbeat.jsonl`, `probe.bin`, and `probe.log`:
  raw closure, event, correctness, topology, resource, timing, and artifact
  identity evidence.
- `runtime-raw-summary.json`: correction-safe raw fields plus the explicit
  `SUM(total)/SUM(span)`, `SUM(total)/(140*SUM(span))`, and `1/(1-f)` formulas.
- `runtime-correction-safe-summary.md`: separated global block-time proxy and
  terminal proxy comparison; raw per-wave instrument ratios are diagnostic
  only. The formal result is `NO_GO` only because existing production speed
  thresholds were not met.

### 2026-08-02 Stage2 sequential A/B rounds 2 and 3

#### Architecture

The existing formal matched-probe harness was run exactly once for each side
in two additional rounds. Round2 was candidate then baseline; round3 was
baseline then candidate. The three-run median aggregate is recorded without
changing the driver, probe schema, or correctness policy.

#### Modules

- `data/formal_start208_stage2_prefix_20260802/ab_run2_baseline/` and
  `ab_run2_candidate/`: round2 command, environment, logs, timing, postflight,
  and raw probe artifacts.
- `data/formal_start208_stage2_prefix_20260802/ab_run3_baseline/` and
  `ab_run3_candidate/`: round3 command, environment, logs, timing, postflight,
  and raw probe artifacts.
- `data/formal_start208_stage2_prefix_20260802/ab_run2-run3-summary.md` and
  `ab_aggregate-summary.md`: pair, median, aggregate, spread, and gate results.

### 2026-08-02 Stage2 phase attribution runtime

#### Architecture

The fresh phase-profile harness used the existing formal matched-probe driver
with event skip `223` and count `4`. It captured phase records for waves
`223..226` without changing the driver, probe schema, or correctness policy.

#### Modules

- `data/formal_start208_stage2_phase_attribution_20260802/runtime-command.txt`
  and `runtime-env.txt`: exact one-pass command and environment.
- `probe.probe.json` and `probe.heartbeat.jsonl`: phase records, closure,
  correctness, hash, topology, and resource evidence.
- `phase-attribution-summary.md` and `phase-attribution-metrics.json`: the
  independently recomputed weighted mean/min/max and explicitly labelled
  absolute-time proxies.

### 2026-08-02 Stage2 sequential A/B run1

#### Architecture

The existing `tests::gpu_v2_formal_driver_matched_probe16` harness ran the
baseline once and the Stage2 candidate once in sequence. It preserved the
formal start `208`, turn/chart/reach configuration, fixed topology, and
correctness gates, while each run wrote an isolated `probe` artifact prefix.

#### Modules

- `src/lib.rs`: formal probe validation and JSON timing/correctness report.
- `data/formal_start208_stage2_prefix_20260802/ab_run1_baseline/` and
  `ab_run1_candidate/`: command, environment, stdout/stderr, exit, wall, and
  raw artifacts for the two non-rerun runs.
- Summary: `data/formal_start208_stage2_prefix_20260802/ab_run1-summary.md`.

> **2026-07-22 M-B2b PASS**: formal dual-shard Turn-Net training completed (`1,000,000` records, batch `512`, `200` epochs, `74m25s`, exact-val relative RMSE `0.08127224`). PT/ONNX Runtime acceptance passed; fixed-sample ONNX/PT max abs diff `2.6426e-08`; `test_train_cfvnet.py` `4/4` PASS. Outputs: `data/cfvnet_turn.pt`, `data/cfvnet_turn.onnx`. Next: **M-B2c DDLS Turn-Splice integration**.
> **2026-07-23 v2 GPU fixed-topology microbatch path**: GPU turn batches now use `forward_sparse_fractional_weights_v2_orbit` when `SLAB_REACH_MODE=forward_sparse_fractional_v2_orbit`; each batch keeps one shared board/private-card topology, while slots differ only in deterministic orbit-invariant fractional weights. Strategy blobs still return to CPU for true-weight `set_initial_weights`, zero-reach masking, and the `1e-5` zero-sum label gate. No CUDA ABI or scalar divisor change.
> Microbenchmark diagnostic only (RTX 5070 Ti, 2,000 iterations, 16 records/B): latest steady B1/B2/B4/B8/B16 = `0.601234/0.483727/0.418606/0.383748/0.367654 sec/record`, or `7.657x/9.517x/10.998x/11.997x/12.522x` versus an external hard-coded CPU v2 reference. The timer includes upload/download and CPU extraction, but starts from prebuilt sampler/topology/game state; it is not a production speedup and does not clear the production timing gate. GPU peak memory was not measured reliably. Scratch artifacts: `data/scratch_v2_fixed_gpu_microbench_20260723.{json,log}`.
> **2026-07-23 paired canary NO-GO**: 256 records / 16 B16 batches completed all correctness gates, with 16 distinct topology hashes and 256 bitwise-unique X. OOP bands low/mid/high=`98/96/62`, IP=`102/109/45`; fractional=`256/256` per player; zero-sum max=`7.0231058e-8`; CPU/GPU X bit-exact; paired Y max=`7.6331198e-5`. Full GPU end-to-end (sampler through write/finalize)=`208.492725s`=`0.814425s/record`; same 16-record independent CPU paired timing=`29.822150s`=`1.863884s/record`; matched=`2.288590x`, below the required `8x`, so manifest status is `NO_GO` and no scale-up is allowed. Artifacts: `data/turn_train_forward_v2_gpu_canary256.{bin,json,log}`.

## 2026-08-03 Record192 state probe r6 identity ready

### Architecture

The temporary host-side state probe is compiled only after the plain Stage9
candidate identity matches. Both fresh builds embed the locked cubin, and the
test remains unexecuted for the next instruction.

### Modules

- `src/lib.rs`: temporary probe hunk retained; production exporter behavior,
  gates, tolerance, FFI, and ABI are unchanged.
- Status: **RECORD192_STATE_PROBE_PRE_RUN_IDENTITY_READY**.
- Evidence: `../../data/formal_record192_state_probe_r6_identity/identity-summary.md`.

## 2026-08-03 Record192 per-iteration entry-path state-divergence diagnostic

### Architecture

The temporary host test reused the existing formal record192 construction,
GPU upload, iteration, strategy/regret download, and scratch helpers. Its
entry path was `GpuRiverSolver::run_iteration`; formal256 uses
`solve_gpu_weight_batch_blobs -> run_persistent_wave`. It was removed after
one exit-0 run; no exporter production path or tolerance changed.

### Modules

- `src/lib.rs`: temporary state-probe test was removed; source scan confirms
  no probe symbol remains. The first mapped strategy divergence was checkpoint
  2, flat index 1241 (node 0, owner 0, action 1, hand 426).
- Status: **PER_ITERATION_ENTRY_PATH_STATE_DIVERGENCE_DIAGNOSTIC**; diagnostic
  result only, not formal batch parity. The r6 checkpoint-8 full-vector
  diagnostic `y_max_abs` was `0.00010634759382810444`; complete `root_y`
  arrays were not retained, so no max index can be independently recomputed.
  The canonical formal record192 gate remains **NO-GO** at
  `0.0020538307726383209`, flat2178/IP canonical hand852.
- Record192 dynamic shared is `19200 B = 24*800`; old `19320 B` is superseded
  audit lineage, corrected in
  `../../data/formal_record192_state_probe_r6_20260803/dynamic-shared-correction.json`.
- Evidence: `../../data/formal_record192_state_probe_r6_20260803/aggregate-summary.md`.

## 2026-08-03 Record192 internal-state probe NO-GO

### Architecture

The temporary exporter-side probe reused the existing formal tree sampler,
CPU reference extraction, GPU solver/upload, state download, and scratch APIs.
It did not reach solver construction because resource preflight observed
`140 regs/1 block-SM/grid70` against the required `<=128 regs/2 blocks-SM/grid140`.

### Modules

- `src/lib.rs`: temporary test hunk removed; no production exporter behavior,
  gate, tolerance, FFI, or ABI changed.
- Status: **RECORD192_STATE_PROBE_NO_GO**; checkpoint comparisons and first
  divergence are unavailable because no kernel launched.
- Evidence: `../../data/formal_record192_state_divergence_probe_20260803/gate-summary.md`.

## 2026-08-03 Stage9 formal parity root probe NO-GO

### Architecture

The existing `gpu_v2_formal_driver_matched_probe16` helper ran four isolated
records-16 probes at starts 96 and 192. CPU replay used the existing R2 census
and record192 cross-iteration helper; no exporter code or tolerance changed.

### Modules

- `src/lib.rs`: no source change. A SHA
  `432D05F3116B53B3B787A73CD2398BE003A87522E1DC8B914F0FECBDF797D8BF`; B SHA
  `4F6E337ED5FD78ABD215F008D2B7D2F0C62CA292E814688612B90D43AF86CF2B`.
- X/Y were A/B bit-exact and CPU repeats were bit-exact; GPU-to-CPU Y stayed
  above `2e-4` at records 96 and 192. Latest status is **PARITY_PROBE_NO_GO**,
  not an NA3-specific regression.
- Evidence:
  `../../data/formal_stage9_parity_root_probe_20260803/aggregate-summary.md`.

## 架構

### Targeted reach sampler (2026-07-22)

`SLAB_REACH_MODE` is one opt-in switch. The default `initial_weights_v1` path is unchanged; the only valid opt-in is `forward_sparse_fractional_v2_orbit`, which applies deterministic orbit-invariant reach weights after the seeded indistinguishable game is built and before solve. CPU and GPU export paths reuse the same sampler semantics. Manifest and resume progress record and validate mode/version. Extract, label, and formal shard paths are unchanged.

Manifest validity: complete exports carry `status=VALID`; older manifests without status remain readable, while `INVALID_DO_NOT_TRAIN` and other non-VALID statuses are rejected by the training loader.

## 模塊

`forward_sparse_fractional_weights_v2_orbit` and `apply_forward_sparse_fractional_v2_orbit` build transitive active suit-orbit components first, choose components using expanded hand-count bands 1..15, 16..100, and 101..min(500,n), assign one weight per component, prune whole components with zero compatible opponent mass, and deterministically retry. `SlabGame::set_initial_weights` rejects non-orbit weights; `validate_zero_sum_target` is a release hard gate at `1e-5`. The retained `forward_sparse_fractional_v1` shard is marked `INVALID_DO_NOT_TRAIN`.
Component selection skips additions above `hi`; post-prune counts below `lo` retry, so every emitted record satisfies its sampled band without overshoot.

**Phase 2 exact turn 資料流**:`SLAB_EXPORT_STREET=turn` + `spots` + `charts.json` → `sample_turn_game_seeded_indist` 以 per-index SplitMix64 抽 4 張不重複 board、`river=None` 與兩個 in-dist range → `BoardState::Turn` 精確 `solve_for_export` → 既有 `extract_training_pair` 自動輸出 `Street::Turn` PBS 與 `expected_value_per_hand÷pot` 標籤 → 同一 `.bin/.json` schema。E0b 已證 river-net bootstrap 跨 spot 不可靠，turn 路徑刻意拒絕 random-range。Q6 已定案：正式批次固定部署對齊 `50%, a`、無 donk、pot=`100`、stack=`900` 雙尺寸樹。

**多日續跑**:`SLAB_EXPORT_RESUME=1` 為批量匯出建立 `<prefix>.progress.json`；每 256 筆先同步資料、再寫入 checkpoint（street、iters、spots、seed、VARSPR、charts、已寫入筆數、下一 index），並保留可回退 `.bak`。恢復時只接受完全相同的設定，且會截去未 checkpoint 尾段；若索引預算內未湊滿目標樣本數會保留 checkpoint 並失敗，絕不把部分資料當完成集；成功完成後才清理 sidecar。

**職責**:Tier B(DDLS + CFVnet)的離線資料產線 —— 把一個 solved subgame 的 root,轉成一筆 `(X=PBS, Y=雙方 root CFV)` 訓練樣本,並以**自描述 flat 二進位 + JSON manifest** 落盤供 PyTorch/numpy 讀取。Rust 核心不含 PyTorch 訓練與 ONNX 推論後端(`ort` 仍在 slab-nn feature)；同 crate 的 `python/` 提供離線訓練／匯出輔助；多 spot 取樣分佈仍是研究決策。

**GPU weight-batch 匯出(2026-07-23，opt-in)**:GPU build 設 `SLAB_EXPORT_GPU_BATCH=N` 時，turn exporter 以一個 batch 的第一個 index 取共同 board，先以本 batch charts 的聯集建立 shared private-card universe；GPU 解算時每個 slot 只替換 deterministic v2 orbit-invariant fractional weights，拓樸、terminal table 與 scalar normalizer 仍共用。strategy blob 下載後回 CPU，以該 slot 真實權重 `set_initial_weights` 重算有效組合數與 root CFV，zero-reach 的 Y 遮為 0，並通過 zero-sum gate。legacy/exact reach 仍沿用原 per-slot charts 權重。

**GPU batch 效能裁決**:舊 Q6/固定 topology microbench 的 `5.573/5.459/5.475 sec/record` 僅是**預建 sampler/topology/game 的 solve-loop 對外部硬編 CPU 參考**；其 timer 實際包含 upload/download 與 CPU label extraction，但不包含 sampler、range union、game/topology build，且 CPU baseline 非同界定、不可比，故不得宣稱 production speedup 或 clears production timing gate。production 判定只能使用獨立 canary 的 matched end-to-end artifact；不同 topology 的 batch-local 聯集仍須按實測成本評估。

**續跑擴充**:checkpoint 現額外保存 gpu_batch；缺少此欄的既有 progress-v1 檔預設為 0，仍可安全恢復 CPU 批次。GPU batch 與非 batch 或不同 N 之間一律拒絕混接。

**設計要點(對齊設計書 draft-0.5 的兩個 grounding 結論)**:
- **gate C(訓練標籤來源)**:標籤取自子博弈 **root**;`expected_value_per_hand`(`slab-cfr/solver.rs:2038`)回傳的就是 root 的 **raw per-hand CFV**(籌碼、無偏置、E2 oracle 驗到 6 位小數)→ **直接當 Y、無需 de-bias wrapper**。`expected_values_detail`(`:2142`,含 `pot/2+node_amount+bias+reweight`)是 study UI 顯示用,**禁止**當訓練標籤(M2 量綱坑)。
- **索引對齊(private_cards ↔ 1326 canonical)**:`expected_value_per_hand` / `initial_weights` 皆以 **private_cards 順序**(`num_hands`,board 篩過)定址;PBS reach 與 NN 輸出皆為 **1326 canonical 佈局**。以 [`slab_core::combo_index`] 把兩者 scatter 到 1326(board 阻擋的 combo 自然留 0)。
- **Y 正規化用真除法**:`Y = expected_value_per_hand ÷ starting_pot`(非乘倒數)→ 與 go/no-go 的「RMSE ≤ 0.5% pot」逐位元同單位(`scatter_div`)。
- **落盤免 HDF5**:守最小依賴紀律 → 自有 flat LE-f32 `.bin` + serde JSON manifest,避開 `hdf5` crate 的 libhdf5 系統依賴(Windows 痛點);numpy/torch `np.fromfile('<f4').reshape(-1, RECORD_FLOATS)` 即讀。

**資料流**:
```
canonical river spot → SlabGame::new → solve(iters)
   ├─ X: initial_weights/board/pot/stack → scatter→1326 + pbs_features → x[2920]
   └─ Y: expected_value_per_hand(0/1) ÷pot → scatter→1326 → y_oop[1326] / y_ip[1326]
        → append_pair（flat LE-f32, x++y_oop++y_ip = RECORD_FLOATS）→ <prefix>.bin
        → write_manifest_file（Manifest serde JSON）        → <prefix>.json
```

**訓練匯出一致性**:`python/train_cfvnet.py` 以 validation relative RMSE 挑選並保存最佳 `.pt`；完成所有 epoch 後，匯出 ONNX 前會回載該 checkpoint。故 `<out>.pt`、`<out>.onnx` 與腳本末端的 ONNX-vs-PyTorch 比對，皆代表同一個最佳 validation 模型。

**Turn-Net 多 shard 訓練資料流(2026-07-22)**:`--data <cpu-exact> <gpu-f32-250>` → `ShardedMemmap` 唯讀映射各 bin，以 cumulative offsets 把 shard-local row 映成 global index；`read_rows` 用 `searchsorted` 一次分流整個 batch，各 shard 依 local index 排序讀 memmap 後再還原原 batch 位置，不做全量 concatenate 且保留 out-of-core I/O 局部性。多 shard 會比對 schema/dtype/endian/dimensions/record/layout/pot normalization/reach，且要求 `--val-data` 為 `--data` 之一。`--limit` 用 shard 樣本數的確定性 largest-remainder 比例分配；validation 僅從指定 exact shard 抽取、從 train 排除，其他 shards 全進 train。mixed-train 統計仍用來標準化，但 Turn-Net gate 的 relative RMSE 分母只來自 exact validation labels。checkpoint 新增 prefix 清單、val prefix、各 manifest 摘要與 split/stats；不新增 training resume，ONNX `2920→2652` 契約不變。

**Turn label QA/smoke**:正式 shards 為 CPU 2,000-iteration `79,726` 筆加 GPU f32/250 `920,274` 筆，共 `1,000,000` 筆。全量 QA 的 schema/record、NaN/Inf、board/street/position one-hot、reach/label mask 皆 PASS；GPU shard 內 16 組整筆重複、跨 shard 6 組同 X/不同 Y，共 `2.2e-5`，不做 duplicate grouping。`--limit 16384` smoke 配額 CPU/GPU=`1306/15078`、train/exact-val=`16254/130`，2 epochs/128 steps 的 train MSE `0.787173→0.747057`、exact-val rel-RMSE `0.9591→0.9557`，checkpoint 與 ONNX 回載 finite，ONNX-vs-PyTorch=`1.05e-09`。這只驗資料流與產物，未通過 M-B2b `≤0.15` 正式 gate。

**Phase 1c'/1d' 控制實驗**:首輪 A/B/C/D 真 history 資料集共 `152,400` 筆（B 盤面群 `30,528` 筆，`20.03%`）在 200 epoch、GPU 常駐資料、AMP 下訓練為 `data/cfvnet_p1c_truehistory.{pt,onnx}`；最佳 validation relative RMSE=`0.0397`，ONNX-vs-PyTorch 最大差=`7.17e-08`，但固定策略 spot B S1=`0.3345` 未過 `<0.3`。將它與 `river_train_spotb` 的 `155,760` 筆完整 record 串流混合後，資料集為 `river_train_p1c_bweighted` 的 `308,160` 筆（B=`186,288`，`60.45%`）；維持 schema、模型、epoch、batch、GPU 常駐與 AMP，輸出 `data/cfvnet_p1c_bweighted.{pt,onnx}`，最佳 val=`0.0316`、ONNX-vs-best-PyTorch=`6.52e-08`、固定策略 S1=`0.0872`，證實只提高 B 權重即可通過 Phase 1 v2 出口。

---

## 模塊(`crates/slab-nn-export/src/`)

**Phase 2 新增模塊責任(2026-07-15)**:`lib.rs` 的 `sample_turn_game_indist` / `sample_turn_game_seeded_indist` 只接受 charts in-dist range，抽 4 張 board 並保持 `river=None`；共用 `sample_distinct_board` 供 4/5 張 card 取樣而不改 river RNG 順序。`main.rs` 以 `SLAB_EXPORT_STREET=turn` 選擇 `BoardState::Turn`，強制要求 `spots + charts.json`，沿用 exact `solve_for_export` 與既有 record schema；`SLAB_EXPORT_RESUME=1` 以確定性 `next_index` checkpoint 支援多日續跑，會拒絕參數不一致並截除未 checkpoint 尾段。checkpoint 現也驗證 GPU_BATCH，舊檔缺欄預設 off；常規測試現為 library 13 項加 CLI 3 項，另有 2 個 CUDA ignored gate（batch-vs-single label、同 topology Q6 B1/B2/B4 throughput）。

**GPU batch 模塊責任(2026-07-23)**:`lib.rs` 的 `sample_turn_gpu_weight_batch_seeded_indist` 建立 shared board/universe；`sample_turn_gpu_weight_batch_seeded_indist_retry` 對 underfilled sampler 結果以 deterministic candidate index refill，只有完整 requested slots 才交給 solver，達 retry 上限明確失敗。`forward_sparse_fractional_weights_v2_orbit` 為每 slot 產生 deterministic orbit weights，`solve_gpu_weight_batch_for_export` 下載 strategy 後回 CPU 重設權重、遮罩 zero-reach 並執行 zero-sum gate；`main.rs` 以 accepted candidate index 推進，legacy/exact 分支仍相容。新增 underfill regression、v2 orbit contract、GPU/CPU label gate 與 scratch-only 256-record paired canary；canary correctness PASS 但 matched end-to-end `2.288590x` NO-GO，不改 scalar divisor 或 CUDA ABI。

**Python 多 shard 模塊責任(2026-07-22)**:`read_manifest`/`open_memmap` 負責單 shard 契約與檔案對齊；`ShardedMemmap` 負責跨 shard global index、per-shard sorted gather、batch 順序還原與 checkpoint 摘要；`proportional_counts` 負責多 shard limit 配額；`split_train_val` 負責 exact shard-only validation 與 train 排除；`streaming_label_stats` 與訓練/驗證 batch 共用同一 global index 空間。`test_train_cfvnet.py` 是唯一 Python 契約測試，以 tempdir 小 bin 驗證邊界映射、val 隔離、比例 limit、manifest mismatch 與單 shard 相容。

| 檔案 | 公開 API | 說明 |
|------|---------|------|
| **lib.rs** | `TrainingPair{x,y_oop,y_ip}`、`extract_training_pair(&mut SlabGame)->TrainingPair`、`append_pair<W:Write>`、`Manifest`(serde)+ `Manifest::new`、`write_manifest_file`、`RECORD_FLOATS`;**取樣器**:`SplitMix64`、`sample_range`、`sample_river_game`、`sample_river_game_seeded`(per-index 決定性、rayon 平行用)、`solve_for_export`(CPU `solve` / `gpu` feature `solve_gpu_blob`+`load_strategy_blob`)、`sample_turn_gpu_weight_batch_seeded_indist`+`solve_gpu_weight_batch_for_export`(共同私牌宇宙的 per-slot root reach batch) | 可測試核心。`extract_training_pair`:phase 1 不可變讀 → X(`pbs_features`),phase 2 `&mut` 讀 → Y(`expected_value_per_hand`,`save=false` 不改解狀態);street/board 由 `card_config` 自適應 flop/turn/river。**取樣器(DeepStack 式隨機子博弈)**:`SplitMix64`(自帶 PRNG、無依賴、seed 可重現)+ `sample_range`(隨機 keep_prob+權重)+ `sample_river_game`(隨機 5 牌 board + 2 range,衝突回 None);**GPU batch** 固定同一 public board、只將本 batch 2N 個 chart range 聯集成共同私牌宇宙，再以每 slot 0/nonzero root reach 還原真實 closed range；只接受不破壞共同 suit-isomorphism / chance assignment 的組合，strategy blob 回 CPU 後重設真實權重算 CFV。含 **13 常規測試**(含 batch-local universe 與 closed-range/zero-weight envelope 等價)與 **1 個 CUDA ignored batch gate**(批次標籤逐位比對單筆)。 |
| **main.rs** | `bin: slab-nn-export <out_prefix> [iters] [spots] [seed]` | CLI 驅動。**省略 `spots`** → 單一 canonical **E2 river spot**(flop Td9d6h / turn Qc / river 2c,與 slab-cfr e2_river / oracle gate 同盤)。**`spots`≥1** → 預設 **rayon 跨 spot 平行** river 取樣；`SLAB_EXPORT_STREET=turn` 則強制 in-dist exact turn 取樣。`SLAB_EXPORT_RESUME=1` 每 256 筆同步 `.bin` 與 checkpoint，使用 `records_written + next_index` 在中斷後確定性續跑。`gpu` feature 時 solve 走 GPU(`solve_for_export`)；`SLAB_EXPORT_GPU_BATCH=N`(N≥2) 只允許 turn + spots + charts JSON + `SLAB_VARSPR=0`，並寫入 checkpoint 的 `gpu_batch` 以避免錯誤續跑。CUDA ignored `gpu_same_topology_q6_batch_throughput_probe` 以正式 Q6 量 B1/B2/B4 的純 batch scaling。寫 `<prefix>.bin`+`<prefix>.json`,印進度/維度/落盤路徑。 |

**常數**:`RECORD_FLOATS = PBS_INPUT_DIM + 2·NUM_COMBOS = 2920 + 2·1326 = 5572`(編譯期 assert 自證)。每筆 `.bin` = `5572 × 4 = 22288` bytes。

### `python/`(訓練骨架,非 Rust;不入 cargo build)
| 檔案 | 說明 |
|------|------|
| **python/train_cfvnet.py** | PyTorch 訓練 + ONNX 匯出**骨架**(讀 `.bin`/`.json` → 訓練 river CFVnet → `<out>.pt`/`.onnx`)。MLP(LayerNorm+GELU);**de-standardization bake 進模型** → ONNX 直接輸出 CFV 尺度(`cfv[:1326]`=Y_oop、`[1326:]`=Y_ip);印**相對 RMSE**(÷標籤 std,訓練進度信號);含可選 `zero_sum_project`(§3.1.4 均勻純量,預設不啟用)。每次 validation 改善保存最佳 `.pt`，**ONNX 匯出前回載它**，使 `.pt`／`.onnx` 和 ONNX-vs-PyTorch check 同版。**memmap 串流**(`np.memmap` 惰性映射 + 標準化統計分塊串流 float64 + 每 batch 按需 gather + index split 不複製)→ 支援 **>RAM 資料集**(1M=22GB 不 OOM)。**P1c'/1d' 實跑**:首輪 152,400 筆/200 epoch/GPU 常駐/AMP 為 val=`0.0397`、S1=`0.3345`；B 加權 308,160 筆（B=60.45%）同設定為 val=`0.0316`、ONNX-vs-best-PyTorch=`6.52e-08`、S1=`0.0872`，Phase 1 v2 出口 PASS。**既有實跑(RTX 5070 Ti/CUDA 12.8/torch 2.8)**:10k→val 相對 RMSE 1.0(均值預測器)、300k/25ep→0.85、**1M/200ep→0.68(random-range)/0.107(in-dist)**(`data/cfvnet_1m{,_indist}.{pt,onnx}`;ONNX-vs-PyTorch 2e-07,每-epoch ~14s 為 I/O+gather 受限非 GPU 算力 → 加速槓桿:大 batch / pinned-prefetch)。**go/no-go 看 Rust 端 TB-2 exploitability,非此 RMSE**。跑需 `pip install torch numpy onnx onnxruntime`。**cp950 修正(2026-06-17)**:腳本頂強制 `sys.stdout/stderr.reconfigure(utf-8)` —— Windows console 預設 cp950 → 中文輸出亂碼 + 訓練末行 `'«'` print `UnicodeEncodeError` 致 exit 1(模型其實已落地、純 cosmetic;根治後可重跑)。 **2026-07-22 多 shard**:`--data` 接單／多 prefix；`ShardedMemmap` 不合併 bins，多 shard 以 `--val-data` 指定 exact validation、比例 `--limit` 覆蓋各 shard，checkpoint 保存 provenance；單 shard舊 split 與 ONNX 契約不變，無 training resume。 |
| **python/test_train_cfvnet.py** | 標準庫 `unittest` + tempdir 契約測試；直接執行 `python crates/slab-nn-export/python/test_train_cfvnet.py`。 |

> 變更同步:本檔在 slab-nn-export 公開 API 異動時更新;對應 changelog 見 [README.md](../../README.md)。多 spot 取樣器 + PyTorch 訓練骨架**皆已建**。**go/no-go 裁決(2026-06-16)= exploitability-based(TB-2,非裸 RMSE)**。**剩餘下一步**:① ✅ `train_cfvnet.py` 已實跑(1M→val 相對 RMSE 0.68;`cfvnet_1m.onnx` 已出)、② ✅ `slab-nn` `ort` 推論後端(`inference` feature)已建;③ **§M10 PBS reach 語意定案(range belief vs ÷44 cfreach)→ 完整 `ddls_recursive` 整合(reach 逐層傳播 + DCFR+ 自我遞迴 + 接 net)→ 把 `cfvnet_1m.onnx` 推論接回 river DDLS 量 TB-2 可剝削度的 go/no-go**(主關卡);(資料分佈擴充 pot/stack/bet/turn/flop + 訓練加速槓桿〔大 batch / pinned-prefetch DataLoader〕為平行可調項)。
## Architecture

### Cursor96 formal root-cause probe (2026-07-29)

The audit-only formal driver accepts a bounded `SLAB_GPU_FORMAL_PROBE_START_INDEX` so the original deterministic schedule can be recaptured at global cursor96 without changing production sampling. Its A-E heartbeat is append-and-flush: CPU parity and validation failures become explicit `NO_GO` fields while D/E still write `PROBE_ONLY` evidence. Reachable-only CPU/GPU parity records X bit identity, RMSE, relative RMSE, p50/p95/max absolute delta with channel/index/value, and finite/unreachable/aggregate zero-sum checks; workload metadata also records cursor mapping, exact board card indices, chart/board/topology hashes, union/reference equality, action count, SD-cap, and per-player fractional reach. After a reproduced over-threshold delta, an explicit opt-in diagnostic records same-topology/input CPU/GPU rows at 500/1000/2000 and deterministic 500 repeats without changing formal settings. The CUDA test is ignored by default and must be explicitly invoked with `--ignored`.

The Python trainer remains an out-of-core memmap pipeline. Optional `--init` loads the prior model state and normalization buffers before batch training; no optimizer state is restored. The checkpoint schema is checked against the selected data manifest.

## Modules

- `src/lib.rs` formal probe: bounded cursor capture, flushed partial failure evidence, and unchanged `2e-4` parity/fidelity gates.

- Stage1 static-bucket A/B evidence (2026-08-02): the formal driver ran fresh baseline/candidate harnesses once at start208, records/batch `16`, and iterations `500`. Correctness passed, but the static-bucket candidate regressed `6.1802%` in production core and `4.1211%` in harness wall. The result is `NO_GO` for speed; artifacts are under `data/stage1_static_card_buckets_20260730/ab_run1-summary.md`.

- `python/train_cfvnet.py`: `load_init_checkpoint` validates checkpoint metadata, `init_architecture` applies checkpoint-first width/depth, and the training loop records init provenance.
- `python/test_train_cfvnet.py`: CPU unit tests cover init weights/stats, architecture precedence, malformed input, reachable masks/denominators, metric selection, metadata, and forward parity.
## Init review contract

`--init` loads with PyTorch `weights_only=True`. `effective_architecture` is authoritative for chained checkpoints; old checkpoints fall back to `args`. The init model buffers provide training normalization, while current shard rows provide train/validation metric standard deviations. Schema compatibility excludes `reach` from rejection and records source/target reach semantics for forward-fractional fine-tuning.

### Masked fine-tune acceptance (2026-07-22)

The target-v2 900/100 probe completed with best reachable relative RMSE `1.0015` at epoch 1 versus baseline `0.9996`; old formal exact 7,972-row relative RMSE regressed from dense/reachable `0.0813/0.0623` to `4.5200/2.9128`. The implementation and export gates pass, but the masked checkpoint is not adopted. Independent retry logs are under `data/cfvnet_turn_forward_v2_masked_ft20_logs/`.

### Reachable loss and current renormalization (2026-07-22)

#### 架構

The trainer keeps the existing dense path as the default. `--loss-mode reachable` maps `x[0:1326]` and `x[1326:2652]` to the OOP/IP output mask, computes squared error as active-label sum divided by active count, and reports both dense and reachable validation metrics. `--renorm-init-current` recomputes current training normalization from active labels in reachable mode: active channels use their current mean/std with only a `1e-8` epsilon floor, while inactive channels retain the init checkpoint mean/std fallback. A zero active-label population fails explicitly; partial inactive channels are valid. The final-head reparameterization preserves de-standardized CFV forward values before the optimizer step. Best-checkpoint selection is dense relative RMSE in dense mode and reachable relative RMSE in reachable mode.

#### 模塊

- `reachable_output_mask`, `masked_mse_sum_count`, and `summarize_validation_metrics` define mask, denominator, and metric contracts; empty reachable populations fail explicitly.
- `streaming_reachable_label_stats` computes per-channel active-label statistics out of core; inactive channels retain the supplied fallback mean/std, while active channels use current statistics with epsilon-only std protection. Metadata records active label count, active/inactive channel counts, fallback semantics, and epsilon-floor settings.
- `renormalize_init_model` updates the final `head` weight/bias and normalization buffers without restoring optimizer state. `build_checkpoint_metadata` records loss mode, selected metric, dense/reachable best metrics, and normalization provenance.
- `test_train_cfvnet.py` covers mapping/denominator, partial/all-inactive statistics, dense compatibility, metric selection, metadata, inactive-channel forward parity, and a tiny integrated reachable+renorm main run.

### Formal replay artifacts (2026-07-23)

The existing `ShardedMemmap`/`CfvNet` evaluation entry was replayed on the seed-0, `val_frac=0.1` formal exact split (`7,972` rows) for both masked checkpoints. Each artifact records the command parameters, checkpoint PT/ONNX SHA-256, dataset manifest/bin SHA-256, split identity, metrics, parity, finite checks, and wall time; the adjacent log is a one-line machine-readable summary. No model was overwritten and no e3 solver was run.

#### 架構

Evaluation loads each checkpoint independently, reconstructs the recorded architecture, evaluates de-standardized PT output over the exact validation indices, and compares the same fixed rows with the paired ONNX artifact. Dense and reachable denominators are recomputed from the exact dataset; the artifact is separate from training checkpoints.

#### 模塊

- `data/cfvnet_turn_forward_v2_masked_ft20_logs/formal_exact_7972_replay.{json,log}` records the 20e replay: dense/reachable rel `4.5200253/2.9127580`.
- `data/cfvnet_turn_forward_v2_masked_lr2e5_e3_logs/formal_exact_7972_replay.{json,log}` records the lr2e5-e3 replay: dense/reachable rel `0.9618527/0.6410711`.
- The formal baseline remains dense/reachable rel `0.0812722/0.0622733`; both masked checkpoints remain NO-GO and are not deployment candidates.

### GPU v2 cursor and evidence contract (2026-07-23)

**Architecture**: the GPU turn driver samples a shared topology in fixed-size batches, retries deterministic candidate indices until a complete batch is accepted, applies per-slot v2 orbit weights, solves/downloads strategies, and lets CPU true-weight extraction perform the label gate. The accepted candidate and next cursor cross the helper boundary; chunk checkpoints and resume use that actual cursor.

**Modules**: `crates/slab-nn-export/src/lib.rs` owns bounded retry, v2 manifest reach-mode/evidence contracts, and paired X/GPU-Y/CPU-Y/topology hashes. `crates/slab-nn-export/src/main.rs` owns chunk cursor propagation and progress writes. The legacy/exact path and CUDA ABI remain unchanged; the existing 256-record artifact remains `NO_GO`.

**Integration test level**: `main.rs` test `gpu_v2_chunk_commit_resume_uses_production_cursor` calls the production `commit_export_chunk`, real underfill retry, `checkpoint_output`, and `parse_progress_file`; it is a main-layer wiring regression, not a library-only cursor model. The Manifest test and ignored canary runner both call `build_v2_canary_manifest`.

### CPU multiprocess microbenchmark (2026-07-23)

**Architecture**: `src/bin/cpu_multiprocess_bench_worker.rs` reads the existing canary JSON, takes assigned batches from the first four B16 batches, rebuilds the shared deterministic turn topology and each CPU game, applies v2 orbit weights, solves, extracts, validates, writes a scratch binary, and flushes/syncs it. `scripts/cpu_multiprocess_benchmark.ps1` launches 1/2/4/8 fresh worker processes for three runs each, times launch through worker exit, aligns records by X hash, and applies the speed, efficiency, RAM, and paging gates.

**Modules**: the library `turn_sampler_tree_config` is the single deterministic topology source shared by the canary and worker. Worker JSON contains per-record X/Y hashes and QA flags; parent JSON/log contains input/output SHA-256, run medians, process efficiency, working set/system RAM, page-read/paging-file indicators, and GO/NO_GO. Outputs stay under `data/scratch_cpu_multiprocess_v2_64_20260723` and are never VALID datasets.

### CPU multiprocess cancellation contract (2026-07-23)

**Architecture**: the PowerShell runner caps P1 at 600 seconds and later runs at the smaller of 600 seconds or twice the completed P1 median wall time. The parent tracks worker PIDs while sampling system metrics; timeout cleanup stops only those tracked workers, and an interrupted sweep is finalized as `INCOMPLETE` rather than treated as a completed gate.

**Modules**: `scripts/cpu_multiprocess_benchmark.ps1` owns timeout calculation, PID cleanup, partial-run summaries, and abort metadata. Existing worker outputs remain under the scratch run directory; no formal dataset or model path is used.

The median helper uses `floor(count / 2)` for odd run counts; this is part of the benchmark evidence contract because a three-run median must select the sorted middle result, not the maximum.
## 2026-07-30 r3 start208 phase canary

### 架構

The formal driver ran the existing `tests::gpu_v2_formal_driver_matched_probe16` harness once with compile-time phase profile `1`, global profile `0`, runtime event mode `on`, and no source or driver changes. It emitted the probe-only JSON and binary artifacts while preserving the r2 X/Y/topology/invariant gates.

### 模塊

- `src/lib.rs`: owns the formal test harness, runtime mode selection, and phase-only JSON export.
- `build.rs`: retained compile-time profile bridge; candidate harness SHA-256 is `91DE3AC0646AFED838D1F294C5ED913ADA1C243DA6B792B3D654C23AEDC7839A`.
- Evidence: `data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attr_gpu_probe_20260730_r3/`; terminal dominance is only a phase/block-time proxy, and single-run profile overhead was not independently measured.

## 2026-07-23 GPU B16 stage profile

### Architecture

`GpuBatchStageTiming` is an opt-in timing result for the shared GPU weight-batch helper. The normal export path passes `None`, so the instrumentation creates no new `Instant` or per-slot timing result. Profile B is split into host preparation, GPU init/upload, solve orchestration wall, and synchronous GPU download; solve subcomponents are mutually exclusive `discount_prep_wall`, `cuda_wave_call_wall`, `host_sleep_wall`, and `control_wall`. D is production validation/hash/metadata preparation and serialization; E is the single production binary plus manifest write/flush/atomic rename. The host sleep is passed explicitly only through the profile path and validated from `SLAB_GPU_HOST_SLEEP_MS` in the inclusive 1..30ms range. Candidate comparisons use caller-locked `BaselineSummaryPath`, `ExpectedBaselineSha256`, and `ExpectedBaselineSleepMs`; no implicit baseline sleep contract is assumed. After preflight, one callback-created run root is passed explicitly to all three candidate run callbacks. The ignored `gpu_v2_b16_stage_profile` test stops production timing immediately after the unique manifest rename. Only afterward does it compute `bin_sha256` (including the PowerShell child), reconstruct paired QA inputs from the production bin, run `Q_cpu_paired_qa`, and write the external `profile.json`/log. The runner supports an independent candidate-only mode with explicit baseline preflight before any runner spawn.

### Modules

`crates/slab-nn-export/src/lib.rs` records production A sampler/topology, B_host_prep, B_gpu_init_upload, B_solve_orchestration_wall, B_gpu_download, C CPU label work, D production validation/hash/metadata/serialization, and E production binary plus manifest write/flush/rename; it writes the production manifest once, stops the timer at that rename, then performs bin hashing and paired-input reconstruction before Q/reporting. `crates/slab-nn-export/scripts/gpu_b16_stage_profile.ps1` retains production/profile/bin hashes, per-record full-bin SHA-256 hashes, raw log SHA-256, runner-log SHA-256 and scan hits, per-run System event query windows/results, nvidia-smi polling count and PID-attribution status, and aggregates production-core sum/mean/p50/p95/percentages, Q QA, mutually exclusive solve substage sums, timer overhead, CV, and the three-run full-wall stage accounting. Same-shape B16 parity requires complete-bin SHA and full-record hash equality; missing/null parity data is explicit unknown/false and `qa.paired` is not a fallback. Cross-batch parity maps `topology_hash` to bin record hashes and compares only overlapping topology prefixes, recording overlap and non-overlap.
Candidate mode requires explicit `BaselineSummaryPath`, `ExpectedBaselineSha256`, and `ExpectedBaselineSleepMs` preflight before any GPU runner process. The B16/1ms run locked to the B16/5ms summary SHA `7474eb52...` with `host_sleep_ms=5`; the B16/5ms rebuild may explicitly lock the B16/10ms summary SHA `0b305d24...`. Baseline status, host sleep, and batch/records/topology contracts are verified fail-closed; self-tests cover mismatch cases with zero runner spawns. The B16/1ms candidate is `CANDIDATE_GO` on the measured gates and remains scratch-only. The existing B32 artifact remains `NO_GO` on performance and is not fully matched batch attribution; it was not rerun here. No CUDA ABI, per-slot divisor, formal data, training, or e3 path changes are part of this profile.

For System-event evidence, `Get-WinEvent`'s successful no-match response is serialized as `clean` with zero events; genuine query failures remain `unknown` and fail the candidate gate. The self-test covers empty, hit, failure, and runner-log scan-hit cases.

The B16 sleep1 candidate ran three sequential profile-on runs with production walls `41.7654021`, `41.7502347`, and `41.7491872` seconds; median `41.7502347` seconds, `0.6523474171875` sec/record, and `0.0177446%` CV. It passed the `41.975515287` second wall, `0.655867426359375` sec/record, `0.64502252096875` CUDA wave-call, and 5% accounting gates. Complete-bin/per-record/topology parity, correctness, exit/log/System event, and VRAM gates passed. The result is [the B16 sleep1 summary](../../data/scratch_gpu_b16_host_sleep_1ms_20260723/gpu_b16_host_sleep_1ms_candidate_20260723.json) and [log](../../data/scratch_gpu_b16_host_sleep_1ms_20260723/gpu_b16_host_sleep_1ms_candidate_20260723.log); it is not a formal dataset.
### Solver-lifetime CUDA wave workspace reuse (2026-07-23)

#### Architecture

The optional workspace is owned by one `GpuRiverSolver`/CUDA handle. `d_disc` and, only when `sd_cap > 256`, the four large-showdown scratch buffers are lazy allocated and grow-only across waves; per-wave discount H2D copies and kernel writes remain fresh. `SLAB_GPU_REUSE_WAVE_WORKSPACE` defaults to OFF, so the production wrapper keeps the old per-wave allocation behavior and creates no profile timing/stat objects when passed `None`.

#### Modules

`slab-equity-cuda` owns allocation/free and the C-compatible counters. `slab-cfr` validates the environment and collects counters only on the profile path. `slab-nn-export` merges per-batch allocation/grow/reuse/peak/wave/showdown fields into the scratch summary and log. The candidate is restricted to B16, sleep1ms, 4 topologies, 64 records, and sequential ON runs; the locked B16/1ms baseline remains unchanged.

The final three-run candidate was `NO_GO` on the configured 3% performance gates, with walls `41.6499727/41.6298934/41.7309662s`, median `41.6499727s`, `0.6507808234375s/record`, CUDA wave-call `0.63912932135416667s/record`, CV `0.10484536189763291%`, and full-wall accounting gap `0.021375107667378868%`. Complete-bin SHA and per-record/topology parity matched `63941036ef3b74cf664ca87208fb9e560a5edac20360de424c8b8b365460081f`; all safety/correctness gates passed. The raw runner logs, event evidence, VRAM samples, and hashes remain in the independent scratch root.
## CUDA Events four-wave profile fallback (2026-07-28)

### Architecture

The B16 stage-profile harness accepts CUDA event mode only for the fixed profile-only experiment: batch 16, three topologies, 48 records, sleep 1ms, workspace reuse OFF, bounded skip (default 223; validated rerun 236), count 4, and a 180-second limit. It emits an independent JSON/log record and never creates a valid production dataset.

### Modules

- lib.rs: routes opt-in event mode through the fallible CUDA path, records the four-wave resource/timing rows, and preserves OFF/ON bin, X, and topology parity checks.
- The event report explicitly marks achieved occupancy and bandwidth as not measured. Missing third-topology sd_cap greater than 256 showdown evidence is INCONCLUSIVE.
- The 2026-07-28 scratch artifacts are under data/scratch_gpu_b16_cuda_event_profile_20260728 and include command, environment, stdout/stderr, nvcc, and SHA-256 evidence.

The shared profiler guard accepts a bounded non-negative skip up to 1,000,000; the default remains 223, while the experiment runner may select another validated skip such as 236. COUNT remains exactly 4 and OFF returns without creating events.

## rcfr_persistent_wave launch-bounds A/B (2026-07-28)

### Architecture

The candidate runner keeps the approved B16/sleep1ms/4-topology/64-record contract, workspace reuse OFF, CUDA event profile OFF, deterministic data, and sequential three-run aggregation. It builds the LB2 variant in an independent Cargo target and compares its production bin, per-record hashes, topology hashes, correctness, VRAM, log, exit, TDR, CV, and accounting evidence against the locked B16 baseline. The result is profile-only scratch evidence, never a formal dataset.

### Modules

- `crates/slab-nn-export/scripts/gpu_b16_stage_profile.ps1`: launches the isolated candidate and retains raw run JSON/log/hash evidence.
- `crates/slab-nn-export/src/lib.rs`: unchanged production export and validation contract; no launch-bounds-specific runtime path.
- `data/scratch_gpu_b16_launch_bounds_lb2_20260728_rerun/`: three raw candidate runs and runner summary; `data/scratch_gpu_launch_bounds_b16_20260728/launch_bounds_lb2_result.json` is the independent A/B裁決 record.

The LB2 candidate passed the fixed gates with walls `30.1562866/30.205543/30.1664731s`, median `30.1664731s` (`0.4713511421875s/record`), CUDA wave-call median `0.4615279796875s/record`, CV below `5%`, accounting gap below `5%`, VRAM peak `1800 MiB`, complete-bin SHA `63941036...`, and conditional showdown evidence. Decision: `CANDIDATE_GO`; default build remains disabled and no formal generation was run.

## Global-showdown attribution export closure (2026-07-29)

### Architecture

`slab-nn-export/src/lib.rs` reads the four profile records supplied by `slab-cfr` and writes global-showdown cycles, total cycles, call count, block count, buffer size, ratio, and profile-enabled state into profile-only JSON. The weighted ratio expression is compile-checked as a value expression without changing the calculation. The export is diagnostic and trainer-ineligible; it does not change production data or solver iterations.

### Modules

- `src/lib.rs`: serializes the C/Rust timing fields and records the clock64 cross-SM approximation note.
- `data/scratch_global_showdown_attribution_20260729/`: isolated build, test, invalid-env, ptxas, command, environment, exit, and hash evidence.

Default-off and opt-in candidate builds both compile in independent targets. No GPU/probe was run for this closure.

### 2026-07-30 build/test revalidation

The workspace `cargo check --release` and `git diff --check` both passed after a fresh targeted test run. The candidate executable is `target/global_showdown_attr_candidate_final_20260729/release/deps/slab_nn_export-d2482e20c907d12b.exe` with SHA-256 `507389B98650CF35BCFBDB7A1EAC9D4E5FD572F22592FF3994638C8D10DF04FA`; raw command/stdout/stderr/exit evidence remains under `data/scratch_global_showdown_attribution_20260729/`. No GPU/probe/data-generation path was run.

## LB2 production 256-record canary driver (2026-07-29)

### Architecture

The existing `gpu_v2_paired_canary256_b16` test is the production generator/driver: deterministic sampler/retry and topology/game construction feed the GPU solve/download path, CPU true-weight label extraction and paired QA, validation, and one binary plus manifest write/flush/atomic rename. The LB2 canary opt-in supplies an independent prefix, the validated host sleep, and full A-E production timing. It never uses the stage-profile runner and never writes the existing canary prefix unless the caller omits the opt-in.

### Modules

- `src/lib.rs`: reads `SLAB_GPU_V2_CANARY_PREFIX` and `SLAB_GPU_HOST_SLEEP_MS` for the ignored production canary test; canary status is `CANARY_GO` at `<=0.55 sec/record`, otherwise `NO_GO`.
- `src/lib.rs` existing driver gates: 256 records, 16 full B16 batches, unique X/topology/cursor progression, v2 orbit fractional reach, finite/unreachable-Y/zero-sum checks, per-batch CPU paired X/Y QA, and atomic bin/manifest artifacts.
- `data/turn_train_forward_v2_gpu_lb2_canary256_20260729.*`: independent scratch canary artifacts; no trainer or formal dataset consumes them.

The completed LB2 rerun is `CANARY_GO`: full production timer `123.6343058s` (`0.48294650703125 sec/record`), batch wall p50/p95/max `8.1956286/9.4904588/9.4904588s`, 256/256 unique X, 16 full batches, 16 distinct topologies, accepted cursors `0..240` in steps of 16 with no repeated seed/cursor pair, band counts OOP `98/96/62` and IP `102/109/45`, zero-sum max `7.0231058e-8`, paired Y max `7.6331198e-5`, VRAM peak `1815 MiB`, and clean TDR. The manifest status is `CANARY_GO`, not `VALID`; `train_cfvnet.py` rejects it at `read_manifest` status validation. No trainer, formal dataset, model, 10k, or e3 run was started.

## LB2 resumable 10k candidate generator (2026-07-29)

### Architecture

The opt-in `SLAB_EXPORT_CANDIDATE=lb2_10k_v1` path is the production driver for the isolated 10k candidate prefix. It keeps the existing sampler/retry, union/topology/game construction, B16 GPU solve/download, CPU true-weight label, validation, and flat-binary writer. Candidate state is resumable only when the output manifest is `IN_PROGRESS` and its config hash matches; the manifest becomes `VALID` only after the complete binary and correctness gates pass. Any normal failure is written as `INCOMPLETE`, which the trainer rejects.

### Modules

- `src/main.rs`: fixed-parameter preflight, atomic progress fields (`records_written`, `next_index`, config hash, binary length, hash-chain), per-chunk timing/audit, one CPU parity sample per 256-record chunk, full-bin finite/fractional/unreachable-Y/zero-sum/unique-X/topology/cursor/band gates, and final manifest transition.
- `src/lib.rs`: existing sampler, v2 orbit weight generation, GPU batch solve/download, CPU pair extraction, masking, zero-sum validation, and pair serialization remain the shared implementation.
- `data/logs/turn_train_forward_v2_gpu_lb2_10k_20260729.audit.json`: resumable audit location for accepted cursors, topology/X hashes, chunk wall p50/p95/max, bands, and the 40 parity records; it is not a training input.

The candidate is fixed to B16, sleep1ms, workspace reuse OFF, CUDA event profile OFF, LB2 compile env `2`, turn, forward sparse fractional v2 orbit, 2,000 iterations, 10,000 records, seed `20260723`, and `preflop_charts/charts.json`. It uses the independent target `target/launch_bounds_lb2_10k_20260729`. The first launch was stopped before the first checkpoint because the formal turn tree exceeded the throughput gate: `742.416695s` elapsed lower bound for 256 records, or `2.90006521484375 sec/record` versus `0.55`. The manifest is `INCOMPLETE`, binary length is zero, and no training, e3, or existing formal dataset/model was touched.

A fresh invocation also rejects an audit file without the matching `IN_PROGRESS` output prefix, so stale audit state cannot be attached to a new binary.

## Formal fixed-topology 256-record canary driver (2026-07-29)

### Architecture

The opt-in `SLAB_EXPORT_CANDIDATE=formal_fixed_topology_canary256_v1` mode is the formal-charts production-driver canary. It fixes turn, 68 formal charts, v2 orbit, seed `20260723`, 500 iterations, B16 batches, LB2, sleep1ms, workspace reuse OFF, CUDA events OFF, and `SLAB_GPU_V2_FIXED_TOPOLOGY=1`. Each accepted batch reuses one deterministic board and chart pair; only `actual_index + offset` changes the v2 orbit weights. Existing retry/cursor/resume semantics remain in force.

All records are first written to the independent checkpointed prefix. Each batch records its chart pair/hash, board/topology hash, single-pair union and reference equality, X/weight hashes, and timing. The runner performs exactly one deterministic CPU paired check per batch, keeps that Q cost outside production core A+B+C(labels)+D+E, and atomically changes the manifest to `CANARY_GO` only after the 256-record, coverage, correctness, resource, timing, hash, and cleanup gates pass. A failed or interrupted run remains non-training status; `VALID` is still reserved for the existing 10k contract.

Formal and 10k fractional coverage is checked per record across the two player reach vectors: at least one player must be fractional, while both-pure records are rejected. Generator and solver semantics are unchanged.

The completed `_r3` artifact under `data/turn_train_forward_v2_gpu_formal_fixed_topology_canary256_20260729_r3` generated 256 records in `255.3714222s` (`5,705,728` bytes, binary SHA-256 `ba2f663771a6edabe86b3ad27c481c7641af5f31e389d4740ea1477f75c62f68`) but stopped at Q parity record 96 because Y max abs was `2.0676851e-4` against the `2e-4` gate. Status is `INCOMPLETE`, atomic commit is false, trainer rejection is preserved, and no 256 canary is approved. The `_r2` run is retained as separate timeout evidence.

### Modules

- `src/main.rs`: `CandidateRunSpec` separates the unchanged `lb2_10k_v1` contract from the formal 256 canary; `CandidateBatchRow` and the extended `CandidateAudit` persist per-batch coverage, hashes, parity, production-core/GPU/wall timing, and final gates. The formal audit is stored beside its output prefix so it cannot collide with the 10k audit.
- `src/lib.rs`: `seeded_turn_range_pair` and `chart_range_union` are existing deterministic sampler helpers exposed for audit metadata only. The shared GPU solve, kernel math, data layout, chunk, divisor, sleep, and workspace/event semantics are unchanged.
- `python/train_cfvnet.py`: existing manifest status validation rejects `CANARY_GO` and all incomplete canary states, so this artifact cannot enter training.

## Formal-driver matched 16-record probe (2026-07-29)

### Architecture

`gpu_v2_formal_driver_matched_probe16` is an ignored, profile-only test boundary. It requires explicit opt-in and accepts only records=batch `4` or `16`, rejecting mismatched street, reach mode, sleep, workspace reuse, CUDA event profile, or LB2 settings before GPU. It uses the formal turn tree (`50%,a`, `2.5x`, stack `900`) and the existing chart-backed batch sampler, then follows GPU solve/download, CPU true-weight label, validation, binary write, manifest write, flush, and rename. It flushes JSONL heartbeat records at preflight and stages A-E; the manifest is always `PROBE_ONLY`, while a failed short run is recorded as `NO_GO` by the launcher.

### Modules

- `src/lib.rs`: probe-only stage timing/report boundary; records chart indices, batch-local union, OOP/IP hands, nodes/bytes, showdown capacity, grid/block/resource fingerprint, wave count, active cardinality, finite/fractional/unreachable-Y/zero-sum checks, one CPU parity record, VRAM queries, and raw artifact paths.
- `python/train_cfvnet.py`: existing manifest gate rejects `PROBE_ONLY`, so probe output cannot enter training.
- Default exporter and non-probe production paths do not construct probe timers or change solve semantics. Probe output is isolated under the caller-supplied prefix and must not reuse canary or 10k prefixes.

The unique 4-record direct executable run on 2026-07-29 passed preflight and A, then reached B with GPU solve call `45.04351s` and timed out at 60s before C. Its final heartbeat, runtime status, VRAM before/after, executable SHA, compile environment, and raw logs are under `data/scratch_gpu_formal_probe4_20260729/`; no bin or manifest was produced and the 0.55 throughput gate was intentionally not evaluated.

## 2026-08-03 fractional reach eligibility host-only correction

### Architecture

`src/main.rs` uses one record-level fractional eligibility predicate for
formal256 and `lb2_10k_v1`: at least one player reach vector must contain a
weight strictly between zero and one; both-pure records are rejected.
Generator, solver, CUDA, FFI, ABI, accepted indices, and CPU parity tolerance
are unchanged.

### Modules

- `fractional_player_count` is the small pure host predicate; the table test
  covers pure-plus-fractional acceptance and both-pure rejection.
- CPU parity remains `DIAGNOSTIC_ONLY / NO_GO` at
  `0.0020538307726383209`; no tolerance was relaxed.
- Runtime user resource is `8752 static + 19320 dynamic = 28072 B`;
  cubin physical resource is `9776 static + 19320 dynamic = 29096 B`, with
  the `1024 B` driver reserve separate.
- Formal evidence: `../../data/stage9_fractional_reach_gate_fix_20260803/`.

## Formal start208 global-showdown attribution wiring (2026-07-30)

### 架構

`build.rs` maps `SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN=0/1` to a package-local Rust cfg. The test-only formal start208 driver validates the compile-time/runtime mode matrix before any GPU preflight: compile-time `1` requires `SLAB_GPU_CUDA_EVENT_PROFILE_MODE=on` and runtime global profile `1`; compile-time `0` requires event-off and global profile `0`. The enabled branch reuses `try_solve_gpu_weight_batch_for_export_profiled_with_sleep_and_event_profile`, while the off branch keeps the existing profiled-without-events call.

### 模塊

- `build.rs`: validates the package compile-time global-profile switch and emits the cfg bridge; it does not add a driver.
- `src/lib.rs`: formal preflight gate, event-profile construction, four-record JSON serialization, and the off/0, on/1, off/1 matrix test. JSON export rejects any attribution record count other than exactly four or any disabled attribution record.
- `slab-cfr::GpuCudaEventProfiler`: existing event-aware batch boundary remains the owner of bounded collection and zero initialization; the formal driver only selects it in the opt-in branch.

The default/candidate/invalid build transcripts, targeted tests, candidate SHA, and raw nvcc/ptxas probe are isolated under `data/scratch_global_showdown_attribution_20260729/`. No GPU was run.

### 2026-07-30 single start208 GPU attribution result (historical pre-correction)

The reviewed LB2/profile=1 test harness ran exactly once with B16/500, start index `208`, event skip `223`, and count `4`. The report captured enabled finite global timing at waves `223..226`; all four records have nonzero cycles, total cycles, calls, blocks, buffers, and finite ratios. The r2 start208 chart/board/topology/nodes/action/sd-cap/X hash and GPU500 parity values match the independent baseline.

The prior weighted-ratio Amdahl interpretation is historical and withdrawn. The artifact is `PROBE_ONLY`; the separate formal speed gate is `NO_GO` at `2.59539915s/record`. Full command, env, preflight, stdout/stderr, exit, wall time, heartbeat, raw bin, report, and offline validation are in `data/scratch_global_showdown_attribution_20260729/formal_start208_attr_gpu_probe_20260730/`.

### 2026-07-30 start208 attribution accounting correction

The valid reading of `sum(global_showdown_cycles) / sum(global_showdown_total_cycles) = 0.010801625` is inverse effective parallelism, not a wall-time critical-path fraction. The corrected block-time proxy is `sum(total)/(140*sum(span)) = 0.661276173`; waves `223..226` are `66.731%`, `65.636%`, `66.378%`, and `65.773%`, giving a proxy complete-elimination upper bound of `2.9523x`. Since wall-time critical path is not measured, the latest attribution classification is `INCONCLUSIVE`; the previous `NOT_ENOUGH` / `1.010920x` decision is withdrawn. Raw `probe.probe.json` and `validation-summary.json` are unchanged; see `start208_attr_block_time_correction.json`, `.md`, and `.sha256.txt` (JSON SHA-256 `48CD185CAB8D21B5C428026600CB5207A1FD95B4F359C35816DB98706916C120`).

## v2 fixed-topology batch QA (2026-07-29)

### Architecture

`SLAB_GPU_V2_FIXED_TOPOLOGY` is a validated, default-OFF switch for v2 formal/candidate/canary QA. The fixed sampler selects one board and one OOP/IP chart pair per accepted candidate, builds the card universe from that pair only, and leaves `actual_index + offset` solely to `forward_sparse_fractional_weights_v2_orbit`. Incompatible candidates return `None`, so the existing bounded retry advances the candidate cursor without changing resume semantics.

### Modules

- `src/lib.rs`: parser, fixed sampler helper, formal B4 gate, and pair/board/topology/union/weight/X metadata.
- `src/main.rs`: candidate preflight requires explicit fixed-topology opt-in; default and legacy/exact paths remain unchanged.
- Formal B16 gate: first pair `[27,67]`, repeated board/topology/chart hashes, exact single-pair reference union `91/91`, 16 unique v2 weight/X hashes, production core A+B+C+D+E `<=8.8s` and `<=0.55s/record`, and completed correctness/write stages. Nodes are recorded only; no size threshold is applied. Q parity is reported separately. The profile artifact status is always `PROBE_ONLY`; its independent gate is `PASS`/`NO_GO`, and the trainer rejects it in either case.

The probe records all B4 workload-gate booleans in stage A and continues through B-E when a gate is false, so `NO_GO` retains GPU, correctness, and write evidence without weakening the threshold.

The prior B4 artifact in `data/scratch_gpu_formal_probe4_fixed_topology_20260729_r3/` is historical only: its `NO_GO` came from the now-retired nodes threshold. It must not be used to judge the fixed-topology formal B16 gate.

The fixed B16/16 probe completed A-E in `27.4583596s` with profile status `PROBE_ONLY` and independent formal gate `NO_GO`. Pair `[27,67]`, repeated chart/board/topology hashes, union `91/91`, 16 unique v2/X hashes, Q parity, finite/fractional/unreachable-Y/zero-sum, VRAM, exit, timeout, and logs passed. Production core was `24.1431065s` (`1.5089442s/record`) against `8.8s` and `0.55s/record`; Q parity `3.3058474s` is excluded from that gate. Full evidence is in `data/scratch_gpu_formal_probe16_fixed_topology_20260729_r2/`.

## record192 GPU2000 correctness probe (2026-07-29)

### Architecture

The ignored `gpu_record192_gpu2000_correctness_probe` is a single, opt-in GPU correctness path. It reconstructs the r2 fixed-topology batch at global record192, validates the existing CPU2000 raw-Y artifact and all 16 source X/weight hashes, then invokes the existing profiled GPU batch solver at 2000 iterations. It writes the GPU raw Y before the final JSON/manifest commit and appends preflight, input, resource, solve, validation, and final heartbeats. The probe is isolated from production generation and remains trainer-ineligible.

### Modules

- `crates/slab-nn-export/src/lib.rs`: fixed input replay, GPU-only solve, raw-Y persistence, reachable-only metrics against CPU2000 plus existing 500-iteration metrics, finite/unreachable/zero-sum checks, resource/VRAM evidence, and `PROBE_ONLY` classification.
- `data/scratch_gpu_record192_gpu2000_20260729/`: independent command/env/preflight, input snapshot, raw Y, report, manifest, heartbeat, logs, exit evidence, and artifact hashes.
- `crates/slab-equity-cuda`: existing wave solver/resource boundary; no CUDA kernel or numeric path was changed for this probe.

The original record192 report label was corrected offline to `WORSENED_STILL_DIVERGENT`: GPU2000-vs-CPU2000 is worse than GPU500-vs-CPU2000 on RMSE and max, with strict `max_abs <= 2e-4` also failing. The raw Y and original report remain unchanged; the correction audit records both source hashes and its own SHA-256.

## Formal fixed-topology B8/500 large-union probe (2026-07-29)

### Architecture

The ignored B8 probe is a single formal fixed-topology batch at global records `48..55`. It uses the existing 68-chart loader, v2 orbit weights, GPU batch solver, CPU parity path, r2 B16 source rows, heartbeat stages A-E, and atomic raw/report/manifest writes. The artifact is always `PROBE_ONLY`; the old broad-range specialized canary is not involved.

### Modules

- `crates/slab-nn-export/src/lib.rs`: opt-in B8 driver, pair/board/topology/nodes/action/SD-cap gates, r2 X/weight/Y comparison, CPU parity, timing, resource, VRAM, and trainer-ineligible manifest.
- `data/scratch_gpu_formal_b8_large_union_20260729/`: command/env/preflight, stdout/stderr/exit, heartbeat, raw bin, original report, corrected all-eight-row aggregate report, manifest, and hashes.

The run passed input/correctness/resource safety evidence but is `B8_NO_GO` on speed. The raw report recorded `20.0286946s` / `2.503586825s-record`; the derived production core is `15.9609937s` / `1.9951242s-record` after excluding CPU parity Q `4.0677009s`. Same-topology B16 baseline is `27.7091173s` / `1.73181983125s-record`; the corrected per-record ratio is `1.1515x`. GPU wall was `15.8075442s`, CUDA wave `15.4420721s`; theoretical occupancy was 25% from the 128-reg/2-block fingerprint, not achieved occupancy.

The raw report and binary are unchanged. `record48_b8_500.core_correction.json` is the derived lineage audit; its manifest pointer and SHA are recorded in `artifact_hashes.json`. CPU parity and r2 comparison are Q/reporting evidence and never belong to production core.

## Formal 256 canary aggregate observability (2026-07-29)

## record192 CPU cross-iteration fidelity probe (2026-07-29)

### Architecture

The test-only `cpu_record192_cross_iter_fidelity_probe` replays the r2 global record192 fixed sampler and v2 weights, reads the original GPU500 pair, then performs exactly one CPU500 and one CPU2000 solve. It writes lossless Y binaries and a `PROBE_ONLY` JSON report with input hashes, correctness checks, CPU wall times, and reachable-only RMSE/relative-RMSE/p50/p95/max metrics. The test contains no GPU solve call and applies no new threshold.
Its sampler replay consumes the existing three-value `(game, selected_pair, slot_weights)` return directly; percentile reporting clones the delta vector only where the existing helper takes ownership. No production sampling or numeric path is changed.

## r2 16-topology CPU fidelity census (2026-07-29)

### P2 evidence correction
The offline aggregate selects true `argmax(abs(delta))` and emits complete reachable concatenated metrics for GPU500-vs-CPU500, CPU500-vs-CPU2000, and GPU500-vs-CPU2000, including RMSE, relative RMSE, max/index, and compared values. It reads existing evidence only and does not solve CPU or GPU.

### 架構
`cpu_r2_16_topology_fidelity_census` is a test-only CPU path. It reads the existing r2 bin and heartbeat, replays each fixed topology at global indices `0,16,...,240`, and never invokes the GPU solver. Each non-reused record performs one CPU500 and one CPU2000 solve, writes Y binaries and a per-record JSON through `.tmp` plus atomic rename, then advances an explicit manifest/progress checkpoint. Record192 is reused only after source/config/raw-hash validation. The final aggregate reports per-record dominance, concatenated reachable error, workload correlations, and outliers; all outputs remain trainer-ineligible `PROBE_ONLY` evidence.
- Record192's approved summary is accepted with an optional UTF-8 BOM stripped before JSON parsing; this is an input-format tolerance only and does not weaken any source, topology, configuration, or raw-Y hash assertion.
- The source SHA comparison also accepts upper/lower hexadecimal presentation while requiring the same digest.
- Census-only JSON reading strips an optional UTF-8 BOM but rejects empty/invalid JSON; SHA comparisons require exactly 64 hexadecimal characters before canonical lowercase comparison. The record192 reuse report also supplies the raw-Y `files` fields consumed by aggregate metrics.
- Aggregate-facing record192 metadata includes only the already-asserted heartbeat board/topology, node/action, sd-cap, and pre-board union fields.
- Resume applies that metadata normalization to an existing record192 checkpoint before aggregation, while reusing its validated raw Y files.
- When the legacy heartbeat omits board-filtered counts, the replayed game supplies them without changing the separate pre-board union fields.
- Aggregate finalization uses replaceable atomic state, while per-record JSON/raw-Y artifacts retain no-overwrite semantics.

### 模塊
- `crates/slab-nn-export/src/lib.rs`: deterministic r2 replay, CPU solve pairs, raw-Y/per-record atomic artifacts, resume validation, and report-only aggregate metrics.
- `data/scratch_r2_cpu_fidelity_census_20260729/`: independent command/env/log/manifest/progress/raw-Y/JSON evidence prefix; stale single-probe files are not enumerated.
The census closure ordering and feature-column selection are test implementation details only; no production sampler or numeric path changes.
The replay tree is the r2 formal 50%/all-in, starting pot 100, stack 900 configuration. The X assertion reads `batch.x_hashes[0]`; the topology assertion reads `batch.topology_hash`, preventing field interchange.
Union and SD-cap mismatches are reported with the global record index before any CPU solve starts.
Range-union counts are taken from the validated single-pair union; board-filtered private-card counts are recorded separately.
Deterministic X replay follows the canonical `pbs_features(PbsInput)` path used by `extract_training_pair`, preserving the 2920-dimensional feature contract.
Manifest/progress state is atomically replaced between records, while per-record raw Y and JSON files are immutable after rename and validated on resume.
Resume recovery uses the explicit 16-record schedule and fixed filenames only; it does not glob or adopt unrelated stale probe files.

### Modules

- `src/lib.rs`: CPU-only replay, raw Y persistence, deterministic X checks, and cross-iteration metric reporting.
- `data/scratch_record192_cpu_fidelity_20260729/`: isolated evidence directory; not a training or production artifact.

### Architecture

The opt-in `formal_fixed_topology_canary256_v1` driver checkpoints at one B16 batch per outer-loop iteration. Each checkpoint flushes the audit JSON and an adjacent JSONL heartbeat containing topology/union/node/action/SD-cap, per-slot X and v2-weight hashes, A-E timing, GPU/wave timing, Q parity metrics, and correctness/error evidence. Q parity is aggregate: a threshold failure is recorded and later batches continue. Finalization writes `CANARY_GO` atomically only when all hard gates pass; otherwise it writes `CANARY_NO_GO` with `committed=false`, leaving diagnostic output trainer-ineligible.

### Modules

- `src/main.rs`: formal-only batch checkpoint sizing, durable heartbeat append, reachable-only RMSE/relative-RMSE/percentile/max parity evidence, aggregate parity gate, and final `CANARY_NO_GO` manifest path. `lb2_10k_v1`, legacy, exact, kernel numeric, iteration, and `2e-4` contracts are unchanged.
- `python/train_cfvnet.py`: existing non-`VALID` manifest rejection keeps both canary outcomes out of training.

## Fixed-topology B4 convergence probe (2026-07-29)

### Architecture

The formal probe keeps the existing fixed-topology sampler and GPU solve boundary. Only the opt-in probe iteration parser accepts the three allowed values `500`, `1000`, and `2000`; default production and non-probe paths retain their existing contracts. B4 convergence is anchored to the immutable `data/scratch_gpu_formal_probe4_fixed_topology_20260729_r3/probe.bin` reference and its SHA-256, with config, finite, exact-zero unreachable targets, and zero-sum checks completed before candidate comparison.

### Modules

- `src/lib.rs`: validates the locked reference, reads the four reference records, and reports X bit equality plus reachable-element Y `RMSE`, `relRMSE=RMSE/std(Y2000)`, `max_abs`, `p50_abs`, and `p95_abs`. `std(Y2000)==0` fails closed; fidelity requires `max_abs <= 2e-4` and the existing correctness gates. Production-core and GPU wall are compared as secondary timing evidence; strategy/regret is recorded as not captured.
- The candidate remains `PROBE_ONLY`; this comparison does not authorize formal dataset generation, training, e3, or any other iteration-count run.

The only B4/1000 run completed A-E in `4.8421778s`. Fidelity passed with X bit-exact and `max_abs=1.7743558e-5`; production core was `3.0624860s` (`0.7656215s/record`) versus the locked B4/2000 reference `6.1387971s` (`1.5346993s/record`), while the unchanged speed gate remains `NO_GO`. Evidence is isolated at `data/scratch_gpu_formal_probe4_fixed_topology_conv1000_20260729/`.

The only B4/500 run completed A-E in `2.4472401s`. Fidelity passed with X/mask bit-exact and `max_abs=3.4131110e-5`; production core was `1.5513339s` (`0.3878335s/record`) and GPU wall was `1.5443791s`, passing the `2.2s` / `0.55s-record` gate. Evidence is isolated at `data/scratch_gpu_formal_probe4_fixed_topology_conv500_20260729/`; status remains `PROBE_ONLY`.

## 2026-07-30 phase attribution formal gate

### 架構

The formal start208 driver now resolves `Off`, `Global`, or `Phase` from compile-time and runtime flags. `SLAB_GPU_PROFILE_WAVE_PHASES=1` requires runtime event mode `on` plus phase `1` and global `0`; compile-time off requires event off and both attribution flags `0`. Global and phase cannot be enabled together. The selected non-off mode reuses the existing `try_solve_gpu_weight_batch_for_export_profiled_with_sleep_and_event_profile` path and emits exactly four profile records; no new driver or `main.rs` path was added.

### 模塊

- `build.rs`: strict phase flag parsing, cfg emission, and mutual exclusion with global attribution.
- `src/lib.rs`: `FormalProfileKind`, fail-close matrix, phase JSON records/aggregate, and compile-time metadata. JSON names the four shares `down`, `terminal`, `up`, `other` and keeps profile data separate from training output.
- `build.rs` is an intentionally retained untracked package-local bridge in the current dirty tree; it is part of the formal compile-time mode wiring and must remain listed with the evidence.
- `slab-cfr::GpuCudaEventProfiler`: source of validated records and event-time weighted aggregate; all malformed phase data propagates error `995`.

The default and phase candidate release builds, invalid/mutual-exclusion builds, targeted tests, and GPU-feature workspace release check are recorded under `solver-lab/data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attribution_candidate_20260730_r2/`. The fresh phase candidate is built through `vcvars64.bat`; it shows no `rustc-cfg=no_cuda`, the phase cfg/kernel symbol, and the corrected ptxas resource gate. No GPU is run.

The r2 source gate is `NO-GO` pending the `run_wave_impl` capture-direction correction. The r3 candidate must prove that compile-enabled normal waves may pass `profile==nullptr`, while the existing profiled C entrypoint still rejects null output.

## 2026-07-30 r3 P0 capture-direction correction

### Architecture

The formal driver and export path are unchanged. The CUDA-side `run_wave_impl` guard now treats a null capture pointer as an unprofiled normal wave under any compile profile; only a non-null pointer paired with an uncompiled requested mode fails closed with `995`.

### Modules

- `crates/slab-equity-cuda/cuda/river_cfr.cu`: minimal global/phase capture-direction guard correction.
- `crates/slab-nn-export/build.rs`: retained untracked package-local bridge remains documented; no new driver was added.
- `data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attribution_candidate_20260730_r3/`: old/new condition lineage and fresh non-GPU evidence; harness SHA `91DE3AC0646AFED838D1F294C5ED913ADA1C243DA6B792B3D654C23AEDC7839A`.

## 2026-07-30 phase resource-gate correction

### 架構

The r2 phase candidate is `profile=1`, `global=0`, `LB2=2` and uses actual CUDA compilation. The prior stop was caused by treating `125` as an exact register count; the valid resource gate is `126` or `125` registers/thread within `32768 regs/block`, `<=128`, `2 blocks/SM`, zero spills, and final `SHARED=9800`. The preserved stop result is historical and the correction evidence is latest. Profile opt-in without CUDA fails closed; default-off alone retains the `no_cuda` fallback.

### 模塊

- `crates/slab-nn-export/build.rs`: retained untracked package-local compile-time bridge; it emits phase/global cfgs and remains part of this evidence, not a new driver.
- `src/lib.rs`: mode matrix and four-record synthetic validation remain the host-side gate.
- `data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attribution_candidate_20260730_r2/`: correction JSON/markdown, per-command transcripts, real exits, candidate identity, and resource evidence; no GPU probe is included.
# 2026-08-03 Stage10 up NA4 fastpath retired (NO-GO)

## Architecture

The temporary NA4 compile selector and nn-export metadata/contract were
removed after strict little-endian strategy/regret comparison. The probe used
existing upload and persistent-wave APIs only; no production FFI, ABI,
generator, or batch path changed. Three streams differed by 55 bytes. The
earlier one-pair speed screen measured preliminary core improvement
`+0.65016224%`, but strict state failure makes the result NO-GO; no three-pair
run was performed.

## Modules

- build.rs and src/lib.rs: NA4 metadata, validation, and contract test removed;
  Stage1-9 metadata remains.
- Evidence: ../../data/stage10_up_na4_fastpath_20260803/state_bitexact_probe/.
