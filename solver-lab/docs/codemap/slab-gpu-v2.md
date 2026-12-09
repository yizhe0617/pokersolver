# slab-gpu-v2 — Multi-Spot Compact GPU CFR 引擎 (Step 2)

> 上層導覽：[../../codemap.md](../../codemap.md) | 相關產線：[slab-nn-export.md](./slab-nn-export.md)
> 狀態：🟢 **Step 2 完成（FP64 末輪評估分離、對稱/除數精度修正 0/1200 零和越界、0 register spill、opt-in PDCFR+ 實測裁決維持 `DCFR+ 255` 預設）**；不取代鎖定 oracle (`crates/slab-cfr/src/solver.rs`) 與舊核 (`crates/slab-equity-cuda/`)。
> 🔒 **隔離**：未列入 workspace `default-members`，`bare cargo build` 不碰 CUDA；建置需 CUDA Toolkit (`CUDA_PATH`，預設 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1`) 與 `sm_120` 支援。

---

## 2026-12-09 Step 2：FP64 末輪評估、同構對稱/除數精度修正與 PDCFR+ 實測裁決

### 架構

```
訓練階段 (Iter 0..N-1) — 純 FP32 / 96 regs / 0 spill
  └─ multispot_cfr_kernel<CF, BLOCK_THREADS, WARP_TERM, ALGO>
       ├─ ALGO_DCFR_PLUS (0) / ALGO_PDCFR_PLUS (1) / ALGO_PDCFR_PLUS_REACH (2)
       ├─ down/up-sweep: 直接 IEEE 除法 `p / denom` (保證純動作 1.0f、消 t=1 花色破對稱)
       ├─ NODE_FLAG_CHANCE: `double acc` 累加 (對齊 CPU `chance_sum_with_iso`)
       └─ 終端: `fold_warp/block<CF, float>` 與 `showdown_warp/block<CF, float>`
            ↓ (訓練循環結束後單次啟動)
最終評估階段 (Average Strategy Eval) — 全 FP64 累加 / 80-96 regs / 0 spill
  └─ multispot_eval_fp64_kernel<CF, BLOCK_THREADS, WARP_TERM>
       ├─ down_node_eval_fp64 / up_node_eval_fp64 (`double` 策略正規化、期望值、chance 累加)
       └─ `fold_warp/block<CF, double>` + `showdown_warp/block<CF, double>` → `out_root_cfv`
```

- **兩項根因修復成效**：
  1. **熱核減壓與吞吐提升**：將 `eval_avg_only` 分支自訓練核移除並獨立為 `multispot_eval_fp64_kernel`，`multispot_cfr_kernel<float, *, true, 0/1>` 降至 **96 regs**（全部 36 個核變體 `0 bytes spill stores/loads`），1200 筆吞吐（`chunk_ms=120, yield_ms=16`）從 Step 1 提升至固定 SPR **`19.14 rec/s` e2e / `23.47 rec/s` active**（+25.3%）、VARSPR **`41.13 rec/s` e2e / `51.75 rec/s` active**（+12.2%）。
  2. **花色同構零和長尾根治**：Step 1 固定 `SPR=9.0` 的 `1.54e-4` 尾差源於 `t=1`（`alpha=0`）時 `p * (1.0f / denom)` 不等於 `1.0f` 與 FP32 chance 不對稱累加序觸發轉牌策略破對稱；改回 `p / denom` 與 chance `double` 累加後，`spot 48`（`it=3`）零和從 `1.555e-3` 降至 `8.136e-8`、`1200` 局固定 SPR `zero_sum max = 5.672e-6`（**`0/1200 > 1e-4`**）、VARSPR `max = 7.928e-7`（**`0/1200 > 1e-4`**）。
- **PDCFR+ 實測裁決**：完整實作 unweighted `AlgoV2::PdcfrPlus` 與 reach-weighted `AlgoV2::PdcfrPlusReach`（Xu et al., IJCAI 2024），兩者皆確定性收斂（1000 迭代 `river_e2` 相對 2k 達 `0.00205 / 0.00068`、`turn_with_iso` 達 `0.00078 / 0.00156`）且零和 `<= 1.61e-8`；但在 100 筆正式 Turn 63–255 迭代對 2k Oracle 上全面落後 `postflop-solver` 版 `DCFR+`（`PDCFR+(2.3,5.0) 127` 中位數 `0.0244` vs `DCFR+ 127` `0.00839` / `DCFR+ 255` `0.00335`），故 `GpuV2Config::default()` 維持 `AlgoV2::DcfrPlus` / `n_iters=255`，保留 PDCFR+ 供研究選用。
- **驗證紀錄**：`cargo test --release -p slab-gpu-v2 --lib` **7/7 通過**（`ffi_spot_desc_size_matches_cpp`、`gpu_v2_e2_river_matches_cpu`、`gpu_v2_compact_vs_full_equivalence`、`gpu_v2_turn_with_iso_matches_cpu`、`gpu_v2_turn_iso_symmetry_and_zero_sum_at_alpha_zero`、`gpu_v2_multispot_mixed_buckets_and_varspr` [255 iters + batch-vs-solo 位元相等]、`gpu_v2_pdcfr_plus_converges_and_zero_sum`）。

### 模塊

- [cuda/v2_types.cuh](../../crates/slab-gpu-v2/cuda/v2_types.cuh)：新增 `ALGO_DCFR_PLUS` / `ALGO_PDCFR_PLUS` / `ALGO_PDCFR_PLUS_REACH`、`SpotDescV2::num_combinations` 升至 `double`（`static_assert(sizeof(SpotDescV2) == 216)`）、`BatchBuffersV2::algo`。
- [cuda/fold_fp32.cuh](../../crates/slab-gpu-v2/cuda/fold_fp32.cuh) & [cuda/showdown_fp32.cuh](../../crates/slab-gpu-v2/cuda/showdown_fp32.cuh)：`fold_warp/block<CF, ACC>` 與 `showdown_warp/block<CF, ACC>` 對累加器型別 `ACC`（`float` / `double`）模板化。
- [cuda/multispot_cfr.cu](../../crates/slab-gpu-v2/cuda/multispot_cfr.cu)：拆分 `multispot_cfr_kernel`（含 `down_hero_reach_fp32`、直接 `p / denom`、FP64 `NODE_FLAG_CHANCE` 累加）與 `multispot_eval_fp64_kernel`（`down_node_eval_fp64`/`up_node_eval_fp64`）；`GpuV2Context` 新增 `pred_regrets` 與 `hero_reach` device buffer。
- [src/ffi.rs](../../crates/slab-gpu-v2/src/ffi.rs)：同步 `ALGO_*` 常數、216B `SpotDescV2` 與 `BatchBuffersV2.algo` FFI 定義。
- [src/pack.rs](../../crates/slab-gpu-v2/src/pack.rs)：`PackedSpot::num_combinations: f64`、`discount_table_pdcfr_plus`、`PackedBatch::algo`。
- [src/lib.rs](../../crates/slab-gpu-v2/src/lib.rs)：匯出 `AlgoV2`、`GpuV2Config`（`algo`、`pdcfr_alpha=2.3`、`pdcfr_gamma=5.0`）、更新 `estimate_spot_vram_bytes`（含 `pred_regrets`/`hero_reach`）及 7 支單元測試。
- [src/bin/bench_v2.rs](../../crates/slab-gpu-v2/src/bin/bench_v2.rs)：支援 `--algo`、`--alpha`、`--gamma` CLI 切換。

## 2026-12-09 Step 1 初版架構實作與門檻驗證

### 架構

```
1326 權重 / 完整 SlabGame
  └─ compact_game_from_weights (僅保留 w > 0 私牌)
       └─ pack_spot (BFS topo/level_start、無哨兵 StrengthItemV2、HeroBoundV2、river/turn card buckets、river iso perm)
            └─ GpuV2Executor (依 stride 分三桶: <=64/256T, <=256/128T, >256/256T; LPT 降序 + VRAM sub-batch)
                 └─ CUDA multispot_dcfr_kernel<CF, BLOCK_THREADS, WARP_TERM> (1 block = 1 spot)
                      ├─ 單塊 <= target_chunk_ms (預設 120ms) + yield_ms (預設 16ms) 防 WDDM TDR 黑屏
                      ├─ down/up-sweep: warp-per-node (ln >= NUM_WARPS) / block-per-node
                      ├─ fold: 零 atomic card-bucket 前綴/加減 (fold_fp32_warp / fold_fp32_block)
                      ├─ showdown: O(1) HeroBoundV2 + warp/block scan (showdown_fp32_warp / showdown_fp32_block)
                      └─ 末輪平均策略直算 eval pass → 直接回傳 out_root_cfv[h0 + h1]
```

- **核心設計決定（Step 1 實測確認）**：
  - 計算全 FP32（零 `double`、零 `grid.sync()`）；`use_bf16_cf` 預設關閉（`false`），因實測 BF16 對 60 手 compact spot 僅快 ~4.3% 卻在窄範圍破 `zero-sum <= 1e-4`（`spot 0 = 9.77e-4`），純 FP32 達 `2.01e-8..1.89e-7` 且連續執行逐位元確定（`max_run_diff = 0.0`）。
  - `WARP_TERM = (max_m <= 256)` 讓單 warp 獨立處理 1 個 terminal（zero `__syncthreads()`），並於末輪各 terminal 自行歸零自身 `cfv_row[0..H_hero)`，移除每輪全樹歸零迴圈。
- **驗證紀錄（RTX 5070 Ti `sm_120`，CUDA 13.1）**：
  - `nvcc -Xptxas=-v`：12 個 kernel 變體 `95–110 regs`、`0 bytes spill stores/loads`。
  - `cargo test --release -p slab-gpu-v2 --lib`：4/4 通過（`gpu_v2_e2_river_matches_cpu`、`gpu_v2_turn_with_iso_matches_cpu`、`gpu_v2_compact_vs_full_equivalence`、`gpu_v2_multispot_mixed_buckets_and_varspr`），1-iter FP32 誤差 `7e-8..1.4e-7`，連續 255-iter 差異 `0.0`。
  - 正式 `forward_sparse_fractional_v2_orbit` Turn 基準（見 [slab-nn-export.md](./slab-nn-export.md)）：300 筆對 CPU 255 `rel_RMSE = 0.001580`（`p50 = 0.000003`、`p95 = 0.000034`、`bias = +6.911e-7`、`zero_sum_max = 9.144e-5`、`unreach = 0.0`）；1200 筆 VARSPR（`chunk=120ms, yield=16ms`）`active_gpu = 47.51 rec/s`、`e2e = 36.67 rec/s`、`max_zs = 6.357e-5`（0/1200 超 `1e-4`）；固定 SPR=9.0 為 `active_gpu = 20.38 rec/s`、`e2e = 15.27 rec/s`、`max_zs = 1.540e-4`（3/1200 超 `1e-4`）。

### 模塊

- [build.rs](../../crates/slab-gpu-v2/build.rs)：偵測 `CUDA_PATH`（預設 CUDA 13.1），以 `cc` 呼叫 `nvcc -std=c++17 -arch=sm_120 -O3 -Xptxas=-v` 編譯 `cuda/multispot_cfr.cu` 並連結 `cudart`。
- [cuda/v2_types.cuh](../../crates/slab-gpu-v2/cuda/v2_types.cuh)：`NodeV2`、`StrengthItemV2`、`HeroBoundV2`、`SpotDescV2`、`BatchBuffersV2`、`BatchTimingV2` ABI 與 `cf_load`/`cf_store`（`float` / `__nv_bfloat16`）。
- [cuda/fold_fp32.cuh](../../crates/slab-gpu-v2/cuda/fold_fp32.cuh)：`fold_fp32_warp` 與 `fold_fp32_block` 零 atomic card-bucket 排容 fold kernel。
- [cuda/showdown_fp32.cuh](../../crates/slab-gpu-v2/cuda/showdown_fp32.cuh)：`showdown_fp32_warp` 與 `showdown_fp32_block` warp-shuffle 前綴和 + `HeroBoundV2` showdown kernel。
- [cuda/multispot_cfr.cu](../../crates/slab-gpu-v2/cuda/multispot_cfr.cu)：`down_node_fp32`、`up_node_fp32`、`run_one_pass_fp32`、`multispot_dcfr_kernel`、`GpuV2Context`（grow-only device buffer 與自適應 chunk loop + host sleep）及 C ABI `slab_gpu_v2_{create,destroy,solve_batch}`。
- [src/ffi.rs](../../crates/slab-gpu-v2/src/ffi.rs)：Rust `#[repr(C)]` FFI 映射與 RAII `RawGpuV2Context`。
- [src/pack.rs](../../crates/slab-gpu-v2/src/pack.rs)：`nlp4`、`discount_table_dcfr`、`parse_card`、`compact_card_config_from_1326`、`compact_game_from_weights`、`pack_spot`（含 `turn_bucket_hdr`/`turn_bucket_opp_hand`）、`PackedBatch`。
- [src/lib.rs](../../crates/slab-gpu-v2/src/lib.rs)：`GpuV2Config`、`GpuV2BatchStats`、`GpuV2Executor`（3 桶 LPT 分批求解與 VRAM 上限保護）及 4 支 CUDA 單元測試。
- [src/bin/bench_v2.rs](../../crates/slab-gpu-v2/src/bin/bench_v2.rs)：獨立合成 Turn 稀疏測試基準執行檔。
