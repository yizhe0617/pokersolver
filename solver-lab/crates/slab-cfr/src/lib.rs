// crates/slab-cfr/src/lib.rs
//
// slab-cfr — DCFR+ 主迴圈、遊戲狀態、節點 arena
//
// M1-C 新增模組:node.rs / game.rs / storage.rs
// M1-E:solver.rs(DCFR+ 求解迴圈;solve_iteration/run_iterations。exploitability/finalize 待 E1b)

// clippy 風格決議(已驗證引擎的刻意風格;非預設加速、refactor 無益且有擾動位元風險):
//   - `needless_range_loop`:DCFR+/equity 熱迴圈刻意用 index loop(per-hand 對應、與平行 chunk 索引一致)。
//   - `too_many_arguments`:solver/評估熱函式參數本多(避免額外結構體配置)。
//   - `excessive_precision`:oracle 黃金常數(測試)以全精度書寫(= 文件化 oracle 輸出,值不變)。
//   - `field_reassign_with_default`:測試以 `default()` + 逐欄賦值建 SlabNode 較清楚(僅測試 setup)。
//   - `unnecessary_unwrap`:評估路徑保留 `.expect("...")` 防禦性斷言(documents invariant;分支已先檢 None)。
//   - `doc_lazy_continuation`:doc 註解的清單後段落沿用現排版(純 doc 風格,零行為)。
#![allow(
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::excessive_precision,
    clippy::field_reassign_with_default,
    clippy::unnecessary_unwrap,
    clippy::doc_lazy_continuation
)]

pub mod compress;
pub mod game;
pub mod node;
// Spike B(2026-06-15):顯式 SIMD node-CFV reduction(繞 LLVM 別名牆;逐位元安全,僅 no-lock 熱路徑)。
pub mod simd;
pub mod solver;

pub mod storage;
// M3 Phase 1(S1):從 SlabGame 抽取 river GPU CFR 上傳資料(僅 gpu feature;純讀、不改既有引擎)。
#[cfg(feature = "gpu")]
pub mod gpu_export;
#[cfg(feature = "gpu")]
pub use gpu_export::{
    validate_gpu_host_sleep_ms, GpuCudaEventProfiler, GpuCudaEventWaveRecord, GpuWeightBatchTiming,
    DEFAULT_GPU_HOST_SLEEP_MS, GPU_CUDA_EVENT_PROFILE_ERROR,
};
// M3 M1:dense 終端(thread-per-row-transposed)上傳資料建構 + 對齊 gate(純讀、不改既有引擎)。
#[cfg(feature = "gpu")]
pub mod gpu_dense_terminal;

// Tier B(DDLS + CFVnet):opt-in `tier-b` feature。**加性**模組 —— 街道邊界截斷 + CfvNet splice;
// **絕不修改** solve_recursive/evaluate_terminal/cfvalue_recursive/best_cfv_recursive(locked oracle)。
// feature off(預設)時不編入 → 既有 20 CPU + 6 GPU oracle gate 路徑逐位元不變。
#[cfg(feature = "tier-b")]
pub mod ddls;

pub use game::{CardConfig, SlabGame};
pub use node::SlabNode;
pub use storage::STORAGE_MODEL;
