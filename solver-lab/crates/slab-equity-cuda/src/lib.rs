//! `slab-equity-cuda` — CUDA C++ equity kernel + **粗界面 FFI** 綁定。
//!
//! 邊界形狀:`batch_equity(packed) -> Vec<Cfv>`,**一次呼叫處理一整批終端節點**
//! (非每節點一次)→ 規避高頻 FFI 損耗。賽局樹/equity 表理想為「一次載入 GPU 常駐」。
//! 詳見 `Phase1-架構設計書.md` §5.2 / §5.3。
//!
//! ⚠️ **M0 不編譯 CUDA**(無 `build.rs`)。真正的 `nvcc` kernel build 於 **M3** 加入,
//! 目標 `sm_120`(Blackwell / RTX 50)+ CUDA Toolkit ≥12.8(本機已驗 **13.1**)。
//!
//! 狀態:**M0 空殼**。
