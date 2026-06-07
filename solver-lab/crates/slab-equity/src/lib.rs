//! `slab-equity` — 終端/showdown 節點 equity 計算。
//!
//! **data-only 純函式**(CPU 參考、正確性 oracle);**不依賴 `slab-equity-cuda`、不感知 GPU 後端**
//! ——後端切換由 `slab-cfr::SlabGame::evaluate` 協調(見 M3-D / N-M5 / R4-L1)。核心運算 =
//! `CFV(hero) = Σ_villain reach(villain) × equity(hero, villain)`,即 equity 矩陣 × reach 向量
//! → 天生適合 GPU 批次(架構書 §5)。
//!
//! 狀態:**M1-D 完成**(river 無 rake 的 fold + showdown 2-pass 純函式);
//! **M2-C 完成**(bunching 終端:inner_product / inner_product_cond + evaluate_*_bunching)。

// clippy:終端 fold/showdown 純函式參數本多(payoff/cfreach/per-hand offsets/strength…,對齊 oracle)→ 允許。
#![allow(clippy::too_many_arguments)]

mod evaluation;

pub use evaluation::{
    evaluate_fold_bunching, evaluate_showdown_bunching, inner_product, inner_product_cond,
    terminal_fold, terminal_showdown_norake,
};
