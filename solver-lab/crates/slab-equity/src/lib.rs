//! `slab-equity` — 終端/showdown 節點 equity 計算。
//!
//! **data-only 純函式**(CPU 參考、正確性 oracle);**不依賴 `slab-equity-cuda`、不感知 GPU 後端**
//! ——後端切換由 `slab-cfr::SlabGame::evaluate` 協調(見 M3-D / N-M5 / R4-L1)。核心運算 = `CFV(hero) = Σ_villain reach(villain) ×
//! equity(hero, villain)`,即 equity 矩陣 × reach 向量 → 天生適合 GPU 批次(架構書 §5)。
//!
//! 狀態:**M0 空殼**。CPU data-only 純函式於 M1;GPU(`slab-equity-cuda`)由 `slab-cfr` 在 M3 呼叫。
