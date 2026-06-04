//! `slab-equity` — 終端/showdown 節點 equity 計算。
//!
//! 提供 **CPU 參考實作**(正確性 oracle)與 **GPU 後端**(`slab-equity-cuda`)兩條路;
//! 兩者結果須一致(M3 驗收)。核心運算 = `CFV(hero) = Σ_villain reach(villain) ×
//! equity(hero, villain)`,即 equity 矩陣 × reach 向量 → 天生適合 GPU 批次(架構書 §5)。
//!
//! 狀態:**M0 空殼**。CPU 參考於 M1、GPU 後端於 M3。
