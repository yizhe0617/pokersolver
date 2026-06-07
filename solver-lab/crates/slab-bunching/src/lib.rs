//! `slab-bunching` — 精確 bunching:`≤4` 家蓋牌範圍 → 精確組合數修正剩餘牌庫機率。
//!
//! **零啟發式、零抽象、零機率捷徑**;產出「修正過牌庫的 **HU** 解」(非多人解)。
//! 棄牌範圍只作**牌庫條件化**、**非賽局樹玩家**;修正後權重在 CPU 算好,再餵 equity
//! kernel(kernel 無需懂 bunching)。詳見 `Phase1-架構設計書.md` §6。
//!
//! 正確性驗收:終端 CFV 須逐數字對齊 postflop-solver bunching 輸出(M2 oracle)。
//!
//! 狀態:**M2-A 進行中** —— `atomic`(lock-free f32/f64)+ `comb`(組合數系統索引)已落地;
//! `data`(BunchingData 三相 inclusion-exclusion)移植中。多 fold(rayon)後續。
//!
//! 📌 整體 near-verbatim port from postflop-solver `src/{atomic_float,bunching}.rs`(AGPL 衍生)。

// clippy:組合數/inclusion-exclusion 熱迴圈刻意用 index loop(對齊 oracle、與 atomic 平行索引一致)→ 允許。
#![allow(clippy::needless_range_loop)]

mod atomic;
mod comb;
mod data;

pub use data::BunchingData;
