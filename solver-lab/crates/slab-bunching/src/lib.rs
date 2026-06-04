//! `slab-bunching` — 精確 bunching:`≤4` 家蓋牌範圍 → 精確組合數修正剩餘牌庫機率。
//!
//! **零啟發式、零抽象、零機率捷徑**;產出「修正過牌庫的 **HU** 解」(非多人解)。
//! 棄牌範圍只作**牌庫條件化**、**非賽局樹玩家**;修正後權重在 CPU 算好,再餵 equity
//! kernel(kernel 無需懂 bunching)。詳見 `Phase1-架構設計書.md` §6。
//!
//! 正確性驗收:終端 CFV 須逐數字對齊 Desktop Postflop bunching 輸出(M2 oracle)。
//!
//! 狀態:**M0 空殼**,實作於 M2。
