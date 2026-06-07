//! `slab-eval` — 手牌強度評估(7 取最佳 5、快速 rank)。
//!
//! **near-verbatim port from** postflop-solver `hand.rs` + `hand_table.rs`
//! (AGPL-3.0-or-later, © 2022 Wataru Inariba;詳見 `NOTICES.md`)→ 法律上構成 **AGPL 衍生作品**。
//! Robopoker `rbp-cards` 僅架構發想初期概念參考、**非移植來源**。詳見 `Phase1-架構設計書.md` §3、§8。
//!
//! 狀態:**M1-A1 完成**(評估器 + 4824 查表移植;窮舉類別計數 gate 見 `hand::tests::test_all_hands`)。

// clippy:`HAND_TABLE: [i32; 4824]` 是逐字移植的查表常數(const 內聯查表為刻意設計)→ 允許 `large_const_arrays`。
#![allow(clippy::large_const_arrays)]

mod hand;
mod hand_table;

pub use hand::Hand;
