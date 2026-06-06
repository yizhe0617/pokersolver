//! `slab-tree` — HU 後翻賽局樹建構。
//!
//! 節點 = chance(發牌)/ 決策(check/bet/call/raise/fold)/ 終端(showdown/fold)。
//! 下注尺寸樹可配置;raise-cap≤3→all-in、Force Donk Check 做成「選單開關」(Shark 式)。
//! ⚠️ A+ 無記憶體牆 → 剪枝是「加速選項」非被迫(架構書 §4.1)。
//!
//! 狀態:**M1-B**(B1 BetSize + B2 ActionTree near-verbatim port from postflop-solver)。

pub mod action_tree;
pub mod bet_size;

pub use action_tree::{ActionTree, BoardState, TreeConfig};
pub use bet_size::{BetSize, BetSizeOptions, DonkSizeOptions};