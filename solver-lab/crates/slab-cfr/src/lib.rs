// crates/slab-cfr/src/lib.rs
//
// slab-cfr — DCFR+ 主迴圈、遊戲狀態、節點 arena
//
// M1-C 新增模組:node.rs / game.rs / storage.rs
// M1-E:solver.rs(DCFR+ 求解迴圈;solve_iteration/run_iterations。exploitability/finalize 待 E1b)

pub mod compress;
pub mod node;
pub mod game;
pub mod solver;
pub mod storage;

pub use node::SlabNode;
pub use game::{CardConfig, SlabGame};
pub use storage::STORAGE_MODEL;
