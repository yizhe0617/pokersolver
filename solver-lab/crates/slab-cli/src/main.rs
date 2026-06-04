//! `slab-cli` — live 介面(stdio/JSON),鏡像 TexasSolver `console_solver` 驅動模式。
//!
//! 🔒 進程邊界:pokersolver 以**子進程 + JSON 指令**驅動(不共用程式碼、守隔離鐵律);
//! 是否接回由 pokersolver 那一側自行決定。詳見 `Phase1-架構設計書.md` §7.2。
//!
//! 狀態:**M0 空殼**,協定與常駐重用於 M4。

fn main() {
    println!("slab-cli (solver-lab Phase 1 / Tier A+) — M0 骨架,引擎尚未實作。");
}
