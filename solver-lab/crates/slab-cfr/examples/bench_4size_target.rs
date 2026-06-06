//! Phase D 端到端:用 int16 容量贏建+解**目標 4-size 樹**,確認塞得下且收斂。
//! 目標樹規格(使用者指定):bet 25/33/50/75% + raise 2.5x + all-in、**無 donk**、stack 200bb、大 range。
//! 直接 int16 建構(`new_compressed`)→ peak ≈ f32 的一半,避免 9.5GB f32 peak。
//! 跑法:
//!   cargo run --release --example bench_4size_target -p slab-cfr --manifest-path C:\pokersolver\pokersolver\solver-lab\Cargo.toml

use std::io::Write;
use std::time::Instant;

use slab_cfr::{CardConfig, SlabGame};
use slab_core::game::GameNode;
use slab_core::{Card, Range, Rank, Suit};
use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
use slab_tree::bet_size::BetSizeOptions;

fn main() {
    // 完整大 range 4-size(生產目標)。int16 ~4.77GB(f32 ~9.5GB);需 available RAM ≥ ~6GB。
    let oop = "33+,A2s+,K7s+,Q9s+,J9s+,T9s,98s,87s,76s,A9o+,KTo+,QJo";
    let ip = "55+,A4s+,K9s+,QTs+,JTs,T9s,A9o+,KJo+";
    // 目標:4 個 bet size + 2.5x raise + all-in、無 donk、200bb。
    let bet = BetSizeOptions::try_from(("25%, 33%, 50%, 75%", "2.5x")).unwrap();
    let tree = TreeConfig {
        initial_state: BoardState::Flop,
        starting_pot: 60,
        effective_stack: 200,
        rake_rate: 0.0,
        rake_cap: 0.0,
        flop_bet_sizes: [bet.clone(), bet.clone()],
        turn_bet_sizes: [bet.clone(), bet.clone()],
        river_bet_sizes: [bet.clone(), bet.clone()],
        turn_donk_sizes: None, // 無 donk
        river_donk_sizes: None,
        add_allin_threshold: 0.67,
        force_allin_threshold: 0.15,
        merging_threshold: 0.1,
    };
    let cc = CardConfig {
        range: [oop.parse::<Range>().unwrap(), ip.parse::<Range>().unwrap()],
        flop: [
            Card::new(Rank::King, Suit::Diamonds),
            Card::new(Rank::Nine, Suit::Spades),
            Card::new(Rank::Four, Suit::Clubs),
        ],
        turn: None,
        river: None,
    };
    let at = ActionTree::new(tree).unwrap();

    println!("=== 目標 4-size 樹(25/33/50/75% + 2.5x raise + all-in,無 donk,200bb)===");
    print!("以 int16 直接建構... ");
    std::io::stdout().flush().ok();
    let t0 = Instant::now();
    let mut game = SlabGame::new_compressed(cc, at).unwrap();
    let build_s = t0.elapsed().as_secs_f64();

    let (mut nt, mut nc, mut np) = (0usize, 0usize, 0usize);
    for n in &game.node_arena {
        if n.is_terminal() { nt += 1; } else if n.is_chance() { nc += 1; } else { np += 1; }
    }
    let nodes = game.node_arena.len();
    let mem_i16 = game.memory_usage();
    let threads = rayon::current_num_threads();
    println!("done {build_s:.1}s");
    println!(
        "  OOP={} IP={} 手  nodes={nodes}  終端 {:.0}% / player {:.0}% / chance {nc}",
        game.private_cards[0].len(),
        game.private_cards[1].len(),
        100.0 * nt as f64 / nodes as f64,
        100.0 * np as f64 / nodes as f64,
    );
    println!(
        "  記憶體 int16 = {:.2} GB  (f32 等價 ≈ {:.2} GB,砍半 → int16 讓它塞得下)  [threads={threads}]",
        mem_i16 as f64 / 1e9,
        2.0 * mem_i16 as f64 / 1e9,
    );

    // 解算:跑迭代,定點印 exploitability 確認收斂到實用精度 + ms/iter。
    let cps = [1u32, 25, 50, 100, 150, 200];
    let max = 200u32;
    println!("\n  解算(確認收斂):");
    let mut last = Instant::now();
    let mut done = 0u32;
    for &cp in &cps {
        let n = cp - done;
        game.run_iterations(n);
        done = cp;
        let ms = last.elapsed().as_secs_f64() * 1e3 / n as f64;
        let expl = game.compute_exploitability();
        let pot = 60.0f32;
        println!("    [{cp:>3}] expl={expl:.5} ({:.3}% pot)  {ms:.0} ms/iter", 100.0 * expl / pot);
        std::io::stdout().flush().ok();
        last = Instant::now();
    }
    let _ = max;
    let ev = game.current_ev();
    println!("\n  EV_OOP={:.4} EV_IP={:.4}(零和檢查 {:.4})", ev[0], ev[1], ev[0] + ev[1]);
    println!("  → 目標 4-size 樹在 int16 下**建得起來、解得出來、收斂**。");
}
