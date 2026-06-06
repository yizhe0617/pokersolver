//! Phase D int16 速度量測:大樹(遠超 LLC,memory-bound)f32 vs int16 的 ms/iter + 記憶體。
//! 假說:工作負載 memory-bandwidth-bound(thread 效率 45%)→ int16 減半 byte 流量 → 滿執行緒處更快。
//! 跑法:
//!   cargo run --release --example bench_int16_speed -p slab-cfr --manifest-path C:\pokersolver\pokersolver\solver-lab\Cargo.toml

use std::time::Instant;

use slab_cfr::{CardConfig, SlabGame};
use slab_core::{Card, Range, Rank, Suit};
use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
use slab_tree::bet_size::BetSizeOptions;

fn main() {
    let oop = "33+,A2s+,K7s+,Q9s+,J9s+,T9s,98s,87s,76s,A9o+,KTo+,QJo";
    let ip = "55+,A4s+,K9s+,QTs+,JTs,T9s,A9o+,KJo+";
    let bet = BetSizeOptions::try_from(("33%, 75%", "")).unwrap();
    let tree = TreeConfig {
        initial_state: BoardState::Flop,
        starting_pot: 60,
        effective_stack: 200,
        rake_rate: 0.0,
        rake_cap: 0.0,
        flop_bet_sizes: [bet.clone(), bet.clone()],
        turn_bet_sizes: [bet.clone(), bet.clone()],
        river_bet_sizes: [bet.clone(), bet.clone()],
        turn_donk_sizes: None,
        river_donk_sizes: None,
        add_allin_threshold: 0.0,
        force_allin_threshold: 0.0,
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
    let threads = rayon::current_num_threads();

    print!("building 2-size big flop... ");
    let mut game = SlabGame::new(cc, at).unwrap();
    let mem_f32 = game.memory_usage();
    println!("nodes={} threads={threads}", game.node_arena.len());

    let k = 10u32;
    // ── f32 ──
    game.run_iterations(2); // 暖機
    let t0 = Instant::now();
    game.run_iterations(k);
    let ms_f32 = t0.elapsed().as_secs_f64() * 1e3 / k as f64;
    println!("  f32  : {ms_f32:6.1} ms/iter  mem={:.0}MB", mem_f32 as f64 / 1e6);

    // ── int16(同樹 set_compression → 釋放 f32、配 int16、重置累積)──
    game.set_compression(true);
    let mem_i16 = game.memory_usage();
    game.run_iterations(2); // 暖機
    let t1 = Instant::now();
    game.run_iterations(k);
    let ms_i16 = t1.elapsed().as_secs_f64() * 1e3 / k as f64;
    println!("  int16: {ms_i16:6.1} ms/iter  mem={:.0}MB", mem_i16 as f64 / 1e6);

    println!(
        "\n  → int16 速度 {:.2}× ({:+.0}%)  記憶體 {:.0}% (砍半)  [threads={threads}]",
        ms_f32 / ms_i16,
        100.0 * (ms_f32 / ms_i16 - 1.0),
        100.0 * mem_i16 as f64 / mem_f32 as f64,
    );
}
