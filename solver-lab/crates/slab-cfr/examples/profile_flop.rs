//! 實機熱點 profile(2026-06-15):量 X1/X2/X3 後**現在**的 per-iter 時間 + 節點型別分佈 + 記憶體,
//! 涵蓋 flop / turn / river 三種起始(river/turn 是 study UI 即時解的主用例)。非數值驗收、不改引擎。
//! 跑法:
//!   cargo run --release --example profile_flop -p slab-cfr --manifest-path C:\pokersolver\pokersolver\solver-lab\Cargo.toml

// run() 參數本多(example 量測工具,非引擎熱函式);比照 slab-cfr lib crate-level allow。
#![allow(clippy::too_many_arguments)]

use std::io::Write;
use std::time::Instant;

use slab_cfr::{CardConfig, SlabGame};
use slab_core::game::GameNode;
use slab_core::{Card, Range, Rank, Suit};
use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
use slab_tree::bet_size::BetSizeOptions;

fn run(label: &str, init: BoardState, oop: &str, ip: &str, sizes: &str, turn: bool, river: bool, k: u32) {
    let bet = BetSizeOptions::try_from((sizes, "2.5x")).unwrap();
    let tree = TreeConfig {
        initial_state: init,
        starting_pot: 60,
        effective_stack: 200,
        rake_rate: 0.0,
        rake_cap: 0.0,
        flop_bet_sizes: [bet.clone(), bet.clone()],
        turn_bet_sizes: [bet.clone(), bet.clone()],
        river_bet_sizes: [bet.clone(), bet.clone()],
        turn_donk_sizes: None,
        river_donk_sizes: None,
        add_allin_threshold: 0.67,
        force_allin_threshold: 0.15,
        merging_threshold: 0.1,
    };
    let card_config = CardConfig {
        range: [oop.parse::<Range>().unwrap(), ip.parse::<Range>().unwrap()],
        flop: [
            Card::new(Rank::King, Suit::Diamonds),
            Card::new(Rank::Nine, Suit::Spades),
            Card::new(Rank::Four, Suit::Clubs),
        ],
        turn: if turn { Some(Card::new(Rank::Two, Suit::Hearts)) } else { None },
        river: if river { Some(Card::new(Rank::Seven, Suit::Diamonds)) } else { None },
    };
    let action_tree = ActionTree::new(tree).unwrap();

    print!("=== {label} (sizes {sizes}+2.5x+allin)  building... ");
    std::io::stdout().flush().ok();
    let t0 = Instant::now();
    let mut game = SlabGame::new(card_config, action_tree).unwrap();
    let build_ms = t0.elapsed().as_secs_f64() * 1e3;

    let (mut nt, mut nc, mut np) = (0usize, 0usize, 0usize);
    for n in &game.node_arena {
        if n.is_terminal() { nt += 1; } else if n.is_chance() { nc += 1; } else { np += 1; }
    }
    let nodes = game.node_arena.len();
    println!("done {build_ms:.0} ms");
    println!(
        "    OOP={} IP={}  nodes={nodes} (terminal {nt}={:.0}% / player {np}={:.0}% / chance {nc}={:.0}%)  mem={:.0} MB",
        game.private_cards[0].len(), game.private_cards[1].len(),
        100.0 * nt as f64 / nodes as f64, 100.0 * np as f64 / nodes as f64, 100.0 * nc as f64 / nodes as f64,
        game.memory_usage() as f64 / 1e6,
    );

    // 暖機 1 迭代(配置/快取就緒)後計時。
    game.run_iterations(1);
    let t1 = Instant::now();
    game.run_iterations(k);
    let per = t1.elapsed().as_secs_f64() * 1e3 / k as f64;
    println!("    {k} iters: {per:.2} ms/iter  → 200 iters ≈ {:.2} s, 1000 ≈ {:.1} s", per * 200.0 / 1e3, per * 1000.0 / 1e3);
    // compute_exploitability = 2× best_cfv_recursive(exploitability 路徑,每 10 迭代跑);量重排後成本。
    let t2 = Instant::now();
    let expl = game.compute_exploitability();
    let expl_ms = t2.elapsed().as_secs_f64() * 1e3;
    println!("    compute_exploitability: {expl_ms:.2} ms (expl={expl:.5})\n");
    std::io::stdout().flush().ok();
}

fn main() {
    // 中等真實範圍(~數百 combo);rainbow Kd9s4c。
    let oop = "33+,A2s+,K7s+,Q9s+,J9s+,T9s,98s,87s,76s,A9o+,KTo+,QJo";
    let ip = "55+,A4s+,K9s+,QTs+,JTs,T9s,A9o+,KJo+";

    // river / turn 起始 = UI 即時解主用例;flop 起始 = 最重(2 層 chance)。
    run("river-initial", BoardState::River, oop, ip, "33%, 75%", true, true, 200);
    run("turn-initial ", BoardState::Turn, oop, ip, "33%, 75%", true, false, 100);
    run("flop 2-size  ", BoardState::Flop, oop, ip, "33%, 75%", false, false, 30);
    run("flop 3-size  ", BoardState::Flop, oop, ip, "33%, 50%, 75%", false, false, 20);
}
