//! 真實規模 flop benchmark:量 (節點數 / 型別分佈 / 記憶體 / 單迭代時間),非數值驗收。
//! 跑法:
//!   cargo run --release --example bench_flop_real -p slab-cfr --manifest-path C:\pokersolver\pokersolver\solver-lab\Cargo.toml
//!
//! Phase-0 基準:量 2→3→4 size(全街)的縮放,看 4-size 目標樹在 f32 下是否塞得下(逐配置 flush,
//! 即使 4-size OOM,前面數據仍留)。樹:raise 2.5x + all-in、**無 donk**、stack 200bb、rainbow Kd9s4c。
//! (終端/內部/chance 佔比已一次性差分插樁量過:終端 ~56% / 內部 ~42% / chance ~2%,見 README §11。)

use std::io::Write;
use std::time::Instant;

use slab_cfr::{CardConfig, SlabGame};
use slab_core::game::GameNode;
use slab_core::{Card, Range, Rank, Suit};
use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
use slab_tree::bet_size::BetSizeOptions;

fn bench(label: &str, oop: &str, ip: &str, sizes: &str, k: u32) {
    let bet = BetSizeOptions::try_from((sizes, "2.5x")).unwrap();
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
        turn: None,
        river: None,
    };
    let action_tree = ActionTree::new(tree).unwrap();

    println!("=== {label}(bet sizes: {sizes} + 2.5x raise + all-in,全街)===");
    print!("  building... ");
    std::io::stdout().flush().ok();
    let t0 = Instant::now();
    let mut game = SlabGame::new(card_config, action_tree).unwrap();
    let build_ms = t0.elapsed().as_secs_f64() * 1e3;

    let (mut nt, mut nc, mut np) = (0usize, 0usize, 0usize);
    for n in &game.node_arena {
        if n.is_terminal() {
            nt += 1;
        } else if n.is_chance() {
            nc += 1;
        } else {
            np += 1;
        }
    }
    let nodes = game.node_arena.len();
    println!(
        "done {build_ms:.0} ms\n  OOP={} IP={}  nodes={nodes}  memory={:.0} MB  (terminal {:.0}% / player {:.0}% / chance {nc})",
        game.private_cards[0].len(),
        game.private_cards[1].len(),
        game.memory_usage() as f64 / 1e6,
        100.0 * nt as f64 / nodes as f64,
        100.0 * np as f64 / nodes as f64,
    );
    std::io::stdout().flush().ok();

    let t1 = Instant::now();
    game.run_iterations(k);
    let ms = t1.elapsed().as_secs_f64() * 1e3 / k as f64;
    println!("  {k} iters:{ms:.1} ms/iter(1000 ≈ {:.0} s)", ms);
    println!();
    std::io::stdout().flush().ok();
}

fn main() {
    let oop = "33+,A2s+,K7s+,Q9s+,J9s+,T9s,98s,87s,76s,A9o+,KTo+,QJo";
    let ip = "55+,A4s+,K9s+,QTs+,JTs,T9s,A9o+,KJo+";

    // 漸增 size(全街),逐配置 flush。4-size 是目標樹(25/33/50/75)。
    bench("2-size", oop, ip, "33%, 75%", 10);
    bench("3-size", oop, ip, "33%, 50%, 75%", 10);
    bench("4-size 目標", oop, ip, "25%, 33%, 50%, 75%", 8);
}
