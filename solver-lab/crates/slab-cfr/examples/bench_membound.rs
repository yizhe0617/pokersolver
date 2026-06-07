//! Phase C 判別:生產目標樹是 compute-bound 還是 memory-bandwidth-bound?
//! 方法:同一棵大樹(遠超 LLC)在不同執行緒數下量 ms/iter。
//!   - 線性擴展(thread×N → 時間/N)→ compute-bound → SIMD 有意義。
//!   - 次線性 / 飽和(加執行緒時間不降)→ memory-bandwidth-bound → int16 才是加速槓桿。
//! 跑法(各別設執行緒數,觀察 ms/iter 擴展):
//!   $env:RAYON_NUM_THREADS=1;  cargo run --release --example bench_membound -p slab-cfr --manifest-path C:\pokersolver\pokersolver\solver-lab\Cargo.toml
//!   $env:RAYON_NUM_THREADS=2;  ...
//!   Remove-Item Env:RAYON_NUM_THREADS; ...  (滿執行緒)

// clippy:doc 清單後段落沿用現排版(純 doc 風格,零行為)。
#![allow(clippy::doc_lazy_continuation)]

use std::time::Instant;

use slab_cfr::{CardConfig, SlabGame};
use slab_core::game::GameNode;
use slab_core::{Card, Range, Rank, Suit};
use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
use slab_tree::bet_size::BetSizeOptions;

fn main() {
    // 生產目標的縮影:大 range(~250/189 手)、無 bunching、全街、單一 size 控樹規模到「夠大但可重複跑」。
    // 2-size flop 全街即遠超 LLC(~GB 級工作集)→ 足以暴露頻寬瓶頸。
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
    let t0 = Instant::now();
    let mut game = SlabGame::new(cc, at).unwrap();
    let build_s = t0.elapsed().as_secs_f64();

    let (mut nt, mut nc, mut np) = (0usize, 0usize, 0usize);
    for n in &game.node_arena {
        if n.is_terminal() { nt += 1; } else if n.is_chance() { nc += 1; } else { np += 1; }
    }
    let nodes = game.node_arena.len();
    println!(
        "done {build_s:.1}s | nodes={nodes} mem={:.0}MB (term {:.0}% / player {:.0}% / chance {nc}) | RAYON_THREADS={threads}",
        game.memory_usage() as f64 / 1e6,
        100.0 * nt as f64 / nodes as f64,
        100.0 * np as f64 / nodes as f64,
    );

    // 暖機 2 迭代(填快取 / 觸發 first-touch 配置),再量 K 迭代均時。
    game.run_iterations(2);
    let k = 8u32;
    let t1 = Instant::now();
    game.run_iterations(k);
    let ms = t1.elapsed().as_secs_f64() * 1e3 / k as f64;
    println!("  {k}-iter avg: {ms:.1} ms/iter   [threads={threads}]");
}
