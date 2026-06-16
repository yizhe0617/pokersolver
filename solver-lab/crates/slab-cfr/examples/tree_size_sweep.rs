//! Bet-size 抽象 × EV 量測 spike(2026-06-15,優化路徑 #1)。
//! 目的:量「下注尺寸數 / merging 門檻」對 ①節點數 ②記憶體 ③解算時間 ④賽局價值(EV)偏移 的 tradeoff,
//! 用來定 on-demand 解庫的「標準下注樹」。**只用 public API、不改引擎、不碰 bit-identity gate**
//! (換 TreeConfig = 換一棵樹,不是破數值路徑;oracle gate 守的是「給定樹」的數值)。
//!
//! 指標說明:
//!  - 節點/記憶體/build:純建樹即得(flop 規模級的省,免解算)。
//!  - EV 偏移:各變體解到「同 exploitability 目標」後的根賽局價值 current_ev()[OOP],對「最豐富樹」之差。
//!    這是「加/減尺寸讓賽局價值變動多少」的實務判準(嚴格抽象成本 = 小樹策略在全樹的可剝削度,屬後續)。
//! 跑法:
//!   cargo run --release --example tree_size_sweep -p slab-cfr --manifest-path C:/pokersolver/pokersolver/solver-lab/Cargo.toml

// 模組 doc 清單沿用 lib 排版風格;比照 slab-cfr lib crate-level allow。
#![allow(clippy::doc_lazy_continuation)]

use std::io::Write;
use std::time::Instant;

use slab_cfr::{CardConfig, SlabGame};
use slab_core::{Card, Range, Rank, Suit};
use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
use slab_tree::bet_size::BetSizeOptions;

const OOP: &str = "33+,A2s+,K7s+,Q9s+,J9s+,T9s,98s,87s,76s,A9o+,KTo+,QJo";
const IP: &str = "55+,A4s+,K9s+,QTs+,JTs,T9s,A9o+,KJo+";

struct Variant {
    label: &'static str,
    sizes: &'static str,
    merge: f64,
}

fn build(init: BoardState, sizes: &str, merge: f64, turn: bool, river: bool) -> (SlabGame, f64) {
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
        merging_threshold: merge,
    };
    let card_config = CardConfig {
        range: [OOP.parse::<Range>().unwrap(), IP.parse::<Range>().unwrap()],
        flop: [
            Card::new(Rank::King, Suit::Diamonds),
            Card::new(Rank::Nine, Suit::Spades),
            Card::new(Rank::Four, Suit::Clubs),
        ],
        turn: if turn { Some(Card::new(Rank::Two, Suit::Hearts)) } else { None },
        river: if river { Some(Card::new(Rank::Seven, Suit::Diamonds)) } else { None },
    };
    let action_tree = ActionTree::new(tree).unwrap();
    let t0 = Instant::now();
    let game = SlabGame::new(card_config, action_tree).unwrap();
    (game, t0.elapsed().as_secs_f64() * 1e3)
}

fn main() {
    let variants = [
        Variant { label: "lean  1-size (66%)        ", sizes: "66%", merge: 0.1 },
        Variant { label: "med   2-size (33,75)      ", sizes: "33%, 75%", merge: 0.1 },
        Variant { label: "rich  3-size (33,50,75)   ", sizes: "33%, 50%, 75%", merge: 0.1 },
        Variant { label: "rich  3-size +merge0.15   ", sizes: "33%, 50%, 75%", merge: 0.15 },
        Variant { label: "rich  3-size +merge0.25   ", sizes: "33%, 50%, 75%", merge: 0.25 },
    ];
    let pot = 60.0f64; // 根底池(% pot 基準)

    // ── TURN-initial:完整 sweep(可解;節點/記憶體/解時間/EV)──
    // 解到同一 exploitability 目標 → 公平比較同等解算品質下的賽局價值。
    println!("=== TURN-initial sweep(解到 expl≤0.02 chips ≈ 0.03% pot;EV=current_ev[OOP])===");
    println!("  {:30} {:>9} {:>9} {:>8} {:>8} {:>10} {:>11} {:>10}", "variant", "nodes", "mem(MB)", "build", "solve", "expl", "EV_oop", "ΔEV vs rich");
    let ref_idx = 2; // "rich 3-size merge0.1" 為最豐富參考
    // 先解參考,取得 ref_ev
    let ref_ev: f64 = {
        let v = &variants[ref_idx];
        let (mut g, _b) = build(BoardState::Turn, v.sizes, v.merge, true, false);
        g.solve(2000, 0.02);
        g.current_ev()[0] as f64
    };
    for v in &variants {
        let (mut g, build_ms) = build(BoardState::Turn, v.sizes, v.merge, true, false);
        let nodes = g.node_arena.len();
        let mem = g.memory_usage() as f64 / 1e6;
        let t0 = Instant::now();
        let expl = g.solve(2000, 0.02);
        let solve_ms = t0.elapsed().as_secs_f64() * 1e3;
        let ev = g.current_ev()[0] as f64;
        let dev = ev - ref_ev;
        let dev_pct = dev.abs() / pot * 100.0;
        println!(
            "  {:30} {:>9} {:>9.1} {:>7.0}m {:>7.0}m {:>10.5} {:>11.4} {:>+8.4} ({:.3}%)",
            v.label, nodes, mem, build_ms, solve_ms, expl, ev, dev, dev_pct
        );
        std::io::stdout().flush().ok();
    }

    // ── FLOP-initial:build-only(規模級節點/記憶體省;解算太慢不在此 sweep)──
    println!("\n=== FLOP-initial sweep(build-only:節點/記憶體 = flop-lib 建庫成本與容量的直接驅動)===");
    println!("  {:30} {:>10} {:>10} {:>9}  {:>8}", "variant", "nodes", "mem(MB)", "build", "vs rich");
    let ref_nodes: f64 = {
        let v = &variants[ref_idx];
        let (g, _b) = build(BoardState::Flop, v.sizes, v.merge, false, false);
        g.node_arena.len() as f64
    };
    for v in &variants {
        let (g, build_ms) = build(BoardState::Flop, v.sizes, v.merge, false, false);
        let nodes = g.node_arena.len();
        let mem = g.memory_usage() as f64 / 1e6;
        let ratio = ref_nodes / nodes as f64;
        println!(
            "  {:30} {:>10} {:>10.0} {:>8.0}m  {:>6.2}× 小",
            v.label, nodes, mem, build_ms, ratio
        );
        std::io::stdout().flush().ok();
    }
}
