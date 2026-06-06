//! HS-DCFR vs 固定 DCFR+ 收斂比較(exploitability-vs-iterations)。驗「同 Nash + 是否更快」。
//! 跑法:
//!   cargo run --release --example bench_hs_dcfr -p slab-cfr --manifest-path C:\pokersolver\pokersolver\solver-lab\Cargo.toml

use slab_cfr::{CardConfig, SlabGame};
use slab_core::{Card, Rank, Suit};
use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
use slab_tree::bet_size::BetSizeOptions;

fn tree(sizes: &str, pot: i32, stack: i32) -> TreeConfig {
    let bet = BetSizeOptions::try_from((sizes, "")).unwrap();
    TreeConfig {
        initial_state: BoardState::Flop,
        starting_pot: pot,
        effective_stack: stack,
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
    }
}

fn flop_kd9s4c() -> [Card; 3] {
    [
        Card::new(Rank::King, Suit::Diamonds),
        Card::new(Rank::Nine, Suit::Spades),
        Card::new(Rank::Four, Suit::Clubs),
    ]
}

fn e3() -> (CardConfig, ActionTree) {
    let cc = CardConfig {
        range: ["QQ,99,AQs,KQs".parse().unwrap(), "QQ,99,AQs,KQs".parse().unwrap()],
        flop: [
            Card::new(Rank::Queen, Suit::Hearts),
            Card::new(Rank::Eight, Suit::Diamonds),
            Card::new(Rank::Three, Suit::Clubs),
        ],
        turn: None,
        river: None,
    };
    (cc, ActionTree::new(tree("75%", 60, 200)).unwrap())
}

fn big() -> (CardConfig, ActionTree) {
    let cc = CardConfig {
        range: [
            "33+,A2s+,K7s+,Q9s+,J9s+,T9s,98s,87s,76s,A9o+,KTo+,QJo".parse().unwrap(),
            "55+,A4s+,K9s+,QTs+,JTs,T9s,A9o+,KJo+".parse().unwrap(),
        ],
        flop: flop_kd9s4c(),
        turn: None,
        river: None,
    };
    (cc, ActionTree::new(tree("75%", 60, 200)).unwrap())
}

fn run(label: &str, spot: fn() -> (CardConfig, ActionTree), variant: Option<(u32, f64)>, n: u32) {
    let (cc, at) = spot();
    let mut game = SlabGame::new(cc, at).unwrap();
    if let Some((nn, g0)) = variant {
        game.hs_dcfr_n = Some(nn);
        game.hs_gamma0 = g0;
    }
    let cps = [25u32, 50, 100, 200, 500, 1000];
    print!("{label:>14}: ");
    let mut ci = 0;
    for t in 0..n {
        game.solve_iteration(t);
        if ci < cps.len() && t + 1 == cps[ci] {
            print!("[{}]={:.5} ", cps[ci], game.compute_exploitability());
            ci += 1;
        }
    }
    game.finalize();
    println!("| EV_OOP={:.6}", game.current_ev()[0]);
}

fn main() {
    let n = 1000u32;
    println!("== e3 flop(15 手;oracle EV_OOP=-0.557303)==");
    run("fixed", e3, None, n);
    run("HS(30)", e3, Some((n, 30.0)), n);
    run("HS(15)", e3, Some((n, 15.0)), n);

    println!("\n== big flop(OOP~250 / IP~189 手,單 75% bet)==");
    run("fixed", big, None, n);
    run("HS(30)", big, Some((n, 30.0)), n);
    run("HS(15)", big, Some((n, 15.0)), n);
}
