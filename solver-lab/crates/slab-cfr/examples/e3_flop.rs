//! M1-G E3 數值驗收:slab 端 flop-initial 輸出(與 oracle `slab_e3_flop.rs` 同 spot)。
//! 跑法:
//!   cargo run --release --example e3_flop -p slab-cfr --manifest-path C:\pokersolver\pokersolver\solver-lab\Cargo.toml

use slab_cfr::{CardConfig, SlabGame};
use slab_core::{Card, Range, Rank, Suit};
use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
use slab_tree::bet_size::BetSizeOptions;

fn main() {
    let card_config = CardConfig {
        // 對稱 spot(雙方同範圍)→ 僅位置小邊、必有 check-down 到河 + showdown + 混合
        range: [
            "QQ,99,AQs,KQs".parse::<Range>().unwrap(),
            "QQ,99,AQs,KQs".parse::<Range>().unwrap(),
        ],
        flop: [
            Card::new(Rank::Queen, Suit::Hearts),
            Card::new(Rank::Eight, Suit::Diamonds),
            Card::new(Rank::Three, Suit::Clubs),
        ],
        turn: None,
        river: None,
    };

    let bet_sizes = BetSizeOptions::try_from(("75%", "")).unwrap();
    let config = TreeConfig {
        initial_state: BoardState::Flop,
        starting_pot: 60,
        effective_stack: 200,
        rake_rate: 0.0,
        rake_cap: 0.0,
        flop_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
        turn_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
        river_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
        turn_donk_sizes: None,
        river_donk_sizes: None,
        add_allin_threshold: 0.0,
        force_allin_threshold: 0.0,
        merging_threshold: 0.1,
    };
    let action_tree = ActionTree::new(config).unwrap();

    let mut game = SlabGame::new(card_config, action_tree).unwrap();
    let exploitability = game.solve(1000, 0.0);
    let cev = game.current_ev();

    let num_hands = game.private_cards[0].len();
    let strat = game.root_average_strategy();
    let num_actions = strat.len() / num_hands;
    let iw0 = &game.initial_weights[0];
    let wsum: f64 = iw0.iter().map(|&w| w as f64).sum();
    let mut freq = vec![0.0f64; num_actions];
    for (a, f) in freq.iter_mut().enumerate() {
        let mut s = 0.0f64;
        for h in 0..num_hands {
            s += strat[a * num_hands + h] as f64 * iw0[h] as f64;
        }
        *f = s / wsum;
    }

    println!("EXPLOITABILITY {exploitability:.6}");
    println!("CURRENT_EV_OOP {:.6}", cev[0]);
    println!("CURRENT_EV_IP {:.6}", cev[1]);
    println!("NUM_OOP_HANDS {num_hands}");
    println!("NUM_IP_HANDS {}", game.private_cards[1].len());

    let children = game.node_arena[game.root_index].children.clone();
    print!("ROOT_ACTIONS");
    for c in children {
        print!(" {:?}", game.node_arena[c].prev_action);
    }
    println!();
    print!("ROOT_FREQ");
    for f in &freq {
        print!(" {f:.6}");
    }
    println!();
}
