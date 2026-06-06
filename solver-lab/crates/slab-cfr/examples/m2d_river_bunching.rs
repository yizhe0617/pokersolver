//! M2-D 數值驗收:slab 端輸出(與 oracle `slab_m2d_river_bunching.rs` 同 spot、同 fold range、同格式)。
//!
//! 跑法:
//!   cargo run --release --example m2d_river_bunching --manifest-path C:\pokersolver\pokersolver\solver-lab\Cargo.toml -p slab-cfr
//!
//! 與 oracle harness 並排比對:exploitability、current_ev[OOP/IP]、root 頻率。
//! 永久 gate 見 slab-cfr 整合測試 `m2d_oracle_river_bunching_cross_validation`(內含 oracle 常數)。

use slab_bunching::BunchingData;
use slab_cfr::{CardConfig, SlabGame};
use slab_core::{Card, Range, Rank, Suit};
use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
use slab_tree::bet_size::{BetSizeOptions, DonkSizeOptions};

const FOLD_RANGE: &str = "22+,A2s+,A8o+,K9s+,KTo+,Q9s+,QJo,J9s+,T9s,98s,87s,76s,65s,54s";

fn main() {
    let flop = [
        Card::new(Rank::Ten, Suit::Diamonds),
        Card::new(Rank::Nine, Suit::Diamonds),
        Card::new(Rank::Six, Suit::Hearts),
    ];
    let card_config = CardConfig {
        range: [
            "66+,A8s+,A5s-A4s,AJo+,K9s+,KQo,QTs+,JTs,96s+,85s+,75s+,65s,54s"
                .parse::<Range>()
                .unwrap(),
            "QQ-22,AQs-A2s,ATo+,K5s+,KJo+,Q8s+,J8s+,T7s+,96s+,86s+,75s+,64s+,53s+"
                .parse::<Range>()
                .unwrap(),
        ],
        flop,
        turn: Some(Card::new(Rank::Queen, Suit::Clubs)),
        river: Some(Card::new(Rank::Two, Suit::Clubs)),
    };

    let bet_sizes = BetSizeOptions::try_from(("60%, e, a", "2.5x")).unwrap();
    let donk_sizes = DonkSizeOptions::try_from("50%").unwrap();
    let config = TreeConfig {
        initial_state: BoardState::River,
        starting_pot: 200,
        effective_stack: 900,
        rake_rate: 0.0,
        rake_cap: 0.0,
        flop_bet_sizes: Default::default(),
        turn_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
        river_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
        turn_donk_sizes: None,
        river_donk_sizes: Some(donk_sizes),
        add_allin_threshold: 1.5,
        force_allin_threshold: 0.15,
        merging_threshold: 0.1,
    };
    let action_tree = ActionTree::new(config).unwrap();

    let mut game = SlabGame::new(card_config, action_tree).unwrap();

    // bunching:1 家蓋牌(與 oracle harness 同範圍)
    let fold_range: Range = FOLD_RANGE.parse().unwrap();
    let mut data = BunchingData::new(&[fold_range], flop).unwrap();
    data.process();
    game.set_bunching_effect(&data).unwrap();

    let exploitability = game.solve(2000, 0.0);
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

    println!("FOLD_RANGE {FOLD_RANGE}");
    println!("BUNCHING_NUM_COMBINATIONS {:.1}", game.bunching_num_combinations);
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
