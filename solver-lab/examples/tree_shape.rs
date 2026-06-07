use slab_cfr::game::{SlabGame, CardConfig};
use slab_core::{Card, Rank, Suit};
use slab_core::game::{PLAYER_TERMINAL_FLAG, PLAYER_CHANCE_FLAG};
use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
use slab_tree::bet_size::{BetSizeOptions, DonkSizeOptions};
use slab_core::Range;

fn make_river_card_config() -> CardConfig {
    let t_d = Card::new(Rank::Ten, Suit::Diamonds);
    let nine_d = Card::new(Rank::Nine, Suit::Diamonds);
    let six_h = Card::new(Rank::Six, Suit::Hearts);
    let q_c = Card::new(Rank::Queen, Suit::Clubs);
    let two_c = Card::new(Rank::Two, Suit::Clubs);
    let oop_range: Range = "66+,A8s+,A5s-A4s,AJo+,K9s+,KQo,QTs+,JTs,96s+,85s+,75s+,65s,54s".parse().unwrap();
    let ip_range: Range = "QQ-22,AQs-A2s,ATo+,K5s+,KJo+,Q8s+,J8s+,T7s+,96s+,86s+,75s+,64s+,53s+".parse().unwrap();
    CardConfig {
        range: [oop_range, ip_range],
        flop: [t_d, nine_d, six_h],
        turn: Some(q_c),
        river: Some(two_c),
    }
}

fn make_river_action_tree() -> ActionTree {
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
        river_bet_sizes: [bet_sizes.clone(), bet_sizes],
        turn_donk_sizes: None,
        river_donk_sizes: Some(donk_sizes),
        add_allin_threshold: 1.5,
        force_allin_threshold: 0.15,
        merging_threshold: 0.1,
    };
    ActionTree::new(config).unwrap()
}

fn main() {
    let game = SlabGame::new(make_river_card_config(), make_river_action_tree()).unwrap();
    let arena = &game.node_arena;
    
    let total = arena.len();
    let terminal_count = arena.iter().filter(|n| n.player & PLAYER_TERMINAL_FLAG != 0).count();
    let chance_count = arena.iter().filter(|n| n.player & PLAYER_CHANCE_FLAG != 0).count();
    let decision_count = total - terminal_count - chance_count;
    
    // max actions per node
    let max_actions = arena.iter().map(|n| n.num_actions).max().unwrap_or(0);
    
    println!("=== E2 River Tree Shape ===");
    println!("Total nodes: {}", total);
    println!("Terminal nodes: {}", terminal_count);
    println!("Chance nodes: {}", chance_count);
    println!("Decision nodes: {}", decision_count);
    println!("Max actions per node: {}", max_actions);
    println!("Max solve depth (tree_depth): {}", game.max_solve_depth);
    println!("OOP hands: {}", game.num_private_hands(0));
    println!("IP hands: {}", game.num_private_hands(1));
    
    // root actions
    let root = &arena[game.root_index];
    println!("Root num_actions: {}", root.num_actions);
    for c in root.children.clone() {
        println!("  child[{}] prev_action={:?}", c, arena[c].prev_action);
    }
}
