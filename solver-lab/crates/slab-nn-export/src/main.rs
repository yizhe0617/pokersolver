//! `slab-nn-export` CLI 驅動 —— 解一個 river spot、抽出一筆 PBS→CFV 訓練樣本、落盤。
//!
//! 跑法:
//!   cargo run --release -p slab-nn-export --manifest-path solver-lab/Cargo.toml -- <out_prefix> [iters]
//!
//! 產出 `<out_prefix>.bin`(flat f32)+ `<out_prefix>.json`([`Manifest`])。
//!
//! 目前為**單一 canonical spot**(= E2 river,與 `slab-cfr` 的 e2_river / oracle gate 同盤),
//! 驗證端到端產線通暢。**多 spot 取樣器**(spot 分佈 = 研究決策)為後續增量;
//! `extract_training_pair` + `append_pair` 已可直接迴圈套用。

use std::env;
use std::fs::File;
use std::io::BufWriter;
use std::process::ExitCode;

use slab_cfr::{CardConfig, SlabGame};
use slab_core::{Card, Range, Rank, Suit};
use slab_nn_export::{append_pair, extract_training_pair, write_manifest_file, Manifest};
use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
use slab_tree::bet_size::{BetSizeOptions, DonkSizeOptions};

/// E2 canonical river spot(flop Td9d6h / turn Qc / river 2c)。
fn canonical_e2_river() -> SlabGame {
    let card_config = CardConfig {
        range: [
            "66+,A8s+,A5s-A4s,AJo+,K9s+,KQo,QTs+,JTs,96s+,85s+,75s+,65s,54s"
                .parse::<Range>()
                .unwrap(),
            "QQ-22,AQs-A2s,ATo+,K5s+,KJo+,Q8s+,J8s+,T7s+,96s+,86s+,75s+,64s+,53s+"
                .parse::<Range>()
                .unwrap(),
        ],
        flop: [
            Card::new(Rank::Ten, Suit::Diamonds),
            Card::new(Rank::Nine, Suit::Diamonds),
            Card::new(Rank::Six, Suit::Hearts),
        ],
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
    SlabGame::new(card_config, action_tree).unwrap()
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("用法: slab-nn-export <out_prefix> [iters]");
        eprintln!("  產出 <out_prefix>.bin(flat f32)+ <out_prefix>.json(manifest)");
        return ExitCode::from(2);
    }
    let out_prefix = &args[1];
    let iters: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(800);

    let mut game = canonical_e2_river();
    let exploitability = game.solve(iters, 0.0);
    let pair = extract_training_pair(&mut game);

    let bin_path = format!("{out_prefix}.bin");
    let json_path = format!("{out_prefix}.json");

    let file = match File::create(&bin_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("無法建立 {bin_path}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut w = BufWriter::new(file);
    if let Err(e) = append_pair(&mut w, &pair) {
        eprintln!("寫入 {bin_path} 失敗: {e}");
        return ExitCode::FAILURE;
    }
    if let Err(e) = std::io::Write::flush(&mut w) {
        eprintln!("flush {bin_path} 失敗: {e}");
        return ExitCode::FAILURE;
    }

    let manifest = Manifest::new(1);
    if let Err(e) = write_manifest_file(std::path::Path::new(&json_path), &manifest) {
        eprintln!("寫入 {json_path} 失敗: {e}");
        return ExitCode::FAILURE;
    }

    println!("EXPLOITABILITY {exploitability:.6}");
    println!("OOP_HANDS {}", game.private_cards[0].len());
    println!("IP_HANDS {}", game.private_cards[1].len());
    println!("X_DIM {}", pair.x.len());
    println!("Y_DIM {}", pair.y_oop.len());
    println!("WROTE {bin_path} ({} samples)", manifest.num_samples);
    println!("WROTE {json_path}");
    ExitCode::SUCCESS
}
