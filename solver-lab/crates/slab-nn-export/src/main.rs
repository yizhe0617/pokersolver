//! `slab-nn-export` CLI 驅動 —— 解 river spot、抽出 PBS→CFV 訓練樣本、落盤。
//!
//! 跑法:
//!   cargo run --release -p slab-nn-export --manifest-path solver-lab/Cargo.toml -- <out_prefix> [iters] [spots] [seed]
//!
//! - **省略 `spots`** → 單一 **canonical E2 river spot**(與 slab-cfr e2_river / oracle gate 同盤;煙霧測試)。
//! - **`spots` ≥ 1** → **隨機取樣** `spots` 個 river spot(隨機 board×range,`seed` 預設 0;DeepStack 式隨機子博弈)。
//!
//! 產出 `<out_prefix>.bin`(flat LE-f32,每筆 [`RECORD_FLOATS`])+ `<out_prefix>.json`([`Manifest`])。
//! **spot 分佈是研究槓桿**(見 lib 取樣器註):bet 樹 / pot / stack 此處固定,變異來自 board×range。

use std::env;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::process::ExitCode;

use slab_cfr::{CardConfig, SlabGame};
use slab_core::{Card, Range, Rank, Suit};
use slab_nn_export::{
    append_pair, extract_training_pair, sample_river_game, write_manifest_file, Manifest,
    SplitMix64,
};
use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
use slab_tree::bet_size::{BetSizeOptions, DonkSizeOptions};

/// 標準 river-initial 下注樹(board 無關;canonical 與取樣器共用,pot 200 / stack 900)。
fn river_tree_config() -> TreeConfig {
    let bet_sizes = BetSizeOptions::try_from(("60%, e, a", "2.5x")).unwrap();
    let donk_sizes = DonkSizeOptions::try_from("50%").unwrap();
    TreeConfig {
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
    }
}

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
    let action_tree = ActionTree::new(river_tree_config()).unwrap();
    SlabGame::new(card_config, action_tree).unwrap()
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("用法: slab-nn-export <out_prefix> [iters] [spots] [seed]");
        eprintln!("  省略 spots → 單一 canonical E2 river spot");
        eprintln!("  spots≥1   → 隨機取樣 spots 個 river spot(seed 預設 0)");
        return ExitCode::from(2);
    }
    let out_prefix = &args[1];
    let iters: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(800);
    let spots_arg: Option<usize> = args.get(3).and_then(|s| s.parse().ok());
    let seed: u64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);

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

    let written = if let Some(spots) = spots_arg {
        // ── 多 spot 隨機取樣(流式:邊解邊寫,不全駐記憶體)──
        let tc = river_tree_config();
        let mut rng = SplitMix64::new(seed);
        let mut written = 0usize;
        let mut attempts = 0usize;
        let max_attempts = spots.saturating_mul(100).max(100);
        while written < spots && attempts < max_attempts {
            attempts += 1;
            let Some(mut game) = sample_river_game(&mut rng, &tc) else {
                continue;
            };
            game.solve(iters, 0.0);
            let pair = extract_training_pair(&mut game);
            if let Err(e) = append_pair(&mut w, &pair) {
                eprintln!("寫入 {bin_path} 失敗: {e}");
                return ExitCode::FAILURE;
            }
            written += 1;
            if written.is_multiple_of(8) || written == spots {
                println!("PROGRESS {written}/{spots} (attempts {attempts})");
            }
        }
        if written < spots {
            eprintln!("警告:{max_attempts} 次嘗試只成功 {written}/{spots}(range 衝突過多 → 提高 keep_prob 或換 seed)");
        }
        written
    } else {
        // ── 單一 canonical E2(煙霧測試,與 oracle gate 同盤)──
        let mut game = canonical_e2_river();
        let exploitability = game.solve(iters, 0.0);
        let pair = extract_training_pair(&mut game);
        if let Err(e) = append_pair(&mut w, &pair) {
            eprintln!("寫入 {bin_path} 失敗: {e}");
            return ExitCode::FAILURE;
        }
        println!("EXPLOITABILITY {exploitability:.6}");
        println!("OOP_HANDS {}", game.private_cards[0].len());
        println!("IP_HANDS {}", game.private_cards[1].len());
        1
    };

    if let Err(e) = w.flush() {
        eprintln!("flush {bin_path} 失敗: {e}");
        return ExitCode::FAILURE;
    }

    let manifest = Manifest::new(written);
    if let Err(e) = write_manifest_file(std::path::Path::new(&json_path), &manifest) {
        eprintln!("寫入 {json_path} 失敗: {e}");
        return ExitCode::FAILURE;
    }

    println!("X_DIM {}", manifest.input_dim);
    println!("Y_DIM {}", manifest.output_dim);
    println!("RECORD_FLOATS {}", manifest.record_floats);
    println!("WROTE {bin_path} ({written} samples)");
    println!("WROTE {json_path}");
    ExitCode::SUCCESS
}
