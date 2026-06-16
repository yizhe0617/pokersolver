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
use rayon::prelude::*;
use slab_nn_export::{
    append_pair, extract_training_pair, load_chart_ranges, sample_river_game_seeded,
    sample_river_game_seeded_indist, solve_for_export, write_manifest_file, Manifest, TrainingPair,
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
        eprintln!("用法: slab-nn-export <out_prefix> [iters] [spots] [seed] [charts.json]");
        eprintln!("  省略 spots → 單一 canonical E2 river spot");
        eprintln!("  spots≥1   → 隨機取樣 spots 個 river spot(seed 預設 0)");
        eprintln!("  charts.json → in-dist range:兩側 range 從 preflop charts 真範圍抽(消 OOD)");
        return ExitCode::from(2);
    }
    let out_prefix = &args[1];
    let iters: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(800);
    let spots_arg: Option<usize> = args.get(3).and_then(|s| s.parse().ok());
    let seed: u64 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
    // [charts.json] 在場 → in-dist range(preflop charts 真範圍池);否則隨機 range。
    let chart_ranges: Option<Vec<Range>> = match args.get(5) {
        Some(p) => match load_chart_ranges(p) {
            Ok(r) => {
                println!("CHART_RANGES {} (in-dist range 來源:{p})", r.len());
                Some(r)
            }
            Err(e) => {
                eprintln!("載入 charts {p} 失敗: {e}");
                return ExitCode::FAILURE;
            }
        },
        None => None,
    };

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
        // ── 多 spot 隨機取樣(rayon 跨 spot 平行;分塊限記憶體 + 循序寫保決定性順序)──
        // 每 spot 以 (seed, 全域 index) 決定性取樣(獨立 RNG → 與緒數/序無關,可重現);
        // river solve 內部不平行 → 外層 rayon 乾淨 ~N核×。分塊 ≤CHUNK pair 駐記憶體(~CHUNK×22KB)。
        const CHUNK: usize = 4096;
        let tc = river_tree_config();
        let mut written = 0usize;
        let mut index_base = 0u64; // 全域 spot index(決定性 seed 來源,每塊推進整塊寬度)
        // 防呆:即使大量 range 衝突(罕見)也終止;index 預算 = spots×4。
        let index_budget = (spots as u64).saturating_mul(4).max(64);
        while written < spots && index_base < index_budget {
            let want = (spots - written).min(CHUNK);
            let pairs: Vec<TrainingPair> = (0..want as u64)
                .into_par_iter()
                .filter_map(|j| {
                    let mut game = match &chart_ranges {
                        Some(rs) => sample_river_game_seeded_indist(seed, index_base + j, &tc, rs)?,
                        None => sample_river_game_seeded(seed, index_base + j, &tc)?,
                    };
                    solve_for_export(&mut game, iters); // CPU solve / GPU(由 `gpu` feature 決定)
                    Some(extract_training_pair(&mut game))
                })
                .collect(); // rayon 保序:輸出 = index 序(略過罕見 None)
            for p in &pairs {
                if let Err(e) = append_pair(&mut w, p) {
                    eprintln!("寫入 {bin_path} 失敗: {e}");
                    return ExitCode::FAILURE;
                }
            }
            written += pairs.len();
            index_base += want as u64;
            println!("PROGRESS {written}/{spots} (indices→{index_base})");
        }
        if written < spots {
            eprintln!("警告:index 預算 {index_budget} 內只成功 {written}/{spots}(range 衝突過多 → 提高 keep_prob 或換 seed)");
        }
        written
    } else {
        // ── 單一 canonical E2(煙霧測試,與 oracle gate 同盤)──
        let mut game = canonical_e2_river();
        let exploitability = solve_for_export(&mut game, iters); // GPU 時回 NaN(wave 不算 exploitability)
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
