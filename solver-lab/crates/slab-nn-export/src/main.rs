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
    sample_river_game_seeded_indist, solve_for_export, write_manifest_file, Manifest, SplitMix64,
    TrainingPair,
};
use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
use slab_tree::bet_size::BetSizeOptions;

/// 標準 river-initial 下注樹(board 無關;canonical 與取樣器共用,pot 200 / stack 900)。
fn river_tree_config() -> TreeConfig {
    // 對齊部署 river 子樹(ddls.rs `deep_turn_game`:bet "50%, a"、無 donk、pot 100)→ 消「訓練 river
    // 賭注樹 ≠ 部署 river 賭注樹」結構性失配(2026-06-17 E0b 揪出:NN 原學的是另一個 river 賽局〔60%,e,a
    // +donk〕的值,semi 解的是 50%,a/no-donk → 即使完美網路也對不上、且非尺度可修)。
    let bet_sizes = BetSizeOptions::try_from(("50%, a", "2.5x")).unwrap();
    TreeConfig {
        initial_state: BoardState::River,
        starting_pot: 100,
        effective_stack: 900,
        rake_rate: 0.0,
        rake_cap: 0.0,
        flop_bet_sizes: Default::default(),
        turn_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
        river_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
        turn_donk_sizes: None,
        river_donk_sizes: None,
        add_allin_threshold: 1.5,
        force_allin_threshold: 0.15,
        merging_threshold: 0.1,
    }
}

/// **varied-SPR 取樣**(`SLAB_VARSPR=1`):per-spot 隨機 effective_stack → SPR = stack/pot log-uniform
/// ∈ [0.1, 10](pot 固定 = `starting_pot` = pot-norm 基底;no-limit scale-invariant → pot_frac/spr 皆比值,
/// 只需掃 SPR 即覆蓋部署 turn-子博弈 river-root 的 pot/SPR 分佈)。修 E0b 揪出的 pot/SPR OOD
/// (river-net 原只見固定 SPR=4.5 → 在 turn 子博弈變動 SPR 上 OOD → 邊界值 ~100× 爆掉)。
fn varspr_tree_config(base: &TreeConfig, seed: u64, index: u64) -> TreeConfig {
    let mut rng = SplitMix64::new(
        seed ^ 0x5350_5256_5350_5256 ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15),
    );
    let r = rng.next_f32() as f64; // [0, 1)
    let spr = 0.1 * (10.0f64 / 0.1).powf(r); // log-uniform SPR ∈ [0.1, 10]
    let stack = (base.starting_pot as f64 * spr).round().clamp(20.0, 5000.0) as i32;
    let mut tc = base.clone();
    tc.effective_stack = stack;
    tc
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
    // varied-SPR(`SLAB_VARSPR=1`):per-spot 隨機 SPR,修 pot/SPR OOD(E0b 發現)。預設關 → 行為不變。
    let varspr = std::env::var("SLAB_VARSPR").map(|v| v != "0").unwrap_or(false);
    if varspr {
        println!("VARSPR on (per-spot SPR log-uniform [0.1,10], pot-norm 基底固定 {})", river_tree_config().starting_pot);
    }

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
                    let idx = index_base + j;
                    // varspr 開 → per-spot 隨機 SPR 的 tc;關 → 用固定 tc(行為位元不變、舊資料可重現)。
                    let local_tc;
                    let tcr = if varspr {
                        local_tc = varspr_tree_config(&tc, seed, idx);
                        &local_tc
                    } else {
                        &tc
                    };
                    let mut game = match &chart_ranges {
                        Some(rs) => sample_river_game_seeded_indist(seed, idx, tcr, rs)?,
                        None => sample_river_game_seeded(seed, idx, tcr)?,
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
