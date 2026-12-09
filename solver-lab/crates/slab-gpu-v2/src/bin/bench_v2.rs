use std::time::Instant;

use slab_cfr::SlabGame;
use slab_core::{Range, NUM_COMBOS};
use slab_gpu_v2::pack::{compact_game_from_weights, parse_card};
use slab_gpu_v2::{AlgoV2, GpuV2Config, GpuV2Executor};
use slab_tree::{ActionTree, BetSizeOptions, BoardState, TreeConfig};

fn make_formal_turn_tree(pot: i32, stack: i32) -> TreeConfig {
    let bet = BetSizeOptions::try_from(("50%, a", "2.5x")).unwrap();
    TreeConfig {
        initial_state: BoardState::Turn,
        starting_pot: pot,
        effective_stack: stack,
        rake_rate: 0.0,
        rake_cap: 0.0,
        flop_bet_sizes: Default::default(),
        turn_bet_sizes: [bet.clone(), bet.clone()],
        river_bet_sizes: [bet.clone(), bet],
        turn_donk_sizes: None,
        river_donk_sizes: None,
        add_allin_threshold: 1.5,
        force_allin_threshold: 0.15,
        merging_threshold: 0.1,
    }
}

fn build_synthetic_sparse_spots(n: usize, varspr: bool) -> Vec<SlabGame> {
    let base0: Range = "22+,A2s+,K6s+,Q8s+,J8s+,T8s+,97s+,87s,76s,A8o+,KTo+,QJo"
        .parse()
        .unwrap();
    let base1: Range = "22+,A4s+,K8s+,Q9s+,J9s+,T8s+,98s,A9o+,KJo+"
        .parse()
        .unwrap();

    let boards = [
        (["As", "Kd", "7c"], "2h"),
        (["Qs", "Jh", "4d"], "9c"),
        (["Ts", "8s", "3c"], "5d"),
        (["Kh", "7d", "2c"], "Qc"),
    ];

    let mut games = Vec::with_capacity(n);
    for i in 0..n {
        let mut w0 = [0.0f32; NUM_COMBOS];
        let mut w1 = [0.0f32; NUM_COMBOS];
        let mut c0 = 0usize;
        let stride0 = 6 + (i % 3);
        let phase0 = i % stride0;
        for (idx, &v) in base0.raw_data().iter().enumerate() {
            if v > 0.0 {
                if c0 % stride0 == phase0 {
                    w0[idx] = 0.25 + 0.25 * (((c0 + i) % 4) as f32);
                }
                c0 += 1;
            }
        }
        let mut c1 = 0usize;
        let stride1 = 5 + ((i + 1) % 3);
        let phase1 = (i * 3) % stride1;
        for (idx, &v) in base1.raw_data().iter().enumerate() {
            if v > 0.0 {
                if c1 % stride1 == phase1 {
                    w1[idx] = 0.25 + 0.25 * (((c1 + i) % 4) as f32);
                }
                c1 += 1;
            }
        }

        let (fb, tb) = boards[i % boards.len()];
        let flop = [
            parse_card(fb[0]).unwrap(),
            parse_card(fb[1]).unwrap(),
            parse_card(fb[2]).unwrap(),
        ];
        let turn = Some(parse_card(tb).unwrap());
        let pot = 100;
        let stack = if varspr {
            // Log-uniform-like spread SPR in [0.2, 10]
            let t = (i % 20) as f64 / 19.0;
            (100.0 * 0.2 * (10.0f64 / 0.2).powf(t)).round() as i32
        } else {
            900
        };
        let tree = ActionTree::new(make_formal_turn_tree(pot, stack)).unwrap();
        if let Ok(g) = compact_game_from_weights(flop, turn, None, &w0, &w1, tree) {
            games.push(g);
        } else {
            let cc = slab_cfr::CardConfig {
                range: [base0, base1],
                flop,
                turn,
                river: None,
            };
            let tree = ActionTree::new(make_formal_turn_tree(pot, stack)).unwrap();
            games.push(SlabGame::new(cc, tree).unwrap());
        }
    }
    games
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut n_spots = 1200usize;
    let mut n_iters = 255u32;
    let mut algo = AlgoV2::DcfrPlus;
    let mut alpha = 2.3f64;
    let mut gamma = 5.0f64;
    let mut bf16 = false;
    let mut varspr = false;
    let mut target_chunk_ms = 120u32;
    let mut yield_ms = 16u64;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--spots" => {
                i += 1;
                n_spots = args[i].parse().unwrap();
            }
            "--iters" => {
                i += 1;
                n_iters = args[i].parse().unwrap();
            }
            "--algo" => {
                i += 1;
                algo = args[i].parse().unwrap();
            }
            "--alpha" => {
                i += 1;
                alpha = args[i].parse().unwrap();
            }
            "--gamma" => {
                i += 1;
                gamma = args[i].parse().unwrap();
            }
            "--bf16" => {
                i += 1;
                bf16 = args[i] != "0";
            }
            "--chunk-ms" => {
                i += 1;
                target_chunk_ms = args[i].parse().unwrap();
            }
            "--yield-ms" => {
                i += 1;
                yield_ms = args[i].parse().unwrap();
            }
            "--varspr" => {
                varspr = true;
            }
            other => {
                panic!("unknown arg: {other}");
            }
        }
        i += 1;
    }

    let games = build_synthetic_sparse_spots(n_spots, varspr);
    let avg_h0: f64 =
        games.iter().map(|g| g.private_cards[0].len() as f64).sum::<f64>() / games.len() as f64;
    let avg_h1: f64 =
        games.iter().map(|g| g.private_cards[1].len() as f64).sum::<f64>() / games.len() as f64;

    let mut exec = GpuV2Executor::new().expect("CUDA init");
    let cfg = GpuV2Config {
        algo,
        n_iters,
        pdcfr_alpha: alpha,
        pdcfr_gamma: gamma,
        use_bf16_cf: bf16,
        target_chunk_ms,
        yield_ms,
        ..Default::default()
    };
    let _ = exec
        .solve_games_root_cfv(&games[..games.len().min(16)], &cfg)
        .unwrap();

    let t0 = Instant::now();
    let (_, stats) = exec.solve_games_root_cfv(&games, &cfg).unwrap();
    let wall_s = t0.elapsed().as_secs_f64();
    let wall_rec_s = games.len() as f64 / wall_s;
    let active_s = (stats.pack_ms + stats.h2d_ms + stats.kernel_ms + stats.d2h_ms) / 1000.0;
    let active_rec_s = games.len() as f64 / active_s.max(1e-9);
    println!(
        "bench_v2: spots={}, algo={}, iters={}, alpha={:.2}, gamma={:.2}, bf16={}, varspr={}, chunk_ms={}, yield_ms={}, avg_h=({:.1},{:.1}), batches={}, wall={:.3}s ({:.2} rec/s, gpu+pack={:.2} rec/s) | pack={:.1}ms h2d={:.1}ms kernel={:.1}ms d2h={:.1}ms",
        games.len(),
        algo.as_str(),
        n_iters,
        alpha,
        gamma,
        bf16,
        varspr,
        target_chunk_ms,
        yield_ms,
        avg_h0,
        avg_h1,
        stats.num_sub_batches,
        wall_s,
        wall_rec_s,
        active_rec_s,
        stats.pack_ms,
        stats.h2d_ms,
        stats.kernel_ms,
        stats.d2h_ms
    );
}
