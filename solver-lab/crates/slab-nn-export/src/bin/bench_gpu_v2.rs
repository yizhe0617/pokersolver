//! Formal `forward_sparse_fractional_v2_orbit` Turn benchmark & oracle accuracy gate for `slab-gpu-v2`.

use std::env;
use std::time::Instant;

use rayon::prelude::*;
use slab_cfr::SlabGame;
use slab_core::{combo_index, HoleCards, Range, Street, NUM_COMBOS, PLAYER_MASK};
use slab_gpu_v2::pack::{compact_game_from_weights, pack_spot, PackedSpot};
use slab_gpu_v2::{AlgoV2, GpuV2Config, GpuV2Executor};
use slab_nn::{pbs_features, PbsInput};
use slab_nn_export::{
    apply_forward_sparse_fractional_v2_orbit, load_chart_ranges, mask_unreached_targets,
    sample_turn_game_seeded_indist, validate_zero_sum_target, SplitMix64, TrainingPair,
};
use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
use slab_tree::bet_size::BetSizeOptions;

fn turn_tree_config() -> TreeConfig {
    let bet_sizes = BetSizeOptions::try_from(("50%, a", "2.5x")).unwrap();
    TreeConfig {
        initial_state: BoardState::Turn,
        starting_pot: 100,
        effective_stack: 900,
        rake_rate: 0.0,
        rake_cap: 0.0,
        flop_bet_sizes: Default::default(),
        turn_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
        river_bet_sizes: [bet_sizes.clone(), bet_sizes],
        turn_donk_sizes: None,
        river_donk_sizes: None,
        add_allin_threshold: 1.5,
        force_allin_threshold: 0.15,
        merging_threshold: 0.1,
    }
}

fn varspr_tree_config(base: &TreeConfig, seed: u64, index: u64) -> TreeConfig {
    let mut rng =
        SplitMix64::new(seed ^ 0x5350_5256_5350_5256 ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let r = rng.next_f32() as f64;
    let spr = 0.1 * (10.0f64 / 0.1).powf(r);
    let stack = (base.starting_pot as f64 * spr).round().clamp(20.0, 5000.0) as i32;
    let mut tc = base.clone();
    tc.effective_stack = stack;
    tc
}

fn scatter_1326(vals: &[f32], cards: &[(slab_core::Card, slab_core::Card)]) -> [f32; NUM_COMBOS] {
    let mut out = [0.0f32; NUM_COMBOS];
    for (&v, &(a, b)) in vals.iter().zip(cards.iter()) {
        let idx = combo_index(HoleCards::new(a, b).expect("distinct cards"));
        out[idx] = v;
    }
    out
}

fn scatter_div(
    vals: &[f32],
    cards: &[(slab_core::Card, slab_core::Card)],
    pot: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; NUM_COMBOS];
    for (&v, &(a, b)) in vals.iter().zip(cards.iter()) {
        let idx = combo_index(HoleCards::new(a, b).expect("distinct cards"));
        out[idx] = if pot > 0.0 { v / pot } else { v };
    }
    out
}

struct SampledCompactSpot {
    pot_f: f32,
    x: Vec<f32>,
    c0: Vec<(slab_core::Card, slab_core::Card)>,
    c1: Vec<(slab_core::Card, slab_core::Card)>,
    compact_game: SlabGame,
    packed: PackedSpot,
}

fn sample_formal_spots(
    count: usize,
    seed: u64,
    varspr: bool,
    ranges: &[Range],
) -> Vec<SampledCompactSpot> {
    let base_tc = turn_tree_config();
    let budget = (count as u64).saturating_mul(4).max(64);
    let mut spots = Vec::with_capacity(count);
    let mut cursor = 0u64;
    while spots.len() < count && cursor < budget {
        let want = count - spots.len();
        let batch_n = (want * 2).min(512) as u64;
        let chunk: Vec<SampledCompactSpot> = (0..batch_n)
            .into_par_iter()
            .filter_map(|j| {
                let idx = cursor + j;
                if idx >= budget {
                    return None;
                }
                let tcr = if varspr {
                    varspr_tree_config(&base_tc, seed, idx)
                } else {
                    base_tc.clone()
                };
                let mut game = sample_turn_game_seeded_indist(seed, idx, &tcr, ranges)?;
                apply_forward_sparse_fractional_v2_orbit(&mut game, seed, idx).ok()?;

                let r_oop = scatter_1326(&game.initial_weights[0], &game.private_cards[0]);
                let r_ip = scatter_1326(&game.initial_weights[1], &game.private_cards[1]);
                let cc = &game.card_config;
                let mut board = vec![cc.flop[0], cc.flop[1], cc.flop[2]];
                if let Some(t) = cc.turn {
                    board.push(t);
                }
                let pot_chips = game.tree_config.starting_pot.max(0) as u32;
                let stack_chips = game.tree_config.effective_stack.max(0) as u32;
                let rake = game.tree_config.rake_rate as f32;
                let acting_position = (game.node_arena[game.root_index].player & PLAYER_MASK) as usize;

                let x = pbs_features(&PbsInput {
                    r_oop: &r_oop,
                    r_ip: &r_ip,
                    board: &board,
                    street: Street::Turn,
                    acting_position,
                    pot: pot_chips,
                    stack: stack_chips,
                    rake_rate: rake,
                });

                let compact_game = compact_game_from_weights(
                    cc.flop,
                    cc.turn,
                    cc.river,
                    &r_oop,
                    &r_ip,
                    ActionTree::new(tcr).ok()?,
                )
                .ok()?;
                let packed = pack_spot(&compact_game).ok()?;
                let c0 = compact_game.private_cards[0].clone();
                let c1 = compact_game.private_cards[1].clone();
                Some(SampledCompactSpot {
                    pot_f: pot_chips as f32,
                    x,
                    c0,
                    c1,
                    compact_game,
                    packed,
                })
            })
            .collect();
        for s in chunk {
            if spots.len() < count {
                spots.push(s);
            }
        }
        cursor += batch_n;
    }
    assert_eq!(spots.len(), count, "failed to sample {count} spots within budget");
    spots
}

struct AccuracySummary {
    n_spots: usize,
    reachable_combos: usize,
    rel_rmse: f64,
    std_rel_rmse: f64,
    spot_p50_rel_rmse: f64,
    spot_p95_rel_rmse: f64,
    p50_abs: f64,
    p95_abs: f64,
    p99_abs: f64,
    max_abs: f64,
    signed_bias: f64,
    zero_sum_max_abs: f64,
    unreachable_max_abs: f64,
    non_finite_count: usize,
}

fn evaluate_accuracy(pairs_gpu: &[TrainingPair], pairs_ref: &[TrainingPair]) -> AccuracySummary {
    assert_eq!(pairs_gpu.len(), pairs_ref.len());
    let mut diffs_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    let mut ref_vals: Vec<f64> = Vec::new();
    let mut spot_rel_rmses: Vec<f64> = Vec::with_capacity(pairs_gpu.len());
    let mut signed_sum = 0.0f64;
    let mut abs_errs: Vec<f64> = Vec::new();
    let mut zero_sum_max_abs = 0.0f64;
    let mut unreachable_max_abs = 0.0f64;
    let mut non_finite_count = 0usize;

    for (pg, pr) in pairs_gpu.iter().zip(pairs_ref.iter()) {
        for (&vx, &vr) in pg.x.iter().zip(pr.x.iter()) {
            assert!((vx - vr).abs() < 1e-6, "X feature mismatch");
        }
        let mut zs = 0.0f64;
        let mut s_diff2 = 0.0f64;
        let mut s_ref2 = 0.0f64;
        let mut s_reach = 0usize;
        for c in 0..NUM_COMBOS {
            for (r_off, y_gpu, y_ref) in [
                (0usize, &pg.y_oop, &pr.y_oop),
                (NUM_COMBOS, &pg.y_ip, &pr.y_ip),
            ] {
                let reach = pg.x[r_off + c] as f64;
                let yg = y_gpu[c] as f64;
                let yr = y_ref[c] as f64;
                if !yg.is_finite() || !yr.is_finite() {
                    non_finite_count += 1;
                    continue;
                }
                zs += reach * yg;
                if reach > 0.0 {
                    let d = yg - yr;
                    diffs_sq += d * d;
                    ref_sq += yr * yr;
                    s_diff2 += d * d;
                    s_ref2 += yr * yr;
                    s_reach += 1;
                    ref_vals.push(yr);
                    signed_sum += d;
                    abs_errs.push(d.abs());
                } else {
                    unreachable_max_abs = unreachable_max_abs.max(yg.abs());
                }
            }
        }
        if s_reach > 0 {
            let sr = if s_ref2 > 0.0 {
                (s_diff2 / s_ref2).sqrt()
            } else {
                (s_diff2 / s_reach as f64).sqrt()
            };
            spot_rel_rmses.push(sr);
        }
        zero_sum_max_abs = zero_sum_max_abs.max(zs.abs());
    }

    abs_errs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    spot_rel_rmses.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct_of = |xs: &[f64], q: f64| -> f64 {
        if xs.is_empty() {
            0.0
        } else {
            let idx = ((xs.len() - 1) as f64 * q).round() as usize;
            xs[idx]
        }
    };
    let n_reach = abs_errs.len();
    let rmse = if n_reach > 0 {
        (diffs_sq / n_reach as f64).sqrt()
    } else {
        0.0
    };
    let std_ref = if n_reach > 0 {
        let mean = ref_vals.iter().sum::<f64>() / n_reach as f64;
        (ref_vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n_reach as f64).sqrt()
    } else {
        0.0
    };
    AccuracySummary {
        n_spots: pairs_gpu.len(),
        reachable_combos: n_reach,
        rel_rmse: if ref_sq > 0.0 {
            (diffs_sq / ref_sq).sqrt()
        } else {
            0.0
        },
        std_rel_rmse: if std_ref > 0.0 { rmse / std_ref } else { 0.0 },
        spot_p50_rel_rmse: pct_of(&spot_rel_rmses, 0.50),
        spot_p95_rel_rmse: pct_of(&spot_rel_rmses, 0.95),
        p50_abs: pct_of(&abs_errs, 0.50),
        p95_abs: pct_of(&abs_errs, 0.95),
        p99_abs: pct_of(&abs_errs, 0.99),
        max_abs: abs_errs.last().copied().unwrap_or(0.0),
        signed_bias: if n_reach > 0 {
            signed_sum / n_reach as f64
        } else {
            0.0
        },
        zero_sum_max_abs,
        unreachable_max_abs,
        non_finite_count,
    }
}

fn solve_gpu_pairs(
    exec: &mut GpuV2Executor,
    samples: &[SampledCompactSpot],
    packed: &[PackedSpot],
    cfg: &GpuV2Config,
) -> Vec<TrainingPair> {
    let (gpu_cfvs, _) = exec.solve_packed_spots(packed, cfg).unwrap();
    samples
        .iter()
        .zip(gpu_cfvs.iter())
        .map(|(s, cfv)| {
            let mut p = TrainingPair {
                x: s.x.clone(),
                y_oop: scatter_div(&cfv[0], &s.c0, s.pot_f),
                y_ip: scatter_div(&cfv[1], &s.c1, s.pot_f),
            };
            mask_unreached_targets(&mut p);
            validate_zero_sum_target(&p, 1e-4).expect("zero-sum gate");
            p
        })
        .collect()
}

fn run_throughput_bench(
    exec: &mut GpuV2Executor,
    samples: &[SampledCompactSpot],
    packed: &[PackedSpot],
    gpu_cfg: &GpuV2Config,
    vspr: bool,
) {
    let bench_spots = samples.len();
    let avg_h0 = samples.iter().map(|s| s.c0.len() as f64).sum::<f64>() / bench_spots as f64;
    let avg_h1 = samples.iter().map(|s| s.c1.len() as f64).sum::<f64>() / bench_spots as f64;
    let _ = exec
        .solve_packed_spots(&packed[..packed.len().min(16)], gpu_cfg)
        .unwrap();

    let t_solve = Instant::now();
    let (cfvs, stats) = exec.solve_packed_spots(packed, gpu_cfg).unwrap();
    let solve_wall_s = t_solve.elapsed().as_secs_f64();

    let t_extract = Instant::now();
    let mut max_zs = 0.0f64;
    let mut over_1e4 = 0usize;
    let mut worst_i = 0usize;
    for (si, (s, cfv)) in samples.iter().zip(cfvs.iter()).enumerate() {
        let mut p = TrainingPair {
            x: s.x.clone(),
            y_oop: scatter_div(&cfv[0], &s.c0, s.pot_f),
            y_ip: scatter_div(&cfv[1], &s.c1, s.pot_f),
        };
        mask_unreached_targets(&mut p);
        let mut gap = 0.0f64;
        for c in 0..NUM_COMBOS {
            gap += p.x[c] as f64 * p.y_oop[c] as f64
                + p.x[NUM_COMBOS + c] as f64 * p.y_ip[c] as f64;
        }
        if gap.abs() > max_zs {
            max_zs = gap.abs();
            worst_i = si;
        }
        if gap.abs() > 1e-4 {
            over_1e4 += 1;
        }
    }
    let extract_ms = t_extract.elapsed().as_secs_f64() * 1000.0;
    let cpu_worst = solve_cpu_pair(
        &samples[worst_i].compact_game,
        255,
        samples[worst_i].pot_f,
        &samples[worst_i].x,
    );
    let cpu_worst_gap: f64 = (0..NUM_COMBOS)
        .map(|c| {
            cpu_worst.x[c] as f64 * cpu_worst.y_oop[c] as f64
                + cpu_worst.x[NUM_COMBOS + c] as f64 * cpu_worst.y_ip[c] as f64
        })
        .sum();
    let active_gpu_ms = stats.h2d_ms + stats.kernel_ms + stats.d2h_ms;
    println!(
        "  [{}/{} varspr={vspr}] avg_h=({avg_h0:.1},{avg_h1:.1}) batches={} | solve_wall={solve_wall_s:.2}s ({:.2} rec/s) active_gpu={:.0}ms ({:.2} rec/s) | h2d={:.1}ms kernel={:.0}ms d2h={:.1}ms extract={:.1}ms | zero_sum: max={max_zs:.3e} over_1e4={over_1e4}/{bench_spots} worst_spot={worst_i} cpu_zs={:.3e}",
        gpu_cfg.algo.as_str(),
        gpu_cfg.n_iters,
        stats.num_sub_batches,
        bench_spots as f64 / solve_wall_s,
        active_gpu_ms,
        bench_spots as f64 / (active_gpu_ms / 1000.0),
        stats.h2d_ms,
        stats.kernel_ms,
        stats.d2h_ms,
        extract_ms,
        cpu_worst_gap.abs(),
    );
}

fn solve_cpu_pair(game: &SlabGame, iters: u32, pot_f: f32, x: &[f32]) -> TrainingPair {
    let mut g = SlabGame::new(
        game.card_config.clone(),
        ActionTree::new(game.tree_config.clone()).unwrap(),
    )
    .unwrap();
    g.run_iterations(iters);
    let e0 = g.expected_value_per_hand(0);
    let e1 = g.expected_value_per_hand(1);
    let mut p = TrainingPair {
        x: x.to_vec(),
        y_oop: scatter_div(&e0, &g.private_cards[0], pot_f),
        y_ip: scatter_div(&e1, &g.private_cards[1], pot_f),
    };
    mask_unreached_targets(&mut p);
    p
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut charts_path = "preflop_charts/charts.json".to_string();
    let mut acc_spots = 300usize;
    let mut oracle_spots = 48usize;
    let mut bench_spots = 1200usize;
    let mut iters = 255u32;
    let mut oracle_iters = 2000u32;
    let mut algo = AlgoV2::DcfrPlus;
    let mut alpha = 2.3f64;
    let mut gamma = 5.0f64;
    let mut chunk_ms_override: Option<u32> = None;
    let mut yield_ms_override: Option<u64> = None;
    let mut seed = 20261209u64;
    let mut skip_accuracy = false;
    let mut varspr_only = false;
    let mut sweep_pdcfr = false;
    let mut oracle_varspr = false;
    let mut autotune = false;
    let mut autotune_refresh = false;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--charts" => {
                i += 1;
                charts_path = args[i].clone();
            }
            "--acc-spots" => {
                i += 1;
                acc_spots = args[i].parse().unwrap();
            }
            "--oracle-spots" => {
                i += 1;
                oracle_spots = args[i].parse().unwrap();
            }
            "--bench-spots" => {
                i += 1;
                bench_spots = args[i].parse().unwrap();
            }
            "--iters" => {
                i += 1;
                iters = args[i].parse().unwrap();
            }
            "--oracle-iters" => {
                i += 1;
                oracle_iters = args[i].parse().unwrap();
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
            "--chunk-ms" => {
                i += 1;
                chunk_ms_override = Some(args[i].parse().unwrap());
            }
            "--yield-ms" => {
                i += 1;
                yield_ms_override = Some(args[i].parse().unwrap());
            }
            "--seed" => {
                i += 1;
                seed = args[i].parse().unwrap();
            }
            "--skip-accuracy" => skip_accuracy = true,
            "--varspr-only" => varspr_only = true,
            "--sweep-pdcfr" => sweep_pdcfr = true,
            "--oracle-varspr" => oracle_varspr = true,
            "--autotune" => autotune = true,
            "--autotune-refresh" => {
                autotune = true;
                autotune_refresh = true;
            }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let ranges = load_chart_ranges(&charts_path).expect("load charts.json");
    let mut exec = GpuV2Executor::new().expect("CUDA init");
    println!("GPU_V2_DEVICE {}", exec.device_info().summary_line());

    let mut gpu_cfg = GpuV2Config::auto_for_device(exec.device_info());
    gpu_cfg.algo = algo;
    gpu_cfg.n_iters = iters;
    gpu_cfg.pdcfr_alpha = alpha;
    gpu_cfg.pdcfr_gamma = gamma;
    gpu_cfg.use_bf16_cf = false;
    if let Some(c) = chunk_ms_override {
        gpu_cfg.target_chunk_ms = c;
    }
    if let Some(y) = yield_ms_override {
        gpu_cfg.yield_ms = y;
    }
    if autotune {
        let rep = exec
            .autotune_or_load(&mut gpu_cfg, None, autotune_refresh)
            .expect("autotune");
        println!(
            "GPU_V2_AUTOTUNE from_cache={} elapsed={:.0}ms path={} buckets=[({}T/{}),({}T/{}),({}T/{})] rps=[{:.1},{:.1},{:.1}]",
            rep.from_cache,
            rep.elapsed_ms,
            rep.cache_path.display(),
            gpu_cfg.buckets[0].block_threads,
            gpu_cfg.buckets[0].max_spots_per_launch,
            gpu_cfg.buckets[1].block_threads,
            gpu_cfg.buckets[1].max_spots_per_launch,
            gpu_cfg.buckets[2].block_threads,
            gpu_cfg.buckets[2].max_spots_per_launch,
            rep.profile.bucket_rec_per_sec[0],
            rep.profile.bucket_rec_per_sec[1],
            rep.profile.bucket_rec_per_sec[2],
        );
    }
    println!(
        "GPU_V2_CONFIG vram_mb={} chunk_ms={} yield_ms={} buckets=[({}T/{}),({}T/{}),({}T/{})]",
        gpu_cfg.max_batch_vram_bytes / (1024 * 1024),
        gpu_cfg.target_chunk_ms,
        gpu_cfg.yield_ms,
        gpu_cfg.buckets[0].block_threads,
        gpu_cfg.buckets[0].max_spots_per_launch,
        gpu_cfg.buckets[1].block_threads,
        gpu_cfg.buckets[1].max_spots_per_launch,
        gpu_cfg.buckets[2].block_threads,
        gpu_cfg.buckets[2].max_spots_per_launch,
    );

    if sweep_pdcfr {
        let n_o = oracle_spots.max(1);
        println!("=== PDCFR+ Sweep vs CPU {oracle_iters}-iter Oracle (oracle_spots={n_o}, oracle_varspr={oracle_varspr}, alpha={alpha:.2}, gamma={gamma:.2}) ===");
        let ora_samples = sample_formal_spots(n_o, seed, oracle_varspr, &ranges);
        let avg_h0 = ora_samples.iter().map(|s| s.c0.len() as f64).sum::<f64>() / n_o as f64;
        let avg_h1 = ora_samples.iter().map(|s| s.c1.len() as f64).sum::<f64>() / n_o as f64;
        println!("sampled {n_o} formal Turn spots: avg_h=({avg_h0:.1}, {avg_h1:.1})");
        let packed_ora: Vec<PackedSpot> = ora_samples.iter().map(|s| s.packed.clone()).collect();

        let t_ora = Instant::now();
        let ora_pairs: Vec<TrainingPair> = ora_samples
            .par_iter()
            .map(|s| solve_cpu_pair(&s.compact_game, oracle_iters, s.pot_f, &s.x))
            .collect();
        println!("CPU {oracle_iters}-iter oracle solved in {:.2}s", t_ora.elapsed().as_secs_f64());

        let t_c255 = Instant::now();
        let cpu255_pairs: Vec<TrainingPair> = ora_samples
            .par_iter()
            .map(|s| solve_cpu_pair(&s.compact_game, 255, s.pot_f, &s.x))
            .collect();
        println!("CPU DCFR+ 255 solved in {:.2}s", t_c255.elapsed().as_secs_f64());

        let print_row = |label: &str, s: &AccuracySummary| {
            println!(
                "  {label:<22} | rel_RMSE={:.6} std_rel={:.6} spot_p50={:.6} spot_p95={:.6} | p50={:.6} p95={:.6} p99={:.6} max={:.6} bias={:+.2e} zs_max={:.2e}",
                s.rel_rmse, s.std_rel_rmse, s.spot_p50_rel_rmse, s.spot_p95_rel_rmse,
                s.p50_abs, s.p95_abs, s.p99_abs, s.max_abs, s.signed_bias, s.zero_sum_max_abs
            );
            assert!(s.zero_sum_max_abs <= 1e-4, "{label} zs={}", s.zero_sum_max_abs);
            assert_eq!(s.unreachable_max_abs, 0.0, "{label} unreach");
            assert_eq!(s.non_finite_count, 0, "{label} non_finite");
        };

        let cpu_s = evaluate_accuracy(&cpu255_pairs, &ora_pairs);
        print_row("CPU DCFR+ 255", &cpu_s);

        for cand_iters in [127u32, 191u32, 255u32] {
            let mut ccfg = gpu_cfg.clone();
            ccfg.algo = AlgoV2::DcfrPlus;
            ccfg.n_iters = cand_iters;
            let pairs = solve_gpu_pairs(&mut exec, &ora_samples, &packed_ora, &ccfg);
            let s = evaluate_accuracy(&pairs, &ora_pairs);
            let label = format!("GPU DCFR+ {cand_iters}");
            print_row(&label, &s);
        }

        let sweep_configs: &[(AlgoV2, f64, f64, &[u32])] = &[
            (AlgoV2::PdcfrPlus, 2.3, 5.0, &[63, 127, 255]),
            (AlgoV2::PdcfrPlusReach, 2.3, 5.0, &[127, 255]),
            (AlgoV2::PdcfrPlus, 1.5, 3.0, &[127, 255]),
        ];
        for &(cand_algo, ca, cg, iter_list) in sweep_configs {
            for &cand_iters in iter_list {
                let mut ccfg = gpu_cfg.clone();
                ccfg.algo = cand_algo;
                ccfg.n_iters = cand_iters;
                ccfg.pdcfr_alpha = ca;
                ccfg.pdcfr_gamma = cg;
                let pairs = solve_gpu_pairs(&mut exec, &ora_samples, &packed_ora, &ccfg);
                let s = evaluate_accuracy(&pairs, &ora_pairs);
                let label = format!("GPU {}({ca:.1},{cg:.1}) {cand_iters}", cand_algo.as_str());
                print_row(&label, &s);
            }
        }

        if bench_spots > 0 {
            println!("=== Step 2 Throughput & Zero-Sum Gate (bench_spots={bench_spots}, chunk_ms={}, yield_ms={}) ===", gpu_cfg.target_chunk_ms, gpu_cfg.yield_ms);
            let modes: &[bool] = if varspr_only { &[true] } else { &[false, true] };
            for &vspr in modes {
                let t_sample = Instant::now();
                let samples = sample_formal_spots(bench_spots, seed + 100_000, vspr, &ranges);
                let sample_pack_ms = t_sample.elapsed().as_secs_f64() * 1000.0;
                let packed: Vec<PackedSpot> = samples.iter().map(|s| s.packed.clone()).collect();
                println!("-- varspr={vspr} ({bench_spots} spots, sample+pack={sample_pack_ms:.0}ms) --");

                for &(cand_algo, cand_iters) in &[
                    (AlgoV2::DcfrPlus, 255u32),
                    (AlgoV2::DcfrPlus, 127u32),
                    (AlgoV2::PdcfrPlus, 127u32),
                ] {
                    let mut ccfg = gpu_cfg.clone();
                    ccfg.algo = cand_algo;
                    ccfg.n_iters = cand_iters;
                    run_throughput_bench(&mut exec, &samples, &packed, &ccfg, vspr);
                }
            }
        }
        return;
    }

    if !skip_accuracy {
        println!("=== Accuracy Gate (algo={}, acc_spots={acc_spots}, oracle_spots={oracle_spots}, iters={iters}, oracle_iters={oracle_iters}) ===", algo.as_str());
        let acc_samples = sample_formal_spots(acc_spots, seed, false, &ranges);
        let avg_h0 = acc_samples.iter().map(|s| s.c0.len() as f64).sum::<f64>() / acc_spots as f64;
        let avg_h1 = acc_samples.iter().map(|s| s.c1.len() as f64).sum::<f64>() / acc_spots as f64;
        println!("sampled {acc_spots} formal Turn spots (forward_sparse_fractional_v2_orbit): avg_h=({avg_h0:.1}, {avg_h1:.1})");

        let packed_acc: Vec<PackedSpot> = acc_samples.iter().map(|s| s.packed.clone()).collect();
        let gpu_pairs = solve_gpu_pairs(&mut exec, &acc_samples, &packed_acc, &gpu_cfg);

        if algo == AlgoV2::DcfrPlus {
            let t_cpu = Instant::now();
            let cpu_pairs: Vec<TrainingPair> = acc_samples
                .par_iter()
                .map(|s| solve_cpu_pair(&s.compact_game, iters, s.pot_f, &s.x))
                .collect();
            println!("CPU {iters}-iter ({acc_spots} spots) solved in {:.2}s", t_cpu.elapsed().as_secs_f64());

            let vs_cpu = evaluate_accuracy(&gpu_pairs, &cpu_pairs);
            println!(
                "[GPU_v2 dcfr+ {iters} vs CPU {iters}] spots={} reach_combos={} rel_RMSE={:.6} std_rel_RMSE={:.6} spot_p50={:.6} spot_p95={:.6} p50={:.6} p95={:.6} p99={:.6} max={:.6} bias={:+.3e} zero_sum_max={:.3e} unreach_max={:.3e} non_finite={}",
                vs_cpu.n_spots, vs_cpu.reachable_combos, vs_cpu.rel_rmse, vs_cpu.std_rel_rmse, vs_cpu.spot_p50_rel_rmse, vs_cpu.spot_p95_rel_rmse, vs_cpu.p50_abs, vs_cpu.p95_abs, vs_cpu.p99_abs, vs_cpu.max_abs, vs_cpu.signed_bias, vs_cpu.zero_sum_max_abs, vs_cpu.unreachable_max_abs, vs_cpu.non_finite_count
            );
            assert!(vs_cpu.rel_rmse <= 0.01, "GPU vs {iters} rel_RMSE={} > 0.01", vs_cpu.rel_rmse);
            assert!(vs_cpu.zero_sum_max_abs <= 1e-4, "zero_sum_max={} > 1e-4", vs_cpu.zero_sum_max_abs);
            assert_eq!(vs_cpu.unreachable_max_abs, 0.0);
            assert_eq!(vs_cpu.non_finite_count, 0);
        }

        if oracle_spots > 0 {
            let n_o = oracle_spots.min(acc_spots);
            let t_ora = Instant::now();
            let ora_pairs: Vec<TrainingPair> = acc_samples[..n_o]
                .par_iter()
                .map(|s| solve_cpu_pair(&s.compact_game, oracle_iters, s.pot_f, &s.x))
                .collect();
            println!("CPU {oracle_iters}-iter oracle ({n_o} spots) solved in {:.2}s", t_ora.elapsed().as_secs_f64());

            let cpu255_pairs: Vec<TrainingPair> = acc_samples[..n_o]
                .par_iter()
                .map(|s| solve_cpu_pair(&s.compact_game, 255, s.pot_f, &s.x))
                .collect();

            let gpu_vs_ora = evaluate_accuracy(&gpu_pairs[..n_o], &ora_pairs);
            let cpu_vs_ora = evaluate_accuracy(&cpu255_pairs, &ora_pairs);
            println!(
                "[GPU_v2 {} {iters} vs CPU {oracle_iters} oracle] spots={} reach_combos={} rel_RMSE={:.6} std_rel_RMSE={:.6} spot_p50={:.6} spot_p95={:.6} p50={:.6} p95={:.6} p99={:.6} max={:.6} bias={:+.3e} zero_sum_max={:.3e}",
                algo.as_str(), gpu_vs_ora.n_spots, gpu_vs_ora.reachable_combos, gpu_vs_ora.rel_rmse, gpu_vs_ora.std_rel_rmse, gpu_vs_ora.spot_p50_rel_rmse, gpu_vs_ora.spot_p95_rel_rmse, gpu_vs_ora.p50_abs, gpu_vs_ora.p95_abs, gpu_vs_ora.p99_abs, gpu_vs_ora.max_abs, gpu_vs_ora.signed_bias, gpu_vs_ora.zero_sum_max_abs
            );
            println!(
                "[CPU    dcfr+ 255 vs CPU {oracle_iters} oracle] spots={} reach_combos={} rel_RMSE={:.6} std_rel_RMSE={:.6} spot_p50={:.6} spot_p95={:.6} p50={:.6} p95={:.6} p99={:.6} max={:.6} bias={:+.3e} zero_sum_max={:.3e}",
                cpu_vs_ora.n_spots, cpu_vs_ora.reachable_combos, cpu_vs_ora.rel_rmse, cpu_vs_ora.std_rel_rmse, cpu_vs_ora.spot_p50_rel_rmse, cpu_vs_ora.spot_p95_rel_rmse, cpu_vs_ora.p50_abs, cpu_vs_ora.p95_abs, cpu_vs_ora.p99_abs, cpu_vs_ora.max_abs, cpu_vs_ora.signed_bias, cpu_vs_ora.zero_sum_max_abs
            );
            assert!(gpu_vs_ora.zero_sum_max_abs <= 1e-4, "zero_sum_max={} > 1e-4", gpu_vs_ora.zero_sum_max_abs);
            assert!(gpu_vs_ora.p95_abs <= 0.005, "GPU vs oracle p95_abs={} > 0.005", gpu_vs_ora.p95_abs);
        }
    }

    if bench_spots > 0 {
        println!("=== Throughput Gate (algo={}, bench_spots={bench_spots}, iters={iters}, chunk_ms={}, yield_ms={}) ===", algo.as_str(), gpu_cfg.target_chunk_ms, gpu_cfg.yield_ms);
        let modes: &[bool] = if varspr_only { &[true] } else { &[false, true] };
        for &vspr in modes {
            let t_sample = Instant::now();
            let samples = sample_formal_spots(bench_spots, seed + 100_000, vspr, &ranges);
            let sample_pack_ms = t_sample.elapsed().as_secs_f64() * 1000.0;
            let packed: Vec<PackedSpot> = samples.iter().map(|s| s.packed.clone()).collect();
            println!("-- varspr={vspr} sample+pack={sample_pack_ms:.0}ms --");
            run_throughput_bench(&mut exec, &samples, &packed, &gpu_cfg, vspr);
        }
    }
}
