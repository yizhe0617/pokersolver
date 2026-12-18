//! ReBeL Flop-trajectory Turn training sample collector (`--features flop-traj`).
//!
//! Runs truncated Flop DDLS (`SlabGame::new_ddls_flop_truncated` + `OnnxCfvNet`) across random
//! real-preflop Flop games (excluding all 24 suit permutations of the 8 benchmark Flops),
//! extracts real Turn-boundary PBS states along Flop trajectories, applies exact `ddls.rs`
//! hero-floor mixing and board-orbit symmetrization, and pipelines those Turn subgames into
//! `slab-gpu-v2` FP64-eval DCFR+ to emit high-accuracy `slab-nn-export/v1` training pairs.

use std::collections::HashSet;
use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{mpsc, Arc};
use std::time::Instant;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use slab_cfr::ddls::{ddls_run_iterations_flop, is_turn_root_boundary, DdlsConfig};
use slab_cfr::{CardConfig, SlabGame};
use slab_core::game::GameNode;
use slab_core::{
    combo_index, Card, HoleCards, Range, Rank, Street, Suit, NUM_COMBOS, PLAYER_IP, PLAYER_OOP,
};
use slab_gpu_v2::pack::{compact_game_from_weights, pack_spot, PackedSpot};
use slab_gpu_v2::{AlgoV2, GpuV2Config, GpuV2Executor};
use slab_nn::{pbs_features, CfvNet, CfvOutput, OnnxCfvNet, PbsInput};
use slab_nn_export::{
    append_pair, load_chart_ranges, mask_unreached_targets, validate_zero_sum_target,
    write_manifest_file, Manifest, SplitMix64, TrainingPair, RECORD_FLOATS,
};
use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
use slab_tree::bet_size::BetSizeOptions;

const PROGRESS_SCHEMA: &str = "slab-flop-traj-progress/v1";
const REACH_MODE_FLOP_TRAJ: &str = "flop_trajectory_rebel_v1";

struct UnreachableRiverNet;

impl CfvNet for UnreachableRiverNet {
    fn boundary_cfv(&self, _pbs: &[f32]) -> CfvOutput {
        unreachable!("river boundary must not be queried during truncate_at_turn=true Flop DDLS")
    }
}

#[derive(Debug, Clone)]
struct CliConfig {
    out_prefix: String,
    onnx_path: String,
    charts_json: String,
    target_spots: usize,
    seed: u64,
    ddls_iters: u32,
    turn_iters: u32,
    spots_per_flop: usize,
    workers: usize,
    zs_tol: f64,
    resume: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TrajProgress {
    schema: String,
    written: usize,
    flop_cursor: u64,
    seed: u64,
    target_spots: usize,
    ddls_iters: u32,
    turn_iters: u32,
    spots_per_flop: usize,
    zs_tol: f64,
    zs_gt_1e4_count: usize,
    zs_max: f64,
}

impl TrajProgress {
    fn ensure_compatible(&self, cfg: &CliConfig) -> Result<(), String> {
        if self.schema != PROGRESS_SCHEMA {
            return Err(format!("progress schema mismatch: {}", self.schema));
        }
        if self.seed != cfg.seed
            || self.target_spots != cfg.target_spots
            || self.ddls_iters != cfg.ddls_iters
            || self.turn_iters != cfg.turn_iters
            || self.spots_per_flop != cfg.spots_per_flop
        {
            return Err("resume progress parameters do not match CLI arguments".to_string());
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct TurnChanceLine {
    pot: u32,
    stack: u32,
    r_oop_local: Vec<f32>,
    r_ip_local: Vec<f32>,
    turn_cards: Vec<Card>,
}

struct PreparedTurnSpot {
    x: Vec<f32>,
    idx0: Vec<usize>,
    idx1: Vec<usize>,
    pot_f: f32,
    packed: PackedSpot,
}

struct PreparedChunk {
    next_flop_cursor: u64,
    spots: Vec<PreparedTurnSpot>,
}

#[inline]
fn mix_seed(seed: u64, a: u64, b: u64) -> u64 {
    let mut rng = SplitMix64::new(
        seed ^ a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0xBF58_476D_1CE4_E5B9),
    );
    rng.next_u64()
}

fn sorted_triple(mut a: [u8; 3]) -> [u8; 3] {
    a.sort_unstable();
    a
}

/// Precompute all 24 suit permutations of the 8 benchmark Flops so test boards never leak into train/val.
fn build_excluded_test_flops() -> HashSet<[u8; 3]> {
    let specs: [[(Rank, Suit); 3]; 8] = [
        // 5 wide real preflop Flop TB-2 spots
        [(Rank::King, Suit::Spades), (Rank::Eight, Suit::Diamonds), (Rank::Three, Suit::Clubs)],
        [(Rank::Jack, Suit::Hearts), (Rank::Nine, Suit::Hearts), (Rank::Six, Suit::Clubs)],
        [(Rank::Queen, Suit::Spades), (Rank::Ten, Suit::Diamonds), (Rank::Four, Suit::Clubs)],
        [(Rank::Ace, Suit::Clubs), (Rank::Seven, Suit::Spades), (Rank::Two, Suit::Diamonds)],
        [(Rank::Nine, Suit::Spades), (Rank::Seven, Suit::Diamonds), (Rank::Four, Suit::Spades)],
        // 3 original Flop TB-2 spots
        [(Rank::Ace, Suit::Spades), (Rank::King, Suit::Diamonds), (Rank::Seven, Suit::Clubs)],
        [(Rank::Ten, Suit::Spades), (Rank::Eight, Suit::Spades), (Rank::Three, Suit::Clubs)],
        [(Rank::Queen, Suit::Hearts), (Rank::Eight, Suit::Diamonds), (Rank::Three, Suit::Clubs)],
    ];
    let suit_perms = all_suit_perms();
    let mut set = HashSet::with_capacity(specs.len() * 24);
    for board in specs {
        let cards = [
            Card::new(board[0].0, board[0].1),
            Card::new(board[1].0, board[1].1),
            Card::new(board[2].0, board[2].1),
        ];
        for perm in &suit_perms {
            let mapped = [
                cards[0].rank() as u8 * 4 + perm[cards[0].suit() as usize],
                cards[1].rank() as u8 * 4 + perm[cards[1].suit() as usize],
                cards[2].rank() as u8 * 4 + perm[cards[2].suit() as usize],
            ];
            set.insert(sorted_triple(mapped));
        }
    }
    set
}

fn all_suit_perms() -> Vec<[u8; 4]> {
    let mut perms = Vec::with_capacity(24);
    for a in 0..4u8 {
        for b in 0..4u8 {
            if b == a {
                continue;
            }
            for c in 0..4u8 {
                if c == a || c == b {
                    continue;
                }
                let d = 6 - a - b - c;
                perms.push([a, b, c, d]);
            }
        }
    }
    perms
}

fn count_positive_combos(range: &Range) -> usize {
    range.raw_data().iter().filter(|&&w| w > 0.0).count()
}

fn build_flop_tree_config(stack: i32) -> TreeConfig {
    let bet = BetSizeOptions::try_from(("50%, a", "2.5x")).expect("valid bet sizes");
    TreeConfig {
        initial_state: BoardState::Flop,
        starting_pot: 100,
        effective_stack: stack,
        rake_rate: 0.0,
        rake_cap: 0.0,
        flop_bet_sizes: [bet.clone(), bet.clone()],
        turn_bet_sizes: [bet.clone(), bet.clone()],
        river_bet_sizes: [bet.clone(), bet],
        turn_donk_sizes: None,
        river_donk_sizes: None,
        add_allin_threshold: 1.5,
        force_allin_threshold: 0.15,
        merging_threshold: 0.1,
    }
}

fn build_turn_tree_config(pot: i32, stack: i32) -> TreeConfig {
    let bet = BetSizeOptions::try_from(("50%, a", "2.5x")).expect("valid bet sizes");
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

fn sample_flop_game(
    seed: u64,
    flop_idx: u64,
    all_ranges: &[Range],
    narrow_ranges: &[Range],
    excluded_flops: &HashSet<[u8; 3]>,
) -> Option<SlabGame> {
    if all_ranges.is_empty() {
        return None;
    }
    for salt in 0..64u64 {
        let mut rng = SplitMix64::new(mix_seed(seed, flop_idx, 0xF10B_0001u64.wrapping_add(salt)));
        let pool = if !narrow_ranges.is_empty() && rng.next_f32() < 0.20 {
            narrow_ranges
        } else {
            all_ranges
        };
        let r0 = pool[rng.below(pool.len() as u64) as usize];
        let r1 = pool[rng.below(pool.len() as u64) as usize];

        let mut board = [0u8; 3];
        let mut k = 0usize;
        while k < 3 {
            let c = rng.below(52) as u8;
            if !board[..k].contains(&c) {
                board[k] = c;
                k += 1;
            }
        }
        if excluded_flops.contains(&sorted_triple(board)) {
            continue;
        }

        let u_spr = rng.next_f32();
        let stack = if u_spr < 0.20 {
            150 + rng.below(150) as i32
        } else if u_spr < 0.65 {
            300 + rng.below(250) as i32
        } else {
            550 + rng.below(551) as i32
        };

        let cc = CardConfig {
            range: [r0, r1],
            flop: [
                Card::from_index(board[0])?,
                Card::from_index(board[1])?,
                Card::from_index(board[2])?,
            ],
            turn: None,
            river: None,
        };
        let tc = build_flop_tree_config(stack);
        let tree = ActionTree::new(tc).ok()?;
        if let Ok(game) = SlabGame::new_ddls_flop_truncated(cc, tree) {
            if game.num_combinations > 0.0 {
                return Some(game);
            }
        }
    }
    None
}

fn normalized_avg_strategy(game: &SlabGame, node_idx: usize) -> Vec<f32> {
    let node = &game.node_arena[node_idx];
    let num_actions = node.num_actions;
    let strategy = node.strategy();
    let row_size = strategy.len() / num_actions;
    let mut out = vec![0.0f32; strategy.len()];
    let mut denom = vec![0.0f32; row_size];
    for a in 0..num_actions {
        let base = a * row_size;
        for h in 0..row_size {
            denom[h] += strategy[base + h];
        }
    }
    let default = 1.0 / num_actions as f32;
    for a in 0..num_actions {
        let base = a * row_size;
        for h in 0..row_size {
            let de = denom[h];
            out[base + h] = if de > 0.0 {
                strategy[base + h] / de
            } else {
                default
            };
        }
    }
    out
}

fn collect_flop_turn_boundaries(
    game: &SlabGame,
    cfg: &DdlsConfig,
    exploratory_eps: f32,
) -> Vec<TurnChanceLine> {
    let mut lines = Vec::new();
    let mut stack: Vec<(usize, Vec<f32>, Vec<f32>)> = vec![(
        game.root_index,
        game.initial_weights[PLAYER_OOP as usize].clone(),
        game.initial_weights[PLAYER_IP as usize].clone(),
    )];
    while let Some((node_idx, r_oop, r_ip)) = stack.pop() {
        let node = &game.node_arena[node_idx];
        if node.is_terminal() {
            continue;
        }
        if node.is_chance() {
            if node.turn.is_none() && !node.children.is_empty() {
                let mut turn_cards = Vec::with_capacity(node.num_actions);
                let mut first_child = None;
                for c in node.children.clone() {
                    let child = &game.node_arena[c];
                    if is_turn_root_boundary(child, cfg) {
                        if first_child.is_none() {
                            first_child = Some(child);
                        }
                        turn_cards.push(child.turn.expect("turn boundary has turn card"));
                    }
                }
                if let Some(child0) = first_child {
                    let amt = child0.amount.max(0);
                    let pot_i = game.tree_config.starting_pot + 2 * amt;
                    let stack_i = game.tree_config.effective_stack - amt;
                    let sum_oop: f32 = r_oop.iter().sum();
                    let sum_ip: f32 = r_ip.iter().sum();
                    if pot_i > 0 && stack_i > 0 && sum_oop > 0.0 && sum_ip > 0.0 {
                        lines.push(TurnChanceLine {
                            pot: pot_i as u32,
                            stack: stack_i as u32,
                            r_oop_local: r_oop,
                            r_ip_local: r_ip,
                            turn_cards,
                        });
                    }
                }
            } else {
                for c in node.children.clone() {
                    stack.push((c, r_oop.clone(), r_ip.clone()));
                }
            }
            continue;
        }

        let num_actions = node.num_actions;
        let children = node.children.clone();
        if num_actions == 1 {
            stack.push((children.start, r_oop, r_ip));
            continue;
        }
        let acting = node.player();
        let num_hands = game.private_cards[acting].len();
        let mut sigma = normalized_avg_strategy(game, node_idx);
        if exploratory_eps > 0.0 {
            let uni = exploratory_eps / num_actions as f32;
            let keep = 1.0 - exploratory_eps;
            for v in &mut sigma {
                *v = keep * *v + uni;
            }
        }
        let r_acting = if acting == PLAYER_OOP as usize {
            &r_oop
        } else {
            &r_ip
        };
        for a in (0..num_actions).rev() {
            let base = a * num_hands;
            let mut next_acting = vec![0.0f32; num_hands];
            let mut pos = false;
            for h in 0..num_hands {
                let w = r_acting[h] * sigma[base + h];
                next_acting[h] = w;
                if w > 0.0 {
                    pos = true;
                }
            }
            if !pos {
                continue;
            }
            if acting == PLAYER_OOP as usize {
                stack.push((children.start + a, next_acting, r_ip.clone()));
            } else {
                stack.push((children.start + a, r_oop.clone(), next_acting));
            }
        }
    }
    lines
}

fn scatter_turn_pruned(reach: &[f32], cards: &[(Card, Card)], turn: Card) -> [f32; NUM_COMBOS] {
    let mut out = [0.0f32; NUM_COMBOS];
    let max_w = reach.iter().copied().fold(0.0f32, f32::max);
    if max_w <= 0.0 {
        return out;
    }
    let dust = 1e-6 * max_w;
    for (&w, &(a, b)) in reach.iter().zip(cards.iter()) {
        if a != turn && b != turn && w > dust {
            out[combo_index(HoleCards::new(a, b).expect("distinct cards"))] = w;
        }
    }
    out
}

/// Mirror `ddls.rs::boundary_hero_floored_reach` on canonical 1326 arrays with unblocked root init weights.
fn floor_hero_1326(
    r_hero: &[f32; NUM_COMBOS],
    init_hero: &[f32; NUM_COMBOS],
    turn: Card,
) -> [f32; NUM_COMBOS] {
    let mut out = [0.0f32; NUM_COMBOS];
    let mut active_cnt = 0usize;
    let mut hero_sum = 0.0f64;
    let mut idx = 0usize;
    for c1 in 0..52u8 {
        for c2 in (c1 + 1)..52u8 {
            if c1 != turn.index() && c2 != turn.index() && init_hero[idx] > 0.0 {
                active_cnt += 1;
                if r_hero[idx] > 0.0 {
                    hero_sum += r_hero[idx] as f64;
                }
            }
            idx += 1;
        }
    }
    if active_cnt == 0 {
        return out;
    }
    if hero_sum > 0.0 {
        let eps = ((1e-4 * (hero_sum / active_cnt as f64)) as f32).max(1e-7);
        let mut k = 0usize;
        for c1 in 0..52u8 {
            for c2 in (c1 + 1)..52u8 {
                if c1 != turn.index() && c2 != turn.index() && init_hero[k] > 0.0 {
                    out[k] = r_hero[k].max(eps);
                }
                k += 1;
            }
        }
    } else {
        let mut k = 0usize;
        for c1 in 0..52u8 {
            for c2 in (c1 + 1)..52u8 {
                if c1 != turn.index() && c2 != turn.index() && init_hero[k] > 0.0 {
                    out[k] = init_hero[k];
                }
                k += 1;
            }
        }
    }
    out
}

/// Average both players' 1326 weight vectors over all suit permutations that preserve the 4-card board,
/// guaranteeing exact suit isomorphism in `SlabGame` / `slab-gpu-v2`.
fn symmetrize_turn_weights_by_board(
    r_oop: &mut [f32; NUM_COMBOS],
    r_ip: &mut [f32; NUM_COMBOS],
    board: [Card; 4],
) {
    let mut rank_masks = [0u16; 4];
    for c in board {
        rank_masks[c.suit() as usize] |= 1u16 << c.rank() as u16;
    }
    let perms: Vec<[u8; 4]> = all_suit_perms()
        .into_iter()
        .filter(|perm| (0..4).all(|s| rank_masks[perm[s] as usize] == rank_masks[s]))
        .collect();
    if perms.len() <= 1 {
        return;
    }
    let src_oop = *r_oop;
    let src_ip = *r_ip;
    let mut sum_oop = [0.0f64; NUM_COMBOS];
    let mut sum_ip = [0.0f64; NUM_COMBOS];
    for perm in &perms {
        let mut idx = 0usize;
        for c1 in 0..52u8 {
            let r1 = c1 / 4;
            let s1 = perm[(c1 % 4) as usize];
            let mc1 = r1 * 4 + s1;
            for c2 in (c1 + 1)..52u8 {
                let r2 = c2 / 4;
                let s2 = perm[(c2 % 4) as usize];
                let mc2 = r2 * 4 + s2;
                let (lo, hi) = if mc1 < mc2 { (mc1, mc2) } else { (mc2, mc1) };
                let midx = lo as usize * (101 - lo as usize) / 2 + hi as usize - 1;
                sum_oop[idx] += src_oop[midx] as f64;
                sum_ip[idx] += src_ip[midx] as f64;
                idx += 1;
            }
        }
    }
    let inv = 1.0 / perms.len() as f64;
    for i in 0..NUM_COMBOS {
        r_oop[i] = (sum_oop[i] * inv) as f32;
        r_ip[i] = (sum_ip[i] * inv) as f32;
    }
}

/// O(1326) exact check whether there is at least one disjoint positive-weight `(oop, ip)` combo pair.
fn has_disjoint_positive_pair_1326(r_oop: &[f32; NUM_COMBOS], r_ip: &[f32; NUM_COMBOS]) -> bool {
    let mut sum_ip = 0.0f64;
    let mut card_ip = [0.0f64; 52];
    let mut idx = 0usize;
    for c1 in 0..52usize {
        for c2 in (c1 + 1)..52usize {
            let w = r_ip[idx] as f64;
            if w > 0.0 {
                sum_ip += w;
                card_ip[c1] += w;
                card_ip[c2] += w;
            }
            idx += 1;
        }
    }
    if sum_ip <= 0.0 {
        return false;
    }
    let mut j = 0usize;
    for c1 in 0..52usize {
        for c2 in (c1 + 1)..52usize {
            if r_oop[j] > 0.0 {
                let same = r_ip[j] as f64;
                if sum_ip + same - card_ip[c1] - card_ip[c2] > 0.0 {
                    return true;
                }
            }
            j += 1;
        }
    }
    false
}

fn prepare_flop_chunk(
    flop_cursor: u64,
    flops_per_chunk: usize,
    cfg: &CliConfig,
    all_ranges: &[Range],
    narrow_ranges: &[Range],
    excluded_flops: &HashSet<[u8; 3]>,
    nets: &[OnnxCfvNet],
) -> PreparedChunk {
    let ddls_cfg = DdlsConfig {
        truncate_at_turn: true,
        truncate_at_river: false,
    };
    let river_net = UnreachableRiverNet;
    let workers = nets.len().max(1);
    let per_flop: Vec<Vec<PreparedTurnSpot>> = (0..flops_per_chunk as u64)
        .into_par_iter()
        .map(|offset| {
            let flop_idx = flop_cursor + offset;
            let Some(mut flop_game) =
                sample_flop_game(cfg.seed, flop_idx, all_ranges, narrow_ranges, excluded_flops)
            else {
                return Vec::new();
            };
            let wid = rayon::current_thread_index().unwrap_or(0) % workers;
            let turn_net = &nets[wid];

            let mut rng = SplitMix64::new(mix_seed(cfg.seed, flop_idx, 0x71A1_0002));
            let n_iters = if rng.next_f32() < 0.70 {
                cfg.ddls_iters
            } else {
                (cfg.ddls_iters / 3).max(8)
            };
            ddls_run_iterations_flop(&mut flop_game, turn_net, &river_net, &ddls_cfg, n_iters);

            let exp_eps = if rng.next_f32() < 0.15 { 0.10 } else { 0.0 };
            let mut lines = collect_flop_turn_boundaries(&flop_game, &ddls_cfg, exp_eps);
            if lines.is_empty() {
                return Vec::new();
            }

            for i in (1..lines.len()).rev() {
                let j = rng.below((i + 1) as u64) as usize;
                lines.swap(i, j);
            }

            let mut out = Vec::with_capacity(cfg.spots_per_flop);
            let mut used_pairs: HashSet<(usize, u8)> = HashSet::new();
            let max_attempts = cfg.spots_per_flop * 4;
            for s_idx in 0..max_attempts {
                if out.len() >= cfg.spots_per_flop {
                    break;
                }
                let line_idx = s_idx % lines.len();
                let line = &lines[line_idx];
                if line.turn_cards.is_empty() {
                    continue;
                }
                let turn_card = line.turn_cards[rng.below(line.turn_cards.len() as u64) as usize];
                if !used_pairs.insert((line_idx, turn_card.index())) {
                    continue;
                }

                let r_oop_raw = scatter_turn_pruned(
                    &line.r_oop_local,
                    &flop_game.private_cards[PLAYER_OOP as usize],
                    turn_card,
                );
                let r_ip_raw = scatter_turn_pruned(
                    &line.r_ip_local,
                    &flop_game.private_cards[PLAYER_IP as usize],
                    turn_card,
                );
                let init_oop = scatter_turn_pruned(
                    &flop_game.initial_weights[PLAYER_OOP as usize],
                    &flop_game.private_cards[PLAYER_OOP as usize],
                    turn_card,
                );
                let init_ip = scatter_turn_pruned(
                    &flop_game.initial_weights[PLAYER_IP as usize],
                    &flop_game.private_cards[PLAYER_IP as usize],
                    turn_card,
                );

                let u_hf = rng.next_f32();
                let (mut r_oop, mut r_ip) = if u_hf < 0.50 {
                    (r_oop_raw, r_ip_raw)
                } else if u_hf < 0.75 {
                    (floor_hero_1326(&r_oop_raw, &init_oop, turn_card), r_ip_raw)
                } else {
                    (r_oop_raw, floor_hero_1326(&r_ip_raw, &init_ip, turn_card))
                };

                let flop = flop_game.card_config.flop;
                symmetrize_turn_weights_by_board(
                    &mut r_oop,
                    &mut r_ip,
                    [flop[0], flop[1], flop[2], turn_card],
                );
                if !has_disjoint_positive_pair_1326(&r_oop, &r_ip) {
                    continue;
                }

                let turn_tc = build_turn_tree_config(line.pot as i32, line.stack as i32);
                let Ok(turn_tree) = ActionTree::new(turn_tc) else {
                    continue;
                };
                let Ok(compact) = compact_game_from_weights(
                    flop,
                    Some(turn_card),
                    None,
                    &r_oop,
                    &r_ip,
                    turn_tree,
                ) else {
                    continue;
                };
                let Ok(packed) = pack_spot(&compact) else {
                    continue;
                };
                let idx0: Vec<usize> = compact.private_cards[0]
                    .iter()
                    .map(|&(a, b)| combo_index(HoleCards::new(a, b).expect("distinct")))
                    .collect();
                let idx1: Vec<usize> = compact.private_cards[1]
                    .iter()
                    .map(|&(a, b)| combo_index(HoleCards::new(a, b).expect("distinct")))
                    .collect();
                let board = [flop[0], flop[1], flop[2], turn_card];
                let x = pbs_features(&PbsInput {
                    r_oop: &r_oop,
                    r_ip: &r_ip,
                    board: &board,
                    street: Street::Turn,
                    acting_position: PLAYER_OOP as usize,
                    pot: line.pot,
                    stack: line.stack,
                    rake_rate: 0.0,
                });
                out.push(PreparedTurnSpot {
                    x,
                    idx0,
                    idx1,
                    pot_f: line.pot as f32,
                    packed,
                });
            }
            out
        })
        .collect();

    let mut spots = Vec::with_capacity(flops_per_chunk * cfg.spots_per_flop);
    for v in per_flop {
        spots.extend(v);
    }
    PreparedChunk {
        next_flop_cursor: flop_cursor + flops_per_chunk as u64,
        spots,
    }
}

fn read_progress(path: &Path) -> Result<TrajProgress, String> {
    let bak = PathBuf::from(format!("{}.bak", path.display()));
    let txt = if path.exists() {
        fs::read_to_string(path).map_err(|e| format!("read progress {}: {e}", path.display()))?
    } else if bak.exists() {
        fs::read_to_string(&bak).map_err(|e| format!("read backup progress {}: {e}", bak.display()))?
    } else {
        return Err("progress file not found".to_string());
    };
    serde_json::from_str(&txt).map_err(|e| format!("parse progress: {e}"))
}

fn write_progress_atomic(path: &Path, progress: &TrajProgress) -> Result<(), String> {
    let json = serde_json::to_string_pretty(progress)
        .map_err(|e| format!("serialize progress: {e}"))?;
    let tmp = PathBuf::from(format!("{}.tmp", path.display()));
    let bak = PathBuf::from(format!("{}.bak", path.display()));
    fs::write(&tmp, &json).map_err(|e| format!("write {}: {e}", tmp.display()))?;
    if path.exists() {
        let _ = fs::copy(path, &bak);
    }
    fs::rename(&tmp, path).map_err(|e| format!("rename {} -> {}: {e}", tmp.display(), path.display()))?;
    Ok(())
}

fn open_traj_output(
    bin_path: &Path,
    progress_path: &Path,
    cfg: &CliConfig,
) -> Result<(BufWriter<File>, TrajProgress), String> {
    let rec_bytes = (RECORD_FLOATS * std::mem::size_of::<f32>()) as u64;
    if cfg.resume && (progress_path.exists() || PathBuf::from(format!("{}.bak", progress_path.display())).exists()) {
        let prog = read_progress(progress_path)?;
        prog.ensure_compatible(cfg)?;
        let expected_len = (prog.written as u64)
            .checked_mul(rec_bytes)
            .ok_or_else(|| "expected bin length overflow".to_string())?;
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(bin_path)
            .map_err(|e| format!("open {} for resume: {e}", bin_path.display()))?;
        let actual_len = file
            .metadata()
            .map_err(|e| format!("stat {}: {e}", bin_path.display()))?
            .len();
        if actual_len < expected_len {
            return Err(format!(
                "bin {} len {actual_len} < checkpoint {expected_len}",
                bin_path.display()
            ));
        }
        if actual_len > expected_len {
            file.set_len(expected_len)
                .map_err(|e| format!("truncate {} to {expected_len}: {e}", bin_path.display()))?;
        }
        file.seek(SeekFrom::End(0))
            .map_err(|e| format!("seek {}: {e}", bin_path.display()))?;
        return Ok((BufWriter::new(file), prog));
    }
    let file =
        File::create(bin_path).map_err(|e| format!("create {}: {e}", bin_path.display()))?;
    let prog = TrajProgress {
        schema: PROGRESS_SCHEMA.to_string(),
        written: 0,
        flop_cursor: 0,
        seed: cfg.seed,
        target_spots: cfg.target_spots,
        ddls_iters: cfg.ddls_iters,
        turn_iters: cfg.turn_iters,
        spots_per_flop: cfg.spots_per_flop,
        zs_tol: cfg.zs_tol,
        zs_gt_1e4_count: 0,
        zs_max: 0.0,
    };
    Ok((BufWriter::new(file), prog))
}

fn parse_cli() -> Result<CliConfig, String> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 6 {
        return Err(format!(
            "用法: {} <out_prefix> <onnx_path> <charts_json> <target_spots> <seed> [--ddls-iters 48] [--turn-iters 255] [--spots-per-flop 16] [--workers 8] [--zs-tol 2e-3] [--resume]",
            args.first().map(String::as_str).unwrap_or("export_flop_traj")
        ));
    }
    let out_prefix = args[1].clone();
    let onnx_path = args[2].clone();
    let charts_json = args[3].clone();
    let target_spots: usize = args[4]
        .parse()
        .map_err(|e| format!("invalid target_spots {:?}: {e}", args[4]))?;
    let seed: u64 = args[5]
        .parse()
        .map_err(|e| format!("invalid seed {:?}: {e}", args[5]))?;
    if target_spots == 0 {
        return Err("target_spots must be > 0".to_string());
    }

    let mut ddls_iters = 48u32;
    let mut turn_iters = 255u32;
    let mut spots_per_flop = 16usize;
    let mut workers = 8usize;
    let mut zs_tol = 2e-3f64;
    let mut resume = env::var("SLAB_EXPORT_RESUME")
        .map(|v| v != "0")
        .unwrap_or(false);

    let mut i = 6usize;
    while i < args.len() {
        match args[i].as_str() {
            "--ddls-iters" => {
                i += 1;
                ddls_iters = args
                    .get(i)
                    .ok_or("--ddls-iters requires value")?
                    .parse()
                    .map_err(|e| format!("invalid --ddls-iters: {e}"))?;
            }
            "--turn-iters" => {
                i += 1;
                turn_iters = args
                    .get(i)
                    .ok_or("--turn-iters requires value")?
                    .parse()
                    .map_err(|e| format!("invalid --turn-iters: {e}"))?;
            }
            "--spots-per-flop" => {
                i += 1;
                spots_per_flop = args
                    .get(i)
                    .ok_or("--spots-per-flop requires value")?
                    .parse()
                    .map_err(|e| format!("invalid --spots-per-flop: {e}"))?;
            }
            "--workers" => {
                i += 1;
                workers = args
                    .get(i)
                    .ok_or("--workers requires value")?
                    .parse()
                    .map_err(|e| format!("invalid --workers: {e}"))?;
            }
            "--zs-tol" => {
                i += 1;
                zs_tol = args
                    .get(i)
                    .ok_or("--zs-tol requires value")?
                    .parse()
                    .map_err(|e| format!("invalid --zs-tol: {e}"))?;
            }
            "--resume" => {
                resume = true;
            }
            other => return Err(format!("unknown flag: {other}")),
        }
        i += 1;
    }
    if ddls_iters == 0 || turn_iters == 0 || spots_per_flop == 0 || workers == 0 || zs_tol <= 0.0 {
        return Err("ddls_iters, turn_iters, spots_per_flop, workers, zs_tol must all be > 0".to_string());
    }
    Ok(CliConfig {
        out_prefix,
        onnx_path,
        charts_json,
        target_spots,
        seed,
        ddls_iters,
        turn_iters,
        spots_per_flop,
        workers,
        zs_tol,
        resume,
    })
}

fn pair_abs_zero_sum_gap(pair: &TrainingPair) -> f64 {
    let mut gap = 0.0f64;
    for i in 0..NUM_COMBOS {
        gap += pair.x[i] as f64 * pair.y_oop[i] as f64;
        gap += pair.x[NUM_COMBOS + i] as f64 * pair.y_ip[i] as f64;
    }
    gap.abs()
}

fn main() -> ExitCode {
    let cfg = match parse_cli() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };

    let all_ranges = match load_chart_ranges(&cfg.charts_json) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("載入 charts 失敗: {e}");
            return ExitCode::FAILURE;
        }
    };
    let narrow_ranges: Vec<Range> = all_ranges
        .iter()
        .copied()
        .filter(|r| count_positive_combos(r) <= 160)
        .collect();
    let excluded_flops = build_excluded_test_flops();
    println!(
        "CHARTS loaded={} narrow(<=160)={} excluded_test_flops={} workers={} spots_per_flop={} ddls_iters={} turn_iters={}",
        all_ranges.len(),
        narrow_ranges.len(),
        excluded_flops.len(),
        cfg.workers,
        cfg.spots_per_flop,
        cfg.ddls_iters,
        cfg.turn_iters,
    );

    let mut nets = Vec::with_capacity(cfg.workers);
    for _ in 0..cfg.workers {
        match OnnxCfvNet::from_file(&cfg.onnx_path) {
            Ok(net) => nets.push(net),
            Err(e) => {
                eprintln!("載入 ONNX 失敗 {}: {e}", cfg.onnx_path);
                return ExitCode::FAILURE;
            }
        }
    }
    let nets = Arc::new(nets);

    let mut exec = match GpuV2Executor::new() {
        Ok(e) => e,
        Err(e) => {
            eprintln!("初始化 GPU v2 失敗: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut gpu_cfg = GpuV2Config::auto_for_device(exec.device_info());
    gpu_cfg.algo = AlgoV2::DcfrPlus;
    gpu_cfg.n_iters = cfg.turn_iters;
    if let Ok(raw) = env::var("SLAB_GPU_V2_CHUNK_MS") {
        if let Ok(v) = raw.parse::<u32>() {
            gpu_cfg.target_chunk_ms = v;
        }
    }
    if let Ok(raw) = env::var("SLAB_GPU_V2_YIELD_MS") {
        if let Ok(v) = raw.parse::<u64>() {
            gpu_cfg.yield_ms = v;
        }
    }
    if let Ok(raw) = env::var("SLAB_GPU_V2_MAX_VRAM_MB") {
        if let Ok(mb) = raw.parse::<usize>() {
            gpu_cfg.max_batch_vram_bytes = mb.saturating_mul(1024 * 1024);
        }
    }
    println!(
        "GPU_V2 {} | chunk_ms={} yield_ms={} max_vram_mb={} zs_tol={:.1e}",
        exec.device_info().summary_line(),
        gpu_cfg.target_chunk_ms,
        gpu_cfg.yield_ms,
        gpu_cfg.max_batch_vram_bytes / (1024 * 1024),
        cfg.zs_tol,
    );

    let bin_path = PathBuf::from(format!("{}.bin", cfg.out_prefix));
    let json_path = PathBuf::from(format!("{}.json", cfg.out_prefix));
    let progress_path = PathBuf::from(format!("{}.progress.json", cfg.out_prefix));
    if let Some(parent) = bin_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }

    let (mut writer, mut progress) = match open_traj_output(&bin_path, &progress_path, &cfg) {
        Ok(res) => res,
        Err(e) => {
            eprintln!("開啟輸出失敗: {e}");
            return ExitCode::FAILURE;
        }
    };
    let start_written = progress.written;
    println!(
        "START out={} written={}/{} flop_cursor={}",
        cfg.out_prefix, progress.written, cfg.target_spots, progress.flop_cursor
    );

    if progress.written >= cfg.target_spots {
        let mut manifest = Manifest::new(progress.written);
        manifest.reach_mode = REACH_MODE_FLOP_TRAJ.to_string();
        if let Err(e) = write_manifest_file(&json_path, &manifest) {
            eprintln!("寫入 manifest 失敗: {e}");
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }

    let pool = match rayon::ThreadPoolBuilder::new().num_threads(cfg.workers).build() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("建立 Rayon thread pool 失敗: {e}");
            return ExitCode::FAILURE;
        }
    };

    let flops_per_chunk = ((512 + cfg.spots_per_flop - 1) / cfg.spots_per_flop).max(8);
    let t_start = Instant::now();
    let max_flops = (cfg.target_spots as u64).saturating_mul(8).max(1024);

    let result: Result<(), String> = std::thread::scope(|scope| {
        let (tx, rx) = mpsc::sync_channel::<PreparedChunk>(1);
        let prod_cfg = cfg.clone();
        let prod_all = &all_ranges;
        let prod_narrow = &narrow_ranges;
        let prod_excl = &excluded_flops;
        let prod_nets = nets.clone();
        let start_cursor = progress.flop_cursor;

        scope.spawn(move || {
            let mut cursor = start_cursor;
            while cursor < max_flops {
                let chunk = pool.install(|| {
                    prepare_flop_chunk(
                        cursor,
                        flops_per_chunk,
                        &prod_cfg,
                        prod_all,
                        prod_narrow,
                        prod_excl,
                        &prod_nets,
                    )
                });
                cursor = chunk.next_flop_cursor;
                if tx.send(chunk).is_err() {
                    break;
                }
            }
        });

        while progress.written < cfg.target_spots {
            let chunk = rx
                .recv()
                .map_err(|_| "producer stopped before target_spots reached".to_string())?;
            if chunk.spots.is_empty() {
                progress.flop_cursor = chunk.next_flop_cursor;
                continue;
            }
            let chunk_t0 = Instant::now();
            let need = cfg.target_spots - progress.written;
            let take = need.min(chunk.spots.len());
            let slice = &chunk.spots[..take];
            let packed_batch: Vec<PackedSpot> = slice.iter().map(|s| s.packed.clone()).collect();

            let (cfvs, _stats) = exec
                .solve_packed_spots(&packed_batch, &gpu_cfg)
                .map_err(|e| format!("GPU v2 求解失敗: {e}"))?;

            for (prep, cfv) in slice.iter().zip(cfvs.iter()) {
                let mut y_oop = vec![0.0f32; NUM_COMBOS];
                for (&v, &k) in cfv[0].iter().zip(prep.idx0.iter()) {
                    y_oop[k] = if prep.pot_f > 0.0 { v / prep.pot_f } else { v };
                }
                let mut y_ip = vec![0.0f32; NUM_COMBOS];
                for (&v, &k) in cfv[1].iter().zip(prep.idx1.iter()) {
                    y_ip[k] = if prep.pot_f > 0.0 { v / prep.pot_f } else { v };
                }
                let mut pair = TrainingPair {
                    x: prep.x.clone(),
                    y_oop,
                    y_ip,
                };
                mask_unreached_targets(&mut pair);
                let gap = pair_abs_zero_sum_gap(&pair);
                if gap > 1e-4 {
                    progress.zs_gt_1e4_count += 1;
                    if progress.zs_gt_1e4_count <= 20 || gap > 1e-3 {
                        eprintln!(
                            "WARN zero-sum > 1e-4 at spot {}: gap={gap:.3e} (tol={:.1e})",
                            progress.written, cfg.zs_tol
                        );
                    }
                }
                if gap > progress.zs_max {
                    progress.zs_max = gap;
                }
                validate_zero_sum_target(&pair, cfg.zs_tol)?;
                append_pair(&mut writer, &pair)
                    .map_err(|e| format!("寫入 .bin 失敗: {e}"))?;
                progress.written += 1;
            }
            progress.flop_cursor = chunk.next_flop_cursor;
            writer.flush().map_err(|e| format!("flush 失敗: {e}"))?;
            writer
                .get_ref()
                .sync_data()
                .map_err(|e| format!("sync_data 失敗: {e}"))?;
            write_progress_atomic(&progress_path, &progress)?;

            let done_now = progress.written - start_written;
            let avg_rate = done_now as f64 / t_start.elapsed().as_secs_f64().max(1e-6);
            println!(
                "PROGRESS {}/{} flops={} (+{} in {:.2}s) avg={:.2} rec/s zs_max={:.3e} (>1e-4: {})",
                progress.written,
                cfg.target_spots,
                progress.flop_cursor,
                take,
                chunk_t0.elapsed().as_secs_f64(),
                avg_rate,
                progress.zs_max,
                progress.zs_gt_1e4_count,
            );
        }
        Ok(())
    });

    if let Err(e) = result {
        eprintln!("產線失敗: {e}");
        return ExitCode::FAILURE;
    }

    let mut manifest = Manifest::new(progress.written);
    manifest.reach_mode = REACH_MODE_FLOP_TRAJ.to_string();
    if let Err(e) = write_manifest_file(&json_path, &manifest) {
        eprintln!("寫入 manifest 失敗: {e}");
        return ExitCode::FAILURE;
    }
    println!(
        "DONE out={} written={} elapsed={:.2}s zs_max={:.3e} (>1e-4: {})",
        cfg.out_prefix,
        progress.written,
        t_start.elapsed().as_secs_f64(),
        progress.zs_max,
        progress.zs_gt_1e4_count,
    );
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    struct ZeroMockNet;
    impl CfvNet for ZeroMockNet {
        fn boundary_cfv(&self, _pbs: &[f32]) -> CfvOutput {
            CfvOutput {
                cfv_oop: vec![0.0f32; NUM_COMBOS],
                cfv_ip: vec![0.0f32; NUM_COMBOS],
            }
        }
    }

    #[test]
    fn excluded_test_flops_blocks_all_suit_permutations() {
        let excluded = build_excluded_test_flops();
        assert!(excluded.len() > 24 && excluded.len() <= 8 * 24);
        // Check a suit-permuted Ks8d3c -> Kh8s3d
        let permuted = sorted_triple([
            Card::new(Rank::King, Suit::Hearts).index(),
            Card::new(Rank::Eight, Suit::Spades).index(),
            Card::new(Rank::Three, Suit::Diamonds).index(),
        ]);
        assert!(excluded.contains(&permuted));
        // Check Jh9h6c suit-permuted -> Js9s6d
        let wet_perm = sorted_triple([
            Card::new(Rank::Jack, Suit::Spades).index(),
            Card::new(Rank::Nine, Suit::Spades).index(),
            Card::new(Rank::Six, Suit::Diamonds).index(),
        ]);
        assert!(excluded.contains(&wet_perm));
        // Unrelated flop should not be excluded
        let unrelated = sorted_triple([
            Card::new(Rank::Queen, Suit::Spades).index(),
            Card::new(Rank::Seven, Suit::Hearts).index(),
            Card::new(Rank::Two, Suit::Clubs).index(),
        ]);
        assert!(!excluded.contains(&unrelated));
    }

    #[test]
    fn symmetrize_turn_weights_by_board_restores_exact_isomorphism() {
        let board = [
            Card::new(Rank::Ace, Suit::Spades),
            Card::new(Rank::King, Suit::Spades),
            Card::new(Rank::Seven, Suit::Clubs),
            Card::new(Rank::Two, Suit::Spades),
        ];
        // Diamonds (1) and Hearts (2) are isomorphic on As Ks 7c 2s.
        let mut r_oop = [0.0f32; NUM_COMBOS];
        let mut r_ip = [0.0f32; NUM_COMBOS];
        let ad_kh = combo_index(
            HoleCards::new(
                Card::new(Rank::Ace, Suit::Diamonds),
                Card::new(Rank::King, Suit::Hearts),
            )
            .unwrap(),
        );
        let ah_kd = combo_index(
            HoleCards::new(
                Card::new(Rank::Ace, Suit::Hearts),
                Card::new(Rank::King, Suit::Diamonds),
            )
            .unwrap(),
        );
        let qd_qd = combo_index(
            HoleCards::new(
                Card::new(Rank::Queen, Suit::Diamonds),
                Card::new(Rank::Queen, Suit::Clubs),
            )
            .unwrap(),
        );
        let qh_qc = combo_index(
            HoleCards::new(
                Card::new(Rank::Queen, Suit::Hearts),
                Card::new(Rank::Queen, Suit::Clubs),
            )
            .unwrap(),
        );
        r_oop[ad_kh] = 0.8;
        r_oop[ah_kd] = 0.2;
        r_ip[qd_qd] = 1.0;

        symmetrize_turn_weights_by_board(&mut r_oop, &mut r_ip, board);
        assert!((r_oop[ad_kh] - 0.5).abs() < 1e-6);
        assert_eq!(r_oop[ad_kh], r_oop[ah_kd]);
        assert_eq!(r_ip[qd_qd], r_ip[qh_qc]);

        let cc = compact_game_from_weights(
            [board[0], board[1], board[2]],
            Some(board[3]),
            None,
            &r_oop,
            &r_ip,
            ActionTree::new(build_turn_tree_config(100, 300)).unwrap(),
        )
        .unwrap();
        assert!(cc.card_config.range[0].is_suit_isomorphic(1, 2));
        assert!(cc.card_config.range[1].is_suit_isomorphic(1, 2));

        // Rainbow 4-card board As Ad 7c 2h: Spades (3) and Diamonds (1) are isomorphic because both share Ace.
        let b2 = [
            Card::new(Rank::Ace, Suit::Spades),
            Card::new(Rank::Ace, Suit::Diamonds),
            Card::new(Rank::Seven, Suit::Clubs),
            Card::new(Rank::Two, Suit::Hearts),
        ];
        let mut r0b = [0.0f32; NUM_COMBOS];
        let mut r1b = [0.0f32; NUM_COMBOS];
        let ks_kc = combo_index(
            HoleCards::new(
                Card::new(Rank::King, Suit::Spades),
                Card::new(Rank::King, Suit::Clubs),
            )
            .unwrap(),
        );
        let kd_kc = combo_index(
            HoleCards::new(
                Card::new(Rank::King, Suit::Diamonds),
                Card::new(Rank::King, Suit::Clubs),
            )
            .unwrap(),
        );
        r0b[ks_kc] = 0.9;
        r1b[kd_kc] = 0.6;
        symmetrize_turn_weights_by_board(&mut r0b, &mut r1b, b2);
        assert_eq!(r0b[ks_kc], r0b[kd_kc]);
        assert_eq!(r1b[ks_kc], r1b[kd_kc]);

        // All 4 suits distinct (As Kd 7c 2h): weights must remain untouched.
        let b3 = [
            Card::new(Rank::Ace, Suit::Spades),
            Card::new(Rank::King, Suit::Diamonds),
            Card::new(Rank::Seven, Suit::Clubs),
            Card::new(Rank::Two, Suit::Hearts),
        ];
        let mut r0c = [0.0f32; NUM_COMBOS];
        let mut r1c = [0.0f32; NUM_COMBOS];
        r0c[ad_kh] = 0.77;
        r1c[ah_kd] = 0.33;
        symmetrize_turn_weights_by_board(&mut r0c, &mut r1c, b3);
        assert_eq!(r0c[ad_kh], 0.77);
        assert_eq!(r1c[ah_kd], 0.33);
    }

    #[test]
    fn floor_hero_1326_matches_ddls_formula_and_zero_fallback() {
        let turn = Card::new(Rank::Two, Suit::Hearts);
        let mut init = [0.0f32; NUM_COMBOS];
        let h1 = combo_index(
            HoleCards::new(Card::new(Rank::Ace, Suit::Spades), Card::new(Rank::Ace, Suit::Clubs)).unwrap(),
        );
        let h2 = combo_index(
            HoleCards::new(Card::new(Rank::King, Suit::Spades), Card::new(Rank::King, Suit::Clubs)).unwrap(),
        );
        let blocked = combo_index(
            HoleCards::new(Card::new(Rank::Ace, Suit::Spades), turn).unwrap(),
        );
        init[h1] = 1.0;
        init[h2] = 0.5;
        init[blocked] = 1.0;

        let mut cur = [0.0f32; NUM_COMBOS];
        cur[h1] = 0.8;
        let floored = floor_hero_1326(&cur, &init, turn);
        let expected_eps = ((1e-4 * (0.8f64 / 2.0)) as f32).max(1e-7);
        assert_eq!(floored[h1], 0.8);
        assert!((floored[h2] - expected_eps).abs() < 1e-10);
        assert_eq!(floored[blocked], 0.0);

        let zero_cur = [0.0f32; NUM_COMBOS];
        let fallback = floor_hero_1326(&zero_cur, &init, turn);
        assert_eq!(fallback[h1], 1.0);
        assert_eq!(fallback[h2], 0.5);
        assert_eq!(fallback[blocked], 0.0);
    }

    #[test]
    fn collect_flop_turn_boundaries_extracts_multiple_lines_with_valid_reaches() {
        let cc = CardConfig {
            range: ["QQ,99,AQs".parse().unwrap(), "QQ,99,AQs".parse().unwrap()],
            flop: [
                Card::new(Rank::Queen, Suit::Hearts),
                Card::new(Rank::Eight, Suit::Diamonds),
                Card::new(Rank::Three, Suit::Clubs),
            ],
            turn: None,
            river: None,
        };
        let mut game = SlabGame::new_ddls_flop_truncated(
            cc,
            ActionTree::new(build_flop_tree_config(300)).unwrap(),
        )
        .unwrap();
        let cfg = DdlsConfig {
            truncate_at_turn: true,
            truncate_at_river: false,
        };
        ddls_run_iterations_flop(&mut game, &ZeroMockNet, &UnreachableRiverNet, &cfg, 3);
        let lines = collect_flop_turn_boundaries(&game, &cfg, 0.05);
        assert!(lines.len() >= 2, "expected >= 2 Turn chance lines, got {}", lines.len());
        let distinct_pots: HashSet<u32> = lines.iter().map(|l| l.pot).collect();
        assert!(distinct_pots.len() >= 2, "expected multiple pot/SPR lines, got {:?}", distinct_pots);
        for line in &lines {
            assert!(!line.turn_cards.is_empty());
            assert!(line.pot > 0 && line.stack > 0);
            assert!(line.r_oop_local.iter().sum::<f32>() > 0.0);
            assert!(line.r_ip_local.iter().sum::<f32>() > 0.0);
        }
    }
}
