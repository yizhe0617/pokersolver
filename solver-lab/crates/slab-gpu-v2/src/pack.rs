use slab_cfr::{CardConfig, SlabGame};
use slab_core::game::{PLAYER_FOLD_FLAG, PLAYER_MASK};
use slab_core::{Card, GameNode, HoleCards, Range, Rank, Suit, NUM_COMBOS};
use slab_tree::ActionTree;

/// Parse two-char card notation (`"As"`, `"Kd"`, `"7c"`, `"2h"`).
pub fn parse_card(s: &str) -> Result<Card, String> {
    let b = s.as_bytes();
    if b.len() != 2 {
        return Err(format!("invalid card '{s}'"));
    }
    let rank = match b[0] {
        b'2' => Rank::Two,
        b'3' => Rank::Three,
        b'4' => Rank::Four,
        b'5' => Rank::Five,
        b'6' => Rank::Six,
        b'7' => Rank::Seven,
        b'8' => Rank::Eight,
        b'9' => Rank::Nine,
        b'T' | b't' => Rank::Ten,
        b'J' | b'j' => Rank::Jack,
        b'Q' | b'q' => Rank::Queen,
        b'K' | b'k' => Rank::King,
        b'A' | b'a' => Rank::Ace,
        _ => return Err(format!("invalid card rank in '{s}'")),
    };
    let suit = match b[1] {
        b'c' | b'C' => Suit::Clubs,
        b'd' | b'D' => Suit::Diamonds,
        b'h' | b'H' => Suit::Hearts,
        b's' | b'S' => Suit::Spades,
        _ => return Err(format!("invalid card suit in '{s}'")),
    };
    Ok(Card::new(rank, suit))
}

use crate::ffi::{
    BatchBuffersV2, HeroBoundV2, NodeV2, SpotDescV2, StrengthItemV2, NODE_FLAG_CHANCE,
    NODE_FLAG_FOLD, NODE_FLAG_TERMINAL, V2_MAX_ACTIONS,
};

#[inline]
pub fn nlp4(t: u32) -> u32 {
    if t == 0 {
        0
    } else {
        let mut p = 1u32;
        while p * 4 <= t {
            p *= 4;
        }
        p
    }
}

/// Precompute DCFR+ discount coefficients `[alpha_t, beta_t, gamma_t]` for `t in 0..n_iters`,
/// matching `slab-cfr/src/solver.rs` `DiscountParams::new(t)` bit-for-bit.
pub fn discount_table_dcfr(n_iters: u32) -> Vec<f32> {
    let mut out = Vec::with_capacity(n_iters as usize * 3);
    for t in 0..n_iters {
        let t_alpha = (t as i32 - 1).max(0) as f64;
        let t_gamma = (t - nlp4(t)) as f64;
        let pow_alpha = t_alpha * t_alpha.sqrt();
        let pow_gamma = (t_gamma / (t_gamma + 1.0)).powi(3);
        let alpha = (pow_alpha / (pow_alpha + 1.0)) as f32;
        let beta = 0.5f32;
        let gamma = pow_gamma as f32;
        out.push(alpha);
        out.push(beta);
        out.push(gamma);
    }
    out
}

/// Precompute PDCFR+ (Xu et al., IJCAI 2024, arXiv:2404.13891) discount schedule
/// `[alpha_prev, alpha_curr, gamma_t]` for `it in 0..n_iters` (1-based `t = it + 1`).
pub fn discount_table_pdcfr_plus(n_iters: u32, alpha: f64, gamma: f64) -> Vec<f32> {
    let mut out = Vec::with_capacity(n_iters as usize * 3);
    for it in 0..n_iters {
        let alpha_prev = if it == 0 {
            0.0f32
        } else {
            let p = (it as f64).powf(alpha);
            (p / (p + 1.0)) as f32
        };
        let alpha_curr = {
            let p = ((it + 1) as f64).powf(alpha);
            (p / (p + 1.0)) as f32
        };
        let gamma_t = ((it as f64) / ((it + 1) as f64)).powf(gamma) as f32;
        out.push(alpha_prev);
        out.push(alpha_curr);
        out.push(gamma_t);
    }
    out
}

#[inline]
fn card_pair_index(c1: u8, c2: u8) -> usize {
    let (lo, hi) = if c1 < c2 { (c1, c2) } else { (c2, c1) };
    lo as usize * (101 - lo as usize) / 2 + hi as usize - 1
}

/// Convert a pair of 1326 canonical weight vectors into a compact `[Range; 2]` keeping only
/// weights `> 0.0`, paired with `board` into a `CardConfig`.
pub fn compact_card_config_from_1326(
    flop: [Card; 3],
    turn: Option<Card>,
    river: Option<Card>,
    r_oop: &[f32; NUM_COMBOS],
    r_ip: &[f32; NUM_COMBOS],
) -> CardConfig {
    let mut range = [Range::default(), Range::default()];
    let mut idx = 0usize;
    for c1 in 0..52u8 {
        let card1 = Card::from_index(c1).expect("valid card 0..52");
        for c2 in (c1 + 1)..52u8 {
            let card2 = Card::from_index(c2).expect("valid card 0..52");
            let w0 = r_oop[idx];
            let w1 = r_ip[idx];
            if w0 > 0.0 || w1 > 0.0 {
                let hc = HoleCards::new(card1, card2).expect("c1 < c2");
                if w0 > 0.0 {
                    range[0].set(hc, w0);
                }
                if w1 > 0.0 {
                    range[1].set(hc, w1);
                }
            }
            idx += 1;
        }
    }
    debug_assert_eq!(idx, NUM_COMBOS);
    CardConfig {
        range,
        flop,
        turn,
        river,
    }
}

/// Build a compact [`SlabGame`] strictly containing positive-weight hands from 1326 arrays.
pub fn compact_game_from_weights(
    flop: [Card; 3],
    turn: Option<Card>,
    river: Option<Card>,
    r_oop: &[f32; NUM_COMBOS],
    r_ip: &[f32; NUM_COMBOS],
    action_root: ActionTree,
) -> Result<SlabGame, String> {
    let cc = compact_card_config_from_1326(flop, turn, river, r_oop, r_ip);
    SlabGame::new(cc, action_root)
}

/// Self-contained CPU-side packed representation of one compact spot (Turn or River).
#[derive(Clone, Debug)]
pub struct PackedSpot {
    pub h: [u32; 2],
    pub stride: u32,
    pub root_index: u32,
    pub strat_len: u32,
    pub starting_pot: i32,
    pub num_combinations: f64,
    pub max_m: u32,
    pub num_river_boards: u32,
    pub iso_len: u32,

    pub nodes: Vec<NodeV2>,
    pub topo: Vec<u32>,
    pub level_start: Vec<u32>,
    pub term_ids: Vec<u32>,

    pub iw: [Vec<f32>; 2],
    pub cards: [Vec<u8>; 2],
    pub same_hand: [Vec<u16>; 2],
    pub turn_valid: [Vec<u16>; 2],

    pub river_slots: [u8; 52],
    pub river_valid_hdr: [Vec<u32>; 2],
    pub river_valid: [Vec<u16>; 2],

    pub sr_hdr: [Vec<u32>; 2],
    pub sr: [Vec<StrengthItemV2>; 2],
    pub hero_bounds: [Vec<HeroBoundV2>; 2],

    pub bucket_hdr: [Vec<u32>; 2],
    pub bucket_opp_hand: [Vec<u16>; 2],

    pub turn_bucket_hdr: [Vec<u32>; 2],
    pub turn_bucket_opp_hand: [Vec<u16>; 2],

    pub iso_rep: Vec<u16>,
    pub iso_perm: Vec<u16>,
}

/// Pack a `SlabGame` (Turn-initial or River-initial, no bunching, no node-locking) into `PackedSpot`.
pub fn pack_spot(game: &SlabGame) -> Result<PackedSpot, String> {
    let turn_card = game
        .card_config
        .turn
        .ok_or_else(|| "slab-gpu-v2 requires turn to be dealt (Turn or River spot)".to_string())?;
    if game.bunching_num_dead_cards != 0 {
        return Err("slab-gpu-v2 does not support bunching dead cards in Step 1".to_string());
    }
    if game.locked_nodes.iter().any(|&b| b) {
        return Err("slab-gpu-v2 does not support node locking".to_string());
    }

    let h0 = game.private_cards[0].len();
    let h1 = game.private_cards[1].len();
    if h0 == 0 || h1 == 0 {
        return Err(format!("empty private_cards: h0={h0}, h1={h1}"));
    }
    if h0 > u16::MAX as usize || h1 > u16::MAX as usize {
        return Err(format!("hand count exceeds u16::MAX: h0={h0}, h1={h1}"));
    }
    let h = [h0 as u32, h1 as u32];
    let stride = h[0].max(h[1]);

    let num_nodes = game.node_arena.len();
    let mut nodes = Vec::with_capacity(num_nodes);
    let mut strat_len: u32 = 0;
    let mut has_chance = false;

    for n in &game.node_arena {
        let is_term = n.is_terminal();
        let is_chance = n.is_chance();
        let na = n.num_actions;
        if !is_term && !is_chance && na > V2_MAX_ACTIONS {
            return Err(format!("decision node num_actions={na} exceeds V2_MAX_ACTIONS={V2_MAX_ACTIONS}"));
        }
        let mut flags = 0u8;
        let mut cf = 0u8;
        let strat_offset = if is_term {
            flags |= NODE_FLAG_TERMINAL;
            if (n.player & PLAYER_FOLD_FLAG) == PLAYER_FOLD_FLAG {
                flags |= NODE_FLAG_FOLD;
            }
            u32::MAX
        } else if is_chance {
            flags |= NODE_FLAG_CHANCE;
            has_chance = true;
            if n.turn.is_none() {
                return Err("chance node with turn=None (Flop-initial) unsupported in Step 1".to_string());
            }
            cf = 44u8;
            u32::MAX
        } else if na >= 2 {
            let p = (n.player & PLAYER_MASK) as usize;
            let off = strat_len;
            strat_len = strat_len
                .checked_add((na as u32) * h[p])
                .ok_or_else(|| "spot strat_len u32 overflow".to_string())?;
            off
        } else {
            u32::MAX
        };

        nodes.push(NodeV2 {
            amount: n.amount,
            children_start: n.children.start as u32,
            strat_offset,
            num_actions: na as u16,
            player: n.player,
            flags,
            cf,
            river_card: n.river.map(|c| c.index()).unwrap_or(0xFF),
            _pad0: 0,
        });
    }

    // Build BFS level-order topo (non-terminal nodes) + term_ids (all reachable terminals).
    let mut topo = Vec::new();
    let mut level_start = vec![0u32];
    let mut term_ids = Vec::new();
    let mut cur_level = vec![game.root_index];
    while !cur_level.is_empty() {
        let mut next_level = Vec::new();
        let prev_len = topo.len();
        for nid in cur_level {
            if (nodes[nid].flags & NODE_FLAG_TERMINAL) != 0 {
                term_ids.push(nid as u32);
            } else {
                topo.push(nid as u32);
                let ch = &game.node_arena[nid].children;
                for cid in ch.start..ch.end {
                    next_level.push(cid);
                }
            }
        }
        if topo.len() > prev_len {
            level_start.push(topo.len() as u32);
        }
        cur_level = next_level;
    }

    // Collect distinct river cards referenced by terminal nodes -> dense slot 0..num_river_boards.
    let mut river_slots = [0xFFu8; 52];
    let mut river_cards: Vec<u8> = Vec::new();
    for &tid in &term_ids {
        let rc = nodes[tid as usize].river_card;
        if rc != 0xFF && river_slots[rc as usize] == 0xFF {
            let slot = river_cards.len() as u8;
            river_slots[rc as usize] = slot;
            river_cards.push(rc);
        }
    }
    let num_river_boards = river_cards.len() as u32;

    let mut cards: [Vec<u8>; 2] = [Vec::with_capacity(h0 * 2), Vec::with_capacity(h1 * 2)];
    for p in 0..2 {
        for &(c1, c2) in &game.private_cards[p] {
            cards[p].push(c1.index());
            cards[p].push(c2.index());
        }
    }

    let turn_idx = turn_card.index() as usize;
    let turn_valid = [
        game.valid_indices_turn[turn_idx][0].clone(),
        game.valid_indices_turn[turn_idx][1].clone(),
    ];

    let mut river_valid_hdr: [Vec<u32>; 2] = [
        Vec::with_capacity(river_cards.len() + 1),
        Vec::with_capacity(river_cards.len() + 1),
    ];
    let mut river_valid: [Vec<u16>; 2] = [Vec::new(), Vec::new()];

    let mut sr_hdr: [Vec<u32>; 2] = [
        Vec::with_capacity(river_cards.len() + 1),
        Vec::with_capacity(river_cards.len() + 1),
    ];
    let mut sr: [Vec<StrengthItemV2>; 2] = [Vec::new(), Vec::new()];
    let mut max_m: u32 = 0;

    let mut bucket_hdr: [Vec<u32>; 2] = [
        Vec::with_capacity(river_cards.len() * 53),
        Vec::with_capacity(river_cards.len() * 53),
    ];
    let mut bucket_opp_hand: [Vec<u16>; 2] = [Vec::new(), Vec::new()];
    let mut hero_bounds: [Vec<HeroBoundV2>; 2] = [Vec::new(), Vec::new()];

    // Temporary per-(slot, player) card-bucketed (strength, hand_index) to build HeroBoundV2 cleanly.
    for &rc in &river_cards {
        let pi = card_pair_index(turn_card.index(), rc);

        // 1. Valid river indices + sentinel-free strength arrays + card buckets per player
        let mut slot_buckets: [Vec<Vec<(u16, u16)>>; 2] = [vec![Vec::new(); 52], vec![Vec::new(); 52]];
        let mut slot_sr_ranges: [(usize, usize); 2] = [(0, 0); 2];

        for p in 0..2 {
            river_valid_hdr[p].push(river_valid[p].len() as u32);
            river_valid[p].extend_from_slice(&game.valid_indices_river[pi][p]);

            let raw_sr = &game.hand_strength[pi][p];
            let clean_sr = if raw_sr.len() >= 2 {
                &raw_sr[1..raw_sr.len() - 1]
            } else {
                &[]
            };
            let sr_start = sr[p].len();
            sr_hdr[p].push(sr_start as u32);
            for item in clean_sr {
                sr[p].push(StrengthItemV2 {
                    strength: item.strength,
                    index: item.index,
                });
                let hi = item.index as usize;
                let c1 = cards[p][2 * hi] as usize;
                let c2 = cards[p][2 * hi + 1] as usize;
                slot_buckets[p][c1].push((item.strength, item.index));
                slot_buckets[p][c2].push((item.strength, item.index));
            }
            let sr_end = sr[p].len();
            slot_sr_ranges[p] = (sr_start, sr_end);
            max_m = max_m.max((sr_end - sr_start) as u32);

            for card in 0..52usize {
                bucket_hdr[p].push(bucket_opp_hand[p].len() as u32);
                for &(_strength, hand_idx) in &slot_buckets[p][card] {
                    bucket_opp_hand[p].push(hand_idx);
                }
            }
            bucket_hdr[p].push(bucket_opp_hand[p].len() as u32);
        }

        // 2. HeroBoundV2 for both players (1-to-1 with sentinel-free sr[p][sr_start..sr_end])
        for p in 0..2 {
            let opp = p ^ 1;
            let (hs_s, hs_e) = slot_sr_ranges[p];
            let (os_s, os_e) = slot_sr_ranges[opp];
            let opp_items = &sr[opp][os_s..os_e];
            for hero_item in &sr[p][hs_s..hs_e] {
                let s = hero_item.strength;
                let hh = hero_item.index as usize;
                let lo_a = opp_items.partition_point(|x| x.strength < s) as u16;
                let lo_b = opp_items.partition_point(|x| x.strength <= s) as u16;

                let hc1 = cards[p][2 * hh] as usize;
                let hc2 = cards[p][2 * hh + 1] as usize;
                let b0 = &slot_buckets[opp][hc1];
                let b1 = &slot_buckets[opp][hc2];

                let lower0 = b0.partition_point(|&(st, _)| st < s) as u16;
                let upper0 = b0.partition_point(|&(st, _)| st <= s) as u16;
                let lower1 = b1.partition_point(|&(st, _)| st < s) as u16;
                let upper1 = b1.partition_point(|&(st, _)| st <= s) as u16;

                hero_bounds[p].push(HeroBoundV2 {
                    lo_a,
                    lo_b,
                    lower0,
                    upper0,
                    lower1,
                    upper1,
                });
            }
        }
    }

    for p in 0..2 {
        river_valid_hdr[p].push(river_valid[p].len() as u32);
        sr_hdr[p].push(sr[p].len() as u32);
    }

    // River isomorphism table for chance nodes (if any exist)
    let mut iso_rep: Vec<u16> = Vec::new();
    let mut iso_perm: Vec<u16> = Vec::new();
    if has_chance {
        let ts = turn_idx & 3;
        let refs = &game.isomorphism_ref_river[turn_idx];
        let card_list = &game.isomorphism_card_river[ts];
        let swap_table = &game.isomorphism_swap_river[ts];
        iso_rep.reserve(refs.len());
        iso_perm.reserve(refs.len() * 2 * stride as usize);
        for (i, &rep) in refs.iter().enumerate() {
            let suit = (card_list[i] & 3) as usize;
            iso_rep.push(rep as u16);
            for p in 0..2 {
                let mut perm: Vec<u16> = (0..stride as u16).collect();
                for &(a, b) in &swap_table[suit][p] {
                    perm.swap(a as usize, b as usize);
                }
                iso_perm.extend_from_slice(&perm);
            }
        }
    }
    let iso_len = iso_rep.len() as u32;

    // Turn-fold opponent card buckets (53 offsets + 2*turn_valid.len() opp hand indices)
    let mut turn_bucket_hdr: [Vec<u32>; 2] = [Vec::with_capacity(53), Vec::with_capacity(53)];
    let mut turn_bucket_opp_hand: [Vec<u16>; 2] = [
        Vec::with_capacity(turn_valid[0].len() * 2),
        Vec::with_capacity(turn_valid[1].len() * 2),
    ];
    for p in 0..2 {
        let mut t_buckets: [Vec<u16>; 52] = std::array::from_fn(|_| Vec::new());
        for &hi in &turn_valid[p] {
            let h_idx = hi as usize;
            let c1 = cards[p][2 * h_idx] as usize;
            let c2 = cards[p][2 * h_idx + 1] as usize;
            t_buckets[c1].push(hi);
            t_buckets[c2].push(hi);
        }
        for c in 0..52 {
            turn_bucket_hdr[p].push(turn_bucket_opp_hand[p].len() as u32);
            turn_bucket_opp_hand[p].extend_from_slice(&t_buckets[c]);
        }
        turn_bucket_hdr[p].push(turn_bucket_opp_hand[p].len() as u32);
    }

    Ok(PackedSpot {
        h,
        stride,
        root_index: game.root_index as u32,
        strat_len,
        starting_pot: game.tree_config.starting_pot,
        num_combinations: game.num_combinations,
        max_m,
        num_river_boards,
        iso_len,
        nodes,
        topo,
        level_start,
        term_ids,
        iw: [
            game.initial_weights[0].clone(),
            game.initial_weights[1].clone(),
        ],
        cards,
        same_hand: [
            game.same_hand_index[0].clone(),
            game.same_hand_index[1].clone(),
        ],
        turn_valid,
        river_slots,
        river_valid_hdr,
        river_valid,
        sr_hdr,
        sr,
        hero_bounds,
        bucket_hdr,
        bucket_opp_hand,
        turn_bucket_hdr,
        turn_bucket_opp_hand,
        iso_rep,
        iso_perm,
    })
}

/// Flattened multi-spot host batch buffers ready to pass via `BatchBuffersV2`.
pub struct PackedBatch {
    pub descs: Vec<SpotDescV2>,
    pub total_strat_elems: u64,
    pub total_scratch_elems: u64,

    pub nodes: Vec<NodeV2>,
    pub topo: Vec<u32>,
    pub level_start: Vec<u32>,
    pub term_ids: Vec<u32>,

    pub iw: Vec<f32>,
    pub cards: Vec<u8>,
    pub same_hand: Vec<u16>,
    pub turn_valid: Vec<u16>,

    pub river_slots: Vec<u8>,
    pub river_valid_hdr: Vec<u32>,
    pub river_valid: Vec<u16>,

    pub sr_hdr: Vec<u32>,
    pub sr: Vec<StrengthItemV2>,
    pub hero_bounds: Vec<HeroBoundV2>,

    pub bucket_hdr: Vec<u32>,
    pub bucket_opp_hand: Vec<u16>,

    pub turn_bucket_hdr: Vec<u32>,
    pub turn_bucket_opp_hand: Vec<u16>,

    pub iso_rep: Vec<u16>,
    pub iso_perm: Vec<u16>,

    pub discount: Vec<f32>,
    pub n_iters: u32,
    pub max_m: u32,
    pub block_threads: u32,
    pub use_bf16_cf: bool,
    pub algo: u8,
    pub total_out_cfv: u32,
    pub target_chunk_ms: u32,
    pub yield_ms: u32,
}

#[inline]
fn to_u32(v: usize, label: &str) -> Result<u32, String> {
    u32::try_from(v).map_err(|_| format!("{label}={v} exceeds u32::MAX"))
}

impl PackedBatch {
    pub fn from_spots(
        spots: &[&PackedSpot],
        block_threads: u32,
        use_bf16_cf: bool,
        algo: u8,
        discount: Vec<f32>,
        n_iters: u32,
        target_chunk_ms: u32,
        yield_ms: u32,
    ) -> Result<Self, String> {
        if discount.len() < (n_iters as usize) * 3 {
            return Err("discount table shorter than 3 * n_iters".to_string());
        }
        let mut descs = Vec::with_capacity(spots.len());
        let mut total_strat_elems: u64 = 0;
        let mut total_scratch_elems: u64 = 0;
        let mut max_m: u32 = 0;
        let mut total_out_cfv: u32 = 0;

        let mut nodes = Vec::new();
        let mut topo = Vec::new();
        let mut level_start = Vec::new();
        let mut term_ids = Vec::new();
        let mut iw = Vec::new();
        let mut cards = Vec::new();
        let mut same_hand = Vec::new();
        let mut turn_valid = Vec::new();
        let mut river_slots = Vec::new();
        let mut river_valid_hdr = Vec::new();
        let mut river_valid = Vec::new();
        let mut sr_hdr = Vec::new();
        let mut sr = Vec::new();
        let mut hero_bounds = Vec::new();
        let mut bucket_hdr = Vec::new();
        let mut bucket_opp_hand = Vec::new();
        let mut turn_bucket_hdr = Vec::new();
        let mut turn_bucket_opp_hand = Vec::new();
        let mut iso_rep = Vec::new();
        let mut iso_perm = Vec::new();

        for s in spots {
            let node_off = to_u32(nodes.len(), "node_off")?;
            let num_nodes = to_u32(s.nodes.len(), "num_nodes")?;
            nodes.extend_from_slice(&s.nodes);

            let topo_off = to_u32(topo.len(), "topo_off")?;
            topo.extend_from_slice(&s.topo);

            let level_off = to_u32(level_start.len(), "level_off")?;
            let num_levels = to_u32(s.level_start.len().saturating_sub(1), "num_levels")?;
            level_start.extend_from_slice(&s.level_start);

            let term_off = to_u32(term_ids.len(), "term_off")?;
            let num_terminals = to_u32(s.term_ids.len(), "num_terminals")?;
            term_ids.extend_from_slice(&s.term_ids);

            let strat_off = u32::try_from(total_strat_elems)
                .map_err(|_| format!("total_strat_elems={total_strat_elems} exceeds u32::MAX"))?;
            total_strat_elems += s.strat_len as u64;

            let scratch_off = u32::try_from(total_scratch_elems)
                .map_err(|_| format!("total_scratch_elems={total_scratch_elems} exceeds u32::MAX"))?;
            total_scratch_elems += (num_nodes as u64) * (s.stride as u64);

            let iw0_off = to_u32(iw.len(), "iw0_off")?;
            iw.extend_from_slice(&s.iw[0]);
            let iw1_off = to_u32(iw.len(), "iw1_off")?;
            iw.extend_from_slice(&s.iw[1]);

            let cards0_off = to_u32(cards.len(), "cards0_off")?;
            cards.extend_from_slice(&s.cards[0]);
            let cards1_off = to_u32(cards.len(), "cards1_off")?;
            cards.extend_from_slice(&s.cards[1]);

            let same0_off = to_u32(same_hand.len(), "same0_off")?;
            same_hand.extend_from_slice(&s.same_hand[0]);
            let same1_off = to_u32(same_hand.len(), "same1_off")?;
            same_hand.extend_from_slice(&s.same_hand[1]);

            let tv0 = to_u32(turn_valid.len(), "tv0")?;
            turn_valid.extend_from_slice(&s.turn_valid[0]);
            let tv1 = to_u32(turn_valid.len(), "tv1")?;
            turn_valid.extend_from_slice(&s.turn_valid[1]);

            let river_slot_off = to_u32(river_slots.len(), "river_slot_off")?;
            river_slots.extend_from_slice(&s.river_slots);

            let rvh0 = to_u32(river_valid_hdr.len(), "rvh0")?;
            river_valid_hdr.extend_from_slice(&s.river_valid_hdr[0]);
            let rvh1 = to_u32(river_valid_hdr.len(), "rvh1")?;
            river_valid_hdr.extend_from_slice(&s.river_valid_hdr[1]);

            let rv0 = to_u32(river_valid.len(), "rv0")?;
            river_valid.extend_from_slice(&s.river_valid[0]);
            let rv1 = to_u32(river_valid.len(), "rv1")?;
            river_valid.extend_from_slice(&s.river_valid[1]);

            let srh0 = to_u32(sr_hdr.len(), "srh0")?;
            sr_hdr.extend_from_slice(&s.sr_hdr[0]);
            let srh1 = to_u32(sr_hdr.len(), "srh1")?;
            sr_hdr.extend_from_slice(&s.sr_hdr[1]);

            let sr0 = to_u32(sr.len(), "sr0")?;
            sr.extend_from_slice(&s.sr[0]);
            let sr1 = to_u32(sr.len(), "sr1")?;
            sr.extend_from_slice(&s.sr[1]);

            let hb0 = to_u32(hero_bounds.len(), "hb0")?;
            hero_bounds.extend_from_slice(&s.hero_bounds[0]);
            let hb1 = to_u32(hero_bounds.len(), "hb1")?;
            hero_bounds.extend_from_slice(&s.hero_bounds[1]);

            let bh0 = to_u32(bucket_hdr.len(), "bh0")?;
            bucket_hdr.extend_from_slice(&s.bucket_hdr[0]);
            let bh1 = to_u32(bucket_hdr.len(), "bh1")?;
            bucket_hdr.extend_from_slice(&s.bucket_hdr[1]);

            let bo0 = to_u32(bucket_opp_hand.len(), "bo0")?;
            bucket_opp_hand.extend_from_slice(&s.bucket_opp_hand[0]);
            let bo1 = to_u32(bucket_opp_hand.len(), "bo1")?;
            bucket_opp_hand.extend_from_slice(&s.bucket_opp_hand[1]);

            let tbh0 = to_u32(turn_bucket_hdr.len(), "tbh0")?;
            turn_bucket_hdr.extend_from_slice(&s.turn_bucket_hdr[0]);
            let tbh1 = to_u32(turn_bucket_hdr.len(), "tbh1")?;
            turn_bucket_hdr.extend_from_slice(&s.turn_bucket_hdr[1]);

            let tbo0 = to_u32(turn_bucket_opp_hand.len(), "tbo0")?;
            turn_bucket_opp_hand.extend_from_slice(&s.turn_bucket_opp_hand[0]);
            let tbo1 = to_u32(turn_bucket_opp_hand.len(), "tbo1")?;
            turn_bucket_opp_hand.extend_from_slice(&s.turn_bucket_opp_hand[1]);

            let iso_rep_off = to_u32(iso_rep.len(), "iso_rep_off")?;
            iso_rep.extend_from_slice(&s.iso_rep);
            let iso_perm_off = to_u32(iso_perm.len(), "iso_perm_off")?;
            iso_perm.extend_from_slice(&s.iso_perm);

            let out_cfv0_off = total_out_cfv;
            total_out_cfv = total_out_cfv
                .checked_add(s.h[0])
                .ok_or_else(|| "total_out_cfv u32 overflow".to_string())?;
            let out_cfv1_off = total_out_cfv;
            total_out_cfv = total_out_cfv
                .checked_add(s.h[1])
                .ok_or_else(|| "total_out_cfv u32 overflow".to_string())?;

            max_m = max_m.max(s.max_m);

            descs.push(SpotDescV2 {
                node_off,
                num_nodes,
                topo_off,
                level_off,
                num_levels,
                root_index: s.root_index,
                term_off,
                num_terminals,
                strat_off,
                strat_len: s.strat_len,
                scratch_off,
                stride: s.stride,
                h0: s.h[0],
                h1: s.h[1],
                starting_pot: s.starting_pot,
                _pad_comb: 0,
                num_combinations: s.num_combinations,
                iw0_off,
                iw1_off,
                cards0_off,
                cards1_off,
                same0_off,
                same1_off,
                turn_valid_off: [tv0, tv1],
                turn_valid_len: [s.turn_valid[0].len() as u32, s.turn_valid[1].len() as u32],
                river_slot_off,
                num_river_boards: s.num_river_boards,
                river_valid_hdr_off: [rvh0, rvh1],
                river_valid_base: [rv0, rv1],
                sr_hdr_off: [srh0, srh1],
                sr_base: [sr0, sr1],
                hero_bounds_base: [hb0, hb1],
                bucket_hdr_off: [bh0, bh1],
                bucket_opp_base: [bo0, bo1],
                turn_bucket_hdr_off: [tbh0, tbh1],
                turn_bucket_opp_base: [tbo0, tbo1],
                iso_rep_off,
                iso_len: s.iso_len,
                iso_perm_off,
                out_cfv0_off,
                out_cfv1_off,
                _pad_end: 0,
            });
        }

        Ok(Self {
            descs,
            total_strat_elems,
            total_scratch_elems,
            nodes,
            topo,
            level_start,
            term_ids,
            iw,
            cards,
            same_hand,
            turn_valid,
            river_slots,
            river_valid_hdr,
            river_valid,
            sr_hdr,
            sr,
            hero_bounds,
            bucket_hdr,
            bucket_opp_hand,
            turn_bucket_hdr,
            turn_bucket_opp_hand,
            iso_rep,
            iso_perm,
            discount,
            n_iters,
            max_m,
            block_threads,
            use_bf16_cf,
            algo,
            total_out_cfv,
            target_chunk_ms,
            yield_ms,
        })
    }

    pub fn as_ffi(&self) -> BatchBuffersV2 {
        BatchBuffersV2 {
            descs: self.descs.as_ptr(),
            num_spots: self.descs.len() as u32,
            total_nodes: self.nodes.len() as u32,
            total_topo: self.topo.len() as u32,
            total_levels: self.level_start.len() as u32,
            total_terms: self.term_ids.len() as u32,
            total_strat_elems: self.total_strat_elems,
            total_scratch_elems: self.total_scratch_elems,
            nodes: self.nodes.as_ptr(),
            topo: self.topo.as_ptr(),
            level_start: self.level_start.as_ptr(),
            term_ids: self.term_ids.as_ptr(),
            iw: self.iw.as_ptr(),
            total_iw: self.iw.len() as u32,
            cards: self.cards.as_ptr(),
            total_cards: self.cards.len() as u32,
            same_hand: self.same_hand.as_ptr(),
            total_same_hand: self.same_hand.len() as u32,
            turn_valid: self.turn_valid.as_ptr(),
            total_turn_valid: self.turn_valid.len() as u32,
            river_slots: self.river_slots.as_ptr(),
            total_river_slots: self.river_slots.len() as u32,
            river_valid_hdr: self.river_valid_hdr.as_ptr(),
            total_river_valid_hdr: self.river_valid_hdr.len() as u32,
            river_valid: self.river_valid.as_ptr(),
            total_river_valid: self.river_valid.len() as u32,
            sr_hdr: self.sr_hdr.as_ptr(),
            total_sr_hdr: self.sr_hdr.len() as u32,
            sr: self.sr.as_ptr(),
            total_sr: self.sr.len() as u32,
            hero_bounds: self.hero_bounds.as_ptr(),
            total_hero_bounds: self.hero_bounds.len() as u32,
            bucket_hdr: self.bucket_hdr.as_ptr(),
            total_bucket_hdr: self.bucket_hdr.len() as u32,
            bucket_opp_hand: self.bucket_opp_hand.as_ptr(),
            total_bucket_opp_hand: self.bucket_opp_hand.len() as u32,
            turn_bucket_hdr: self.turn_bucket_hdr.as_ptr(),
            total_turn_bucket_hdr: self.turn_bucket_hdr.len() as u32,
            turn_bucket_opp_hand: self.turn_bucket_opp_hand.as_ptr(),
            total_turn_bucket_opp_hand: self.turn_bucket_opp_hand.len() as u32,
            iso_rep: self.iso_rep.as_ptr(),
            total_iso_rep: self.iso_rep.len() as u32,
            iso_perm: self.iso_perm.as_ptr(),
            total_iso_perm: self.iso_perm.len() as u32,
            discount: self.discount.as_ptr(),
            n_iters: self.n_iters,
            max_m: self.max_m,
            block_threads: self.block_threads,
            use_bf16_cf: u8::from(self.use_bf16_cf),
            algo: self.algo,
            _pad_flags: 0,
            total_out_cfv: self.total_out_cfv,
            target_chunk_ms: self.target_chunk_ms,
            yield_ms: self.yield_ms,
        }
    }
}
