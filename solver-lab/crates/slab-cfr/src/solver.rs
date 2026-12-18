//! `solver` — DCFR+ 求解迴圈(M1-E)。
//!
//! 📌 near-verbatim port from postflop-solver `src/solver.rs`(AGPL 衍生;見 `NOTICES.md`)。
//! **借用模型(R5-H2 / R7-RUST-2)**:oracle 用 `MutexLike` 內部可變性同時持 node + child;
//! 本實作用 **per-node storage + arena index 遍歷**——`solve_recursive` 吃 `&mut [SlabNode]` + `node_idx`,
//! **不持跨節點 `&mut`**(遞迴間只傳 arena 切片與索引);終端評估所需的唯讀牌資料以
//! `EvalData`(不相交欄位借用)分開傳入,避免 `&self` 與 `&mut node_arena` 衝突。
//!
//! 本回合(M1-E 更新引擎):DiscountParams / regret-matching / solve_recursive / solve_iteration。
//! **`compute_exploitability` / `finalize` 與 E2 oracle 數值驗收留下一步。**

use rayon::prelude::*;

use slab_core::game::{GameNode, StrengthItem, PLAYER_FOLD_FLAG, PLAYER_MASK};
use slab_core::{Action, Card};

use crate::compress;
use crate::game::SwapList;
use crate::node::SlabNode;

// ─────────────────────────────────────────────────────────────────────────────
// DiscountParams + nlp4(N-H1 型別安全 loop)
// 📌 來源 solver.rs:11-37
// ─────────────────────────────────────────────────────────────────────────────

/// nearest lower power of 4(0,1,4,16,64,…)。
/// 📌 N-H1:用型別安全 loop 取代源碼位元法(`1<<((lz^31)&!1)` 在 usize 會溢位)。
#[inline]
fn nlp4(t: u32) -> u32 {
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

/// DCFR+ 每迭代折扣係數。
/// 📌 來源 solver.rs:11-37(α=pow/(pow+1)、β=0.5、γ=(t_g/(t_g+1))³)
pub(crate) struct DiscountParams {
    pub alpha_t: f32,
    pub beta_t: f32,
    pub gamma_t: f32,
}

impl DiscountParams {
    pub(crate) fn new(current_iteration: u32) -> Self {
        let t_alpha = (current_iteration as i32 - 1).max(0) as f64;
        let t_gamma = (current_iteration - nlp4(current_iteration)) as f64;

        let pow_alpha = t_alpha * t_alpha.sqrt();
        let pow_gamma = (t_gamma / (t_gamma + 1.0)).powi(3);

        Self {
            alpha_t: (pow_alpha / (pow_alpha + 1.0)) as f32,
            beta_t: 0.5,
            gamma_t: pow_gamma as f32,
        }
    }

    /// **HS-DCFR** 時變排程折扣係數(Zhang/McAleer/Sandholm 2024,arXiv:2404.09097,Eq.2-4)。
    /// `gamma0` = γ 截距:**15 = HS-DCFR(15)、30 = HS-DCFR(30)**。對抗式驗證後規格
    /// (haiku 草證 ×3 → haiku 互辯 → sonnet 逐條駁):
    /// - **1-based t**:`t = current_iteration + 1`(內部 0-based counter → 論文 t∈[1,n]);0-based 會在
    ///   首迭代對負遺憾算 `0^(-1)`=除零。`n` = 總迭代預算(排程分母)。
    /// - 排程:α(t)=1+(3/n)t∈[1,4]、β(t)=−1−(2/n)t∈[−3,−1]、γ(t)=γ0−(5/n)t,皆**嚴格內含**於
    ///   Theorem 3.1 範圍 α∈[1,5]/β∈[−5,0]/γ∈[0,U=γ0] → 保證 O(1/√T)-Nash(同 DCFR+ 收斂階)。
    /// - 乘子:αₜ=tᵃ/(tᵃ+1)、βₜ=tᵝ/(tᵝ+1)、γₜ=(t/(t+1))^γ(t)(**γ 指數用排程值、非常數;無 nlp4 reset**)。
    /// 更新碼不變(與 `new` 共用三乘子)。
    /// **實測(本 repo)**:對「postflop-solver DCFR+(含 nlp4 平均重置)」這個**已調得很好**的基準,
    /// HS 在**大樹高迭代**處 exploitability 約低 4×(更精確、單調收斂),但達「實用 poker 精度」不更快
    /// (基準早期更快、且兩者 ~200 迭代即 <0.02% pot)。故設為**選用模式**(預設關),非預設加速。
    pub(crate) fn new_hs_g(current_iteration: u32, n: u32, gamma0: f64) -> Self {
        let t = (current_iteration + 1) as f64; // 0-based → 1-based(t∈[1,n])
        let n = n.max(1) as f64;
        let alpha = 1.0 + (3.0 / n) * t;
        let beta = -1.0 - (2.0 / n) * t;
        let gamma = gamma0 - (5.0 / n) * t;
        let ta = t.powf(alpha);
        let tb = t.powf(beta); // t≥1、β∈[−3,−1] → 任何實際 n 皆無下溢
        let ratio = t / (t + 1.0);
        Self {
            alpha_t: (ta / (ta + 1.0)) as f32,
            beta_t: (tb / (tb + 1.0)) as f32,
            gamma_t: ratio.powf(gamma) as f32,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// regret-matching:見 `regret_matching_into`(M1-X1,寫入重用 buffer 的熱路徑版本)。
// 佈局:row-major [action][hand],長度 = num_actions * row_size。
// ─────────────────────────────────────────────────────────────────────────────

// ─────────────────────────────────────────────────────────────────────────────
// normalized_strategy(平均策略 = 累積策略正規化)— R7-ALGO-5
// 📌 來源 utility.rs:748-768
// **與 regret_matching 的差別**:輸入是「累積策略」欄(`SlabNode::strategy`,各迭代
// `cum=cum·γ+σ` 累加,恆非負)→ **不做 max(·,0) 截斷**,直接各 hand 欄正規化。
// 這是「最終解 = 平均策略」的依據:best-response / cfvalue 評估均用此(非 regret_matching)。
// ─────────────────────────────────────────────────────────────────────────────

fn normalized_strategy(strategy: &[f32], num_actions: usize) -> Vec<f32> {
    let row_size = strategy.len() / num_actions;

    // denom[h] = Σ_a strategy[a][h]
    let mut denom = vec![0.0f32; row_size];
    for a in 0..num_actions {
        let base = a * row_size;
        for h in 0..row_size {
            denom[h] += strategy[base + h];
        }
    }

    let default = 1.0 / num_actions as f32;
    let mut out = vec![0.0f32; strategy.len()];
    for a in 0..num_actions {
        let base = a * row_size;
        for h in 0..row_size {
            let d = denom[h];
            out[base + h] = if d > 0.0 {
                strategy[base + h] / d
            } else {
                default
            };
        }
    }
    out
}

// ─────────────────────────────────────────────────────────────────────────────
// M1-X1:配置重用(scratch pool)— 純效能,輸出位元不變(E2/M2-D 回歸 gate)
// 遞迴每多動作節點原本配 `cfv_actions` + `regret_matching/normalized_strategy` 回傳 Vec
// + 每動作 `cfr_row.to_vec()` → 改 **depth-indexed pool**:每層用 `scratch[0]`、`split_at_mut`
// 拆出 `&mut scratch[1..]` 給子層(不相交借用);buffer 以 `clear()+resize()/extend()` 重用
// (容量不釋放);opponent 改傳切片消除 `.to_vec()`。
// ─────────────────────────────────────────────────────────────────────────────

/// 單一遞迴層的重用緩衝(`cfv`=各動作 CFV、`strat`=策略/reach、`denom`=正規化分母、
/// `acc`=chance 節點 f64 加總緩衝〔代表子 + 同構還原〕)。
// pub(crate):tier-b `ddls.rs` 的 `ddls_recursive` 共用此重用緩衝(僅可見性;結構/欄位/邏輯零變動 → oracle 逐位元不變)。
#[derive(Default, Clone)]
pub(crate) struct Scratch {
    pub(crate) cfv: Vec<f32>,
    pub(crate) strat: Vec<f32>,
    pub(crate) denom: Vec<f32>,
    pub(crate) acc: Vec<f64>,
}

// A chance child may synchronously run another Rayon task on the same thread.
// Move the buffer out of TLS before recursion; never hold a RefCell borrow or
// share a mutable frame between an outer and a nested child.
thread_local! {
    static SCRATCH_CACHE: std::cell::RefCell<Vec<Vec<Scratch>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

struct ScratchLease {
    frames: Vec<Scratch>,
    depth: usize,
}

impl ScratchLease {
    #[inline]
    fn new(depth: usize) -> Self {
        let depth = depth.max(1);
        let mut frames = SCRATCH_CACHE.with(|cache| cache.borrow_mut().pop().unwrap_or_default());
        if frames.len() < depth {
            frames.resize_with(depth, Scratch::default);
        }
        Self { frames, depth }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [Scratch] {
        &mut self.frames[..self.depth]
    }
}

impl Drop for ScratchLease {
    #[inline]
    fn drop(&mut self) {
        // Two leases per worker cover the ordinary two-layer chance tree.
        // Bound cached (not active) memory even when a later game is smaller.
        const MAX_CACHED_BYTES: usize = 2 * 1024 * 1024;
        const MAX_CACHED_POOLS: usize = 2;
        let _ = SCRATCH_CACHE.try_with(|cache| {
            let mut cache = cache.borrow_mut();
            if cache.len() < MAX_CACHED_POOLS {
                let bytes = self.frames.capacity() * std::mem::size_of::<Scratch>()
                    + self
                        .frames
                        .iter()
                        .map(|f| {
                            (f.cfv.capacity() + f.strat.capacity() + f.denom.capacity()) * 4
                                + f.acc.capacity() * 8
                        })
                        .sum::<usize>();
                if bytes <= MAX_CACHED_BYTES {
                    cache.push(std::mem::take(&mut self.frames));
                }
            }
        });
    }
}

/// 樹最大遞迴深度(scratch pool 長度 = 此值 + 1;一次性 arena 掃描,單動作 passthrough 略過用)。
/// 回傳「節點數深度」上界(≥ 實際消耗的 frame 層數,安全 over-size)。
pub(crate) fn tree_depth(arena: &[SlabNode], idx: usize) -> usize {
    if arena[idx].is_terminal() {
        return 0;
    }
    let mut m = 0;
    for c in arena[idx].children.clone() {
        let dc = tree_depth(arena, c);
        if dc > m {
            m = dc;
        }
    }
    m + 1
}

/// regret-matching 寫入重用 buffer(語義同 [`regret_matching`],輸出位元一致)。
/// pub(crate):tier-b `ddls_recursive` 共用(僅可見性;邏輯零變動 → oracle 逐位元不變)。
pub(crate) fn regret_matching_into(
    out: &mut Vec<f32>,
    denom: &mut Vec<f32>,
    regret: &[f32],
    num_actions: usize,
) {
    let row_size = regret.len() / num_actions;
    out.resize(regret.len(), 0.0);
    denom.resize(row_size, 0.0);
    denom.fill(0.0);
    for a in 0..num_actions {
        let base = a * row_size;
        let end = base + row_size;
        for ((dst, &r), sum) in out[base..end]
            .iter_mut()
            .zip(&regret[base..end])
            .zip(denom.iter_mut())
        {
            let clipped = if r > 0.0 { r } else { 0.0 };
            *dst = clipped;
            *sum += clipped;
        }
    }
    // Valid game storage has exact rows; retain the legacy tail behavior
    // for malformed/non-divisible input.
    for (dst, &r) in out[row_size * num_actions..]
        .iter_mut()
        .zip(&regret[row_size * num_actions..])
    {
        *dst = if r > 0.0 { r } else { 0.0 };
    }
    normalize_rows(out, denom, num_actions);
}

/// Normalize a contiguous action row against the per-hand denominator.
#[inline]
fn normalize_rows(out: &mut [f32], denom: &[f32], num_actions: usize) {
    let row_size = denom.len();
    let default = 1.0 / num_actions as f32;
    for a in 0..num_actions {
        let base = a * row_size;
        for (dst, &d) in out[base..base + row_size].iter_mut().zip(denom) {
            *dst = if d > 0.0 { *dst / d } else { default };
        }
    }
}

/// regret-matching(壓縮版):把 i16 累積遺憾直接當 f32(`r.max(0) as f32`)做正規化。
/// 📌 來源 oracle solver.rs:429-444(`regret_matching_compressed`)。
/// scale 為**per-node(per-slice)共同因子**,在每手正規化中抵銷(denom 與分子同乘 scale/32767)→ **無需 decode**。
/// 語義同 [`regret_matching_into`],僅輸入型別 i16、負值以 i16 比較濾零。
/// pub(crate):tier-b `ddls_recursive` 共用(僅可見性;邏輯零變動 → oracle 逐位元不變)。
pub(crate) fn regret_matching_compressed_into(
    out: &mut Vec<f32>,
    denom: &mut Vec<f32>,
    regret: &[i16],
    num_actions: usize,
) {
    let row_size = regret.len() / num_actions;
    out.resize(regret.len(), 0.0);
    denom.resize(row_size, 0.0);
    denom.fill(0.0);
    for a in 0..num_actions {
        let base = a * row_size;
        let end = base + row_size;
        for ((dst, &r), sum) in out[base..end]
            .iter_mut()
            .zip(&regret[base..end])
            .zip(denom.iter_mut())
        {
            let clipped = if r > 0 { r as f32 } else { 0.0 };
            *dst = clipped;
            *sum += clipped;
        }
    }
    // Valid game storage has exact rows; retain the legacy tail behavior
    // for malformed/non-divisible input.
    for (dst, &r) in out[row_size * num_actions..]
        .iter_mut()
        .zip(&regret[row_size * num_actions..])
    {
        *dst = if r > 0 { r as f32 } else { 0.0 };
    }
    normalize_rows(out, denom, num_actions);
}

/// normalized_strategy 寫入重用 buffer(語義同 [`normalized_strategy`],輸出位元一致)。
fn normalized_strategy_into(
    out: &mut Vec<f32>,
    denom: &mut Vec<f32>,
    strategy: &[f32],
    num_actions: usize,
) {
    let row_size = strategy.len() / num_actions;
    denom.resize(row_size, 0.0);
    denom.fill(0.0);
    for a in 0..num_actions {
        let base = a * row_size;
        for (d, &v) in denom.iter_mut().zip(&strategy[base..base + row_size]) {
            *d += v;
        }
    }
    out.resize(strategy.len(), 0.0);
    let default = 1.0 / num_actions as f32;
    for a in 0..num_actions {
        let base = a * row_size;
        let end = base + row_size;
        for ((dst, &v), &d) in out[base..end]
            .iter_mut()
            .zip(&strategy[base..end])
            .zip(denom.iter())
        {
            *dst = if d > 0.0 { v / d } else { default };
        }
    }
    out[row_size * num_actions..].fill(0.0);
}

/// 平均策略(壓縮版):讀 u16 累積策略,直接正規化(scale 為 per-node 共同因子,正規化中抵銷)。
/// 語義同 [`normalized_strategy_into`],輸入型別 u16。
fn normalized_strategy_compressed_into(
    out: &mut Vec<f32>,
    denom: &mut Vec<f32>,
    strategy: &[u16],
    num_actions: usize,
) {
    let row_size = strategy.len() / num_actions;
    denom.resize(row_size, 0.0);
    denom.fill(0.0);
    for a in 0..num_actions {
        let base = a * row_size;
        for (d, &v) in denom.iter_mut().zip(&strategy[base..base + row_size]) {
            *d += v as f32;
        }
    }
    out.resize(strategy.len(), 0.0);
    let default = 1.0 / num_actions as f32;
    for a in 0..num_actions {
        let base = a * row_size;
        let end = base + row_size;
        for ((dst, &v), &d) in out[base..end]
            .iter_mut()
            .zip(&strategy[base..end])
            .zip(denom.iter())
        {
            *dst = if d > 0.0 { v as f32 / d } else { default };
        }
    }
    out[row_size * num_actions..].fill(0.0);
}

/// 平均策略 dispatch:壓縮模式讀 `node.strategy_c`(u16),否則讀 `node.strategy`(f32)。
/// 供 best_cfv / cfvalue 的對手與英雄節點共用。
#[inline]
fn avg_strategy_into(
    out: &mut Vec<f32>,
    denom: &mut Vec<f32>,
    node: &SlabNode,
    num_actions: usize,
    compression: bool,
) {
    if compression {
        normalized_strategy_compressed_into(out, denom, node.strategy_c.as_slice(), num_actions);
    } else {
        normalized_strategy_into(out, denom, node.strategy(), num_actions);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 終端評估(把唯讀牌資料與 arena 解耦;見 borrow 說明)
// ─────────────────────────────────────────────────────────────────────────────

/// 終端評估所需的唯讀牌資料(借用自 SlabGame 的不相交欄位)。
/// 持**全表**(非單一 pair):終端依自身 `node.turn/river` 選板 → 支援 turn 局面
/// 每個 chance 分支的不同 river,且不需把 pair 穿線過遞迴。
pub(crate) struct EvalData<'a> {
    pub private_cards: &'a [Vec<(Card, Card)>; 2],
    /// flop 板(**flop-fold 終端**用;turn=None、river=None)。
    pub valid_indices_flop: &'a [Vec<u16>; 2],
    /// turn 板,外層以 turn card index 定址(**turn-fold 終端**用;river=None、turn=Some)。
    pub valid_indices_turn: &'a [[Vec<u16>; 2]],
    /// 全 (turn,river) pair 表(**river 終端** fold 用)。
    pub valid_indices_river: &'a [[Vec<u16>; 2]],
    /// 全 (turn,river) pair 表(**river showdown** 用)。
    pub hand_strength: &'a [[Vec<StrengthItem>; 2]],
    pub same_hand_index: &'a [Vec<u16>; 2],
    pub num_combinations: f64,
    pub starting_pot: i32,
    /// Phase D:int16 壓縮模式(true → player 節點走壓縮 DCFR+ 更新路徑;讀寫 `node.*_c`)。
    pub compression: bool,
    /// bunching 死牌數(=2×折牌人數;0=未啟用 → 走 M1 路徑)。dispatch 守衛 + chance_factor。
    pub bunching_dead: usize,
    // ── bunching(M2-C;`bunching_dead==0` 時全為 None / 0.0,不被讀取)──────────
    /// bunching 正規化分母(取代 num_combinations);啟用時 = SlabGame.bunching_num_combinations。
    pub bunching_num_combinations: f64,
    /// 扁平 bunching 權重 arena(index 0 = dummy);None = 未啟用。
    pub bunching_arena: Option<&'a [f32]>,
    /// river arena offset 索引 `[player][pair_idx][hand]`;None = 未啟用。
    pub bunching_num_river: Option<&'a [Vec<Vec<usize>>; 2]>,
    /// turn arena offset 索引 `[player][turn_card(0..52)][hand]`(**turn 層 fold 終端**);None = 未啟用。
    pub bunching_num_turn: Option<&'a [Vec<Vec<usize>>; 2]>,
    /// flop arena offset 索引 `[player][hand]`(**flop 層 fold 終端**;turn-initial 為空);None = 未啟用。
    pub bunching_num_flop: Option<&'a [Vec<usize>; 2]>,
    /// showdown 強度表 `[pair_idx][player][hand]`;None = 未啟用。
    pub bunching_strength: Option<&'a [[Vec<u16>; 2]]>,
    // ── 花色同構(M1-X2)──────────────────────────────────────────────────────
    // 全空(無同構)時 chance 分支的同構迴圈 0 次 → 與無同構逐位元一致。📌 base.rs:85-101。
    /// turn-deal chance:被消去 turn 牌 → 代表子索引。
    pub iso_ref_turn: &'a [u8],
    /// turn-deal chance:被消去 turn 牌原始 index(與 iso_ref_turn 同序;花色查 `&3`)。
    pub iso_card_turn: &'a [u8],
    /// turn-deal chance:`[被消去花色]` → 互換清單。
    pub iso_swap_turn: &'a [SwapList; 4],
    /// river-deal chance:外層 turn card index(0..52)。
    pub iso_ref_river: &'a [Vec<u8>],
    /// river-deal chance:外層 turn 花色(turn&3)。
    pub iso_card_river: &'a [Vec<u8>; 4],
    /// river-deal chance:`[turn 花色][被消去花色]` → 互換清單。
    pub iso_swap_river: &'a [[SwapList; 4]; 4],
    // ── 節點鎖定(node locking;study UI)─────────────────────────────────────
    /// 鎖定節點旗標(`[node_idx]`;= `SlabGame.locked_nodes`)。**空 = 無鎖定**(預設)→
    /// 鎖定檢查 `!locked.is_empty() && locked[idx]` 恆 false,所有路徑逐位元不變。
    /// 鎖定節點:solve 以 `node.strategy` 內鎖定分佈為**鎖定手**的當前策略(覆寫 regret-matching)、
    /// 跳過該手遺憾/累積更新;best_cfv 英雄側鎖定手改鎖定策略加權(不可偏離)。
    pub locked: &'a [bool],
    /// per-hand 部分鎖定 mask(= `SlabGame.locked_hand_masks`;`node_idx → [bool;num_hands]`,
    /// true=鎖定)。鎖定節點查無 mask = 全節點鎖定。
    pub locked_masks: &'a std::collections::BTreeMap<usize, Vec<bool>>,
}

/// 鎖定覆寫(部分鎖定):把 `strat`(當前策略,row-major `[action][hand]`)中**鎖定手**的欄
/// 覆寫為累積儲存(=鎖定分佈)的 per-hand 正規化值;`mask=None` = 全節點鎖定(全部覆寫)。
/// 未鎖手保留傳入的 regret-matching 結果(繼續訓練)。
fn overwrite_locked_columns(
    strat: &mut [f32],
    node: &SlabNode,
    num_actions: usize,
    compression: bool,
    mask: Option<&[bool]>,
) {
    let mut lockbuf = Vec::new();
    let mut lockden = Vec::new();
    avg_strategy_into(&mut lockbuf, &mut lockden, node, num_actions, compression);
    let nh = strat.len() / num_actions;
    for h in 0..nh {
        if mask.is_none_or(|m| m[h]) {
            for a in 0..num_actions {
                strat[a * nh + h] = lockbuf[a * nh + h];
            }
        }
    }
}

/// 在 `result` 寫入終端節點對 `player` 的 CFV(river,無 rake)。
/// 📌 對齊 evaluation.rs:22-151;依 fold/showdown dispatch 到 `slab_equity`。`result` 已歸零。
pub(crate) fn evaluate_terminal(
    result: &mut [f32],
    node: &SlabNode,
    player: usize,
    cfreach: &[f32],
    d: &EvalData,
) {
    let pot = (d.starting_pot + 2 * node.amount) as f64;
    let half_pot = 0.5 * pot;

    // 📌 base.rs:46-51:bunching_dead==0 → M1 路徑(嚴格等同);>0 → bunching 路徑。
    if d.bunching_dead != 0 {
        evaluate_terminal_bunching(result, node, player, cfreach, d, half_pot);
        return;
    }

    let amount_win = half_pot / d.num_combinations;
    let amount_lose = -half_pot / d.num_combinations;

    let player_cards = &d.private_cards[player];
    let opponent_cards = &d.private_cards[player ^ 1];

    if node.player & PLAYER_FOLD_FLAG == PLAYER_FOLD_FLAG {
        // 板態感知選 valid_indices(📌 evaluation.rs:49-55):
        //   river 終端 → (turn,river) pair 表;turn-fold(turn=Some,river=None)→ per-turn 表;
        //   flop-fold(turn=None,river=None)→ flop 表。showdown 不可能在 turn/flop。
        let valid: &[Vec<u16>; 2] = if let Some(river) = node.river {
            let turn = node.turn.expect("river 已發 → turn 必已發");
            &d.valid_indices_river[card_pair_idx(turn.index(), river.index())]
        } else if let Some(turn) = node.turn {
            &d.valid_indices_turn[turn.index() as usize]
        } else {
            d.valid_indices_flop
        };
        let folded_player = (node.player & PLAYER_MASK) as usize;
        let payoff = if folded_player != player {
            amount_win
        } else {
            amount_lose
        };
        slab_equity::terminal_fold(
            result,
            payoff,
            cfreach,
            player_cards,
            opponent_cards,
            &valid[player],
            &valid[player ^ 1],
            &d.same_hand_index[player],
        );
    } else {
        // showdown 恆在 river(turn 終端只會是 fold)。📌 evaluation.rs:95-96
        let river = node.river.expect("showdown 必在 river");
        let turn = node.turn.expect("river 已發 → turn 必已發");
        let hs = &d.hand_strength[card_pair_idx(turn.index(), river.index())];
        slab_equity::terminal_showdown_norake(
            result,
            amount_win,
            amount_lose,
            cfreach,
            &hs[player],
            &hs[player ^ 1],
            player_cards,
            opponent_cards,
        );
    }
}

/// 終端 CFV — bunching 路徑(M2-C,river-initial;無 rake → amount_tie=0)。
/// 📌 來源 evaluation.rs:255-323(evaluate_internal_bunching)。
/// 前置:`d.bunching_dead > 0`(river-initial 或 **M2-B2 turn-initial**)。
/// **fold 終端依街道分派**索引表(river/turn/flop);**showdown 必在 river**(全板)。
fn evaluate_terminal_bunching(
    result: &mut [f32],
    node: &SlabNode,
    player: usize,
    cfreach: &[f32],
    d: &EvalData,
    half_pot: f64,
) {
    let amount_win = (half_pot / d.bunching_num_combinations) as f32;
    let amount_lose = (-half_pot / d.bunching_num_combinations) as f32;
    let amount_tie = 0.0f32; // 無 rake

    let opponent_len = d.private_cards[player ^ 1].len();
    let arena = d.bunching_arena.expect("bunching 啟用但 arena 為 None");
    let num_river = d
        .bunching_num_river
        .expect("bunching 啟用但 num_river 為 None");

    if node.player & PLAYER_FOLD_FLAG == PLAYER_FOLD_FLAG {
        let folded_player = (node.player & PLAYER_MASK) as usize;
        let payoff = if folded_player != player {
            amount_win
        } else {
            amount_lose
        };
        // 📌 evaluation.rs:279-285:river-fold → num_river;turn-fold → num_turn;flop-fold → num_flop。
        let indices = if let Some(river) = node.river {
            let turn = node.turn.expect("river 已發 → turn 必已發");
            &num_river[player][card_pair_idx(turn.index(), river.index())]
        } else if let Some(turn) = node.turn {
            let num_turn = d.bunching_num_turn.expect("turn-fold 但 num_turn 為 None");
            &num_turn[player][turn.index() as usize]
        } else {
            let num_flop = d.bunching_num_flop.expect("flop-fold 但 num_flop 為 None");
            &num_flop[player]
        };
        slab_equity::evaluate_fold_bunching(result, payoff, cfreach, indices, arena, opponent_len);
    } else {
        // showdown 必在 river(全板)。📌 evaluation.rs:298
        let river = node.river.expect("bunching showdown 必在 river");
        let turn = node.turn.expect("river 已發 → turn 必已發");
        let pair_idx = card_pair_idx(turn.index(), river.index());
        let strength = d
            .bunching_strength
            .expect("bunching 啟用但 strength 為 None");
        slab_equity::evaluate_showdown_bunching(
            result,
            amount_win,
            amount_lose,
            amount_tie,
            cfreach,
            &num_river[player][pair_idx],
            arena,
            opponent_len,
            &strength[pair_idx][player ^ 1], // 對手強度向量(slice)
            &strength[pair_idx][player],     // 英雄逐手強度
        );
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 花色同構(M1-X2):chance 分支的 swap 還原
// 📌 來源 postflop-solver/src/solver.rs:204-219 + game/base.rs:85-101
// ─────────────────────────────────────────────────────────────────────────────

/// 對 `slice` 套用花色互換(就地交換每對索引)。📌 來源 solver.rs apply_swap。
/// 連續呼叫兩次 = 還原(solver 用此「swap→加總→swap 復原」保留代表子 CFV 供多個被消去牌共用)。
#[inline]
fn apply_swap(slice: &mut [f32], swap_list: &[(u16, u16)]) {
    for &(i, j) in swap_list {
        slice.swap(i as usize, j as usize);
    }
}

/// 取此 chance 節點的同構資料:(代表參照 refs、被消去牌 card_list、`[花色]`→swap 表)。
/// turn-deal(`node.turn=None`)/ river-deal(`Some(t)`,按 turn 花色定址)。📌 base.rs:85-101。
#[inline]
fn chance_iso<'a>(node: &SlabNode, d: &'a EvalData) -> (&'a [u8], &'a [u8], &'a [SwapList; 4]) {
    match node.turn {
        None => (d.iso_ref_turn, d.iso_card_turn, d.iso_swap_turn),
        Some(t) => {
            let ts = (t.index() & 3) as usize;
            (
                &d.iso_ref_river[t.index() as usize],
                &d.iso_card_river[ts],
                &d.iso_swap_river[ts],
            )
        }
    }
}

/// chance 節點收尾:把已填入 `frame.cfv` 的代表子 CFV 以 **f64** 加總,並加上被消去同構牌
/// (從其代表子 CFV 經 swap 還原)後寫入 `result`。📌 對齊 oracle solver.rs:198-223。
/// 無同構(refs 空)時 = 純代表加總,與無同構**逐位元一致**(回歸 gate 依賴此)。
// pub(crate):tier-b `ddls_recursive` 共用此 chance 聚合(代表子 f64 加總 + 同構還原;僅可見性,邏輯零變動 → oracle 逐位元不變)。
pub(crate) fn chance_sum_with_iso(
    result: &mut [f32],
    frame: &mut Scratch,
    node: &SlabNode,
    player: usize,
    num_hands: usize,
    num_actions: usize,
    d: &EvalData,
) {
    // 代表子 f64 加總(順序同無同構版)。
    frame.acc.clear();
    frame.acc.resize(num_hands, 0.0);
    for a in 0..num_actions {
        let row = &frame.cfv[a * num_hands..(a + 1) * num_hands];
        for (sum, &cfv) in frame.acc.iter_mut().zip(row) {
            *sum += cfv as f64;
        }
    }
    // 被消去同構牌:取代表子 CFV row、swap 成被消去牌視角、加總、再 swap 復原。📌 solver.rs:208-219。
    let (refs, card_list, swap_table) = chance_iso(node, d);
    for (i, &rep) in refs.iter().enumerate() {
        let suit = (card_list[i] & 3) as usize;
        let swap = &swap_table[suit][player];
        let base = rep as usize * num_hands;
        apply_swap(&mut frame.cfv[base..base + num_hands], swap);
        for h in 0..num_hands {
            frame.acc[h] += frame.cfv[base + h] as f64;
        }
        apply_swap(&mut frame.cfv[base..base + num_hands], swap);
    }
    for h in 0..num_hands {
        result[h] = frame.acc[h] as f32;
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// solve_recursive(per-node storage,arena index)
// 📌 來源 solver.rs:135-356(非壓縮、無 node-locking 路徑;M1-X2 起含同構 swap)
// ─────────────────────────────────────────────────────────────────────────────

/// 遞迴計算 `player` 的反事實值,寫入 `result`;副作用 = 更新沿途節點的累積策略/遺憾。
/// `scratch`:depth-indexed 重用緩衝池(本層用 `scratch[0]`、子層用 `&mut scratch[1..]`)。
///
/// **M1-X3**:`arena: &[SlabNode]`(共享唯讀拓樸)+ 節點儲存經 `CellVec` 內部可變寫入
/// → chance fanout 可平行(各 task 操作不相交子樹,見 `CellVec` 安全不變量)。
fn solve_recursive(
    result: &mut [f32],
    arena: &[SlabNode],
    node_idx: usize,
    player: usize,
    cfreach: &[f32],
    params: &DiscountParams,
    d: &EvalData,
    scratch: &mut [Scratch],
) {
    // 終端:寫 CFV 後返回(📌 solver.rs:145-148)
    if arena[node_idx].is_terminal() {
        evaluate_terminal(result, &arena[node_idx], player, cfreach, d);
        return;
    }

    let is_chance = arena[node_idx].is_chance();
    let num_actions = arena[node_idx].num_actions;
    let children = arena[node_idx].children.clone(); // Range<usize>(Copy 範圍)
    let num_hands = result.len();

    // 單動作直接遞迴(📌 solver.rs:153-158)— passthrough 不消耗 frame,傳整個 scratch。
    if num_actions == 1 && !is_chance {
        solve_recursive(
            result,
            arena,
            children.start,
            player,
            cfreach,
            params,
            d,
            scratch,
        );
        return;
    }

    // 本層 frame(scratch[0])+ 子層 scratch(scratch[1..]);split_at_mut 拆出不相交借用。
    let (head, tail) = scratch.split_at_mut(1);
    let frame = &mut head[0];
    frame.cfv.clear();
    frame.cfv.resize(num_actions * num_hands, 0.0);

    if is_chance {
        // 機會節點。📌 solver.rs:166-224。cfreach_updated 寫進 frame.strat(重用)。
        let cf = ((if arena[node_idx].turn.is_none() {
            45
        } else {
            44
        }) - d.bunching_dead) as f32;
        frame.strat.clear();
        frame.strat.extend(cfreach.iter().map(|&x| x / cf));
        // M1-X3:chance fanout 平行。各代表子 = 不相交子樹 → 可跨執行緒(arena 共享唯讀拓樸,
        // 節點儲存經 CellVec 內部可變寫入;不同子樹節點不相交 → 無資料競爭,見 CellVec 不變量)。
        // 輸出切 disjoint chunk(par_chunks_mut)、各 task 本地 scratch;加總在 join 後序列做 → 與單執行緒逐位元一致。
        let children_start = children.start;
        // 子層 scratch 深度 = 本層剩餘(tail.len() = scratch.len()-1)。tree_depth 把 root pool 設為
        // max_solve_depth+1、逐層 -1 → tail.len() 恆 ≥ 子樹最大深度,各 task 本地 pool 足夠(維度5 已驗)。
        let child_depth = tail.len();
        let strat: &[f32] = &frame.strat;
        frame
            .cfv
            .par_chunks_mut(num_hands)
            .enumerate()
            .for_each(|(a, out)| {
                let mut local = ScratchLease::new(child_depth);
                solve_recursive(
                    out,
                    arena,
                    children_start + a,
                    player,
                    strat,
                    params,
                    d,
                    local.as_mut_slice(),
                );
            });
        // 代表子 f64 加總 + 被消去同構牌 swap 還原(📌 solver.rs:198-223)
        chance_sum_with_iso(
            result,
            frame,
            &arena[node_idx],
            player,
            num_hands,
            num_actions,
            d,
        );
        return;
    }

    if arena[node_idx].player() == player {
        // 當前玩家 = player(📌 solver.rs:225-318)
        for a in 0..num_actions {
            let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
            solve_recursive(
                &mut frame.cfv[lo..hi],
                arena,
                children.start + a,
                player,
                cfreach,
                params,
                d,
                tail,
            );
        }

        // 節點鎖定:鎖定手的當前策略 = 鎖定分佈(`node.strategy` 內鎖定值,per-hand 正規化讀出),
        // 覆寫 regret-matching;未鎖手(部分鎖定)保留 regret-matching 繼續訓練。
        // `d.locked` 空(預設)→ 此分支恆 false,原路徑逐位元不變。
        let locked = !d.locked.is_empty() && d.locked[node_idx];
        let lock_mask: Option<&[bool]> = if locked {
            d.locked_masks.get(&node_idx).map(|v| v.as_slice())
        } else {
            None
        };
        // 策略 = regret-matching(寫進 frame.strat);壓縮模式讀 i16 regrets_c(scale 抵銷)。
        if d.compression {
            regret_matching_compressed_into(
                &mut frame.strat,
                &mut frame.denom,
                arena[node_idx].regrets_c.as_slice(),
                num_actions,
            );
        } else {
            regret_matching_into(
                &mut frame.strat,
                &mut frame.denom,
                arena[node_idx].regrets(),
                num_actions,
            );
        }
        if locked {
            overwrite_locked_columns(
                &mut frame.strat,
                &arena[node_idx],
                num_actions,
                d.compression,
                lock_mask,
            );
        }
        // node CFV = Σ_a σ[a]·cfv[a]。Spike B:顯式 SIMD(crate::simd)繞 LLVM 別名牆(result 是
        // frame.cfv 同池子片,LLVM 證不出不重疊 → 自動向量化失敗、退化純量)。沿 hand 維度向量化、
        // mul 後 add(非 FMA)、tail 走純量 → 每個 result[h] 的 a 加總序不變 → **逐位元等價**
        // (simd.rs bit_identity_mac + oracle gate 雙重把關)。非 AVX-512 建置 fallback 純量(行為不變)。
        crate::simd::node_cfv_mac(
            &mut result[..num_hands],
            &frame.strat,
            &frame.cfv,
            num_actions,
        );

        if locked {
            // 鎖定節點:鎖定手凍結(累積儲存恆=鎖定分佈);**未鎖手**(部分鎖定 mask)照常
            // DCFR+ 更新(per-element 合併:cum·(α|β)+cfv−nodeCFV 與「先全元素再扣列」逐元素等價)。
            // mask=None(全節點鎖定)→ 全凍結。鎖定僅非壓縮(lock API 拒壓縮)。
            if let Some(mask) = lock_mask {
                if !d.compression {
                    let gamma = params.gamma_t;
                    {
                        let cum = arena[node_idx].strategy.as_mut_slice();
                        for a in 0..num_actions {
                            let base = a * num_hands;
                            for h in 0..num_hands {
                                if !mask[h] {
                                    cum[base + h] = cum[base + h] * gamma + frame.strat[base + h];
                                }
                            }
                        }
                    }
                    let (alpha, beta) = (params.alpha_t, params.beta_t);
                    let cum = arena[node_idx].regrets.as_mut_slice();
                    for a in 0..num_actions {
                        let base = a * num_hands;
                        for h in 0..num_hands {
                            if !mask[h] {
                                let i = base + h;
                                let coef = if cum[i] >= 0.0 { alpha } else { beta };
                                cum[i] = cum[i] * coef + frame.cfv[i] - result[h];
                            }
                        }
                    }
                }
            }
        } else if d.compression {
            // ── 壓縮 DCFR+ 更新(📌 oracle solver.rs:255-299;block-FP per-node scale)──
            // 累積策略:frame.strat += γ·decode(strategy_c);再 encode_unsigned 回 strategy_c。
            // (frame.strat 此刻 = 本迭代 σ;decode 用「上一迭代的 scale」)
            let sc = &arena[node_idx].strategy_c;
            // 不變量:壓縮陣列與 frame buffer 等長(allocate_memory 保證);防繞過初始化的靜默越界。
            debug_assert_eq!(
                sc.as_slice().len(),
                frame.strat.len(),
                "strategy_c 長度須 = frame.strat"
            );
            let decoder = params.gamma_t * sc.scale() / compress::U16_MAX_F;
            {
                let cum = sc.as_slice();
                for i in 0..frame.strat.len() {
                    frame.strat[i] += cum[i] as f32 * decoder;
                }
            }
            // 讀完舊 cum 後才寫(frame.strat≠cum,無 partial aliasing;陷阱⑧)
            let new_scale = compress::encode_unsigned_slice(sc.as_mut_slice(), &frame.strat);
            sc.set_scale(new_scale);

            // 累積遺憾:frame.cfv += (α|β)·decode(regrets_c)(符號取自儲存 i16,陷阱③);
            // 各動作列 − node CFV;再 encode_signed 回 regrets_c。
            let rc = &arena[node_idx].regrets_c;
            debug_assert_eq!(
                rc.as_slice().len(),
                frame.cfv.len(),
                "regrets_c 長度須 = frame.cfv"
            );
            let scale = rc.scale();
            let alpha_dec = params.alpha_t * scale / compress::I16_MAX_F;
            let beta_dec = params.beta_t * scale / compress::I16_MAX_F;
            {
                let cum = rc.as_slice();
                for i in 0..frame.cfv.len() {
                    frame.cfv[i] += cum[i] as f32 * if cum[i] >= 0 { alpha_dec } else { beta_dec };
                }
            }
            for a in 0..num_actions {
                let base = a * num_hands;
                for h in 0..num_hands {
                    frame.cfv[base + h] -= result[h];
                }
            }
            let new_scale = compress::encode_signed_slice(rc.as_mut_slice(), &frame.cfv);
            rc.set_scale(new_scale);
        } else {
            // ── f32 路徑(原碼,逐位元 gate)──
            // 累積策略:cum = cum·γ + σ(📌 solver.rs:301-306)
            let gamma = params.gamma_t;
            {
                // M1-X3:&self CellVec 寫入(此節點在單一遞迴路徑上、無並行存取 → sound,見 CellVec 不變量)。
                let cum = arena[node_idx].strategy.as_mut_slice();
                for (dst, &strat) in cum.iter_mut().zip(&frame.strat) {
                    *dst = *dst * gamma + strat;
                }
            }
            // 累積遺憾:cum = cum·(α|β) + cfv[a];再各動作列 − node CFV(📌 solver.rs:308-317)
            let (alpha, beta) = (params.alpha_t, params.beta_t);
            {
                let cum = arena[node_idx].regrets.as_mut_slice();
                for a in 0..num_actions {
                    let base = a * num_hands;
                    let end = base + num_hands;
                    for ((dst, &cfv), &node_cfv) in cum[base..end]
                        .iter_mut()
                        .zip(&frame.cfv[base..end])
                        .zip(result.iter())
                    {
                        let coef = if *dst >= 0.0 { alpha } else { beta };
                        *dst = *dst * coef + cfv - node_cfv;
                    }
                }
            }
        }
    } else {
        // 對手節點(📌 solver.rs:320-355):策略乘進 reach(frame.strat),遞迴後加總。
        // 對手節點不更新累積量,只讀 regrets 算當前策略 → 壓縮模式讀 i16 regrets_c。
        // 節點鎖定:鎖定手以鎖定分佈為當前策略(覆寫);未鎖手保留 regret-matching。
        let locked = !d.locked.is_empty() && d.locked[node_idx];
        if d.compression {
            regret_matching_compressed_into(
                &mut frame.strat,
                &mut frame.denom,
                arena[node_idx].regrets_c.as_slice(),
                num_actions,
            );
        } else {
            regret_matching_into(
                &mut frame.strat,
                &mut frame.denom,
                arena[node_idx].regrets(),
                num_actions,
            );
        }
        if locked {
            overwrite_locked_columns(
                &mut frame.strat,
                &arena[node_idx],
                num_actions,
                d.compression,
                d.locked_masks.get(&node_idx).map(|v| v.as_slice()),
            );
        }
        let row_size = cfreach.len();
        for a in 0..num_actions {
            let base = a * row_size;
            for (strat, &reach) in frame.strat[base..base + row_size].iter_mut().zip(cfreach) {
                *strat *= reach;
            }
        }
        for a in 0..num_actions {
            let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
            let (rlo, rhi) = (a * row_size, (a + 1) * row_size);
            // frame.cfv(mut)與 frame.strat(immut 切片)為不相交欄位 → 同時借用無衝突
            // (消除原 `cfr_row.to_vec()` 複製)。
            solve_recursive(
                &mut frame.cfv[lo..hi],
                arena,
                children.start + a,
                player,
                &frame.strat[rlo..rhi],
                params,
                d,
                tail,
            );
        }
        // result[h] = Σ_a cfv[a][h](📌 solver.rs:351-354)。Spike B:顯式 SIMD(crate::simd)繞別名牆。
        // 沿 hand 維度 vaddps、a 加總序不變 → **逐位元等價**(simd.rs bit_identity_sum + oracle gate)。
        crate::simd::node_cfv_sum(&mut result[..num_hands], &frame.cfv, num_actions);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// best_cfv_recursive(最佳反應 CFV;exploitability 用)— 唯讀 arena
// 📌 來源 utility.rs:566-720(compute_best_cfv_recursive)
// 與 solve_recursive 差異:① player 節點取 **element-wise max**(英雄選最佳動作),
// 不更新遺憾;② opponent 節點用 **平均策略**(normalized_strategy)而非 regret_matching。
// 唯讀(`arena: &[SlabNode]`)→ 與 compute_exploitability 的 `&self` 相容。
// ─────────────────────────────────────────────────────────────────────────────

fn best_cfv_recursive(
    result: &mut [f32],
    arena: &[SlabNode],
    node_idx: usize,
    player: usize,
    cfreach: &[f32],
    d: &EvalData,
    scratch: &mut [Scratch],
) {
    if arena[node_idx].is_terminal() {
        evaluate_terminal(result, &arena[node_idx], player, cfreach, d);
        return;
    }

    let is_chance = arena[node_idx].is_chance();
    let num_actions = arena[node_idx].num_actions;
    let children = arena[node_idx].children.clone();
    let num_hands = result.len();

    // 單動作直接遞迴(📌 utility.rs:583-587)— passthrough 不消耗 frame。
    if num_actions == 1 && !is_chance {
        best_cfv_recursive(result, arena, children.start, player, cfreach, d, scratch);
        return;
    }

    let (head, tail) = scratch.split_at_mut(1);
    let frame = &mut head[0];
    frame.cfv.clear();
    frame.cfv.resize(num_actions * num_hands, 0.0);

    if is_chance {
        // 機會節點。📌 utility.rs:596-652。cfreach_updated 寫進 frame.strat(重用)。
        let cf = ((if arena[node_idx].turn.is_none() {
            45
        } else {
            44
        }) - d.bunching_dead) as f32;
        frame.strat.clear();
        frame.strat.extend(cfreach.iter().map(|&x| x / cf));
        // M1-X3:chance fanout 平行。best_cfv 唯讀 arena(&[SlabNode] Sync)→ 各代表子可跨執行緒並行。
        // arena/strat/d 皆 Sync(共享唯讀);輸出切 disjoint chunk(par_chunks_mut)、各 task 本地 scratch。
        // **與單執行緒逐位元一致**:各 chunk 獨立、最終加總(chance_sum_with_iso)在 join 後序列做。
        let children_start = children.start;
        let child_depth = tail.len(); // 子層 scratch 深度(tree_depth 保證足夠)
        let strat: &[f32] = &frame.strat;
        frame
            .cfv
            .par_chunks_mut(num_hands)
            .enumerate()
            .for_each(|(a, out)| {
                let mut local = ScratchLease::new(child_depth);
                best_cfv_recursive(
                    out,
                    arena,
                    children_start + a,
                    player,
                    strat,
                    d,
                    local.as_mut_slice(),
                );
            });
        chance_sum_with_iso(
            result,
            frame,
            &arena[node_idx],
            player,
            num_hands,
            num_actions,
            d,
        );
    } else if arena[node_idx].player() == player {
        // 英雄節點:遞迴後各 hand 取「最佳動作」的 CFV(📌 utility.rs:653-677,max_slices)
        for a in 0..num_actions {
            let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
            best_cfv_recursive(
                &mut frame.cfv[lo..hi],
                arena,
                children.start + a,
                player,
                cfreach,
                d,
                tail,
            );
        }
        // 節點鎖定:英雄**鎖定手**在此節點不可偏離(鎖定 = 強制行為)→ 以鎖定分佈加權;
        // 未鎖手(部分鎖定)仍取 max(可自由 best-response)。子樹內(未鎖定處)亦自由。
        // `d.locked` 空 → 原 max 路徑逐位元不變。
        if !d.locked.is_empty() && d.locked[node_idx] {
            let mask = d.locked_masks.get(&node_idx).map(|v| v.as_slice());
            avg_strategy_into(
                &mut frame.strat,
                &mut frame.denom,
                &arena[node_idx],
                num_actions,
                d.compression,
            );
            for h in 0..num_hands {
                if mask.is_none_or(|m| m[h]) {
                    let mut s = 0.0f32;
                    for a in 0..num_actions {
                        s += frame.strat[a * num_hands + h] * frame.cfv[a * num_hands + h];
                    }
                    result[h] = s;
                } else {
                    let mut m = frame.cfv[h]; // a=0
                    for a in 1..num_actions {
                        let v = frame.cfv[a * num_hands + h];
                        if v > m {
                            m = v;
                        }
                    }
                    result[h] = m;
                }
            }
        } else {
            // a-outer/h-inner + 等長子片(連續 streaming 取代 column-major stride);max fold 的 a 序
            // (a0→a1…)與 `>` 嚴格比較不變(平手保留較早 a)→ **逐位元等價**。
            let res = &mut result[..num_hands];
            res.copy_from_slice(&frame.cfv[..num_hands]); // a=0
            for a in 1..num_actions {
                let cfv = &frame.cfv[a * num_hands..a * num_hands + num_hands];
                for (r, &v) in res.iter_mut().zip(cfv) {
                    if v > *r {
                        *r = v;
                    }
                }
            }
        }
    } else {
        // 對手節點:用**平均策略**乘進 reach(frame.strat),遞迴後加總(📌 utility.rs:678-719)
        avg_strategy_into(
            &mut frame.strat,
            &mut frame.denom,
            &arena[node_idx],
            num_actions,
            d.compression,
        );
        let row_size = cfreach.len();
        for a in 0..num_actions {
            let base = a * row_size;
            for (strat, &reach) in frame.strat[base..base + row_size].iter_mut().zip(cfreach) {
                *strat *= reach;
            }
        }
        for a in 0..num_actions {
            let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
            let (rlo, rhi) = (a * row_size, (a + 1) * row_size);
            best_cfv_recursive(
                &mut frame.cfv[lo..hi],
                arena,
                children.start + a,
                player,
                &frame.strat[rlo..rhi],
                d,
                tail,
            );
        }
        // a-outer/h-inner + 等長子片;Σ_a cfv 的 a 加總序不變 → 逐位元等價(同 solve_recursive 對手)。
        let res = &mut result[..num_hands];
        res.fill(0.0);
        for a in 0..num_actions {
            let cfv = &frame.cfv[a * num_hands..a * num_hands + num_hands];
            res.iter_mut().zip(cfv).for_each(|(r, &c)| *r += c);
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// cfvalue_recursive(現行平均策略 CFV;EV / finalize 用)— 可選存回節點
// 📌 來源 utility.rs:359-563(compute_cfvalue_recursive)
// 與 best_cfv 差異:player 節點用**平均策略加權(fma)**而非 max。
// `save=true` 時把各動作 CFV 存進 `node.cfvalues`(M4 查詢用;需 allocate 過)。
// ─────────────────────────────────────────────────────────────────────────────

/// **M4-2**:在 subgame-root 節點(`has_cfvalues_ip`)存 **IP(player 1)節點級逐手 CFV** 到
/// `cfvalues_ip`,供 interpreter `expected_values(IP)` 在「IP 非行動方」的 subgame-root 查詢。
/// 📌 對齊 oracle `utility.rs:553-562`(函式末、任一節點型別處理完後;`player==1` && `has_cfvalues_ip`)。
/// **M4-4**:compression 模式 encode 進 `cfvalues_ip_c`(int16);否則寫 f32 `cfvalues_ip`。長度守衛防越界。
#[inline]
fn save_cfvalues_ip(
    arena: &[SlabNode],
    node_idx: usize,
    player: usize,
    result: &[f32],
    save: bool,
    compression: bool,
) {
    if save && player == 1 && arena[node_idx].has_cfvalues_ip() {
        // M1-X3:&self Cell 寫入(此節點單一遞迴路徑、無並行 → sound;同 cfvalues save)。
        if compression {
            let cc = &arena[node_idx].cfvalues_ip_c;
            if cc.len() == result.len() {
                let new_scale = compress::encode_signed_slice(cc.as_mut_slice(), result);
                cc.set_scale(new_scale);
            }
        } else {
            let dst = arena[node_idx].cfvalues_ip.as_mut_slice();
            if dst.len() == result.len() {
                dst.copy_from_slice(result);
            }
        }
    }
}

fn cfvalue_recursive(
    result: &mut [f32],
    arena: &[SlabNode],
    node_idx: usize,
    player: usize,
    cfreach: &[f32],
    d: &EvalData,
    save: bool,
    scratch: &mut [Scratch],
) {
    if arena[node_idx].is_terminal() {
        evaluate_terminal(result, &arena[node_idx], player, cfreach, d);
        return;
    }

    let is_chance = arena[node_idx].is_chance();
    let num_actions = arena[node_idx].num_actions;
    let children = arena[node_idx].children.clone();
    let num_hands = result.len();

    if num_actions == 1 && !is_chance {
        cfvalue_recursive(
            result,
            arena,
            children.start,
            player,
            cfreach,
            d,
            save,
            scratch,
        );
        // M4-2:單動作節點亦須在 subgame-root 存 IP CFV(對齊 oracle 末端 IP save,不因早返略過)。
        save_cfvalues_ip(arena, node_idx, player, result, save, d.compression);
        return;
    }

    let (head, tail) = scratch.split_at_mut(1);
    let frame = &mut head[0];
    frame.cfv.clear();
    frame.cfv.resize(num_actions * num_hands, 0.0);

    if is_chance {
        let cf = ((if arena[node_idx].turn.is_none() {
            45
        } else {
            44
        }) - d.bunching_dead) as f32;
        frame.strat.clear();
        frame.strat.extend(cfreach.iter().map(|&x| x / cf));
        // M1-X3:chance fanout 平行(同 solve_recursive;save 時各子樹節點 cfvalues 寫入不相交)。
        let children_start = children.start;
        // 子層 scratch 深度 = 本層剩餘(tail.len() = scratch.len()-1)。tree_depth 把 root pool 設為
        // max_solve_depth+1、逐層 -1 → tail.len() 恆 ≥ 子樹最大深度,各 task 本地 pool 足夠(維度5 已驗)。
        let child_depth = tail.len();
        let strat: &[f32] = &frame.strat;
        frame
            .cfv
            .par_chunks_mut(num_hands)
            .enumerate()
            .for_each(|(a, out)| {
                let mut local = ScratchLease::new(child_depth);
                cfvalue_recursive(
                    out,
                    arena,
                    children_start + a,
                    player,
                    strat,
                    d,
                    save,
                    local.as_mut_slice(),
                );
            });
        chance_sum_with_iso(
            result,
            frame,
            &arena[node_idx],
            player,
            num_hands,
            num_actions,
            d,
        );
        // M4-4:chance 節點存 storage player 的節點級逐手 CFV(供 interpreter expected_values 在 chance 節點查)。
        // 📌 oracle utility.rs:442-450。slab 用 node.cfvalues / cfvalues_c(chance 已於 allocate 配 storage-player 手數)。
        if save && arena[node_idx].cfvalue_storage_player() == Some(player) {
            if d.compression {
                let cc = &arena[node_idx].cfvalues_c;
                if cc.len() == result.len() {
                    let new_scale = compress::encode_signed_slice(cc.as_mut_slice(), result);
                    cc.set_scale(new_scale);
                }
            } else {
                let cf = arena[node_idx].cfvalues.as_mut_slice();
                if cf.len() == result.len() {
                    cf.copy_from_slice(result);
                }
            }
        }
    } else if arena[node_idx].player() == player {
        for a in 0..num_actions {
            let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
            cfvalue_recursive(
                &mut frame.cfv[lo..hi],
                arena,
                children.start + a,
                player,
                cfreach,
                d,
                save,
                tail,
            );
        }
        // node CFV = Σ_a σ̄[a]·cfv[a](σ̄ = 平均策略,寫進 frame.strat)
        avg_strategy_into(
            &mut frame.strat,
            &mut frame.denom,
            &arena[node_idx],
            num_actions,
            d.compression,
        );
        // a-outer/h-inner + 等長子片;Σ_a σ·cfv 的 a 加總序不變 + Rust 不融 FMA → **逐位元等價**。
        let res = &mut result[..num_hands];
        res.fill(0.0);
        for a in 0..num_actions {
            let base = a * num_hands;
            let strat = &frame.strat[base..base + num_hands];
            let cfv = &frame.cfv[base..base + num_hands];
            res.iter_mut()
                .zip(strat)
                .zip(cfv)
                .for_each(|((r, &s), &c)| *r += s * c);
        }
        // 存各動作 CFV(M4 查詢;僅在 allocate 過 cfvalues 時)。📌 utility.rs:489-497
        // 陷阱⑦:cfvalues 是 finalize-only(此處 save=true 僅 finalize 呼叫),非逐迭代。
        if save {
            // M1-X3:&self CellVec 寫入(此節點單一遞迴路徑、無並行存取 → sound)。
            if d.compression {
                let cc = &arena[node_idx].cfvalues_c;
                if cc.len() == frame.cfv.len() {
                    let new_scale = compress::encode_signed_slice(cc.as_mut_slice(), &frame.cfv);
                    cc.set_scale(new_scale);
                }
            } else {
                let cf = arena[node_idx].cfvalues.as_mut_slice();
                if cf.len() == frame.cfv.len() {
                    cf.copy_from_slice(&frame.cfv);
                }
            }
        }
    } else {
        avg_strategy_into(
            &mut frame.strat,
            &mut frame.denom,
            &arena[node_idx],
            num_actions,
            d.compression,
        );
        let row_size = cfreach.len();
        for a in 0..num_actions {
            let base = a * row_size;
            for (strat, &reach) in frame.strat[base..base + row_size].iter_mut().zip(cfreach) {
                *strat *= reach;
            }
        }
        for a in 0..num_actions {
            let (lo, hi) = (a * num_hands, (a + 1) * num_hands);
            let (rlo, rhi) = (a * row_size, (a + 1) * row_size);
            cfvalue_recursive(
                &mut frame.cfv[lo..hi],
                arena,
                children.start + a,
                player,
                &frame.strat[rlo..rhi],
                d,
                save,
                tail,
            );
        }
        // a-outer/h-inner + 等長子片;Σ_a cfv 的 a 加總序不變 → 逐位元等價(同 solve_recursive 對手)。
        let res = &mut result[..num_hands];
        res.fill(0.0);
        for a in 0..num_actions {
            let cfv = &frame.cfv[a * num_hands..a * num_hands + num_hands];
            res.iter_mut().zip(cfv).for_each(|(r, &c)| *r += c);
        }
    }

    // M4-2:函式末 IP save(對齊 oracle utility.rs:553-562:chance/player/opponent 任一分支處理完後)。
    // 終端分支已早返(終端 prev_action 非 None/Chance → has_cfvalues_ip 為 false,本就不需)。
    save_cfvalues_ip(arena, node_idx, player, result, save, d.compression);
}

// ─────────────────────────────────────────────────────────────────────────────
// SlabGame 求解介面
// ─────────────────────────────────────────────────────────────────────────────

/// 把兩張公共牌 index 轉 combo 索引(c1<c2;與 oracle card_pair_to_index 一致)。
#[inline]
fn card_pair_idx(a: u8, b: u8) -> usize {
    let (c1, c2) = if a < b { (a, b) } else { (b, a) };
    c1 as usize * (101 - c1 as usize) / 2 + c2 as usize - 1
}

impl crate::game::SlabGame {
    /// 啟用 **HS-DCFR(γ₀=`hs_gamma0`,預設 15)** 時變排程折扣(arXiv:2404.09097)。**選用模式**:
    /// 對本 repo 已調好的 DCFR+ 基準,HS 在大樹高迭代處更精確(~4× 低 exploitability、單調),但達實用
    /// poker 精度不更快(見 `new_hs_g` 說明)。`total_iterations` = 排程分母 n,應 = 之後迭代預算。
    /// 解出的是**同一 Nash**(Theorem 3.1 O(1/√T))。`hs_dcfr_n=None` 還原固定 DCFR+(oracle 逐位元)。
    pub fn set_hs_dcfr(&mut self, total_iterations: u32) {
        self.hs_dcfr_n = Some(total_iterations.max(1));
    }

    /// 跑一次 DCFR+ 迭代(alternating updates:player 0 與 1)。
    /// 借用模型:解構為**不相交欄位**——`&mut node_arena` + 唯讀牌資料(EvalData)。
    pub fn solve_iteration(&mut self, current_iteration: u32) {
        self.assert_full_tree_api("SlabGame::solve_iteration");
        let _ = self.solve_iteration_root_cfv(current_iteration);
    }

    /// 同 [`SlabGame::solve_iteration`],另回傳本迭代兩玩家的**根 CFV**(當前迭代策略下、
    /// 單位=籌碼、未對 reach 加權;player 1 的值是在 player 0 本迭代更新後算的 = alternating 語意)。
    /// 供「迭代 CFV 加權平均當標籤」研究(examples/value_avg_probe);更新路徑與 `solve_iteration` 逐位元相同。
    pub fn solve_iteration_root_cfv(&mut self, current_iteration: u32) -> [Vec<f32>; 2] {
        self.assert_full_tree_api("SlabGame::solve_iteration_root_cfv");
        let mut roots: [Vec<f32>; 2] = [Vec::new(), Vec::new()];
        // 折扣模式:預設固定 DCFR+(oracle 逐位元);`hs_dcfr_n=Some(n)` → HS-DCFR(30) 時變排程(2-10× 少迭代)。
        let params = match self.hs_dcfr_n {
            Some(n) => DiscountParams::new_hs_g(current_iteration, n, self.hs_gamma0),
            None => DiscountParams::new(current_iteration),
        };
        // M1-X1:scratch pool 一次配置、兩玩家共用(遞迴 clear/resize 重用,免每節點配置)。
        let mut pool = ScratchLease::new(self.max_solve_depth + 1);

        for player in 0..2usize {
            let num_hands = self.private_cards[player].len();
            // ── 不相交欄位借用(全表;終端依 node.turn/river 自選板)──
            let d = EvalData {
                private_cards: &self.private_cards,
                valid_indices_flop: &self.valid_indices_flop,
                valid_indices_turn: &self.valid_indices_turn,
                valid_indices_river: &self.valid_indices_river,
                hand_strength: &self.hand_strength,
                same_hand_index: &self.same_hand_index,
                num_combinations: self.num_combinations,
                starting_pot: self.tree_config.starting_pot,
                compression: self.compression_enabled,
                bunching_dead: self.bunching_num_dead_cards,
                bunching_num_combinations: self.bunching_num_combinations,
                bunching_arena: (self.bunching_num_dead_cards != 0)
                    .then_some(self.bunching_arena.as_slice()),
                bunching_num_river: (self.bunching_num_dead_cards != 0)
                    .then_some(&self.bunching_num_river),
                bunching_num_turn: (self.bunching_num_dead_cards != 0)
                    .then_some(&self.bunching_num_turn),
                bunching_num_flop: (self.bunching_num_dead_cards != 0)
                    .then_some(&self.bunching_num_flop),
                bunching_strength: (self.bunching_num_dead_cards != 0)
                    .then_some(self.bunching_strength.as_slice()),
                iso_ref_turn: &self.isomorphism_ref_turn,
                iso_card_turn: &self.isomorphism_card_turn,
                iso_swap_turn: &self.isomorphism_swap_turn,
                iso_ref_river: &self.isomorphism_ref_river,
                iso_card_river: &self.isomorphism_card_river,
                iso_swap_river: &self.isomorphism_swap_river,
                locked: &self.locked_nodes,
                locked_masks: &self.locked_hand_masks,
            };
            let cfreach = &self.initial_weights[player ^ 1];
            let root = self.root_index;
            let arena = &self.node_arena;

            let mut result = vec![0.0f32; num_hands];
            solve_recursive(
                &mut result,
                arena,
                root,
                player,
                cfreach,
                &params,
                &d,
                pool.as_mut_slice(),
            );
            // 副作用是樹上累積策略/遺憾的更新;result = 本迭代根 CFV(`solve_iteration` 丟棄之)。
            roots[player] = result;
        }
        roots
    }

    /// 固定迭代求解(不早停、不 finalize)。回傳跑了幾次迭代。
    /// 早停 + 收尾請用 [`SlabGame::solve`]。
    pub fn run_iterations(&mut self, num_iterations: u32) -> u32 {
        self.assert_full_tree_api("SlabGame::run_iterations");
        for t in 0..num_iterations {
            self.solve_iteration(t);
        }
        num_iterations
    }

    /// 計算當前**平均策略**的可剝削度(exploitability,單位=籌碼;無 rake)。
    /// 📌 來源 utility.rs:279-291 + compute_mes_ev:331-356。
    /// 無 rake → `(mes[0]+mes[1])·0.5`;`mes[p]` = 英雄 p 對對手平均策略的最佳反應 CFV
    /// 對其 reach 加權和(終端金額已減去 pot/2 偏置 → 直接零和)。
    /// 唯讀(`&self`):best-response 不更新樹,可在 solve 迴圈中安全呼叫。
    pub fn compute_exploitability(&self) -> f32 {
        self.assert_full_tree_api("SlabGame::compute_exploitability");
        let mut mes = [0.0f32; 2];
        // M1-X1:本地 scratch pool(每約 10 迭代呼叫一次,非熱路徑)。
        let mut pool = ScratchLease::new(self.max_solve_depth + 1);
        for (player, m) in mes.iter_mut().enumerate() {
            let d = EvalData {
                private_cards: &self.private_cards,
                valid_indices_flop: &self.valid_indices_flop,
                valid_indices_turn: &self.valid_indices_turn,
                valid_indices_river: &self.valid_indices_river,
                hand_strength: &self.hand_strength,
                same_hand_index: &self.same_hand_index,
                num_combinations: self.num_combinations,
                starting_pot: self.tree_config.starting_pot,
                compression: self.compression_enabled,
                bunching_dead: self.bunching_num_dead_cards,
                bunching_num_combinations: self.bunching_num_combinations,
                bunching_arena: (self.bunching_num_dead_cards != 0)
                    .then_some(self.bunching_arena.as_slice()),
                bunching_num_river: (self.bunching_num_dead_cards != 0)
                    .then_some(&self.bunching_num_river),
                bunching_num_turn: (self.bunching_num_dead_cards != 0)
                    .then_some(&self.bunching_num_turn),
                bunching_num_flop: (self.bunching_num_dead_cards != 0)
                    .then_some(&self.bunching_num_flop),
                bunching_strength: (self.bunching_num_dead_cards != 0)
                    .then_some(self.bunching_strength.as_slice()),
                iso_ref_turn: &self.isomorphism_ref_turn,
                iso_card_turn: &self.isomorphism_card_turn,
                iso_swap_turn: &self.isomorphism_swap_turn,
                iso_ref_river: &self.isomorphism_ref_river,
                iso_card_river: &self.isomorphism_card_river,
                iso_swap_river: &self.isomorphism_swap_river,
                locked: &self.locked_nodes,
                locked_masks: &self.locked_hand_masks,
            };
            let cfreach = &self.initial_weights[player ^ 1];
            let num_hands = self.private_cards[player].len();
            let mut result = vec![0.0f32; num_hands];
            best_cfv_recursive(
                &mut result,
                &self.node_arena,
                self.root_index,
                player,
                cfreach,
                &d,
                pool.as_mut_slice(),
            );
            // weighted_sum(result, reach[player])(f64 累加)📌 utility.rs:73-76
            let reach = &self.initial_weights[player];
            let mut s = 0.0f64;
            for h in 0..num_hands {
                s += result[h] as f64 * reach[h] as f64;
            }
            *m = s as f32;
        }
        (mes[0] + mes[1]) * 0.5
    }

    /// 根節點(OOP 首行動)的**平均策略**(row-major `[action][hand]`,機率)。
    /// 供數值驗收比對 root 動作頻率。
    pub fn root_average_strategy(&self) -> Vec<f32> {
        let root = &self.node_arena[self.root_index];
        if self.compression_enabled {
            // 壓縮:讀 u16 累積策略,直接正規化(scale 為 per-slice 共同因子,正規化中抵銷)。
            let mut out = Vec::new();
            let mut denom = Vec::new();
            normalized_strategy_compressed_into(
                &mut out,
                &mut denom,
                root.strategy_c.as_slice(),
                root.num_actions,
            );
            out
        } else {
            normalized_strategy(root.strategy(), root.num_actions)
        }
    }

    // ─────────────────────────────────────────────────────────────────────
    // 解庫(lib-build):全節點正規化平均策略 flat blob ⇄ 注回(序列化 / 查表用)
    // ─────────────────────────────────────────────────────────────────────

    /// **解庫**:全決策節點的**累積策略(raw)**串成 flat blob(非終端非機會節點,`node_arena` 序;
    /// 每節點 `num_actions × num_hands` row-major,與 `strat_offset` 佈局同序)。長度 = `strat_total_len`。
    /// 存 **raw 累積**(非正規化)→ 查表端 [`load_strategy_blob`] 注回後讀取端**正規化一次** = 與重解
    /// **逐位元相同**(存正規化會在讀取端二次正規化 → f32 重正規化漂移、非位元等同)。**僅非壓縮**(查表 game 非壓縮重建)。
    pub fn strategy_blob(&self) -> Vec<f32> {
        assert!(
            !self.compression_enabled,
            "strategy_blob:lib 以非壓縮解/存(v1;int16 lib 壓縮延後)"
        );
        let mut out = Vec::new();
        for n in &self.node_arena {
            if n.is_terminal() || n.is_chance() {
                continue;
            }
            out.extend_from_slice(n.strategy());
        }
        out
    }

    /// **解庫**:把 [`strategy_blob`] 佈局的 `blob`(raw 累積策略)注回各節點 `strategy`(**非壓縮**;查表用
    /// —— 注後 `back_to_root`/`navigate`/`strategy`/`expected_values` 與原解**逐位元相同**)。`blob` 須來自
    /// **結構相同**的 spot(同樹 → 同 `strat_offset` 佈局);長度不符或壓縮模式 → panic。
    pub fn load_strategy_blob(&mut self, blob: &[f32]) {
        assert!(
            !self.compression_enabled,
            "load_strategy_blob:查表 game 須非壓縮重建"
        );
        let mut off = 0usize;
        for n in &self.node_arena {
            if n.is_terminal() || n.is_chance() {
                continue;
            }
            let len = n.strategy().len();
            let dst = n.strategy.as_mut_slice();
            dst.copy_from_slice(&blob[off..off + len]);
            off += len;
        }
        assert_eq!(
            off,
            blob.len(),
            "load_strategy_blob:blob 長度 {} 須 = strat_total_len {off}(spot 結構須相同)",
            blob.len()
        );
    }

    /// **GPU 鎖定**:鎖定策略 blob([`strategy_blob`](Self::strategy_blob) **同佈局**;
    /// **未鎖定 (node,hand) = `-1.0` 哨兵**,鎖定手 = 鎖定分佈機率〔儲存內已 per-hand 正規化〕)。
    /// 全樹無鎖 → `None`(GPU 走原路徑,零開銷)。**僅非壓縮**。
    pub fn locked_strategy_blob(&self) -> Option<Vec<f32>> {
        if !self.locked_nodes.iter().any(|&b| b) {
            return None;
        }
        assert!(
            !self.compression_enabled,
            "locked_strategy_blob:鎖定僅非壓縮"
        );
        let mut out = Vec::new();
        for (idx, n) in self.node_arena.iter().enumerate() {
            if n.is_terminal() || n.is_chance() {
                continue;
            }
            let len = n.strategy().len();
            let start = out.len();
            if !self.locked_nodes.get(idx).copied().unwrap_or(false) {
                out.resize(start + len, -1.0);
                continue;
            }
            out.extend_from_slice(n.strategy());
            if let Some(mask) = self.locked_hand_masks.get(&idx) {
                let na = n.num_actions;
                let nh = len / na;
                for h in 0..nh {
                    if !mask[h] {
                        for a in 0..na {
                            out[start + a * nh + h] = -1.0;
                        }
                    }
                }
            }
        }
        Some(out)
    }

    /// **GPU 鎖定**:把鎖定手欄的鎖定分佈**重新寫回**儲存(GPU 解算後 `load_strategy_blob`
    /// 會以 GPU 累積值覆寫全部欄;GPU kernel 對鎖定手不累積 → 該欄為 0 → 需以鎖定值回填,
    /// 讓讀取端 per-hand 正規化後恆 = 鎖定分佈)。`locked_blob` = 解前的 [`locked_strategy_blob`](Self::locked_strategy_blob)。
    pub fn restore_locked_columns(&mut self, locked_blob: &[f32]) {
        let mut off = 0usize;
        for n in &self.node_arena {
            if n.is_terminal() || n.is_chance() {
                continue;
            }
            let len = n.strategy().len();
            let dst = n.strategy.as_mut_slice();
            for i in 0..len {
                let lv = locked_blob[off + i];
                if lv >= 0.0 {
                    dst[i] = lv;
                }
            }
            off += len;
        }
        assert_eq!(
            off,
            locked_blob.len(),
            "restore_locked_columns:blob 長度不符"
        );
    }

    /// **解庫(int16 壓縮)**:全決策節點的**正規化平均策略**串成 flat blob(與 [`strategy_blob`] **同佈局**:
    /// `node_arena` 序、每節點 `num_actions × num_hands` row-major)。每值 ∈ [0,1](per-hand 機率;全零手 → 均勻
    /// `1/num_actions`)。int16 壓縮存 `round(p·32767)`,查表端 [`load_strategy_blob`] 注回(視為累積)+ 讀取端
    /// 再正規化(`normalized_strategy` 除 per-hand 總和)→ 還原機率(量化容差 ~1e-4)。**僅非壓縮**。
    pub fn normalized_strategy_blob(&self) -> Vec<f32> {
        assert!(
            !self.compression_enabled,
            "normalized_strategy_blob:lib 以非壓縮解/存"
        );
        let mut out = Vec::new();
        for n in &self.node_arena {
            if n.is_terminal() || n.is_chance() {
                continue;
            }
            out.extend(normalized_strategy(n.strategy(), n.num_actions));
        }
        out
    }

    /// **解庫(非-canonical flop 查表)**:把「結構相同的同構樹(全域花色置換 σ)」之策略 blob `src`
    /// 翻譯注入本 game —— 逐決策節點以 `hand_perm[player]` 重排**手維度**(action 維度不動):
    /// `dst[a][h] = src[a][hand_perm[player][h]]`。`hand_perm[p][h]` = 本(actual)game player p 第 h 手
    /// 經 σ 後在 src(canonical)game 對應的手索引(由 [`crate::...`] 端的 hand_index_perm 算出)。
    ///
    /// **前提**:本 game 與 `src` 來源 game **逐決策節點對應**(同 betting 樹 ⇒ 同 `node_arena` 序、
    /// 同 num_actions;花色對稱範圍 ⇒ 同 num_hands)。river-initial(無 chance 發牌)時必然成立;
    /// flop/turn-initial 因同構縮減可能逐節點不對應 → 不適用(留待後續 board-frame 翻譯)。**僅非壓縮**。
    pub fn load_translated_strategy_blob(&mut self, src: &[f32], hand_perm: &[Vec<usize>; 2]) {
        assert!(
            !self.compression_enabled,
            "load_translated_strategy_blob:查表 game 須非壓縮重建"
        );
        let mut off = 0usize;
        for n in &self.node_arena {
            if n.is_terminal() || n.is_chance() {
                continue;
            }
            let p = n.player();
            debug_assert!(p < 2, "決策節點 player 須 0/1,got {p}");
            let perm = &hand_perm[p];
            let nh = perm.len();
            let len = n.strategy().len();
            assert_eq!(
                len % nh.max(1),
                0,
                "load_translated_strategy_blob:節點策略長 {len} 非 num_hands {nh} 倍數(樹/範圍不對應?)"
            );
            let na = len.checked_div(nh).unwrap_or(0);
            let dst = n.strategy.as_mut_slice();
            for a in 0..na {
                let base = a * nh;
                for h in 0..nh {
                    dst[base + h] = src[off + base + perm[h]];
                }
            }
            off += len;
        }
        assert_eq!(
            off,
            src.len(),
            "load_translated_strategy_blob:src 長度 {} 須 = strat_total_len {off}(spot 結構須相同)",
            src.len()
        );
    }

    // ─────────────────────────────────────────────────────────────────────
    // M4 interpreter — 導覽 + 節點查詢(M4-1;無同構,彩虹 spot)
    // 📌 對齊 oracle game/interpreter.rs。M4-1 省略同構 swap(turn_swap/river_swap 恆 None),M4-3 補。
    // ─────────────────────────────────────────────────────────────────────

    /// 當前導覽節點的 arena index(空 history = root)。
    #[inline]
    pub fn current_node_idx(&self) -> usize {
        *self.node_history.last().unwrap_or(&self.root_index)
    }

    /// 回到 root,重設導覽狀態 + reach 權重 = initial_weights。📌 interpreter.rs:16-34。
    /// **任何導覽前須先呼叫**(或 `apply_history` 內部呼叫)。
    pub fn back_to_root(&mut self) {
        self.action_history.clear();
        self.node_history.clear();
        self.is_normalized_weight_cached = false;
        self.interp_turn = self.card_config.turn;
        self.interp_river = self.card_config.river;
        self.turn_swapped_suit = None;
        self.turn_swap = None;
        self.river_swap = None;
        self.total_bet_amount = self.root_bet_amount;
        self.interp_weights = [
            self.initial_weights[0].clone(),
            self.initial_weights[1].clone(),
        ];
        self.cfvalues_cache = [
            vec![0.0f32; self.private_cards[0].len()],
            vec![0.0f32; self.private_cards[1].len()],
        ];
        // 對齊 oracle(interpreter.rs:33,back_to_root 末呼叫 assign_zero_weights)。M4-3b:bunching 路徑已實作
        // → **無條件呼叫**(non-bunching 與 bunching 各走對應分支)。root 多為冗餘(init_hands 已過濾撞板手、
        //   w_norm==0 守衛使「阻擋全部對手」手輸出為 0),但保持與 oracle 結構一致。
        self.assign_zero_weights();
    }

    /// 當前節點是否終端(含 all-in 後 call → turn/river 視為終端)。📌 interpreter.rs:75-82。
    pub fn is_terminal_node(&self) -> bool {
        let node = &self.node_arena[self.current_node_idx()];
        node.is_terminal() || node.amount == self.tree_config.effective_stack
    }

    /// 當前節點是否 chance(turn/river 發牌;終端不算)。📌 interpreter.rs:88-94。
    pub fn is_chance_node(&self) -> bool {
        self.node_arena[self.current_node_idx()].is_chance() && !self.is_terminal_node()
    }

    /// 當前行動玩家旗標值(0=OOP/1=IP;chance/terminal 為 PLAYER_* 旗標)。📌 interpreter.rs:232。
    pub fn current_player(&self) -> usize {
        self.node_arena[self.current_node_idx()].player()
    }

    /// 當前節點可用動作(終端 = 空;chance 列代表牌)。📌 interpreter.rs:104-118。
    pub fn available_actions(&self) -> Vec<Action> {
        if self.is_terminal_node() {
            return Vec::new();
        }
        let node = &self.node_arena[self.current_node_idx()];
        node.children
            .clone()
            .map(|c| self.node_arena[c].prev_action)
            .collect()
    }

    /// 當前導覽 board(flop 3 + 已發 turn/river 的 card index)。📌 interpreter.rs:245-272。
    pub fn current_board(&self) -> Vec<u8> {
        let mut b: Vec<u8> = self.card_config.flop.iter().map(|c| c.index()).collect();
        if let Some(t) = self.interp_turn {
            b.push(t.index());
        }
        if let Some(r) = self.interp_river {
            b.push(r.index());
        }
        b
    }

    /// 已執行動作序列。📌 interpreter.rs:43-49。
    #[inline]
    pub fn history(&self) -> &[usize] {
        &self.action_history
    }

    /// 從 root 套用一串動作(先 back_to_root)。📌 interpreter.rs:59-68。
    pub fn apply_history(&mut self, history: &[usize]) {
        self.back_to_root();
        for &a in history {
            self.play(a);
        }
    }

    /// 當前節點的**平均策略**(row-major `[action][hand]`;壓縮/非壓縮分派)。📌 interpreter.rs:815。
    pub fn strategy(&self) -> Vec<f32> {
        let node = &self.node_arena[self.current_node_idx()];
        let na = node.num_actions;
        if self.compression_enabled {
            let mut out = Vec::new();
            let mut denom = Vec::new();
            normalized_strategy_compressed_into(
                &mut out,
                &mut denom,
                node.strategy_c.as_slice(),
                na,
            );
            out
        } else {
            normalized_strategy(node.strategy(), na)
        }
    }

    /// 更新下注額(`play` 內部用)。📌 interpreter.rs:401-415。
    fn update_bet_amount(&mut self, player: usize, cur_idx: usize, child_idx: usize) {
        let prev_action_of_cur = if cur_idx == self.root_index {
            self.root_prev_action
        } else {
            self.node_arena[cur_idx].prev_action
        };
        let action_taken = self.node_arena[child_idx].prev_action;
        match action_taken {
            Action::Call => {
                self.total_bet_amount[player] = self.total_bet_amount[player ^ 1];
            }
            Action::Bet(amount) | Action::Raise(amount) | Action::AllIn(amount) => {
                let prev_bet = match prev_action_of_cur {
                    Action::Bet(a) | Action::Raise(a) | Action::AllIn(a) => a,
                    _ => 0,
                };
                let to_call = self.total_bet_amount[player ^ 1] - self.total_bet_amount[player];
                self.total_bet_amount[player] += amount - prev_bet + to_call;
            }
            _ => {}
        }
    }

    /// 導覽:執行動作。player:平均策略乘進該玩家 reach + 快取 cfvalues + 更新下注額;
    /// chance:發牌推進。**M4-1 不含同構**(彩虹 spot;同構消去牌須傳代表牌,否則 panic)。📌 interpreter.rs:274-424。
    /// 前置:已 `back_to_root`(interp_weights 已初始化)。
    pub fn play(&mut self, action: usize) {
        assert!(!self.is_terminal_node(), "play: 終端節點不可 play");
        assert_eq!(
            self.interp_weights[0].len(),
            self.private_cards[0].len(),
            "play: 須先 back_to_root() 初始化導覽權重"
        );
        let cur = self.current_node_idx();

        if self.is_chance_node() {
            // M4-3:支援同構。action = 實際 card index(或 usize::MAX = 第一張代表牌;牌譜實務傳明確牌)。
            // 📌 逐字移植 interpreter.rs:284-369。
            let is_turn = self.interp_turn.is_none();
            let actions = self.available_actions();
            let actual_card = if action == usize::MAX {
                match actions.first() {
                    Some(Action::Chance(c)) => *c,
                    _ => panic!("play: chance 節點無可發牌"),
                }
            } else {
                Card::from_index(action as u8).expect("play: 非法 card index")
            };
            // 若 turn 曾 swap,river 牌(actual 幀)須先翻回代表幀以利搜尋。📌 interpreter.rs:299-309。
            let actual_idx = actual_card.index();
            let action_card_idx = if let Some((s1, s2)) = self.turn_swapped_suit {
                let suit = actual_idx & 3;
                if suit == s1 {
                    actual_idx - s1 + s2
                } else if suit == s2 {
                    actual_idx + s1 - s2
                } else {
                    actual_idx
                }
            } else {
                actual_idx
            };
            // ① 先在可用動作(代表子)找。📌 interpreter.rs:311-320。
            let mut action_index = usize::MAX;
            for (i, a) in actions.iter().enumerate() {
                if let Action::Chance(c) = a {
                    if c.index() == action_card_idx {
                        action_index = i;
                        break;
                    }
                }
            }
            // ② 找不到 → 同構消去牌:查 iso 表取代表子索引 + 記錄 swap 狀態。📌 interpreter.rs:322-352。
            if action_index == usize::MAX {
                // 先搜(只持不可變欄位借用),再設 swap 狀態(可變),避免借用衝突。
                let found: Option<(usize, usize)> = {
                    let (refs, cards): (&[u8], &[u8]) = if is_turn {
                        (&self.isomorphism_ref_turn, &self.isomorphism_card_turn)
                    } else {
                        // 📌 interpreter.rs:325-329:river 搜尋表用 **node.turn(代表幀)**——turn 曾 swap 時
                        //   (單花 flop)代表 turn ≠ actual turn(interp_turn);action_card_idx 已先翻回代表幀,
                        //   故搜尋表也須用代表 turn 才一致。river_swap(下)則用 actual turn(self.turn)。
                        let node_turn = self.node_arena[cur]
                            .turn
                            .expect("river-deal 節點 turn 必已發")
                            .index();
                        (
                            self.isomorphism_ref_river[node_turn as usize].as_slice(),
                            self.isomorphism_card_river[(node_turn & 3) as usize].as_slice(),
                        )
                    };
                    let mut res = None;
                    for (i, &repr_index) in refs.iter().enumerate() {
                        if action_card_idx == cards[i] {
                            res = Some((repr_index as usize, i));
                            break;
                        }
                    }
                    res
                };
                if let Some((repr_index, i)) = found {
                    action_index = repr_index;
                    if is_turn {
                        // turn 被 swap:記錄 (消去花色 → 代表花色) + 消去花色。📌 interpreter.rs:334-338。
                        if let Action::Chance(repr_card) = actions[repr_index] {
                            self.turn_swapped_suit =
                                Some((action_card_idx & 3, repr_card.index() & 3));
                        }
                        self.turn_swap = Some(action_card_idx & 3);
                    } else {
                        // river 被 swap:(turn 花色, 消去 river 花色)。📌 interpreter.rs:344-347。
                        let turn_idx = self.interp_turn.unwrap().index();
                        let elim_suit = self.isomorphism_card_river[(turn_idx & 3) as usize][i] & 3;
                        self.river_swap = Some((turn_idx & 3, elim_suit));
                    }
                }
            }
            assert_ne!(
                action_index,
                usize::MAX,
                "play: 無效 chance 牌 {actual_card:?}"
            );
            // ③ 推進:child = 代表子;interp_turn/river = **actual 幀**牌(顯示用);發牌後歸零撞板手 reach。
            let child = self.node_arena[cur].children.start + action_index;
            self.node_history.push(child);
            if is_turn {
                self.interp_turn = Some(actual_card);
            } else {
                self.interp_river = Some(actual_card);
            }
            self.assign_zero_weights(); // 📌 interpreter.rs:369(發牌後撞板手 reach 歸零)
        } else {
            // player 節點
            let node = &self.node_arena[cur];
            assert!(action < node.num_actions, "play: 無效動作 index {action}");
            let player = node.player() & (PLAYER_MASK as usize);
            let num_hands = self.private_cards[player].len();

            // 平均策略乘進該玩家 reach(num_actions>1 時;單動作不改 reach)。
            if node.num_actions > 1 {
                let strat = self.strategy();
                let base = action * num_hands;
                let w = &mut self.interp_weights[player];
                for h in 0..num_hands {
                    w[h] *= strat[base + h];
                }
            }

            // 快取此動作 cfvalues(EV 用;須 finalize 過才有意義)。壓縮 decode。
            let node = &self.node_arena[cur];
            let base = action * num_hands;
            if self.compression_enabled {
                let cc = node.cfvalues_c.as_slice();
                let dec = node.cfvalues_c.scale() / compress::I16_MAX_F;
                if cc.len() >= base + num_hands {
                    for h in 0..num_hands {
                        self.cfvalues_cache[player][h] = cc[base + h] as f32 * dec;
                    }
                }
            } else {
                let cf = node.cfvalues();
                if cf.len() >= base + num_hands {
                    self.cfvalues_cache[player][..num_hands]
                        .copy_from_slice(&cf[base..base + num_hands]);
                }
            }

            let child = self.node_arena[cur].children.start + action;
            self.update_bet_amount(player, cur, child);
            self.node_history.push(child);
        }

        self.action_history.push(action);
        self.is_normalized_weight_cached = false;
    }

    /// **M4-3**:對 `slice`(逐手向量)套用導覽花色 swap 排列(代表幀 ↔ actual 幀)。
    /// `reverse=false`:turn→river 順序;`reverse=true`:river→turn 逆序。
    /// 彩虹(`turn_swap`/`river_swap` 皆 None)→ 兩 map 皆 None → **no-op**(故 M4-2 彩虹 gate 無回歸)。
    /// 📌 逐字移植 oracle `interpreter.rs:1086-1106`;swap 清單來自 `isomorphism_swap_turn/river[..][player]`。
    /// (命名 `apply_interp_swap` 以別於 game.rs 的單清單泛型 `apply_swap<T>`。)
    /// `pub(crate)`:M4-3b 的 game.rs bunching swap 點(cache_normalized_weights/equity_internal_bunching)亦呼叫。
    pub(crate) fn apply_interp_swap(&self, slice: &mut [f32], player: usize, reverse: bool) {
        let turn_swap = self
            .turn_swap
            .map(|suit| &self.isomorphism_swap_turn[suit as usize][player]);
        let river_swap = self.river_swap.map(|(turn_suit, suit)| {
            &self.isomorphism_swap_river[turn_suit as usize][suit as usize][player]
        });
        let swaps = if !reverse {
            [turn_swap, river_swap]
        } else {
            [river_swap, turn_swap]
        };
        for swap in swaps.into_iter().flatten() {
            for &(i, j) in swap {
                slice.swap(i as usize, j as usize);
            }
        }
    }

    /// **M4-3 / M4-3b**:發牌後把「撞當前導覽板 / 阻擋全部對手手 / 無 bunching 相容組合」的逐手 reach 歸零。
    /// 📌 移植 oracle `interpreter.rs:1009-1043`(非-bunching)+ `1044-1081`(**M4-3b bunching**)。
    fn assign_zero_weights(&mut self) {
        if self.bunching_num_dead_cards != 0 {
            // ── M4-3b bunching 路徑(逐字移植 oracle interpreter.rs:1044-1081)──
            // bunching 表以 **node.turn/river(代表幀)** 索引;weights 轉代表幀(reverse=true)歸零後轉回(false)。
            let cur = self.current_node_idx();
            let node_turn = self.node_arena[cur].turn;
            let node_river = self.node_arena[cur].river;
            for player in 0..2 {
                let opponent_len = self.private_cards[player ^ 1].len();
                let indices: Vec<usize> = match (node_turn, node_river) {
                    (None, _) => self.bunching_num_flop[player].clone(),
                    (Some(t), None) => self.bunching_num_turn[player][t.index() as usize].clone(),
                    (Some(t), Some(r)) => {
                        self.bunching_num_river[player][card_pair_idx(t.index(), r.index())].clone()
                    }
                };
                let mut wbuf = self.interp_weights[player].clone();
                self.apply_interp_swap(&mut wbuf, player, true);
                for (w, &index) in wbuf.iter_mut().zip(indices.iter()) {
                    if index == 0 {
                        *w = 0.0;
                    } else {
                        let slice = &self.bunching_arena[index..index + opponent_len];
                        if slice.iter().all(|&n| n == 0.0) {
                            *w = 0.0;
                        }
                    }
                }
                self.apply_interp_swap(&mut wbuf, player, false);
                self.interp_weights[player].copy_from_slice(&wbuf);
            }
            return;
        }
        let mut board_mask: u64 = 0;
        if let Some(t) = self.interp_turn {
            board_mask |= 1u64 << t.index();
        }
        if let Some(r) = self.interp_river {
            board_mask |= 1u64 << r.index();
        }
        for player in 0..2 {
            // dead_mask = 「不撞板的對手手」卡片交集(= 阻擋全部對手手的卡)+ board。📌 interpreter.rs:1020-1032。
            let mut dead_mask: u64 = (1u64 << 52) - 1;
            for &(c1, c2) in &self.private_cards[player ^ 1] {
                let mask: u64 = (1u64 << c1.index()) | (1u64 << c2.index());
                if mask & board_mask == 0 {
                    dead_mask &= mask;
                }
                if dead_mask == 0 {
                    break;
                }
            }
            dead_mask |= board_mask;
            for (&(c1, c2), w) in self.private_cards[player]
                .iter()
                .zip(self.interp_weights[player].iter_mut())
            {
                let mask: u64 = (1u64 << c1.index()) | (1u64 << c2.index());
                if mask & dead_mask != 0 {
                    *w = 0.0;
                }
            }
        }
    }

    /// 雙方累計下注額。📌 interpreter.rs:851-868。
    #[inline]
    pub fn total_bet_amount(&self) -> [i32; 2] {
        self.total_bet_amount
    }

    // ─────────────────────────────────────────────────────────────────────
    // 節點鎖定(node locking;study UI「鎖定重解」,PioSolver-style)
    // 鎖定值直接寫入 `node.strategy` 累積儲存 → 所有讀取路徑(strategy()/finalize/EV/
    // best-response)經 per-hand 正規化讀出,自動看到鎖定分佈,無需額外分支。
    // ─────────────────────────────────────────────────────────────────────

    /// 鎖定**當前導覽節點**的策略為 `strategy`(row-major `[action][hand]`;每手欄將被正規化)。
    /// **per-hand 部分鎖定**:每手欄總和為 0 的手 = **不鎖**(繼續訓練;postflop-solver 語意);
    /// 總和 > 0 的手鎖定 — solve / 重解時該手策略固定、不參與遺憾/累積更新,exploitability 的
    /// best-response 亦不可在該手偏離(鎖定 = 強制行為)。重解流程:鎖定 →
    /// [`reset_for_resolve`](Self::reset_for_resolve) → [`solve`](Self::solve)。
    /// **限制**:非壓縮模式;當前節點須為玩家決策節點;至少需鎖定一手。
    pub fn lock_current_node_strategy(&mut self, strategy: &[f32]) -> Result<(), String> {
        if self.compression_enabled {
            return Err("節點鎖定僅支援非壓縮模式".into());
        }
        let cur = self.current_node_idx();
        let node = &self.node_arena[cur];
        if node.is_terminal() || node.is_chance() {
            return Err("終端 / 機會節點不可鎖定".into());
        }
        let player = node.player();
        let num_actions = node.num_actions;
        let num_hands = self.private_cards[player].len();
        let expected = num_actions * num_hands;
        if strategy.len() != expected {
            return Err(format!(
                "鎖定策略長度 {} ≠ num_actions×num_hands = {num_actions}×{num_hands} = {expected}",
                strategy.len()
            ));
        }
        if strategy.iter().any(|&x| x < 0.0 || !x.is_finite()) {
            return Err("鎖定策略含負值或非有限值".into());
        }
        let mut normalized = vec![0.0f32; expected];
        let mut mask = vec![false; num_hands];
        let mut any = false;
        for h in 0..num_hands {
            let sum: f32 = (0..num_actions).map(|a| strategy[a * num_hands + h]).sum();
            if sum <= 0.0 {
                continue; // 零欄 = 該手不鎖(部分鎖定)
            }
            mask[h] = true;
            any = true;
            for a in 0..num_actions {
                normalized[a * num_hands + h] = strategy[a * num_hands + h] / sum;
            }
        }
        if !any {
            return Err("鎖定策略全為 0(至少需鎖定一手;零欄 = 該手不鎖)".into());
        }
        // 只覆寫**鎖定手**的欄(未鎖手保留現有累積策略,讀取端 avg 仍正確)
        {
            let cum = self.node_arena[cur].strategy.as_mut_slice();
            for h in 0..num_hands {
                if mask[h] {
                    for a in 0..num_actions {
                        cum[a * num_hands + h] = normalized[a * num_hands + h];
                    }
                }
            }
        }
        if self.locked_nodes.is_empty() {
            self.locked_nodes = vec![false; self.node_arena.len()];
        }
        self.locked_nodes[cur] = true;
        self.locked_hand_masks.insert(cur, mask);
        Ok(())
    }

    /// 解除當前導覽節點的鎖定。策略儲存保留鎖定分佈(之後 solve 自此繼續累積);
    /// 重解前 [`reset_for_resolve`](Self::reset_for_resolve) 會將其與遺憾一併歸零重訓。
    pub fn unlock_current_node(&mut self) -> Result<(), String> {
        let cur = self.current_node_idx();
        if self.locked_nodes.get(cur).copied() != Some(true) {
            return Err("當前節點未鎖定".into());
        }
        self.locked_nodes[cur] = false;
        self.locked_hand_masks.remove(&cur);
        Ok(())
    }

    /// 當前導覽節點的**鎖定手數**(未鎖定 = 0;鎖定但無 mask〔手動構造〕= 全部手)。
    pub fn current_node_locked_hand_count(&self) -> usize {
        let cur = self.current_node_idx();
        if !self.locked_nodes.get(cur).copied().unwrap_or(false) {
            return 0;
        }
        match self.locked_hand_masks.get(&cur) {
            Some(m) => m.iter().filter(|&&b| b).count(),
            None => {
                let p = self.node_arena[cur].player();
                self.private_cards[p].len()
            }
        }
    }

    /// 當前導覽節點是否已鎖定。
    pub fn current_node_locked(&self) -> bool {
        self.locked_nodes
            .get(self.current_node_idx())
            .copied()
            .unwrap_or(false)
    }

    /// 鎖定節點總數。
    pub fn locked_node_count(&self) -> usize {
        self.locked_nodes.iter().filter(|&&b| b).count()
    }

    /// **鎖定重解**前置:所有**未鎖定**決策節點的累積策略 / 遺憾歸零(fresh re-solve),
    /// 鎖定節點保留鎖定分佈;`is_solved=false` 使重解後 `finalize` 重算 CFV 快取。
    /// 之後呼叫 [`solve`](Self::solve) 即為「以鎖定重解」。v1 僅非壓縮模式。
    pub fn reset_for_resolve(&mut self) -> Result<(), String> {
        self.assert_full_tree_api("SlabGame::reset_for_resolve");
        if self.compression_enabled {
            return Err("鎖定重解僅支援非壓縮模式".into());
        }
        for (idx, node) in self.node_arena.iter().enumerate() {
            if node.is_terminal() || node.is_chance() {
                continue;
            }
            if self.locked_nodes.get(idx).copied().unwrap_or(false) {
                // 鎖定節點:鎖定手欄保留鎖定分佈;**未鎖手欄**(部分鎖定)歸零 fresh 重訓;
                // 遺憾全歸零(鎖定手遺憾不被讀、未鎖手 fresh)。mask 無(全鎖)→ 策略全保留。
                node.regrets.as_mut_slice().fill(0.0);
                if let Some(mask) = self.locked_hand_masks.get(&idx) {
                    let na = node.num_actions;
                    let nh = mask.len();
                    let cum = node.strategy.as_mut_slice();
                    for h in 0..nh {
                        if !mask[h] {
                            for a in 0..na {
                                cum[a * nh + h] = 0.0;
                            }
                        }
                    }
                }
                continue;
            }
            node.strategy.as_mut_slice().fill(0.0);
            node.regrets.as_mut_slice().fill(0.0);
        }
        self.is_solved = false;
        Ok(())
    }

    /// `player` 在根節點的**每手 CFV**(現行平均策略;EV per hand,單位=籌碼)。
    /// 📌 對應 compute_current_ev 的 per-hand 向量(未對 reach 加權)。`save=false` 不寫節點。
    pub fn expected_value_per_hand(&mut self, player: usize) -> Vec<f32> {
        self.assert_full_tree_api("SlabGame::expected_value_per_hand");
        let num_hands = self.private_cards[player].len();
        // ── 不相交欄位借用(全表)──
        let d = EvalData {
            private_cards: &self.private_cards,
            valid_indices_flop: &self.valid_indices_flop,
            valid_indices_turn: &self.valid_indices_turn,
            valid_indices_river: &self.valid_indices_river,
            hand_strength: &self.hand_strength,
            same_hand_index: &self.same_hand_index,
            num_combinations: self.num_combinations,
            starting_pot: self.tree_config.starting_pot,
            compression: self.compression_enabled,
            bunching_dead: self.bunching_num_dead_cards,
            bunching_num_combinations: self.bunching_num_combinations,
            bunching_arena: (self.bunching_num_dead_cards != 0)
                .then_some(self.bunching_arena.as_slice()),
            bunching_num_river: (self.bunching_num_dead_cards != 0)
                .then_some(&self.bunching_num_river),
            bunching_num_turn: (self.bunching_num_dead_cards != 0)
                .then_some(&self.bunching_num_turn),
            bunching_num_flop: (self.bunching_num_dead_cards != 0)
                .then_some(&self.bunching_num_flop),
            bunching_strength: (self.bunching_num_dead_cards != 0)
                .then_some(self.bunching_strength.as_slice()),
            iso_ref_turn: &self.isomorphism_ref_turn,
            iso_card_turn: &self.isomorphism_card_turn,
            iso_swap_turn: &self.isomorphism_swap_turn,
            iso_ref_river: &self.isomorphism_ref_river,
            iso_card_river: &self.isomorphism_card_river,
            iso_swap_river: &self.isomorphism_swap_river,
            locked: &self.locked_nodes,
            locked_masks: &self.locked_hand_masks,
        };
        let cfreach = &self.initial_weights[player ^ 1];
        let root = self.root_index;
        let mut pool = ScratchLease::new(self.max_solve_depth + 1);
        let arena = &self.node_arena;
        let mut result = vec![0.0f32; num_hands];
        cfvalue_recursive(
            &mut result,
            arena,
            root,
            player,
            cfreach,
            &d,
            false,
            pool.as_mut_slice(),
        );
        result
    }

    /// 雙方**賽局價值**(現行平均策略;已減 pot/2 偏置 → 無 rake 時零和)。
    /// 📌 對齊 oracle `compute_current_ev`(utility.rs:298-324):
    /// `ev[p] = Σ_h cfv_root[p][h]·initial_weights[p][h]`(用**原始** range 權重,非正規化)。
    /// 此值在均衡點唯一 → 與 oracle 交叉驗收的主指標(E2)。
    pub fn current_ev(&mut self) -> [f32; 2] {
        self.assert_full_tree_api("SlabGame::current_ev");
        let mut out = [0.0f32; 2];
        for (player, o) in out.iter_mut().enumerate() {
            let cfv = self.expected_value_per_hand(player);
            let reach = &self.initial_weights[player];
            let mut s = 0.0f64;
            for (h, &c) in cfv.iter().enumerate() {
                s += c as f64 * reach[h] as f64;
            }
            *o = s as f32;
        }
        out
    }

    /// 建構終端評估所需的 `EvalData`(不相交 `&self` 全表欄位借用)。
    /// **M4-2**:供 interpreter 終端查詢重用(既有 4 處 inline literal 維持原樣,零回歸)。
    /// pub(crate)(2026-06-17):tier-b `ddls_run_iterations` driver 共用(僅可見性,零邏輯變動)。
    pub(crate) fn eval_data(&self) -> EvalData<'_> {
        EvalData {
            private_cards: &self.private_cards,
            valid_indices_flop: &self.valid_indices_flop,
            valid_indices_turn: &self.valid_indices_turn,
            valid_indices_river: &self.valid_indices_river,
            hand_strength: &self.hand_strength,
            same_hand_index: &self.same_hand_index,
            num_combinations: self.num_combinations,
            starting_pot: self.tree_config.starting_pot,
            compression: self.compression_enabled,
            bunching_dead: self.bunching_num_dead_cards,
            bunching_num_combinations: self.bunching_num_combinations,
            bunching_arena: (self.bunching_num_dead_cards != 0)
                .then_some(self.bunching_arena.as_slice()),
            bunching_num_river: (self.bunching_num_dead_cards != 0)
                .then_some(&self.bunching_num_river),
            bunching_num_turn: (self.bunching_num_dead_cards != 0)
                .then_some(&self.bunching_num_turn),
            bunching_num_flop: (self.bunching_num_dead_cards != 0)
                .then_some(&self.bunching_num_flop),
            bunching_strength: (self.bunching_num_dead_cards != 0)
                .then_some(self.bunching_strength.as_slice()),
            iso_ref_turn: &self.isomorphism_ref_turn,
            iso_card_turn: &self.isomorphism_card_turn,
            iso_swap_turn: &self.isomorphism_swap_turn,
            iso_ref_river: &self.isomorphism_ref_river,
            iso_card_river: &self.isomorphism_card_river,
            iso_swap_river: &self.isomorphism_swap_river,
            locked: &self.locked_nodes,
            locked_masks: &self.locked_hand_masks,
        }
    }

    /// **M4-2**:`player` 在**當前導覽節點**、各動作的逐手 EV(絕對籌碼值,含 pot 分額偏置)。
    /// 行動方查詢 → 長度 `num_actions × num_hands`(第 a 動作第 h 手 = `a·num_hands + h`);
    /// 終端 / 非行動方 → 長度 `num_hands`。📌 逐字移植 oracle `interpreter.rs:713-801`。
    /// 前置:`finalize()`(已解)+ `cache_normalized_weights()`。
    /// 五分支 dispatch:terminal→evaluate / **chance→node.cfvalues〔M4-4〕** / cfvalues_ip〔IP 非行動方,
    /// **M4-4 壓縮 decode cfvalues_ip_c**〕/ current_player→node.cfvalues〔壓縮 cfvalues_c〕/ else→cfvalues_cache。
    /// 同構 swap(M4-3/M4-3b)+ 壓縮 decode(M4-4)皆已支援。
    pub fn expected_values_detail(&self, player: usize) -> Vec<f32> {
        self.assert_full_tree_api("SlabGame::expected_values_detail");
        assert!(
            self.is_solved,
            "expected_values_detail:需先 finalize()(已解)"
        );
        assert!(
            self.is_normalized_weight_cached,
            "expected_values_detail:需先 cache_normalized_weights()"
        );

        let cur = self.current_node_idx();
        let children_start = self.node_arena[cur].children.start;
        let node_amount = self.node_arena[cur].amount;
        let num_hands = self.private_cards[player].len();

        // chance_factor:自 card_config 起「導覽板」已多發的街(45/44,減 bunching 死牌)。
        // 📌 interpreter.rs:725-731。
        let mut chance_factor = 1usize;
        if self.card_config.turn.is_none() && self.interp_turn.is_some() {
            chance_factor *= 45 - self.bunching_num_dead_cards;
        }
        if self.card_config.river.is_none() && self.interp_river.is_some() {
            chance_factor *= 44 - self.bunching_num_dead_cards;
        }

        let num_combinations = if self.bunching_num_dead_cards == 0 {
            self.num_combinations
        } else {
            self.bunching_num_combinations
        };

        let mut have_actions = false;
        let mut normalizer = (num_combinations * chance_factor as f64) as f32;

        // 依節點型別取「原始 CFV」(per-hand 或 per-action×per-hand)。📌 interpreter.rs:741-776。
        let node = &self.node_arena[cur];
        let mut ret: Vec<f32> = if node.is_terminal() {
            normalizer = num_combinations as f32;
            // 終端:直接評估。**M4-3**:終端用**代表節點**板 → cfreach 須先 apply_swap 到代表幀
            // (彩虹 swap=None → no-op)。📌 interpreter.rs:744-746。
            let mut r = vec![0.0f32; num_hands];
            let d = self.eval_data();
            let mut cfreach = self.interp_weights[player ^ 1].clone();
            self.apply_interp_swap(&mut cfreach, player ^ 1, true);
            evaluate_terminal(&mut r, node, player, &cfreach, &d);
            r
        } else if node.is_chance() && node.cfvalue_storage_player() == Some(player) {
            // **M4-4**:chance 節點 storage player 的節點級 CFV(finalize 寫進 node.cfvalues / 壓縮 cfvalues_c)。
            // 📌 interpreter.rs:749-756。
            if self.compression_enabled {
                let cc = node.cfvalues_c.as_slice();
                let dec = node.cfvalues_c.scale() / compress::I16_MAX_F;
                cc.iter().map(|&x| x as f32 * dec).collect()
            } else {
                node.cfvalues().to_vec()
            }
        } else if node.has_cfvalues_ip() && player == 1 {
            // 非行動方 IP 在 subgame-root(prev_action None/Chance):讀 cfvalues_ip。
            // **M4-4**:壓縮模式 decode int16 變體 `cfvalues_ip_c`,否則 f32 `cfvalues_ip`。
            if self.compression_enabled {
                let cc = node.cfvalues_ip_c.as_slice();
                let dec = node.cfvalues_ip_c.scale() / compress::I16_MAX_F;
                cc.iter().map(|&x| x as f32 * dec).collect()
            } else {
                node.cfvalues_ip.as_slice().to_vec()
            }
        } else if player == self.current_player() {
            // 行動方:per-action CFV(node.cfvalues;壓縮 decode)。
            have_actions = true;
            if self.compression_enabled {
                let cc = node.cfvalues_c.as_slice();
                let dec = node.cfvalues_c.scale() / compress::I16_MAX_F;
                cc.iter().map(|&x| x as f32 * dec).collect()
            } else {
                node.cfvalues().to_vec()
            }
        } else {
            // 其餘非行動方:導覽時(play)快取的逐手 CFV。📌 interpreter.rs:775。
            self.cfvalues_cache[player].clone()
        };

        let starting_pot = self.tree_config.starting_pot;
        let total_bet_amount = self.total_bet_amount;
        let bias = (total_bet_amount[player] - total_bet_amount[player ^ 1]).max(0);

        // reweight + 偏置 → 絕對 EV(籌碼)。📌 interpreter.rs:782-798。
        for (action, row) in ret.chunks_exact_mut(num_hands).enumerate() {
            let is_fold = have_actions
                && self.node_arena[children_start + action].prev_action == Action::Fold;
            // **M4-3**:row(代表幀 CFV)還原到 actual 幀,再以 actual 幀 reach 重權(彩虹 swap=None → no-op)。
            // 📌 interpreter.rs:786。
            self.apply_interp_swap(row, player, false);
            for ((v, &w_raw), &w_norm) in row
                .iter_mut()
                .zip(self.interp_weights[player].iter())
                .zip(self.normalized_weights[player].iter())
            {
                if is_fold || w_norm == 0.0 {
                    *v = 0.0;
                } else {
                    *v *= normalizer * (w_raw / w_norm);
                    *v += starting_pot as f32 * 0.5 + (node_amount + bias) as f32;
                }
            }
        }
        ret
    }

    /// **M4-2**:`player` 在**當前導覽節點**的逐手 EV(絕對籌碼值)。
    /// 行動方 → 對各動作以平均策略加權成逐手;終端 / chance / 非行動方 → 同 `expected_values_detail`。
    /// 📌 逐字移植 oracle `interpreter.rs:661-691`。前置:finalize() + cache_normalized_weights()。
    pub fn expected_values(&self, player: usize) -> Vec<f32> {
        self.assert_full_tree_api("SlabGame::expected_values");
        let detail = self.expected_values_detail(player);

        if self.is_terminal_node() || self.is_chance_node() || self.current_player() != player {
            return detail;
        }

        let cur = self.current_node_idx();
        let num_actions = self.node_arena[cur].num_actions;
        let num_hands = self.private_cards[player].len();
        let strategy = self.strategy();

        let mut ret = Vec::with_capacity(num_hands);
        for i in 0..num_hands {
            let mut ev = 0.0f32;
            for j in 0..num_actions {
                let index = i + j * num_hands;
                ev += detail[index] * strategy[index];
            }
            ret.push(ev);
        }
        ret
    }

    /// 收尾:以**平均策略**計算雙方均衡 CFV、存回節點(若已配置 cfvalues),標記已解。
    /// 📌 來源 utility.rs:245-275(compute_cfvalue_recursive save=true ×2 + set_solved)。
    /// 已解則為 no-op。
    pub fn finalize(&mut self) {
        self.assert_full_tree_api("SlabGame::finalize");
        if self.is_solved {
            return;
        }
        for player in 0..2usize {
            let num_hands = self.private_cards[player].len();
            // ── 不相交欄位借用(全表)──
            let d = EvalData {
                private_cards: &self.private_cards,
                valid_indices_flop: &self.valid_indices_flop,
                valid_indices_turn: &self.valid_indices_turn,
                valid_indices_river: &self.valid_indices_river,
                hand_strength: &self.hand_strength,
                same_hand_index: &self.same_hand_index,
                num_combinations: self.num_combinations,
                starting_pot: self.tree_config.starting_pot,
                compression: self.compression_enabled,
                bunching_dead: self.bunching_num_dead_cards,
                bunching_num_combinations: self.bunching_num_combinations,
                bunching_arena: (self.bunching_num_dead_cards != 0)
                    .then_some(self.bunching_arena.as_slice()),
                bunching_num_river: (self.bunching_num_dead_cards != 0)
                    .then_some(&self.bunching_num_river),
                bunching_num_turn: (self.bunching_num_dead_cards != 0)
                    .then_some(&self.bunching_num_turn),
                bunching_num_flop: (self.bunching_num_dead_cards != 0)
                    .then_some(&self.bunching_num_flop),
                bunching_strength: (self.bunching_num_dead_cards != 0)
                    .then_some(self.bunching_strength.as_slice()),
                iso_ref_turn: &self.isomorphism_ref_turn,
                iso_card_turn: &self.isomorphism_card_turn,
                iso_swap_turn: &self.isomorphism_swap_turn,
                iso_ref_river: &self.isomorphism_ref_river,
                iso_card_river: &self.isomorphism_card_river,
                iso_swap_river: &self.isomorphism_swap_river,
                locked: &self.locked_nodes,
                locked_masks: &self.locked_hand_masks,
            };
            let cfreach = &self.initial_weights[player ^ 1];
            let root = self.root_index;
            let mut pool = ScratchLease::new(self.max_solve_depth + 1);
            let arena = &self.node_arena;
            let mut result = vec![0.0f32; num_hands];
            cfvalue_recursive(
                &mut result,
                arena,
                root,
                player,
                cfreach,
                &d,
                true,
                pool.as_mut_slice(),
            );
        }
        self.is_solved = true;
    }

    /// DCFR+ 主迴圈:跑到 `max_iterations` 或 exploitability ≤ `target_exploitability`,
    /// 然後 `finalize`。回傳最終 exploitability(籌碼)。
    /// 📌 來源 solver.rs:43-105(每 10 迭代或末次重算 exploitability 早停)。
    pub fn solve(&mut self, max_iterations: u32, target_exploitability: f32) -> f32 {
        self.assert_full_tree_api("SlabGame::solve");
        let mut exploitability = self.compute_exploitability();
        for t in 0..max_iterations {
            if exploitability <= target_exploitability {
                break;
            }
            self.solve_iteration(t);
            // 每 10 迭代或末次重算(📌 solver.rs:86-88)
            if (t + 1) % 10 == 0 || t + 1 == max_iterations {
                exploitability = self.compute_exploitability();
            }
        }
        self.finalize();
        exploitability
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32, eps: f32, msg: &str) {
        assert!((a - b).abs() < eps, "{msg}: {a} vs {b}");
    }

    #[test]
    fn scratch_lease_isolated_nested_and_reused() {
        // This test thread has its own TLS cache.
        SCRATCH_CACHE.with(|cache| cache.borrow_mut().clear());
        let mut outer = ScratchLease::new(4);
        outer.as_mut_slice()[0].cfv.extend_from_slice(&[1.0, 2.0]);
        let outer_ptr = outer.as_mut_slice()[0].cfv.as_ptr();
        {
            let mut inner = ScratchLease::new(2);
            inner.as_mut_slice()[0].cfv.extend_from_slice(&[9.0, 8.0]);
            assert_ne!(inner.as_mut_slice()[0].cfv.as_ptr(), outer_ptr);
        }
        assert_eq!(outer.as_mut_slice()[0].cfv, [1.0, 2.0]);
        drop(outer);
        let mut next = ScratchLease::new(3);
        assert_eq!(next.as_mut_slice().len(), 3);
        assert_eq!(next.as_mut_slice()[0].cfv.as_ptr(), outer_ptr);
        drop(next);
        // A large buffer is discarded instead of surviving across solves.
        let mut large = ScratchLease::new(1);
        large.as_mut_slice()[0].cfv.reserve(600_000);
        drop(large);
        SCRATCH_CACHE.with(|cache| {
            let cache = cache.borrow();
            assert!(cache.len() <= 2);
            assert!(cache.iter().all(|pool| pool[0].cfv.capacity() < 600_000));
        });
    }

    #[test]
    fn fused_normalizers_match_scalar_bits() {
        fn old_normalize(values: &[f32], actions: usize, clip: bool) -> Vec<f32> {
            let mut out: Vec<f32> = values
                .iter()
                .map(|&v| if clip && !(v > 0.0) { 0.0 } else { v })
                .collect();
            let hands = values.len() / actions;
            for h in 0..hands {
                let mut d = 0.0f32;
                for a in 0..actions {
                    d += out[a * hands + h];
                }
                for a in 0..actions {
                    let i = a * hands + h;
                    out[i] = if d > 0.0 {
                        out[i] / d
                    } else {
                        1.0 / actions as f32
                    };
                }
            }
            out
        }

        fn assert_bits(actual: &[f32], expected: &[f32]) {
            assert_eq!(actual.len(), expected.len());
            for (a, b) in actual.iter().zip(expected) {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }

        let mut out = Vec::new();
        let mut denom = Vec::new();
        for actions in [1, 2, 3, 5, 8] {
            for hands in [1326, 0, 1, 7, 16, 17, 167, 246] {
                let r: Vec<f32> = (0..actions * hands)
                    .map(|i| {
                        if i % hands.max(1) == 0 {
                            -0.0
                        } else {
                            ((i * 73 % 167) as f32 - 83.0) / 13.0
                        }
                    })
                    .collect();
                let sc: Vec<u16> = r.iter().map(|&v| (v.abs() * 800.0) as u16).collect();
                let rc: Vec<i16> = r.iter().map(|&v| (v * 800.0) as i16).collect();
                let strategy: Vec<f32> = r.iter().map(|&v| v.abs()).collect();
                regret_matching_into(&mut out, &mut denom, &r, actions);
                assert_bits(&out, &old_normalize(&r, actions, true));
                normalized_strategy_into(&mut out, &mut denom, &strategy, actions);
                assert_bits(&out, &old_normalize(&strategy, actions, false));
                regret_matching_compressed_into(&mut out, &mut denom, &rc, actions);
                let rc_float: Vec<f32> = rc.iter().map(|&v| v as f32).collect();
                assert_bits(&out, &old_normalize(&rc_float, actions, true));
                normalized_strategy_compressed_into(&mut out, &mut denom, &sc, actions);
                let sc_float: Vec<f32> = sc.iter().map(|&v| v as f32).collect();
                assert_bits(&out, &old_normalize(&sc_float, actions, false));
            }
        }
    }

    #[test]
    fn nlp4_values() {
        // 📌 N-H1 驗收點
        for (t, e) in [
            (0, 0),
            (1, 1),
            (3, 1),
            (4, 4),
            (15, 4),
            (16, 16),
            (63, 16),
            (64, 64),
        ] {
            assert_eq!(nlp4(t), e, "nlp4({t})");
        }
    }

    #[test]
    fn discount_params_values() {
        // 手算自公式(N-M1:係數為源碼忠實定義)
        let p0 = DiscountParams::new(0);
        approx(p0.alpha_t, 0.0, 1e-6, "t0 alpha");
        approx(p0.beta_t, 0.5, 1e-6, "t0 beta");
        approx(p0.gamma_t, 0.0, 1e-6, "t0 gamma");

        let p1 = DiscountParams::new(1);
        approx(p1.alpha_t, 0.0, 1e-6, "t1 alpha"); // t_alpha=0
        approx(p1.gamma_t, 0.0, 1e-6, "t1 gamma"); // t_gamma=0

        let p4 = DiscountParams::new(4);
        // t_alpha=3, pow=3·√3=5.196152, α=5.196152/6.196152=0.838609
        approx(p4.alpha_t, 0.838609, 1e-4, "t4 alpha");
        approx(p4.gamma_t, 0.0, 1e-6, "t4 gamma"); // nlp4(4)=4 → t_gamma=0

        let p5 = DiscountParams::new(5);
        // t_alpha=4, pow=4·2=8, α=8/9=0.888889;nlp4(5)=4, t_gamma=1, γ=(1/2)³=0.125
        approx(p5.alpha_t, 0.888889, 1e-4, "t5 alpha");
        approx(p5.gamma_t, 0.125, 1e-4, "t5 gamma");

        let p16 = DiscountParams::new(16);
        // t_alpha=15, pow=15·√15=58.09475, α=58.09475/59.09475=0.983078
        approx(p16.alpha_t, 0.983078, 1e-4, "t16 alpha");
        approx(p16.gamma_t, 0.0, 1e-6, "t16 gamma");
    }

    #[test]
    fn regret_matching_normalizes_per_hand() {
        // num_actions=2, row_size=2(2 hands);[a0h0,a0h1, a1h0,a1h1]
        // hand0: regrets (2,6) → (0.25,0.75);hand1: regrets (-1, 0) → 全非正 → 均勻 (0.5,0.5)
        let regret = vec![2.0, -1.0, 6.0, 0.0];
        let mut s = Vec::new();
        let mut denom = Vec::new();
        regret_matching_into(&mut s, &mut denom, &regret, 2);
        approx(s[0], 0.25, 1e-6, "a0h0"); // 2/8
        approx(s[2], 0.75, 1e-6, "a1h0"); // 6/8
        approx(s[1], 0.5, 1e-6, "a0h1 uniform"); // denom=0 → default
        approx(s[3], 0.5, 1e-6, "a1h1 uniform");
        // 各 hand 欄總和 = 1
        approx(s[0] + s[2], 1.0, 1e-6, "hand0 sums to 1");
        approx(s[1] + s[3], 1.0, 1e-6, "hand1 sums to 1");
    }

    #[test]
    fn normalized_strategy_per_hand() {
        // 累積策略(已非負,不做 max 截斷):num_actions=2, row_size=2
        // [a0h0,a0h1, a1h0,a1h1] = [3,0, 1,0]
        // hand0: (3,1) → (0.75,0.25);hand1: (0,0) 全零 → 均勻 (0.5,0.5)
        let strat = vec![3.0, 0.0, 1.0, 0.0];
        let s = normalized_strategy(&strat, 2);
        approx(s[0], 0.75, 1e-6, "a0h0"); // 3/4
        approx(s[2], 0.25, 1e-6, "a1h0"); // 1/4
        approx(s[1], 0.5, 1e-6, "a0h1 uniform");
        approx(s[3], 0.5, 1e-6, "a1h1 uniform");
        approx(s[0] + s[2], 1.0, 1e-6, "hand0 sums to 1");
        approx(s[1] + s[3], 1.0, 1e-6, "hand1 sums to 1");
    }
}
