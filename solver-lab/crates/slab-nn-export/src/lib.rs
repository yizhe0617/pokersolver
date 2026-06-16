//! `slab-nn-export` —— Tier B CFVnet 訓練資料產線(library 核心)。
//!
//! 把一個**已解子博弈**的 root 轉成一筆訓練樣本:
//!   - **X**:[`slab_nn::pbs_features`] 產出的 2920 維 PBS 向量(硬契約)。
//!   - **Y**:雙方 root 的**每手 CFV**(`expected_value_per_hand`)scatter 到 1326 canonical
//!     佈局、並 **÷ starting_pot**(pot-normalised,與 go/no-go 的「RMSE ≤ 0.5% pot」同單位)。
//!
//! ## 兩個關鍵對齊(gate B / gate C,設計書 draft-0.5)
//! - **gate C**:訓練標籤取自子博弈 **root**;`expected_value_per_hand`(solver.rs:2038)回傳的
//!   就是未加 bias 的原始 root CFV(籌碼,E2 已逐位元驗證)→ **無需** de-bias 包裝
//!   (`expected_values_detail` 的 `pot/2+node_amount+bias+reweight` 是 UI 顯示用,**不可**當標籤)。
//! - **索引對齊**:`expected_value_per_hand` / `initial_weights` 皆以 **private_cards 順序**(num_hands)
//!   定址;PBS 的 reach 與 NN 輸出皆為 **1326 canonical 佈局**。本 crate 以 [`slab_core::combo_index`]
//!   把兩者 scatter 到 1326(board 阻擋的 combo 自然留 0)。
//!
//! ## 落盤格式(免 HDF5 系統依賴)
//! flat little-endian **f32** `.bin`:每筆 = `x[2920] ++ y_oop[1326] ++ y_ip[1326]` = [`RECORD_FLOATS`] 個 f32;
//! 連同 [`Manifest`] JSON sidecar。numpy/torch 端 `np.fromfile(p, '<f4').reshape(-1, RECORD_FLOATS)` 即讀。

use std::io::{self, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use slab_cfr::{CardConfig, SlabGame};
use slab_core::{combo_index, Card, HoleCards, Range, Street, NUM_COMBOS, PLAYER_MASK};
use slab_nn::{pbs_features, PbsInput, PBS_INPUT_DIM};
use slab_tree::action_tree::{ActionTree, TreeConfig};

/// 每筆樣本的 f32 數量:`x[2920] ++ y_oop[1326] ++ y_ip[1326]`。
pub const RECORD_FLOATS: usize = PBS_INPUT_DIM + 2 * NUM_COMBOS;
// 編譯期自證(任一維度漂移即編譯失敗)。
const _: () = assert!(RECORD_FLOATS == 2920 + 2 * 1326);

/// 一筆訓練樣本(已對齊 1326 canonical 佈局)。
#[derive(Debug, Clone)]
pub struct TrainingPair {
    /// 2920 維 PBS 輸入(= [`PBS_INPUT_DIM`])。前 1326 = r_oop、次 1326 = r_ip。
    pub x: Vec<f32>,
    /// OOP root 每手 CFV ÷ pot(1326 = [`NUM_COMBOS`])。
    pub y_oop: Vec<f32>,
    /// IP root 每手 CFV ÷ pot(1326)。
    pub y_ip: Vec<f32>,
}

/// 把 `vals`(private_cards 順序)scatter 到 1326 canonical 佈局;`idx[i]` = 第 i 手的 combo 索引。
fn scatter(vals: &[f32], idx: &[usize]) -> Vec<f32> {
    let mut out = vec![0.0f32; NUM_COMBOS];
    for (&v, &k) in vals.iter().zip(idx.iter()) {
        out[k] = v;
    }
    out
}

/// 同 [`scatter`] 但每值先 ÷ pot(pot ≤ 0 退化為不除,避免除零)。
/// 用**真除法** `v / pot`(非乘倒數)→ 與「Y = evph ÷ pot」逐位元一致(go/no-go 對齊基準)。
fn scatter_div(vals: &[f32], idx: &[usize], pot: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; NUM_COMBOS];
    for (&v, &k) in vals.iter().zip(idx.iter()) {
        out[k] = if pot > 0.0 { v / pot } else { v };
    }
    out
}

/// private_cards 各手的 1326 combo 索引(private_cards 的 combo 必為相異雙牌 → `HoleCards::new` 必 Some)。
fn combo_indices(combos: &[(Card, Card)]) -> Vec<usize> {
    combos
        .iter()
        .map(|&(a, b)| combo_index(HoleCards::new(a, b).expect("private_cards combo 必相異")))
        .collect()
}

/// 從一個**已解**(或至少已 `solve`/`finalize`)的 [`SlabGame`] root 抽出一筆訓練樣本。
///
/// X 只讀 config / `initial_weights`(reach);Y 透過 `expected_value_per_hand`(`&mut self`,
/// `save=false` 不改解狀態)。street/board 由 `card_config` 自適應(flop/turn/river 皆可),
/// `acting_position` 取 root 節點行動方(river-initial root = OOP = 0)。
pub fn extract_training_pair(game: &mut SlabGame) -> TrainingPair {
    // ── phase 1:不可變讀 → X(完成後不持有對 game 的借用,才能進 &mut 階段)──
    let pot_chips = game.tree_config.starting_pot.max(0) as u32;
    let stack_chips = game.tree_config.effective_stack.max(0) as u32;
    let rake = game.tree_config.rake_rate as f32;

    let idx_oop = combo_indices(&game.private_cards[0]);
    let idx_ip = combo_indices(&game.private_cards[1]);

    let r_oop = scatter(&game.initial_weights[0], &idx_oop);
    let r_ip = scatter(&game.initial_weights[1], &idx_ip);

    let cc = &game.card_config;
    let mut board = vec![cc.flop[0], cc.flop[1], cc.flop[2]];
    if let Some(t) = cc.turn {
        board.push(t);
    }
    if let Some(r) = cc.river {
        board.push(r);
    }
    let street = match board.len() {
        3 => Street::Flop,
        4 => Street::Turn,
        _ => Street::River,
    };
    let acting_position = (game.node_arena[game.root_index].player & PLAYER_MASK) as usize;

    let x = pbs_features(&PbsInput {
        r_oop: &r_oop,
        r_ip: &r_ip,
        board: &board,
        street,
        acting_position,
        pot: pot_chips,
        stack: stack_chips,
        rake_rate: rake,
    });

    // ── phase 2:&mut 讀 → Y(root 每手 CFV ÷ pot)──
    let pot_f = pot_chips as f32;
    let evph_oop = game.expected_value_per_hand(0);
    let evph_ip = game.expected_value_per_hand(1);
    let y_oop = scatter_div(&evph_oop, &idx_oop, pot_f);
    let y_ip = scatter_div(&evph_ip, &idx_ip, pot_f);

    TrainingPair { x, y_oop, y_ip }
}

/// 解一個 spot 供匯出 —— 解算後端的**單一進入點**(CPU / GPU 由 `gpu` feature 決定);解完即可
/// [`extract_training_pair`]。兩後端皆收斂到同一 GTO 平均策略(GPU oracle gate 已驗 L2 一致 → 訓練標籤等價)。
///
/// - **預設(無 `gpu`)**:CPU [`SlabGame::solve`](slab_cfr::SlabGame::solve)(DCFR+ in-place),回 exploitability。
/// - **`gpu` feature**:[`solve_gpu_blob`](slab_cfr::SlabGame::solve_gpu_blob)(GPU wave 解)→
///   [`load_strategy_blob`](slab_cfr::SlabGame::load_strategy_blob)(注回 `node.strategy`;其 doc 保證注後
///   `expected_values` 與原解**逐位元相同** → `extract_training_pair` 的 `expected_value_per_hand` 即正確)→
///   回 `f32::NAN`(GPU wave 不算 exploitability)。river 樹小、VRAM 不緊 → 用 **f32(`fp16=false`)保標籤精度**。
#[cfg(not(feature = "gpu"))]
pub fn solve_for_export(game: &mut SlabGame, iters: u32) -> f32 {
    game.solve(iters, 0.0)
}

/// GPU 後端;見無 `gpu` 版 `solve_for_export` 的完整說明。
#[cfg(feature = "gpu")]
pub fn solve_for_export(game: &mut SlabGame, iters: u32) -> f32 {
    // f32(fp16=false):river 樹小、VRAM 不緊 → 標籤精度優先。失敗(rc<0=此 build 無 CUDA;rc>0=cudaError_t)
    // → panic(gpu build 明示要 GPU,靜默退化到錯誤標籤更糟)。
    let blob = game
        .solve_gpu_blob(iters, false)
        .unwrap_or_else(|rc| panic!("GPU solve 失敗 rc={rc}(rc<0=此 build 無 CUDA;rc>0=cudaError_t)"));
    // 注回 node.strategy:doc 保證注後 expected_values 與原解逐位元相同(GPU 累積策略 blob = strategy_blob 佈局)。
    game.load_strategy_blob(&blob);
    f32::NAN
}

/// 把一筆樣本以 flat little-endian f32 附加到 writer(`x ++ y_oop ++ y_ip`)。
/// 呼叫端應以 `BufWriter` 包裝以攤平 syscall。
pub fn append_pair<W: Write>(w: &mut W, pair: &TrainingPair) -> io::Result<()> {
    debug_assert_eq!(pair.x.len(), PBS_INPUT_DIM);
    debug_assert_eq!(pair.y_oop.len(), NUM_COMBOS);
    debug_assert_eq!(pair.y_ip.len(), NUM_COMBOS);
    let mut buf = Vec::with_capacity(RECORD_FLOATS * 4);
    for &v in pair.x.iter().chain(pair.y_oop.iter()).chain(pair.y_ip.iter()) {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    w.write_all(&buf)
}

/// `.bin` 資料集的 JSON sidecar(自描述,供 numpy/torch 端解讀)。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    /// 格式版本標籤。
    pub schema: String,
    /// X 維度(2920)。
    pub input_dim: usize,
    /// 單側 Y 維度(1326)。
    pub output_dim: usize,
    /// 每筆 f32 數量(= [`RECORD_FLOATS`])。
    pub record_floats: usize,
    /// 樣本數。
    pub num_samples: usize,
    /// 元素型別。
    pub dtype: String,
    /// 位元組序。
    pub byte_order: String,
    /// 每筆內部段落順序。
    pub layout: Vec<String>,
    /// Y 是否已 ÷ pot。
    pub pot_normalized: bool,
    /// reach 慣例(本產線:未正規化的 initial_weights = solver 實際所用)。
    pub reach: String,
}

impl Manifest {
    /// 以樣本數建一份標準 manifest。
    pub fn new(num_samples: usize) -> Self {
        Self {
            schema: "slab-nn-export/v1".to_string(),
            input_dim: PBS_INPUT_DIM,
            output_dim: NUM_COMBOS,
            record_floats: RECORD_FLOATS,
            num_samples,
            dtype: "f32".to_string(),
            byte_order: "little_endian".to_string(),
            layout: vec!["x".to_string(), "y_oop".to_string(), "y_ip".to_string()],
            pot_normalized: true,
            reach: "unnormalized_initial_weights".to_string(),
        }
    }
}

/// 把 manifest 以 pretty JSON 寫檔。
pub fn write_manifest_file(path: &Path, m: &Manifest) -> io::Result<()> {
    let json = serde_json::to_string_pretty(m)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    std::fs::write(path, json)
}

// ─────────────────────────────────────────────────────────────────────────────
// 取樣器 —— DeepStack 式隨機子博弈訓練樣本生成
//
// **方法學**:CFVnet 在**隨機 PBS**(隨機 board × 隨機 range)上訓練 → 學會泛化、非過擬合
// 單一 spot(對齊 DeepStack 的 random-range 子博弈訓練)。**spot 分佈是研究槓桿** —— 此為
// 可調基線:bet 樹 / pot / stack 由呼叫端 `TreeConfig` 固定(本 river PoC 變異來自 board×range);
// pot/stack/bet 多樣化、range 結構化(依手強度而非均勻)為後續旋鈕。
// PRNG 自帶(SplitMix64,無外部依賴)→ 守最小依賴紀律 + seed 固定 → 資料集可重現。
// ─────────────────────────────────────────────────────────────────────────────

/// 決定性 SplitMix64 PRNG(無外部依賴;同 seed → 同序列 → 資料集可重現)。
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// 以 seed 起始。
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// 下一個 u64(標準 SplitMix64 finalizer)。
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// `[0, 1)` 的 f32(取高 24 bit 當尾數)。
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }

    /// `[0, n)` 的 u64(n > 0)。
    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }
}

/// 取樣一個隨機 range:每 combo 以 `keep_prob` 機率納入,權重 ∈ (0, 1]。
pub fn sample_range(rng: &mut SplitMix64, keep_prob: f32) -> Range {
    let mut r = Range::new();
    for i in 0..52u8 {
        for j in (i + 1)..52u8 {
            if rng.next_f32() < keep_prob {
                let h = HoleCards::new(
                    Card::from_index(i).unwrap(),
                    Card::from_index(j).unwrap(),
                )
                .unwrap();
                r.set(h, rng.next_f32() * 0.999 + 0.001);
            }
        }
    }
    r
}

/// 取樣一個隨機 **river** spot(隨機 5 牌 board + 兩個隨機 range,共用呼叫端 `tree_config`)。
/// range 衝突致 `num_combinations == 0`(或建樹失敗)時回 `None` → 呼叫端重抽。
pub fn sample_river_game(rng: &mut SplitMix64, tree_config: &TreeConfig) -> Option<SlabGame> {
    // 5 張相異公共牌(rejection sampling)。
    let mut board = [0u8; 5];
    let mut k = 0usize;
    while k < 5 {
        let c = rng.below(52) as u8;
        if !board[..k].contains(&c) {
            board[k] = c;
            k += 1;
        }
    }
    // 每側 range 寬度隨機 ∈ [0.15, 0.50](控制手數 → 解算成本)。
    let kp0 = 0.15 + rng.next_f32() * 0.35;
    let kp1 = 0.15 + rng.next_f32() * 0.35;
    let card_config = CardConfig {
        range: [sample_range(rng, kp0), sample_range(rng, kp1)],
        flop: [
            Card::from_index(board[0]).unwrap(),
            Card::from_index(board[1]).unwrap(),
            Card::from_index(board[2]).unwrap(),
        ],
        turn: Some(Card::from_index(board[3]).unwrap()),
        river: Some(Card::from_index(board[4]).unwrap()),
    };
    let tree = ActionTree::new(tree_config.clone()).ok()?;
    SlabGame::new(card_config, tree).ok()
}

/// 把 `(seed, index, salt)` 混成獨立 u64 子 seed(SplitMix64 finalizer;供跨 spot 平行的決定性獨立 RNG)。
#[inline]
fn derive_seed(seed: u64, index: u64, salt: u64) -> u64 {
    let mut z = seed
        ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ salt.wrapping_mul(0xD1B5_4A32_D192_ED03);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// **跨 spot 平行生成用**:以 `(seed, index)` **決定性**取樣第 `index` 個 river spot —— 每 index 自帶獨立 RNG,
/// 故可 `rayon` 平行且**與執行緒數/序無關**(輸出可重現)。range 衝突致 `None` 時換 salt 內部重試至多 64 次;
/// 全失敗回 `None`(隨機 board 下極罕見)。
///
/// ⚠️ 與 [`sample_river_game`](self::sample_river_game)(單一序列 RNG)是**不同取樣序列** → 同 seed 下兩者
/// 產出的資料集**不可互相比較**;平行產線一律走本函式。
pub fn sample_river_game_seeded(seed: u64, index: u64, tree_config: &TreeConfig) -> Option<SlabGame> {
    const MAX_RETRY: u64 = 64;
    (0..MAX_RETRY).find_map(|salt| {
        let mut rng = SplitMix64::new(derive_seed(seed, index, salt));
        sample_river_game(&mut rng, tree_config)
    })
}

// ─────────────────────────────────────────────────────────────────────────────
// in-distribution range 取樣:從 preflop charts.json 的「真範圍」抽 OOP/IP,取代隨機-range
// (消 TB-2 OOD 保留、讓 net 學真實 spot;board 仍隨機)。承使用者裁決(2026-06-17)。
// ─────────────────────────────────────────────────────────────────────────────

/// 從 preflop `charts.json`(`{nodes:{name:{actions:{手牌類別:動作}}}}`)載入每節點的
/// **非-fold 範圍**(= 該位置實際遊玩的手 → in-dist range 來源池)。手牌類別清單組成 range 字串
/// 交 [`Range`] 解析器展開(pair=6 / suited=4 / offsuit=12 combo)。回各節點一個 `Range`(~68 個)。
pub fn load_chart_ranges(path: &str) -> Result<Vec<Range>, String> {
    let txt = std::fs::read_to_string(path).map_err(|e| format!("讀 {path}: {e}"))?;
    let v: serde_json::Value =
        serde_json::from_str(&txt).map_err(|e| format!("解析 {path}: {e}"))?;
    let nodes = v
        .get("nodes")
        .and_then(|n| n.as_object())
        .ok_or_else(|| "charts.json 缺 nodes 物件".to_string())?;
    let mut ranges = Vec::new();
    for (name, node) in nodes {
        let Some(actions) = node.get("actions").and_then(|a| a.as_object()) else {
            continue;
        };
        // 非-fold 類別 = 該節點實際遊玩的手(raise/call/3bet/4bet/... 皆納入,fold 排除)。
        let classes: Vec<&str> = actions
            .iter()
            .filter(|(_, act)| act.as_str().is_some_and(|s| s != "fold"))
            .map(|(cls, _)| cls.as_str())
            .collect();
        if classes.is_empty() {
            continue;
        }
        match classes.join(",").parse::<Range>() {
            Ok(r) => ranges.push(r),
            Err(e) => eprintln!("跳過節點 {name}:range 解析失敗 {e:?}"),
        }
    }
    if ranges.is_empty() {
        return Err("charts.json 無有效範圍(全節點解析失敗?)".into());
    }
    Ok(ranges)
}

/// in-dist 變體:board 隨機,兩側 range 從 `ranges`(preflop charts 真範圍池)各隨機挑一個。
/// 與 [`sample_river_game`] 同結構,僅 range 來源改為真範圍(消 OOD)。
pub fn sample_river_game_indist(
    rng: &mut SplitMix64,
    tree_config: &TreeConfig,
    ranges: &[Range],
) -> Option<SlabGame> {
    if ranges.is_empty() {
        return None;
    }
    let mut board = [0u8; 5];
    let mut k = 0usize;
    while k < 5 {
        let c = rng.below(52) as u8;
        if !board[..k].contains(&c) {
            board[k] = c;
            k += 1;
        }
    }
    let r0 = ranges[rng.below(ranges.len() as u64) as usize];
    let r1 = ranges[rng.below(ranges.len() as u64) as usize];
    let card_config = CardConfig {
        range: [r0, r1],
        flop: [
            Card::from_index(board[0]).unwrap(),
            Card::from_index(board[1]).unwrap(),
            Card::from_index(board[2]).unwrap(),
        ],
        turn: Some(Card::from_index(board[3]).unwrap()),
        river: Some(Card::from_index(board[4]).unwrap()),
    };
    let tree = ActionTree::new(tree_config.clone()).ok()?;
    SlabGame::new(card_config, tree).ok()
}

/// in-dist 跨 spot 平行生成用(決定性,同 [`sample_river_game_seeded`] 語義,range 改真範圍池)。
pub fn sample_river_game_seeded_indist(
    seed: u64,
    index: u64,
    tree_config: &TreeConfig,
    ranges: &[Range],
) -> Option<SlabGame> {
    const MAX_RETRY: u64 = 64;
    (0..MAX_RETRY).find_map(|salt| {
        let mut rng = SplitMix64::new(derive_seed(seed, index, salt));
        sample_river_game_indist(&mut rng, tree_config, ranges)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use slab_cfr::CardConfig;
    use slab_core::{Range, Rank, Suit};
    use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
    use slab_tree::bet_size::BetSizeOptions;

    /// 窄 range 的小 river spot(數十手 → 解算瞬間完成)。
    fn tiny_river_game() -> SlabGame {
        let card_config = CardConfig {
            range: [
                "QQ+,AKs".parse::<Range>().unwrap(),
                "KK+,AQs+".parse::<Range>().unwrap(),
            ],
            flop: [
                Card::new(Rank::Ten, Suit::Diamonds),
                Card::new(Rank::Nine, Suit::Diamonds),
                Card::new(Rank::Six, Suit::Hearts),
            ],
            turn: Some(Card::new(Rank::Queen, Suit::Clubs)),
            river: Some(Card::new(Rank::Two, Suit::Clubs)),
        };
        let bet = BetSizeOptions::try_from(("60%, a", "2.5x")).unwrap();
        let config = TreeConfig {
            initial_state: BoardState::River,
            starting_pot: 100,
            effective_stack: 200,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: Default::default(),
            turn_bet_sizes: [bet.clone(), bet.clone()],
            river_bet_sizes: [bet.clone(), bet.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: None,
            add_allin_threshold: 1.5,
            force_allin_threshold: 0.15,
            merging_threshold: 0.1,
        };
        let tree = ActionTree::new(config).unwrap();
        SlabGame::new(card_config, tree).unwrap()
    }

    fn bits_eq(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    #[test]
    fn dims_and_record_layout() {
        assert_eq!(RECORD_FLOATS, 5572);
        let mut game = tiny_river_game();
        game.solve(32, 0.0);
        let pair = extract_training_pair(&mut game);
        assert_eq!(pair.x.len(), PBS_INPUT_DIM);
        assert_eq!(pair.y_oop.len(), NUM_COMBOS);
        assert_eq!(pair.y_ip.len(), NUM_COMBOS);
    }

    /// gate C 對齊:Y 必須逐位元等於 `expected_value_per_hand` ÷ pot,scatter 到 1326。
    #[test]
    fn y_is_expected_value_per_hand_over_pot_bit_identical() {
        let mut game = tiny_river_game();
        game.solve(64, 0.0);
        let pair = extract_training_pair(&mut game);

        let pot = game.tree_config.starting_pot as f32;
        for player in 0..2 {
            let idx = combo_indices(&game.private_cards[player]);
            let evph = game.expected_value_per_hand(player);
            let mut expect = vec![0.0f32; NUM_COMBOS];
            for (&v, &k) in evph.iter().zip(idx.iter()) {
                expect[k] = v / pot;
            }
            let got = if player == 0 { &pair.y_oop } else { &pair.y_ip };
            assert!(bits_eq(got, &expect), "player {player} Y 非逐位元對齊 evph/pot");
        }
    }

    /// X 的 reach 段(前 2×1326)必須逐位元等於 scatter 後的 initial_weights。
    #[test]
    fn x_reach_segment_matches_initial_weights() {
        let mut game = tiny_river_game();
        game.solve(16, 0.0);
        let idx_oop = combo_indices(&game.private_cards[0]);
        let idx_ip = combo_indices(&game.private_cards[1]);
        let exp_oop = scatter(&game.initial_weights[0], &idx_oop);
        let exp_ip = scatter(&game.initial_weights[1], &idx_ip);

        let pair = extract_training_pair(&mut game);
        assert!(bits_eq(&pair.x[0..NUM_COMBOS], &exp_oop), "r_oop 段不符");
        assert!(bits_eq(&pair.x[NUM_COMBOS..2 * NUM_COMBOS], &exp_ip), "r_ip 段不符");
        // reach 質量守恆:scatter 不增減總和。
        let s_in: f64 = game.initial_weights[0].iter().map(|&w| w as f64).sum();
        let s_out: f64 = exp_oop.iter().map(|&w| w as f64).sum();
        assert!((s_in - s_out).abs() < 1e-6, "reach 總和漂移");
    }

    #[test]
    fn deterministic() {
        let mut game = tiny_river_game();
        game.solve(48, 0.0);
        let a = extract_training_pair(&mut game);
        let b = extract_training_pair(&mut game);
        assert!(bits_eq(&a.x, &b.x));
        assert!(bits_eq(&a.y_oop, &b.y_oop));
        assert!(bits_eq(&a.y_ip, &b.y_ip));
    }

    #[test]
    fn append_pair_byte_len_and_roundtrip() {
        let mut game = tiny_river_game();
        game.solve(16, 0.0);
        let pair = extract_training_pair(&mut game);
        let mut buf: Vec<u8> = Vec::new();
        append_pair(&mut buf, &pair).unwrap();
        assert_eq!(buf.len(), RECORD_FLOATS * 4);
        // 首 f32 = x[0]。
        let first = f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        assert_eq!(first.to_bits(), pair.x[0].to_bits());
    }

    #[test]
    fn manifest_roundtrips() {
        let m = Manifest::new(7);
        let json = serde_json::to_string(&m).unwrap();
        let back: Manifest = serde_json::from_str(&json).unwrap();
        assert_eq!(back.num_samples, 7);
        assert_eq!(back.input_dim, PBS_INPUT_DIM);
        assert_eq!(back.output_dim, NUM_COMBOS);
        assert_eq!(back.record_floats, RECORD_FLOATS);
        assert!(back.pot_normalized);
    }

    // ── 取樣器 ──
    fn sampler_tree_config() -> TreeConfig {
        let bet = BetSizeOptions::try_from(("60%, a", "2.5x")).unwrap();
        TreeConfig {
            initial_state: BoardState::River,
            starting_pot: 100,
            effective_stack: 200,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: Default::default(),
            turn_bet_sizes: [bet.clone(), bet.clone()],
            river_bet_sizes: [bet.clone(), bet.clone()],
            turn_donk_sizes: None,
            river_donk_sizes: None,
            add_allin_threshold: 1.5,
            force_allin_threshold: 0.15,
            merging_threshold: 0.1,
        }
    }

    fn first_sampled_game(seed: u64, tc: &TreeConfig) -> SlabGame {
        let mut rng = SplitMix64::new(seed);
        for _ in 0..200 {
            if let Some(g) = sample_river_game(&mut rng, tc) {
                return g;
            }
        }
        panic!("200 次抽樣都建樹失敗(seed={seed})");
    }

    #[test]
    fn splitmix_deterministic() {
        let mut a = SplitMix64::new(12345);
        let mut b = SplitMix64::new(12345);
        let mut c = SplitMix64::new(99999);
        let xa: Vec<u64> = (0..8).map(|_| a.next_u64()).collect();
        let xb: Vec<u64> = (0..8).map(|_| b.next_u64()).collect();
        let xc: Vec<u64> = (0..8).map(|_| c.next_u64()).collect();
        assert_eq!(xa, xb, "同 seed → 同序");
        assert_ne!(xa, xc, "不同 seed → 不同序");
        let mut r = SplitMix64::new(7);
        for _ in 0..1000 {
            let f = r.next_f32();
            assert!((0.0..1.0).contains(&f), "next_f32 須 ∈ [0,1):{f}");
        }
    }

    #[test]
    fn sampled_river_game_extracts_well_formed_pair() {
        let tc = sampler_tree_config();
        let mut game = first_sampled_game(2026, &tc);
        game.solve(16, 0.0);
        let pair = extract_training_pair(&mut game);
        assert_eq!(pair.x.len(), PBS_INPUT_DIM);
        assert_eq!(pair.y_oop.len(), NUM_COMBOS);
        assert_eq!(pair.y_ip.len(), NUM_COMBOS);
    }

    #[test]
    fn sampler_is_seed_deterministic_end_to_end() {
        let tc = sampler_tree_config();
        let mut g1 = first_sampled_game(555, &tc);
        let mut g2 = first_sampled_game(555, &tc);
        g1.solve(24, 0.0);
        g2.solve(24, 0.0);
        let p1 = extract_training_pair(&mut g1);
        let p2 = extract_training_pair(&mut g2);
        assert!(bits_eq(&p1.x, &p2.x), "同 seed X 應逐位元相同");
        assert!(bits_eq(&p1.y_oop, &p2.y_oop), "同 seed Y_oop 應逐位元相同");
        assert!(bits_eq(&p1.y_ip, &p2.y_ip), "同 seed Y_ip 應逐位元相同");
    }

    /// in-dist:載入真 `charts.json`(相對 crate manifest dir)→ 驗 ≥50 節點範圍 → 決定性取樣 +
    /// 抽 pair。同時鐵證 [`Range`] 解析器能吃 charts 的類別清單(pair/suited/offsuit)。
    #[test]
    fn indist_chart_ranges_load_and_sample() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../preflop_charts/charts.json");
        let ranges = match load_chart_ranges(path) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("跳過 indist 測試(charts.json 不可讀):{e}");
                return;
            }
        };
        assert!(ranges.len() >= 50, "應載入 ≥50 個節點範圍,實得 {}", ranges.len());
        let tc = sampler_tree_config();
        let mut game = (0..64u64)
            .find_map(|i| sample_river_game_seeded_indist(2026, i, &tc, &ranges))
            .expect("in-dist 取樣應成功");
        assert!(!game.private_cards[0].is_empty() && !game.private_cards[1].is_empty());
        game.solve(8, 0.0);
        let pair = extract_training_pair(&mut game);
        assert_eq!(pair.x.len(), PBS_INPUT_DIM);
        assert_eq!(pair.y_oop.len(), NUM_COMBOS);
    }
}
