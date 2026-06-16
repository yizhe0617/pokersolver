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
use slab_cfr::SlabGame;
use slab_core::{combo_index, Card, HoleCards, Street, NUM_COMBOS, PLAYER_MASK};
use slab_nn::{pbs_features, PbsInput, PBS_INPUT_DIM};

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
}
