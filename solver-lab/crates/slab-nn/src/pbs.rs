//! PBS(public belief state)特徵向量化 —— Tier B CFVnet 的硬輸入契約。
//!
//! **2920 維 schema(draft-0.5 §3.1.2,與 §3.3.1 訓練表統一)**:
//!
//! | 區段 | 維度 | 偏移 |
//! |------|------|------|
//! | r_oop(OOP reach) | 1326 | 0 |
//! | r_ip(IP reach) | 1326 | 1326 |
//! | board(5×52 one-hot,未發 slot = 全 0) | 260 | 2652 |
//! | street one-hot(flop/turn/river) | 3 | 2912 |
//! | position one-hot(行動視角 OOP/IP) | 2 | 2915 |
//! | pot_fraction = pot/(pot+2·stack) | 1 | 2917 |
//! | spr = stack/pot | 1 | 2918 |
//! | rake_rate | 1 | 2919 |
//!
//! 合計 = **2920**。
//!
//! ⚠️ 此為 NN input 層 / exporter / ONNX 介面的**硬契約**:訓練端與推論端**必須**共用同一 schema
//! ([`pbs_features`] 為唯一真實來源)。任何 exporter 產出維度須 `== PBS_INPUT_DIM`。

use slab_core::{Card, Street, NUM_COMBOS};

/// PBS 特徵總維度(硬契約;見模組頂註表)。
pub const PBS_INPUT_DIM: usize = 2920;

// 區段偏移(內部常數;見模組表)。
const OFF_R_OOP: usize = 0;
const OFF_R_IP: usize = NUM_COMBOS; // 1326
const OFF_BOARD: usize = NUM_COMBOS * 2; // 2652
const OFF_STREET: usize = OFF_BOARD + 5 * 52; // 2912
const OFF_POSITION: usize = OFF_STREET + 3; // 2915
const OFF_POT_FRAC: usize = OFF_POSITION + 2; // 2917
const OFF_SPR: usize = OFF_POT_FRAC + 1; // 2918
const OFF_RAKE: usize = OFF_SPR + 1; // 2919
// 編譯期自證 schema 區段加總 == PBS_INPUT_DIM(任一偏移改動而忘記同步即編譯失敗)。
const _: () = assert!(OFF_RAKE + 1 == PBS_INPUT_DIM);

/// PBS 特徵化的輸入(slab-core 型別;不綁 `SlabGame` / `SpotConfig` → slab-nn 只依賴 slab-core)。
pub struct PbsInput<'a> {
    /// OOP reach 向量,長度 `NUM_COMBOS`(`Range::raw_data()`)。
    pub r_oop: &'a [f32],
    /// IP reach 向量,長度 `NUM_COMBOS`。
    pub r_ip: &'a [f32],
    /// 已發公共牌(3..=5 張;flop/turn/river 依序)。
    pub board: &'a [Card],
    /// 當前街道。
    pub street: Street,
    /// 行動視角:0=OOP、1=IP。
    pub acting_position: usize,
    /// 底池(籌碼)。
    pub pot: u32,
    /// 有效籌碼(籌碼)。
    pub stack: u32,
    /// rake 比例(無 rake = 0.0)。
    pub rake_rate: f32,
}

/// 把 PBS 編成 [`PBS_INPUT_DIM`] 維 f32 特徵向量(唯一真實來源)。
///
/// # Panics
/// `r_oop` / `r_ip` 長度非 `NUM_COMBOS`,或 `board` 超過 5 張。
pub fn pbs_features(input: &PbsInput) -> Vec<f32> {
    assert_eq!(input.r_oop.len(), NUM_COMBOS, "r_oop 須 {NUM_COMBOS} 長");
    assert_eq!(input.r_ip.len(), NUM_COMBOS, "r_ip 須 {NUM_COMBOS} 長");
    assert!(input.board.len() <= 5, "board ≤ 5 張");

    let mut v = vec![0.0f32; PBS_INPUT_DIM];
    v[OFF_R_OOP..OFF_R_OOP + NUM_COMBOS].copy_from_slice(input.r_oop);
    v[OFF_R_IP..OFF_R_IP + NUM_COMBOS].copy_from_slice(input.r_ip);
    // board:每張牌一個 52-one-hot slot(未發 slot 留全 0)。
    for (slot, c) in input.board.iter().enumerate() {
        v[OFF_BOARD + slot * 52 + c.index() as usize] = 1.0;
    }
    // street one-hot。
    let s = match input.street {
        Street::Flop => 0,
        Street::Turn => 1,
        Street::River => 2,
    };
    v[OFF_STREET + s] = 1.0;
    // position one-hot(行動視角)。
    v[OFF_POSITION + (input.acting_position & 1)] = 1.0;
    // 純量特徵(pot=0 等退化情形回 0,避免除零)。
    let (pot, stack) = (input.pot as f32, input.stack as f32);
    v[OFF_POT_FRAC] = if pot + 2.0 * stack > 0.0 { pot / (pot + 2.0 * stack) } else { 0.0 };
    v[OFF_SPR] = if pot > 0.0 { stack / pot } else { 0.0 };
    v[OFF_RAKE] = input.rake_rate;
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reach(val: f32) -> Vec<f32> {
        vec![val; NUM_COMBOS]
    }

    #[test]
    fn dim_and_segment_sum() {
        assert_eq!(PBS_INPUT_DIM, 2920);
        assert_eq!(OFF_RAKE + 1, PBS_INPUT_DIM);
        // 1326 + 1326 + 260 + 3 + 2 + 1 + 1 + 1 = 2920
        assert_eq!(NUM_COMBOS * 2 + 5 * 52 + 3 + 2 + 1 + 1 + 1, PBS_INPUT_DIM);
    }

    #[test]
    // board 斷言刻意用 `OFF_BOARD + slot*52 + card` 形式表達 one-hot 佈局;
    // slot 0/1 的 `0*52`/`1*52` 為可讀性(非真要計算)→ 允許 identity_op/erasing_op。
    #[allow(clippy::identity_op, clippy::erasing_op)]
    fn flop_layout_is_correct() {
        let r_oop = reach(0.3);
        let r_ip = reach(0.7);
        let board = [
            Card::from_index(0).unwrap(),
            Card::from_index(5).unwrap(),
            Card::from_index(10).unwrap(),
        ];
        let inp = PbsInput {
            r_oop: &r_oop,
            r_ip: &r_ip,
            board: &board,
            street: Street::Flop,
            acting_position: 1,
            pot: 200,
            stack: 900,
            rake_rate: 0.0,
        };
        let v = pbs_features(&inp);
        assert_eq!(v.len(), PBS_INPUT_DIM);
        // reach 區段。
        assert!(v[OFF_R_OOP..OFF_R_OOP + NUM_COMBOS].iter().all(|&x| x == 0.3));
        assert!(v[OFF_R_IP..OFF_R_IP + NUM_COMBOS].iter().all(|&x| x == 0.7));
        // board:3 slot 各一個 one-hot,slot 3/4 全 0。
        assert_eq!(v[OFF_BOARD + 0 * 52 + 0], 1.0);
        assert_eq!(v[OFF_BOARD + 1 * 52 + 5], 1.0);
        assert_eq!(v[OFF_BOARD + 2 * 52 + 10], 1.0);
        assert_eq!(v[OFF_BOARD + 3 * 52..OFF_STREET].iter().filter(|&&x| x != 0.0).count(), 0);
        assert_eq!(v[OFF_BOARD..OFF_STREET].iter().filter(|&&x| x == 1.0).count(), 3);
        // street = flop。
        assert_eq!(v[OFF_STREET], 1.0);
        assert_eq!(v[OFF_STREET + 1], 0.0);
        assert_eq!(v[OFF_STREET + 2], 0.0);
        // position = IP。
        assert_eq!(v[OFF_POSITION + 1], 1.0);
        assert_eq!(v[OFF_POSITION], 0.0);
        // 純量。
        assert!((v[OFF_POT_FRAC] - 200.0 / (200.0 + 1800.0)).abs() < 1e-6);
        assert!((v[OFF_SPR] - 900.0 / 200.0).abs() < 1e-6);
        assert_eq!(v[OFF_RAKE], 0.0);
    }

    #[test]
    fn river_board_and_rake() {
        let r = reach(0.0);
        let board: Vec<Card> = (0..5u8).map(|i| Card::from_index(i * 3).unwrap()).collect();
        let inp = PbsInput {
            r_oop: &r,
            r_ip: &r,
            board: &board,
            street: Street::River,
            acting_position: 0,
            pot: 100,
            stack: 100,
            rake_rate: 0.05,
        };
        let v = pbs_features(&inp);
        assert_eq!(v[OFF_STREET + 2], 1.0); // river
        assert_eq!(v[OFF_BOARD..OFF_STREET].iter().filter(|&&x| x == 1.0).count(), 5);
        assert_eq!(v[OFF_POSITION], 1.0); // OOP
        assert_eq!(v[OFF_RAKE], 0.05);
        assert!((v[OFF_SPR] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn deterministic() {
        let r = reach(0.5);
        let board = [
            Card::from_index(0).unwrap(),
            Card::from_index(1).unwrap(),
            Card::from_index(2).unwrap(),
        ];
        let inp = PbsInput {
            r_oop: &r,
            r_ip: &r,
            board: &board,
            street: Street::Flop,
            acting_position: 0,
            pot: 50,
            stack: 200,
            rake_rate: 0.0,
        };
        assert_eq!(pbs_features(&inp), pbs_features(&inp));
    }

    #[test]
    #[should_panic]
    fn wrong_reach_len_panics() {
        let short = vec![0.0; 10];
        let r = reach(0.0);
        let board = [
            Card::from_index(0).unwrap(),
            Card::from_index(1).unwrap(),
            Card::from_index(2).unwrap(),
        ];
        let inp = PbsInput {
            r_oop: &short,
            r_ip: &r,
            board: &board,
            street: Street::Flop,
            acting_position: 0,
            pot: 50,
            stack: 200,
            rake_rate: 0.0,
        };
        let _ = pbs_features(&inp);
    }
}
