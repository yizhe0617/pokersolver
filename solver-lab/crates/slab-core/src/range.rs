//! 手牌範圍:對底牌組合的權重分佈。
//!
//! `C(52, 2) = 1326` 個組合。[`combo_index`] 提供穩定的 `0..1326` 索引,供日後
//! 陣列式(而非 HashMap)的高效儲存使用;M0 先用 HashMap 表達語意。

use crate::card::NUM_CARDS;
use crate::hand::HoleCards;
use std::collections::HashMap;

/// 底牌組合總數 `C(52, 2) = 1326`。
pub const NUM_COMBOS: usize = NUM_CARDS * (NUM_CARDS - 1) / 2;

/// 把一手底牌映成 `0..NUM_COMBOS` 的穩定索引(上三角編號)。
///
/// 對 `lo < hi`(`HoleCards` 保證)的兩張牌索引 `(i, j)`:
/// `index = i * NUM_CARDS - i*(i+1)/2 + (j - i - 1)`。
///
/// ✅ **與 postflop-solver `card_pair_to_index(c1,c2) = c1*(101-c1)/2 + c2 - 1` 數學等價**
/// (恆等式 `i*52 - i(i+1)/2 + (j-i-1) ≡ i*(101-i)/2 + j - 1`;已**逐值**驗證,見
/// `lib.rs::tests::combo_index_matches_oracle_formula`)→ 與 oracle 對照位址無需轉換層。
pub fn combo_index(h: HoleCards) -> usize {
    let [lo, hi] = h.cards();
    let i = lo.index() as usize;
    let j = hi.index() as usize;
    i * NUM_CARDS - i * (i + 1) / 2 + (j - i - 1)
}

/// 手牌範圍:每個底牌組合一個權重(`0.0..=1.0`);未列出者視為 `0`。
#[derive(Debug, Clone, Default)]
pub struct Range {
    weights: HashMap<HoleCards, f32>,
}

impl Range {
    pub fn new() -> Range {
        Range {
            weights: HashMap::new(),
        }
    }

    /// 設定某組合的權重;`w <= 0` 視為移除。
    pub fn set(&mut self, h: HoleCards, w: f32) {
        if w > 0.0 {
            self.weights.insert(h, w);
        } else {
            self.weights.remove(&h);
        }
    }

    pub fn weight(&self, h: HoleCards) -> f32 {
        self.weights.get(&h).copied().unwrap_or(0.0)
    }

    /// 範圍內非零組合數。
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&HoleCards, &f32)> {
        self.weights.iter()
    }
}
