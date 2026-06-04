//! 底牌(hold'em 兩張手牌)。

use crate::card::Card;

/// 一手底牌(兩張不同的牌,無序)。內部保證 `lo < hi`(以索引排序),便於組合索引。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HoleCards {
    lo: Card,
    hi: Card,
}

impl HoleCards {
    /// 建立底牌;兩張相同回傳 `None`。自動排序成 `lo < hi`。
    pub fn new(a: Card, b: Card) -> Option<HoleCards> {
        match a.index().cmp(&b.index()) {
            std::cmp::Ordering::Less => Some(HoleCards { lo: a, hi: b }),
            std::cmp::Ordering::Greater => Some(HoleCards { lo: b, hi: a }),
            std::cmp::Ordering::Equal => None,
        }
    }

    /// 兩張牌,保證 `[lo, hi]` 且 `lo < hi`。
    pub fn cards(self) -> [Card; 2] {
        [self.lo, self.hi]
    }

    pub fn contains(self, c: Card) -> bool {
        self.lo == c || self.hi == c
    }
}
