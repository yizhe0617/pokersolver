//! 一個 HU 後翻求解局面(spot)。
//!
//! M0 驗收點:本型別足以表示一個 HU 後翻 spot。

use crate::board::Board;
use crate::range::Range;

/// Bunching 輸入(M2 才用):`≤4` 家(6-max 場景)蓋牌範圍。
///
/// ⚠️ 棄牌範圍只作**牌庫條件化(card-removal)**,**非賽局樹玩家**——那 `≤4` 家不進
/// 賽局樹、無決策節點、無策略,只改變「剩餘牌庫機率」;被解的賽局仍嚴格是 2 人。
/// 詳見架構書 §1.1 / §6。
#[derive(Debug, Clone, Default)]
pub struct Bunching {
    /// `0..=4` 家蓋牌範圍。空 = 等同未開 bunching。
    pub fold_ranges: Vec<Range>,
}

impl Bunching {
    /// 6-max 下 HU 之外最多 4 家蓋牌。
    pub const MAX_FOLDERS: usize = 4;

    /// 蓋牌家數須 `<= MAX_FOLDERS`,否則回傳 `None`。
    pub fn new(fold_ranges: Vec<Range>) -> Option<Bunching> {
        if fold_ranges.len() <= Self::MAX_FOLDERS {
            Some(Bunching { fold_ranges })
        } else {
            None
        }
    }

    /// 是否實際帶有蓋牌資訊。
    pub fn is_active(&self) -> bool {
        !self.fold_ranges.is_empty()
    }
}

/// HU(2 人)後翻局面。`oop` = 先動方(out of position),`ip` = 後動方(in position)。
#[derive(Debug, Clone)]
pub struct Spot {
    pub board: Board,
    pub oop_range: Range,
    pub ip_range: Range,
    /// 起始底池(籌碼)。
    pub starting_pot: u32,
    /// 有效堆疊(籌碼)。
    pub effective_stack: u32,
    /// `None` = M1(均勻牌庫,**不含**任何棄牌範圍);`Some` = M2(牌庫條件化)。
    pub bunching: Option<Bunching>,
}
