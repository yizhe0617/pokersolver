// 📌 來源 postflop-solver/src/action_tree.rs:16-44
//!
//! 玩家動作型別,逐字對齊 oracle `action_tree.rs:17-44`。
//!
//! 金額欄位改為 **i32**(與 oracle 一致);`Chance` 攜帶 `slab_core::Card`
//! (oracle 原為 `u8` 別名,但編碼相同:`rank*4+suit`,無需轉換層)。
//! `Default = None`(對應 oracle `#[default] None`)。

use crate::card::Card;

/// 後翻決策動作。
///
/// 照搬 oracle `action_tree.rs:17-44`(僅將 `Card = u8` 換成 `slab_core::Card`)。
// 📌 來源 action_tree.rs:17-44
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Action {
    /// 預設值(節點初始化用)。
    // 📌 action_tree.rs:21-22
    #[default]
    None,

    /// 蓋牌。
    // 📌 action_tree.rs:24-25
    Fold,

    /// 過牌。
    // 📌 action_tree.rs:27-28
    Check,

    /// 跟注。
    // 📌 action_tree.rs:30-31
    Call,

    /// 下注,攜帶籌碼量(i32,to-amount)。
    // 📌 action_tree.rs:33-34
    Bet(i32),

    /// 加注,攜帶籌碼量(i32,to-amount)。
    // 📌 action_tree.rs:36-37
    Raise(i32),

    /// 全押,攜帶籌碼量(i32,to-amount)。
    // 📌 action_tree.rs:39-40
    AllIn(i32),

    /// 發牌(turn 或 river):攜帶所發的牌。
    /// oracle 原型為 `Chance(Card)`,其中 `Card = u8`;
    /// 此處改為 `slab_core::Card`(相同編碼 `rank*4+suit`)。
    // 📌 action_tree.rs:42-43
    Chance(Card),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Card;

    /// 確認 Default = None。
    #[test]
    fn action_default_is_none() {
        assert_eq!(Action::default(), Action::None);
    }

    /// 確認判別式排序(None < Fold < Check < Call < Bet < Raise < AllIn < Chance)。
    // 📌 對應 oracle derive(PartialOrd, Ord) 的判別式排序語義
    #[test]
    fn action_discriminant_order() {
        assert!(Action::None < Action::Fold);
        assert!(Action::Fold < Action::Check);
        assert!(Action::Check < Action::Call);
        assert!(Action::Call < Action::Bet(0));
        assert!(Action::Bet(0) < Action::Raise(0));
        assert!(Action::Raise(0) < Action::AllIn(0));
        // 同判別式:金額大者排後
        assert!(Action::Bet(100) < Action::Bet(200));
        assert!(Action::AllIn(900) < Action::Chance(Card::from_index(0).unwrap()));
    }

    /// 確認 Chance 攜帶的 Card 可正確比較。
    #[test]
    fn action_chance_carries_card() {
        let c0 = Card::from_index(0).unwrap();
        let c1 = Card::from_index(1).unwrap();
        assert_eq!(Action::Chance(c0), Action::Chance(c0));
        assert!(Action::Chance(c0) < Action::Chance(c1));
    }

    /// 確認 Copy/Clone 可用。
    #[test]
    fn action_is_copy() {
        let a = Action::Bet(120);
        let b = a; // Copy
        assert_eq!(a, b);
    }

    /// 確認金額型別為 i32(負值合法,不應編譯失敗)。
    #[test]
    fn action_amount_is_i32() {
        // 負值在 oracle 內部不出現,但型別本身需接受 i32
        let _ = Action::Bet(-1_i32);
        let _ = Action::Raise(i32::MAX);
        let _ = Action::AllIn(0_i32);
    }
}
