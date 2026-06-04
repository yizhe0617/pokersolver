//! 玩家動作。下注/加注金額以籌碼(chips)表示;尺寸樹(bet sizing)由 `slab-tree` 設定。

/// 後翻決策動作。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Fold,
    Check,
    Call,
    /// 下注到指定籌碼量。
    Bet(u32),
    /// 加注到指定籌碼量(to-amount)。
    Raise(u32),
    AllIn,
}
