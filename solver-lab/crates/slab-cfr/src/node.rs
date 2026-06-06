// 📌 來源 postflop-solver/src/game/mod.rs:117-143 (PostFlopNode 結構體定義)
// 📌 來源 postflop-solver/src/game/node.rs:6-205 (GameNode impl)
//
// 移植說明(C1):
//   oracle PostFlopNode 以 *mut u8 raw pointer + 全域 storage Vec 管理策略/遺憾資料;
//   slab-cfr SlabNode 改為「每節點自有 Vec<f32>」(per-node storage),
//   完全消除 raw pointer、RefCell、全域別名問題(R5-H2 / R7-RUST-2)。
//   children 欄位改為 Range<usize>,索引進 SlabGame::node_arena。
//   turn/river 以 Option<Card> 表示 NOT_DEALT(N-M3 決策)。
//   num_actions 以 usize 儲存,取代 oracle 的 num_children: u16。

use slab_core::{
    game::{
        GameNode,
        PLAYER_TERMINAL_FLAG, PLAYER_CHANCE_FLAG,
    },
    Action, Card,
};
use std::cell::UnsafeCell;
use std::ops::Range;

// ─────────────────────────────────────────────────────────────────────────────
// CellVec — per-node 儲存的內部可變包裝(M1-X3 rayon 前置)
// ─────────────────────────────────────────────────────────────────────────────

/// `Vec<f32>` 的內部可變包裝,讓 solver 能透過 **`&SlabNode`(共享)** 寫入節點儲存,
/// 從而把 chance fanout 的不相交子樹分派到多執行緒(rayon)。
///
/// # 安全不變量(SAFETY)
/// 對任一 `CellVec`,**任一時刻至多一個執行緒**呼叫 [`as_mut_slice`](Self::as_mut_slice),
/// 且該期間無其他 `as_slice`/`as_mut_slice` 並行存取同一 `CellVec`。solver 的保證:
/// 1. 每節點儲存僅由「到達該節點的唯一遞迴路徑」存取(樹 → 每節點恰一父路徑);
/// 2. 平行只發生在 chance 分支,各 task 操作**不相交子樹**(無共享節點);
/// 3. 雙玩家 pass(player 0/1)序列執行,非並行。
///
/// 故同一節點儲存恆由 ≤1 執行緒存取 → UnsafeCell 使 aliased 存取已定義、無資料競爭。
/// **對齊 oracle 的 `MutexLike`(本質即不上鎖的 `UnsafeCell`,依同樣的不相交性保證安全)。**
/// 這是 M1-X3 為平行化、對「零 unsafe / per-node 儲存」原則的受控破例(使用者拍板)。
#[derive(Default)]
pub struct CellVec(UnsafeCell<Vec<f32>>);

impl CellVec {
    /// 空 `CellVec`。
    #[inline]
    pub fn new() -> Self {
        Self(UnsafeCell::new(Vec::new()))
    }

    /// 唯讀切片。SAFETY:見型別不變量(此 `CellVec` 當下無並行 `as_mut_slice`)。
    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        unsafe { &*self.0.get() }
    }

    /// 從 `&self` 取**可變**切片(內部可變)。
    /// SAFETY:呼叫端須保證此節點儲存當下無其他執行緒存取(見型別不變量;solver 以子樹不相交 + 唯一路徑保證)。
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub fn as_mut_slice(&self) -> &mut [f32] {
        unsafe { &mut *self.0.get() }
    }

    /// 取底層 `Vec` 的 `&mut`(需 `&mut self` → 安全,無 unsafe;供 resize/初始化)。
    #[inline]
    pub fn vec_mut(&mut self) -> &mut Vec<f32> {
        self.0.get_mut()
    }

    /// 元素數。
    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// 是否為空。
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl From<Vec<f32>> for CellVec {
    #[inline]
    fn from(v: Vec<f32>) -> Self {
        Self(UnsafeCell::new(v))
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// CompCell<T> — int16/u16 壓縮儲存的內部可變包裝(Phase D)
// ─────────────────────────────────────────────────────────────────────────────

/// 壓縮儲存單元:`Vec<T>`(i16/u16)+ per-node `scale: f32`,兩者皆內部可變,
/// 讓 solver 能透過 **`&SlabNode`(共享)** 在 chance fanout 平行路徑寫入(同 [`CellVec`] 不變量)。
///
/// # 為何 scale 也需 `UnsafeCell`(證明軌陷阱⑤)
/// oracle 透過 `&mut node` 寫 scale;我們的熱路徑只有 `&arena[idx]`(共享),
/// 故 `scale` 必須包進 `UnsafeCell` 才能從 `&self` 安全寫入(plain f32 從 `&self` 寫 = UB)。
/// `data` 與 `scale` 永遠由同一執行緒在同一節點 pass 中成對更新 → 同 [`CellVec`] 的
/// 「任一節點儲存任一時刻 ≤1 執行緒」不變量覆蓋,無資料競爭。
pub struct CompCell<T> {
    data: UnsafeCell<Vec<T>>,
    scale: UnsafeCell<f32>,
}

impl<T> Default for CompCell<T> {
    #[inline]
    fn default() -> Self {
        Self { data: UnsafeCell::new(Vec::new()), scale: UnsafeCell::new(0.0) }
    }
}

impl<T> CompCell<T> {
    /// 唯讀整數切片。SAFETY:見型別不變量。
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        unsafe { &*self.data.get() }
    }

    /// 從 `&self` 取可變整數切片(內部可變;熱路徑 re-encode 用)。
    /// SAFETY:呼叫端保證此節點儲存當下無其他執行緒存取(solver 子樹不相交 + 唯一路徑)。
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub fn as_mut_slice(&self) -> &mut [T] {
        unsafe { &mut *self.data.get() }
    }

    /// 取底層 `Vec` 的 `&mut`(需 `&mut self` → 安全;供 allocate 時 resize)。
    #[inline]
    pub fn data_mut(&mut self) -> &mut Vec<T> {
        self.data.get_mut()
    }

    /// 讀 scale。
    #[inline]
    pub fn scale(&self) -> f32 {
        unsafe { *self.scale.get() }
    }

    /// 從 `&self` 寫 scale(內部可變;熱路徑 re-encode 用)。SAFETY:同型別不變量。
    #[inline]
    pub fn set_scale(&self, s: f32) {
        unsafe { *self.scale.get() = s }
    }

    /// 從 `&mut self` 寫 scale(安全路徑,無 unsafe;供 allocate/set_compression 等獨佔存取處用)。
    #[inline]
    pub fn set_scale_mut(&mut self, s: f32) {
        *self.scale.get_mut() = s;
    }

    /// 元素數。
    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// 是否為空。
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// SlabNode — 安全版 PostFlopNode
// 📌 來源 postflop-solver/src/game/mod.rs:117-143
// ─────────────────────────────────────────────────────────────────────────────

/// 賽局樹節點(安全版;per-node Vec<f32> 策略/遺憾儲存)。
///
/// # 儲存模型
/// oracle 以全域 Vec<u8> + *mut u8 offset 管理;此實作改為每個節點自帶
/// `strategy`、`regrets`、`cfvalues` 三個 `Vec<f32>`(per-node),
/// `GameNode::strategy_mut()` = `&mut self.strategy`,零 unsafe、零 RefCell。
///
/// # children 欄位
/// `children: Range<usize>` 是 node_arena 的子節點索引範圍;
/// `play(a)` = `children.start + a` 即子節點的 arena index。
#[derive(Default)]
pub struct SlabNode {
    // ── 節點標識 ───────────────────────────────────────────────────────────

    /// 到達此節點的前一個動作。
    /// 📌 來源 game/mod.rs:123
    pub prev_action: Action,

    /// 當前行動玩家旗標(用 PLAYER_* 常數解讀)。
    /// bit3=TERMINAL_FLAG, bit2=CHANCE_FLAG, bit[1:0]=player_id。
    /// 📌 來源 game/mod.rs:124
    pub player: u8,

    /// 此節點的轉牌(None = NOT_DEALT)。
    /// 📌 來源 game/mod.rs:125(oracle: Card 型別 u8,sentinel NOT_DEALT=255)
    ///      → slab-cfr 以 Option<Card> 取代 sentinel(N-M3)
    pub turn: Option<Card>,

    /// 此節點的河牌(None = NOT_DEALT)。
    /// 📌 來源 game/mod.rs:126
    pub river: Option<Card>,

    /// 累積下注差額(自初始籌碼計)。
    /// 📌 來源 game/mod.rs:128
    pub amount: i32,

    // ── 樹結構 ─────────────────────────────────────────────────────────────

    /// 子節點在 node_arena 中的索引範圍(不含上界)。
    /// 📌 來源 game/mod.rs:129(oracle: children_offset: u32)
    pub children: Range<usize>,

    /// 可用動作數(= children.len())。
    /// 📌 來源 game/mod.rs:130(oracle: num_children: u16)
    pub num_actions: usize,

    // ── per-node 策略/遺憾儲存 ────────────────────────────────────────────
    // 此三欄為 oracle *mut u8 raw pointer 儲存的安全等價替換(R5-H2 / R7-RUST-2)。
    // 大小 = num_actions * num_private_hands(player),於 allocate_memory 時 resize。

    /// 當前迭代策略切片(row-major [action][hand])。**M1-X3:`CellVec` 內部可變**(rayon 共享 &arena 寫入)。
    /// 📌 來源 game/mod.rs:136(oracle: storage1 *mut u8;本實作以 UnsafeCell 對齊其 MutexLike)
    pub strategy: CellVec,

    /// 累積遺憾切片(玩家決策節點)或反事實值(OOP/IP,視節點類型)。M1-X3:`CellVec`。
    /// 📌 來源 game/mod.rs:137(oracle: storage2 *mut u8)
    pub regrets: CellVec,

    /// OOP/IP 反事實值暫存(視節點);cfvalues for the current node player。M1-X3:`CellVec`。
    /// 📌 來源 game/mod.rs:138(oracle: storage3 / storage2 for cfvalues)
    pub cfvalues: CellVec,

    /// **M4-2**:subgame-root(`prev_action` ∈ {None, Chance})節點的 **IP(player 1)節點級逐手 CFV**。
    /// 大小 = `num_private_hands(IP)`(非 ×num_actions),其餘節點為空。
    /// 由 `finalize`(`cfvalue_recursive` save=true 的 player=1 pass)在函式末寫入,
    /// 讓 interpreter `expected_values(IP)` 能在「IP 非行動方」的 subgame-root 節點查到 IP 的 EV。
    /// 📌 來源 oracle storage3 / `cfvalues_ip`(game/mod.rs:131 num_elements_ip、base.rs:795-798、utility.rs:553-562)。
    /// M4-2 f32-only;int16 變體(`cfvalues_ip_c`)留 M4-4(int16 interpreter 相容)。
    pub cfvalues_ip: CellVec,

    // ── Phase D:int16/u16 壓縮儲存(`compression_enabled` 時取代上述 f32 欄位)──────
    // compression_enabled==false(預設)時三者皆空、不被讀寫 → f32 路徑逐位元不變。
    // 我們的 cfvalues 為**獨立** CompCell(非 oracle 的 storage2 aliasing)→ 港口更乾淨。

    /// 壓縮累積策略(無號 u16 + scale)。決策節點;逐迭代 re-encode。📌 oracle storage1(strategy_compressed)。
    pub strategy_c: CompCell<u16>,

    /// 壓縮累積遺憾(有號 i16 + scale)。決策節點;逐迭代 re-encode。📌 oracle storage2(regrets_compressed)。
    pub regrets_c: CompCell<i16>,

    /// 壓縮反事實值(有號 i16 + scale)。**finalize-only**(陷阱⑦:非逐迭代更新)。📌 oracle cfvalues_compressed。
    pub cfvalues_c: CompCell<i16>,

    /// **M4-4**:`cfvalues_ip` 的 int16 壓縮變體(subgame-root 的 IP 節點級 CFV)。
    /// 僅壓縮模式配置/寫入;供 interpreter `expected_values(IP)` 在壓縮樹的 subgame-root decode。
    /// 📌 oracle cfvalues_ip_compressed(node.rs:130-137 / utility.rs:557)。
    pub cfvalues_ip_c: CompCell<i16>,
}

// SAFETY(M1-X3 + Phase D):SlabNode 含 `CellVec`(UnsafeCell<Vec<f32>>)與 `CompCell<T>`
// (UnsafeCell<Vec<T>> + UnsafeCell<f32>),皆本身 !Sync。
// `unsafe impl Sync` 的正當性 = 二者共用的安全不變量:任一節點儲存(含壓縮陣列 + scale)任一時刻
// 至多 1 執行緒存取(solver 以「每節點唯一遞迴路徑 + 平行只在 chance、各 task 不相交子樹 +
// 雙玩家 pass 序列」保證;Phase D 壓縮路徑沿用同一遍歷結構,scale 與 data 成對更新不跨執行緒)。
// 其餘欄位皆 primitive(u8/i32/usize/Option<Card>/Range/Action)→ Send+Sync。
// 對齊 oracle 以 unsafe impl 繞過 MutexLike(= UnsafeCell)。📌 來源 game/mod.rs:141-142。
unsafe impl Send for SlabNode {}
unsafe impl Sync for SlabNode {}

// ─────────────────────────────────────────────────────────────────────────────
// impl SlabNode — 固有方法(非 trait)
// ─────────────────────────────────────────────────────────────────────────────

impl SlabNode {
    /// **M4-2**:此節點是否為 subgame-root(`prev_action` ∈ {None, Chance}),
    /// 即 oracle `has_cfvalues_ip`(`num_elements_ip != 0`)的等價判斷。
    /// 為真 → `allocate_memory` 配置 `cfvalues_ip`(IP 節點級逐手 CFV)、
    /// `finalize` 於函式末寫入 player=1 的節點級 CFV。📌 來源 base.rs:795-798。
    #[inline]
    pub fn has_cfvalues_ip(&self) -> bool {
        matches!(self.prev_action, Action::None | Action::Chance(_))
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// impl GameNode for SlabNode
// 📌 來源 postflop-solver/src/game/node.rs:6-205
// ─────────────────────────────────────────────────────────────────────────────

impl GameNode for SlabNode {
    // ── 必實作:節點類型判斷 ───────────────────────────────────────────────

    /// 是否終端節點。
    /// 📌 來源 game/node.rs:8-10
    #[inline]
    fn is_terminal(&self) -> bool {
        self.player & PLAYER_TERMINAL_FLAG != 0
    }

    /// 是否機會節點(turn/river 發牌)。
    /// 📌 來源 game/node.rs:13-15
    #[inline]
    fn is_chance(&self) -> bool {
        self.player & PLAYER_CHANCE_FLAG != 0
    }

    /// 當前行動玩家(usize 旗標值,供 PLAYER_* 常數解讀)。
    /// 📌 來源 game/node.rs:28-30
    #[inline]
    fn player(&self) -> usize {
        self.player as usize
    }

    /// 可用動作數。
    /// 📌 來源 game/node.rs:33-35
    #[inline]
    fn num_actions(&self) -> usize {
        self.num_actions
    }

    /// 執行第 `action` 個動作,回傳子節點的 arena index。
    /// 📌 來源 game/node.rs:38-40 (oracle 回傳 MutexGuardLike → 改回 usize arena index)
    #[inline]
    fn play(&self, action: usize) -> usize {
        // 📌 安全性:建樹時保證 children.len() == num_actions;
        // action < num_actions → children.start + action < children.end (已驗)
        self.children.start + action
    }

    // ── 策略 / 遺憾 / 反事實值 ─────────────────────────────────────────────
    // per-node Vec 直接回傳切片;oracle 以 raw pointer 從全域 storage 取切片 → 等價實作。
    // 📌 來源 game/node.rs:43-70

    #[inline]
    fn strategy(&self) -> &[f32] {
        self.strategy.as_slice()
    }

    #[inline]
    fn strategy_mut(&mut self) -> &mut [f32] {
        // &mut self → 走 vec_mut(安全,無 unsafe);solver 熱路徑改用 CellVec::as_mut_slice(&self)。
        self.strategy.vec_mut().as_mut_slice()
    }

    #[inline]
    fn regrets(&self) -> &[f32] {
        self.regrets.as_slice()
    }

    #[inline]
    fn regrets_mut(&mut self) -> &mut [f32] {
        self.regrets.vec_mut().as_mut_slice()
    }

    #[inline]
    fn cfvalues(&self) -> &[f32] {
        self.cfvalues.as_slice()
    }

    #[inline]
    fn cfvalues_mut(&mut self) -> &mut [f32] {
        self.cfvalues.vec_mut().as_mut_slice()
    }

    // ── cfvalue_storage_player:機會節點的反事實值歸屬 ─────────────────────
    // 📌 來源 game/node.rs:18-25
    // river-only 無機會節點,但仍實作以利 turn/flop 擴充(M1-F/G)。
    #[inline]
    fn cfvalue_storage_player(&self) -> Option<usize> {
        use slab_core::game::PLAYER_MASK;
        let prev_player = self.player & PLAYER_MASK;
        match prev_player {
            0 => Some(1), // OOP 前手 → IP 的 cfvalue
            1 => Some(0), // IP 前手 → OOP 的 cfvalue
            _ => None,
        }
    }

    // ── enable_parallelization:river-only 版一律 false ────────────────────
    // 📌 來源 game/node.rs:202-204 (oracle: self.river == NOT_DEALT → 改 Option)
    #[inline]
    fn enable_parallelization(&self) -> bool {
        // river-only:river 一定是 Some;turn+flop 擴充(M1-F/G)時改為 self.river.is_none()
        false
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 單元測試
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use slab_core::game::{
        PLAYER_OOP, PLAYER_IP, PLAYER_TERMINAL_FLAG, PLAYER_CHANCE_FLAG, PLAYER_FOLD_FLAG,
    };

    // ── 終端/機會節點旗標判斷 ──────────────────────────────────────────────
    #[test]
    fn is_terminal_flag() {
        let mut node = SlabNode::default();
        node.player = PLAYER_TERMINAL_FLAG | PLAYER_OOP;
        assert!(node.is_terminal());
        assert!(!node.is_chance());
    }

    #[test]
    fn is_chance_flag() {
        let mut node = SlabNode::default();
        node.player = PLAYER_CHANCE_FLAG | PLAYER_OOP;
        assert!(node.is_chance());
        assert!(!node.is_terminal());
    }

    #[test]
    fn fold_flag_is_terminal() {
        // FOLD_FLAG = 24 = TERMINAL(8) | OOP(0) | 16? → 24 = 8 | 16; bit3 set
        let mut node = SlabNode::default();
        node.player = PLAYER_FOLD_FLAG;
        assert!(node.is_terminal());
    }

    // ── play() 回傳正確 arena index ────────────────────────────────────────
    #[test]
    fn play_returns_arena_index() {
        let mut node = SlabNode::default();
        node.children = 10..15;
        node.num_actions = 5;
        assert_eq!(node.play(0), 10);
        assert_eq!(node.play(4), 14);
    }

    // ── player() 傳遞旗標值 ───────────────────────────────────────────────
    #[test]
    fn player_returns_flag_value() {
        let mut node = SlabNode::default();
        node.player = PLAYER_IP;
        assert_eq!(node.player(), PLAYER_IP as usize);
    }

    // ── strategy/regrets/cfvalues 切片存取 ────────────────────────────────
    #[test]
    fn strategy_slice_access() {
        let mut node = SlabNode::default();
        node.strategy = vec![0.25, 0.75].into();
        assert_eq!(node.strategy(), &[0.25f32, 0.75f32]);
        node.strategy_mut()[0] = 0.5;
        assert_eq!(node.strategy()[0], 0.5f32);
    }

    #[test]
    fn regrets_slice_access() {
        let mut node = SlabNode::default();
        node.regrets = vec![1.0, -1.0, 0.0].into();
        assert_eq!(node.regrets().len(), 3);
        node.regrets_mut()[1] = 2.0;
        assert_eq!(node.regrets()[1], 2.0f32);
    }

    // ── cfvalue_storage_player ────────────────────────────────────────────
    #[test]
    fn cfvalue_storage_player_oop_prev() {
        // OOP 前手 → IP 的反事實值
        let mut node = SlabNode::default();
        node.player = PLAYER_CHANCE_FLAG | PLAYER_OOP; // prev_player = OOP
        assert_eq!(node.cfvalue_storage_player(), Some(1));
    }

    #[test]
    fn cfvalue_storage_player_ip_prev() {
        let mut node = SlabNode::default();
        node.player = PLAYER_CHANCE_FLAG | PLAYER_IP;
        assert_eq!(node.cfvalue_storage_player(), Some(0));
    }
}
