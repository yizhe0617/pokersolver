// 📌 來源 postflop-solver/src/interface.rs:1-296
//
// 移植說明(A4):
//   - oracle 的 `MutexGuardLike<Self::Node>` 在 `root()` 與 `play()` 中作為「可寫智慧指標」
//     使用;M1 改為直接依賴 arena index 存取(方案 B 前置設計),trait 本身以 `&mut Self::Node`
//     取代,避免把 UnsafeCell 帶入 slab-core。
//   - M1 單執行緒不啟用壓縮 → 所有 `*_compressed`/`*_scale`/`is_compression_enabled` 方法
//     保留 default 實作(回 `unreachable!()` / `false`),結構保留 `if` 分支以供 M1-X1 填入。
//   - `Game: Send + Sync` 繼承源碼(R7-RUST-2:若使用方案 A RefCell 則 X3 前必須遷移至方案 B)。
//   - `GameNode: Send + Sync` 繼承源碼。
//   - `action_indices()` 保留 default 實作(0..num_actions())。
//   - `enable_parallelization()` 保留 default false(X3 再啟用)。

use std::mem::MaybeUninit;
use std::ops::Range;

// 註:本檔 trait 僅用 std 型別與 u8/usize/f32/u16/i16,不需引入 slab-core 具體型別。

// ─────────────────────────────────────────────────────────────────────────────
// 玩家旗標常數(📌 來源 action_tree.rs:8-14)
// 在此重新宣告以供 game.rs 使用端(C1/C3)直接引用,而不依賴 slab-tree。
// ─────────────────────────────────────────────────────────────────────────────

/// OOP 玩家識別碼(= 0)。
pub const PLAYER_OOP: u8 = 0;
/// IP 玩家識別碼(= 1)。
pub const PLAYER_IP: u8 = 1;
/// Chance 玩家邏輯碼(僅與 PLAYER_CHANCE_FLAG 合用)。
pub const PLAYER_CHANCE: u8 = 2;
/// 取玩家識別位的遮罩(低 2 位元)。
pub const PLAYER_MASK: u8 = 3;
/// Chance 節點旗標(= 4);chance_player = PLAYER_CHANCE_FLAG | prev_player。
pub const PLAYER_CHANCE_FLAG: u8 = 4;
/// 終端節點旗標(= 8)。
pub const PLAYER_TERMINAL_FLAG: u8 = 8;
/// Fold 終端節點旗標(= 24 = TERMINAL|OOP 棄牌語意)。
pub const PLAYER_FOLD_FLAG: u8 = 24;

// ─────────────────────────────────────────────────────────────────────────────
// trait Game
// 📌 來源 interface.rs:6-80
// ─────────────────────────────────────────────────────────────────────────────

/// 代表一個後翻撲克賽局的 trait。
///
/// # 借用模型(R5-H2 / R7-RUST-2)
///
/// oracle 版本以 `MutexLike<Node>`(UnsafeCell 包裝)提供內部可變性並滿足 `Send+Sync`。
/// slab-core 不引入 unsafe wrapper;實作端可選:
///
/// - **方案 A(M1 單執行緒)**:`SlabGame` 以 `RefCell<Vec<f32>>` 管理 storage_strategy /
///   storage_regret,`root()` / `play()` 透過索引取 `RefMut` 切片。注意 `RefCell: !Sync`,
///   X3 平行化前必須先遷移至方案 B。
/// - **方案 B(X3 前提)**:唯讀拓樸(`TreeTopology`)與可變狀態(`GameStorage`)拆分為兩個
///   結構;solver 熱路徑持 `&mut GameStorage`,依 offset 寫入切片,不持 per-node `&mut`。
///
/// trait 本身不強制哪種方案,只要 `Self: Send + Sync` 即可(方案 A 需在 X3 前完成遷移)。
pub trait Game: Send + Sync {
    // ── 關聯型別 ───────────────────────────────────────────────────────────
    /// 賽局樹中節點的型別。
    /// 📌 來源 interface.rs:9
    #[doc(hidden)]
    type Node: GameNode;

    // ── 必實作方法 ─────────────────────────────────────────────────────────

    /// 回傳賽局樹的根節點(不可變引用)。
    ///
    /// 設計備注:oracle 回傳 `MutexGuardLike<Self::Node>`;M1 改為回傳 `&Self::Node`。
    /// 修改根節點(如 `set_solved`)走獨立的 `&mut self` 路徑,不透過此方法。
    /// 📌 來源 interface.rs:13
    #[doc(hidden)]
    fn root(&self) -> &Self::Node;

    /// 回傳指定玩家的私牌組合數。
    /// 📌 來源 interface.rs:17
    #[doc(hidden)]
    fn num_private_hands(&self, player: usize) -> usize;

    /// 回傳指定玩家的初始到達機率(reach probability)切片。
    /// 📌 來源 interface.rs:21
    #[doc(hidden)]
    fn initial_weights(&self, player: usize) -> &[f32];

    /// 計算給定節點的反事實值(CFV),結果寫入 `result`。
    ///
    /// `result` 以 `MaybeUninit<f32>` 避免不必要的零初始化(照搬源碼語義)。
    /// 📌 來源 interface.rs:25-31
    #[doc(hidden)]
    fn evaluate(
        &self,
        result: &mut [MaybeUninit<f32>],
        node: &Self::Node,
        player: usize,
        cfreach: &[f32],
    );

    /// 回傳有效機會數(chance factor)。
    ///
    /// 無 bunching 時:turn 發牌節點 = 45、river 發牌節點 = 44。
    /// (📌 來源 game/base.rs:54-59;詳見 M1.md F 節)
    /// 📌 來源 interface.rs:35
    #[doc(hidden)]
    fn chance_factor(&self, node: &Self::Node) -> usize;

    /// 回傳本局是否已求解完畢。
    /// 📌 來源 interface.rs:39
    #[doc(hidden)]
    fn is_solved(&self) -> bool;

    /// 標記本局為已求解。
    /// 📌 來源 interface.rs:43
    #[doc(hidden)]
    fn set_solved(&mut self);

    // ── 有 default 的方法 ──────────────────────────────────────────────────

    /// 回傳本局是否已準備好可以求解。
    /// 📌 來源 interface.rs:47-49
    #[doc(hidden)]
    fn is_ready(&self) -> bool {
        true
    }

    /// 回傳本局是否有抽水(rake)。
    /// 📌 來源 interface.rs:53-55
    #[doc(hidden)]
    fn is_raked(&self) -> bool {
        false
    }

    /// 回傳同構機會節點的參照索引列表(同構對映,M1 無同構 → 空切片)。
    /// 📌 來源 interface.rs:59-61
    #[doc(hidden)]
    fn isomorphic_chances(&self, _node: &Self::Node) -> &[u8] {
        &[]
    }

    /// 回傳給定同構機會的花色對換列表(M1 無同構 → unreachable!)。
    /// 📌 來源 interface.rs:65-67
    #[doc(hidden)]
    fn isomorphic_swap(&self, _node: &Self::Node, _index: usize) -> &[Vec<(u16, u16)>; 2] {
        unreachable!()
    }

    /// 回傳鎖定策略(locking strategy);預設空切片。
    /// 📌 來源 interface.rs:71-73
    #[doc(hidden)]
    fn locking_strategy(&self, _node: &Self::Node) -> &[f32] {
        &[]
    }

    /// 回傳是否啟用 int16 壓縮儲存。M1 不啟用 → false。
    /// 結構保留供 M1-X1 實作端覆寫。
    /// 📌 來源 interface.rs:77-79
    #[doc(hidden)]
    fn is_compression_enabled(&self) -> bool {
        false
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// trait GameNode
// 📌 來源 interface.rs:83-295
// ─────────────────────────────────────────────────────────────────────────────

/// 代表賽局樹中一個節點的 trait。
///
/// # 存取模式(R5-H2 / R7-RUST-2)
///
/// oracle 的 `play()` 回傳 `MutexGuardLike<Self>`,允許對子節點取可變引用。
/// slab-core M1 改為:
/// - `play()` 回傳 arena index(`usize`);呼叫端透過 `&mut arena[idx]` 取得 `&mut Node`。
///   如此熱路徑只需 `&mut [Node]` 切片,不持多個 `&mut Node`,符合 Rust 借用規則。
/// - 若實作採方案 B(`GameStorage` 拆分),strategy/regrets/cfvalues 的 `_mut` 方法
///   可由 solver 直接透過 storage offset 寫入,而不透過節點引用。
pub trait GameNode: Send + Sync {
    // ── 必實作方法 ─────────────────────────────────────────────────────────

    /// 是否為終端節點。
    /// 📌 來源 interface.rs:86-88
    #[doc(hidden)]
    fn is_terminal(&self) -> bool;

    /// 是否為機會節點(turn/river 發牌節點)。
    /// 📌 來源 interface.rs:90-92
    #[doc(hidden)]
    fn is_chance(&self) -> bool;

    /// 當前行動玩家(`u8` 旗標值,用 `PLAYER_*` 常數解讀)。
    /// 📌 來源 interface.rs:94-96
    #[doc(hidden)]
    fn player(&self) -> usize;

    /// 可用動作數。
    /// 📌 來源 interface.rs:98-100
    #[doc(hidden)]
    fn num_actions(&self) -> usize;

    /// 執行第 `action` 個動作後的子節點 arena index。
    ///
    /// oracle 版本回傳 `MutexGuardLike<Self>`;M1 改為回傳 `usize`(arena index),
    /// 呼叫端用 `&mut arena[idx]` 取得對應節點。
    /// 此設計允許 solver 持 `&mut Vec<Node>` 同時走樹,不違反 Rust 借用規則。
    /// 📌 來源 interface.rs:102-104
    #[doc(hidden)]
    fn play(&self, action: usize) -> usize;

    /// 回傳策略切片(當前迭代策略,row-major `[action][hand]`)。
    /// 📌 來源 interface.rs:106-108
    #[doc(hidden)]
    fn strategy(&self) -> &[f32];

    /// 回傳策略切片(可變)。
    /// 📌 來源 interface.rs:110-112
    #[doc(hidden)]
    fn strategy_mut(&mut self) -> &mut [f32];

    /// 回傳累積遺憾切片。
    /// 📌 來源 interface.rs:114-116
    #[doc(hidden)]
    fn regrets(&self) -> &[f32];

    /// 回傳累積遺憾切片(可變)。
    /// 📌 來源 interface.rs:118-120
    #[doc(hidden)]
    fn regrets_mut(&mut self) -> &mut [f32];

    /// 回傳 OOP 玩家的反事實值切片。
    /// 📌 來源 interface.rs:122-124
    #[doc(hidden)]
    fn cfvalues(&self) -> &[f32];

    /// 回傳 OOP 玩家的反事實值切片(可變)。
    /// 📌 來源 interface.rs:126-128
    #[doc(hidden)]
    fn cfvalues_mut(&mut self) -> &mut [f32];

    // ── 有 default 的方法 ──────────────────────────────────────────────────

    /// IP 玩家的反事實值是否有獨立儲存(機會節點優化)。
    /// 📌 來源 interface.rs:130-132
    #[doc(hidden)]
    fn has_cfvalues_ip(&self) -> bool {
        false
    }

    /// 回傳 IP 玩家的反事實值切片(M1 無獨立儲存 → unreachable!)。
    /// 📌 來源 interface.rs:134-138
    #[doc(hidden)]
    fn cfvalues_ip(&self) -> &[f32] {
        unreachable!()
    }

    /// 回傳 IP 玩家的反事實值切片(可變,M1 → unreachable!)。
    /// 📌 來源 interface.rs:140-144
    #[doc(hidden)]
    fn cfvalues_ip_mut(&mut self) -> &mut [f32] {
        unreachable!()
    }

    /// 機會節點中儲存反事實值的玩家索引;`None` = 非機會節點。
    /// 📌 來源 interface.rs:146-150
    #[doc(hidden)]
    fn cfvalue_storage_player(&self) -> Option<usize> {
        None
    }

    /// 機會節點暫存 buffer:反事實值(M1 一律 unreachable!)。
    /// 📌 來源 interface.rs:152-156
    #[doc(hidden)]
    fn cfvalues_chance(&self) -> &[f32] {
        unreachable!()
    }

    /// 機會節點暫存 buffer 可變版(M1 → unreachable!)。
    /// 📌 來源 interface.rs:158-162
    #[doc(hidden)]
    fn cfvalues_chance_mut(&mut self) -> &mut [f32] {
        unreachable!()
    }

    /// 回傳動作 index 的 Range(預設 `0..num_actions()`)。
    /// 📌 來源 interface.rs:164-168
    #[doc(hidden)]
    fn action_indices(&self) -> Range<usize> {
        0..self.num_actions()
    }

    // ── 壓縮相關方法(M1 不啟用;保留結構供 M1-X1 填入) ────────────────────

    /// 壓縮策略切片(u16)。M1 不啟用 → unreachable!。
    /// 📌 來源 interface.rs:172-174
    #[doc(hidden)]
    fn strategy_compressed(&self) -> &[u16] {
        unreachable!()
    }

    /// 壓縮策略切片(可變)。
    /// 📌 來源 interface.rs:176-180
    #[doc(hidden)]
    fn strategy_compressed_mut(&mut self) -> &mut [u16] {
        unreachable!()
    }

    /// 壓縮累積遺憾切片(i16)。
    /// 📌 來源 interface.rs:182-186
    #[doc(hidden)]
    fn regrets_compressed(&self) -> &[i16] {
        unreachable!()
    }

    /// 壓縮累積遺憾切片(可變)。
    /// 📌 來源 interface.rs:188-192
    #[doc(hidden)]
    fn regrets_compressed_mut(&mut self) -> &mut [i16] {
        unreachable!()
    }

    /// 壓縮反事實值切片(i16)。
    /// 📌 來源 interface.rs:194-198
    #[doc(hidden)]
    fn cfvalues_compressed(&self) -> &[i16] {
        unreachable!()
    }

    /// 壓縮反事實值切片(可變)。
    /// 📌 來源 interface.rs:200-204
    #[doc(hidden)]
    fn cfvalues_compressed_mut(&mut self) -> &mut [i16] {
        unreachable!()
    }

    /// IP 壓縮反事實值切片。
    /// 📌 來源 interface.rs:206-210
    #[doc(hidden)]
    fn cfvalues_ip_compressed(&self) -> &[i16] {
        unreachable!()
    }

    /// IP 壓縮反事實值切片(可變)。
    /// 📌 來源 interface.rs:212-216
    #[doc(hidden)]
    fn cfvalues_ip_compressed_mut(&mut self) -> &mut [i16] {
        unreachable!()
    }

    /// 機會節點壓縮暫存 buffer。
    /// 📌 來源 interface.rs:218-222
    #[doc(hidden)]
    fn cfvalues_chance_compressed(&self) -> &[i16] {
        unreachable!()
    }

    /// 機會節點壓縮暫存 buffer(可變)。
    /// 📌 來源 interface.rs:224-228
    #[doc(hidden)]
    fn cfvalues_chance_compressed_mut(&mut self) -> &mut [i16] {
        unreachable!()
    }

    // ── 壓縮縮放因子(M1 不啟用;保留 default 供 X1 覆寫) ─────────────────

    /// 策略壓縮縮放因子。M1 → unreachable!。
    /// 📌 來源 interface.rs:232-234
    #[doc(hidden)]
    fn strategy_scale(&self) -> f32 {
        unreachable!()
    }

    /// 設定策略壓縮縮放因子。
    /// 📌 來源 interface.rs:236-240
    #[doc(hidden)]
    fn set_strategy_scale(&mut self, _scale: f32) {
        unreachable!()
    }

    /// 累積遺憾壓縮縮放因子。
    /// 📌 來源 interface.rs:242-244
    #[doc(hidden)]
    fn regret_scale(&self) -> f32 {
        unreachable!()
    }

    /// 設定累積遺憾壓縮縮放因子。
    /// 📌 來源 interface.rs:246-250
    #[doc(hidden)]
    fn set_regret_scale(&mut self, _scale: f32) {
        unreachable!()
    }

    /// OOP 反事實值壓縮縮放因子。
    /// 📌 來源 interface.rs:252-254
    #[doc(hidden)]
    fn cfvalue_scale(&self) -> f32 {
        unreachable!()
    }

    /// 設定 OOP 反事實值壓縮縮放因子。
    /// 📌 來源 interface.rs:256-260
    #[doc(hidden)]
    fn set_cfvalue_scale(&mut self, _scale: f32) {
        unreachable!()
    }

    /// IP 反事實值壓縮縮放因子。
    /// 📌 來源 interface.rs:262-264
    #[doc(hidden)]
    fn cfvalue_ip_scale(&self) -> f32 {
        unreachable!()
    }

    /// 設定 IP 反事實值壓縮縮放因子。
    /// 📌 來源 interface.rs:266-270
    #[doc(hidden)]
    fn set_cfvalue_ip_scale(&mut self, _scale: f32) {
        unreachable!()
    }

    /// 機會節點暫存 buffer 壓縮縮放因子。
    /// 📌 來源 interface.rs:272-274
    #[doc(hidden)]
    fn cfvalue_chance_scale(&self) -> f32 {
        unreachable!()
    }

    /// 設定機會節點暫存 buffer 壓縮縮放因子。
    /// 📌 來源 interface.rs:276-280
    #[doc(hidden)]
    fn set_cfvalue_chance_scale(&mut self, _scale: f32) {
        unreachable!()
    }

    // ── 平行化提示(X3 再啟用) ───────────────────────────────────────────────

    /// 是否建議對此節點的子樹做平行求解。
    /// oracle 以 `self.river == NOT_DEALT` 判斷;M1 單執行緒一律 false。
    /// X3 時覆寫此方法即可,不必改 trait 簽名。
    /// 📌 來源 interface.rs:291-294
    #[doc(hidden)]
    fn enable_parallelization(&self) -> bool {
        false
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// StrengthItem — 手牌強度項目
// 📌 來源 game/card.rs:67-71(oracle 版)→ 移至 slab-core 共用(M1.md A4 / N-M5)
// ─────────────────────────────────────────────────────────────────────────────

/// 手牌強度排序項目。
///
/// - `strength`:評估器回傳值(高 = 強);`0` 與 `u16::MAX` 作為哨兵。
/// - `index`:對應 `private_cards[player]` 中的索引。
///
/// `Ord` 依 `(strength, index)` 字典序,用於升冪排序供 showdown 2-pass 掃描。
/// 📌 來源 game/card.rs:67-71(derive 順序以源碼為準)
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct StrengthItem {
    /// 手牌強度(高 = 強)。
    pub strength: u16,
    /// 在玩家私牌陣列中的索引。
    pub index: u16,
}

// ─────────────────────────────────────────────────────────────────────────────
// 單元測試
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    // ── PLAYER_* 旗標數值驗收(📌 對齊 action_tree.rs:8-14) ───────────────────
    #[test]
    fn player_constants_match_oracle() {
        assert_eq!(PLAYER_OOP, 0);
        assert_eq!(PLAYER_IP, 1);
        assert_eq!(PLAYER_CHANCE, 2);
        assert_eq!(PLAYER_MASK, 3);
        assert_eq!(PLAYER_CHANCE_FLAG, 4);
        assert_eq!(PLAYER_TERMINAL_FLAG, 8);
        assert_eq!(PLAYER_FOLD_FLAG, 24);
    }

    // ── PLAYER_MASK 旗標解讀驗收 ──────────────────────────────────────────────
    #[test]
    fn player_flags_decode_correctly() {
        // chance 節點:player = PLAYER_CHANCE_FLAG | prev_player
        let chance_oop = PLAYER_CHANCE_FLAG | PLAYER_OOP;
        assert_eq!(chance_oop & PLAYER_MASK, PLAYER_OOP);
        assert!(chance_oop & PLAYER_CHANCE_FLAG != 0);
        assert!(chance_oop & PLAYER_TERMINAL_FLAG == 0);

        // fold 終端節點
        let fold = PLAYER_FOLD_FLAG;
        assert!(fold & PLAYER_TERMINAL_FLAG != 0);
    }

    // ── StrengthItem Ord 方向驗收 ─────────────────────────────────────────────
    #[test]
    fn strength_item_ord_ascending_strength() {
        let weak = StrengthItem { strength: 100, index: 0 };
        let strong = StrengthItem { strength: 200, index: 0 };
        assert!(weak < strong, "StrengthItem 應以 strength 升冪排序(弱 < 強)");
    }

    #[test]
    fn strength_item_sentinel_values() {
        // 哨兵:strength=0 為最弱,u16::MAX 為最強
        let sentinel_low = StrengthItem { strength: 0, index: u16::MAX };
        let normal = StrengthItem { strength: 1000, index: 0 };
        let sentinel_high = StrengthItem { strength: u16::MAX, index: u16::MAX };
        assert!(sentinel_low < normal);
        assert!(normal < sentinel_high);
    }

    // ── Game trait object safety 驗收:確認可作為 dyn 使用 ────────────────────
    // 注意:Game 含關聯型別,故不可直接 dyn Game;此測試以具體 DummyGame 驗收編譯。
    struct DummyNode {
        storage: Vec<f32>,
        child_idx: usize,
    }

    unsafe impl Send for DummyNode {}
    unsafe impl Sync for DummyNode {}

    impl GameNode for DummyNode {
        fn is_terminal(&self) -> bool { false }
        fn is_chance(&self) -> bool { false }
        fn player(&self) -> usize { PLAYER_OOP as usize }
        fn num_actions(&self) -> usize { 1 }
        fn play(&self, _action: usize) -> usize { self.child_idx }
        fn strategy(&self) -> &[f32] { &self.storage }
        fn strategy_mut(&mut self) -> &mut [f32] { &mut self.storage }
        fn regrets(&self) -> &[f32] { &self.storage }
        fn regrets_mut(&mut self) -> &mut [f32] { &mut self.storage }
        fn cfvalues(&self) -> &[f32] { &self.storage }
        fn cfvalues_mut(&mut self) -> &mut [f32] { &mut self.storage }
    }

    struct DummyGame {
        node: DummyNode,
        solved: bool,
    }

    unsafe impl Send for DummyGame {}
    unsafe impl Sync for DummyGame {}

    impl Game for DummyGame {
        type Node = DummyNode;
        fn root(&self) -> &DummyNode { &self.node }
        fn num_private_hands(&self, _player: usize) -> usize { 10 }
        fn initial_weights(&self, _player: usize) -> &[f32] { &[] }
        fn evaluate(
            &self,
            _result: &mut [MaybeUninit<f32>],
            _node: &DummyNode,
            _player: usize,
            _cfreach: &[f32],
        ) {}
        fn chance_factor(&self, _node: &DummyNode) -> usize { 45 }
        fn is_solved(&self) -> bool { self.solved }
        fn set_solved(&mut self) { self.solved = true; }
    }

    #[test]
    fn dummy_game_implements_trait() {
        let g = DummyGame {
            node: DummyNode { storage: vec![1.0; 10], child_idx: 0 },
            solved: false,
        };
        assert_eq!(g.num_private_hands(0), 10);
        assert!(!g.is_solved());
        assert_eq!(g.chance_factor(g.root()), 45);
        assert!(!g.is_compression_enabled());
        assert!(!g.is_raked());
        assert!(g.isomorphic_chances(g.root()).is_empty());
        assert_eq!(g.root().action_indices(), 0..1);
        assert!(!g.root().enable_parallelization());
        assert!(!g.root().has_cfvalues_ip());
        assert_eq!(g.root().cfvalue_storage_player(), None);
    }

    #[test]
    fn dummy_game_set_solved() {
        let mut g = DummyGame {
            node: DummyNode { storage: vec![], child_idx: 0 },
            solved: false,
        };
        assert!(!g.is_solved());
        g.set_solved();
        assert!(g.is_solved());
    }

    // ── play() 回傳 usize arena index 驗收 ────────────────────────────────────
    #[test]
    fn play_returns_arena_index() {
        let node = DummyNode { storage: vec![], child_idx: 42 };
        assert_eq!(node.play(0), 42);
    }
}
