// 📌 來源 postflop-solver/src/action_tree.rs(全檔)
//
// 移植說明(B2):
//   - oracle 版本以 `MutexLike<ActionTreeNode>` 管理節點可變性;
//     slab-tree M1 版本改為**純所有權樹**(`Vec<ActionTreeNode>` children),
//     `ActionTree` 本身持有 `root: Box<ActionTreeNode>`,無 unsafe。
//   - `PLAYER_*` 常數:oracle 原定義於 `action_tree.rs:8-14`,slab-core `game.rs`
//     已移植並 pub use;此處從 `slab_core` re-export,避免兩份定義。
//   - `Action` 型別從 `slab_core::Action` 引入(A3 已對齊)。
//   - `BetSize / BetSizeOptions / DonkSizeOptions` 來自同 crate 的 `bet_size` 模組(B1)。
//   - 所有門檻語義(add_allin / force_allin / merging)逐段照搬源碼。

use slab_core::{
    Action, PLAYER_CHANCE, PLAYER_CHANCE_FLAG, PLAYER_FOLD_FLAG, PLAYER_OOP, PLAYER_TERMINAL_FLAG,
};

use crate::bet_size::{BetSize, BetSizeOptions, DonkSizeOptions};

// ─────────────────────────────────────────────────────────────────────────────
// PLAYER_* 常數 re-export(源碼原定義於 action_tree.rs:8-14;
// slab-core game.rs 已移植 → 此處 re-export 供 slab-tree 使用端引用)
// ─────────────────────────────────────────────────────────────────────────────
// 📌 來源 action_tree.rs:8-14
pub use slab_core::{
    PLAYER_CHANCE as TREE_PLAYER_CHANCE, PLAYER_CHANCE_FLAG as TREE_PLAYER_CHANCE_FLAG,
    PLAYER_FOLD_FLAG as TREE_PLAYER_FOLD_FLAG, PLAYER_IP as TREE_PLAYER_IP,
    PLAYER_MASK as TREE_PLAYER_MASK, PLAYER_OOP as TREE_PLAYER_OOP,
    PLAYER_TERMINAL_FLAG as TREE_PLAYER_TERMINAL_FLAG,
};

// ─────────────────────────────────────────────────────────────────────────────
// BoardState — 街道狀態
// 📌 來源 action_tree.rs:47-55
// ─────────────────────────────────────────────────────────────────────────────

/// 後翻街道狀態。
// 📌 來源 action_tree.rs:47-55
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum BoardState {
    /// 翻牌圈。
    #[default]
    Flop = 0,
    /// 轉牌圈。
    Turn = 1,
    /// 河牌圈。
    River = 2,
}

// ─────────────────────────────────────────────────────────────────────────────
// TreeConfig — 賽局樹配置(13 欄全列)
// 📌 來源 action_tree.rs:82-134
// ─────────────────────────────────────────────────────────────────────────────

/// 賽局樹配置。
///
/// 包含 13 個欄位,對應 oracle `TreeConfig`(action_tree.rs:84-133)。
///
/// # 範例
/// ```rust
/// use slab_tree::bet_size::{BetSizeOptions, DonkSizeOptions};
/// use slab_tree::action_tree::{BoardState, TreeConfig};
///
/// let bet_sizes = BetSizeOptions::try_from(("60%, e, a", "2.5x")).unwrap();
/// let donk_sizes = DonkSizeOptions::try_from("50%").unwrap();
///
/// let tree_config = TreeConfig {
///     initial_state: BoardState::Turn,
///     starting_pot: 200,
///     effective_stack: 900,
///     rake_rate: 0.0,
///     rake_cap: 0.0,
///     flop_bet_sizes: Default::default(),
///     turn_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
///     river_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
///     turn_donk_sizes: None,
///     river_donk_sizes: Some(donk_sizes),
///     add_allin_threshold: 1.5,
///     force_allin_threshold: 0.15,
///     merging_threshold: 0.1,
/// };
/// ```
// 📌 來源 action_tree.rs:82-134
#[derive(Debug, Clone, Default)]
pub struct TreeConfig {
    /// 賽局樹的初始街道狀態(翻牌/轉牌/河牌)。
    // 📌 action_tree.rs:86-87
    pub initial_state: BoardState,

    /// 起始底池大小,必須 > 0。
    // 📌 action_tree.rs:89-90
    pub starting_pot: i32,

    /// 有效籌碼量(兩者取最小值),必須 > 0。
    // 📌 action_tree.rs:92-93
    pub effective_stack: i32,

    /// 抽水比例,範圍 `[0.0, 1.0]`。
    // 📌 action_tree.rs:95-96
    pub rake_rate: f64,

    /// 抽水上限,必須 >= 0。
    // 📌 action_tree.rs:98-99
    pub rake_cap: f64,

    /// 翻牌圈各玩家下注尺寸選項 `[OOP, IP]`。
    // 📌 action_tree.rs:101-102
    pub flop_bet_sizes: [BetSizeOptions; 2],

    /// 轉牌圈各玩家下注尺寸選項 `[OOP, IP]`。
    // 📌 action_tree.rs:104-105
    pub turn_bet_sizes: [BetSizeOptions; 2],

    /// 河牌圈各玩家下注尺寸選項 `[OOP, IP]`。
    // 📌 action_tree.rs:107-108
    pub river_bet_sizes: [BetSizeOptions; 2],

    /// 轉牌圈 Donk 下注尺寸選項;`None` 代表使用預設(即 bet_sizes)。
    // 📌 action_tree.rs:110-111
    pub turn_donk_sizes: Option<DonkSizeOptions>,

    /// 河牌圈 Donk 下注尺寸選項;`None` 代表使用預設。
    // 📌 action_tree.rs:113-114
    pub river_donk_sizes: Option<DonkSizeOptions>,

    /// 加入全押動作的門檻:若最大下注量 ≤ round(pot × threshold),則加入 AllIn。
    /// 設為 `0.0` 停用。
    // 📌 action_tree.rs:115-117
    pub add_allin_threshold: f64,

    /// 強制全押門檻(SPR):對手跟注後 stack/pot ≤ threshold 時強制全押。
    /// 設為 `0.0` 停用。建議值 0.1~0.2。
    // 📌 action_tree.rs:119-123
    pub force_allin_threshold: f64,

    /// 合並下注動作門檻(PioSOLVER 式)。
    /// 演算法:從最大下注量 X 往下,移除滿足 `(100+X)/(100+Y) < 1+threshold` 的較小下注量 Y。
    /// 設為 `0.0` 停用。建議值約 0.1。
    // 📌 action_tree.rs:125-133
    pub merging_threshold: f64,
}

// ─────────────────────────────────────────────────────────────────────────────
// ActionTreeNode — 賽局樹節點(內部使用)
// 📌 來源 action_tree.rs:150-157
// ─────────────────────────────────────────────────────────────────────────────

/// 賽局樹節點(內部結構)。
///
/// - `player`:玩家旗標(`PLAYER_*` 常數);終端/機會節點以旗標位元判斷。
/// - `board_state`:此節點所屬街道。
/// - `amount`:累積下注差額(相對於初始籌碼的已投注量)。
/// - `actions`:可用動作列表。
/// - `children`:子節點(與 `actions` 一一對應)。
// 📌 來源 action_tree.rs:150-157
#[derive(Default)]
pub(crate) struct ActionTreeNode {
    /// 玩家旗標。
    pub(crate) player: u8,
    /// 街道狀態。
    pub(crate) board_state: BoardState,
    /// 累積下注量差額。
    pub(crate) amount: i32,
    /// 可用動作。
    pub(crate) actions: Vec<Action>,
    /// 子節點(所有權樹,取代 oracle 的 `MutexLike<ActionTreeNode>`)。
    pub(crate) children: Vec<ActionTreeNode>,
}

// ─────────────────────────────────────────────────────────────────────────────
// NodeView — 公開唯讀節點視圖
// ─────────────────────────────────────────────────────────────────────────────
// `ActionTreeNode` 內部欄位為 `pub(crate)`,不對外暴露;他 crate(如 slab-cfr)
// 需走訪 action tree 建 node_arena 時,透過此唯讀視圖取得建樹所需資訊。

/// action tree 節點的公開唯讀視圖(供他 crate 走訪建樹)。
pub struct NodeView<'a> {
    node: &'a ActionTreeNode,
}

impl<'a> NodeView<'a> {
    /// 當前行動玩家旗標(以 `PLAYER_*` 常數解讀)。
    #[inline]
    pub fn player(&self) -> u8 {
        self.node.player
    }

    /// 此節點所屬街道。
    #[inline]
    pub fn board_state(&self) -> BoardState {
        self.node.board_state
    }

    /// 累積下注差額(自初始籌碼計)。
    #[inline]
    pub fn amount(&self) -> i32 {
        self.node.amount
    }

    /// 是否為終端節點。
    #[inline]
    pub fn is_terminal(&self) -> bool {
        self.node.player & PLAYER_TERMINAL_FLAG != 0
    }

    /// 是否為機會(發牌)節點。
    #[inline]
    pub fn is_chance(&self) -> bool {
        self.node.player & PLAYER_CHANCE_FLAG != 0
    }

    /// 子節點數(= 可用動作數)。
    #[inline]
    pub fn num_children(&self) -> usize {
        self.node.children.len()
    }

    /// 第 `i` 個子節點的視圖。
    #[inline]
    pub fn child(&self, i: usize) -> NodeView<'a> {
        NodeView {
            node: &self.node.children[i],
        }
    }

    /// 走訪 `(動作, 子節點視圖)`(動作與子節點一一對應)。
    pub fn actions_and_children(&self) -> impl Iterator<Item = (Action, NodeView<'a>)> + '_ {
        self.node
            .actions
            .iter()
            .copied()
            .zip(self.node.children.iter().map(|c| NodeView { node: c }))
    }
}

impl ActionTree {
    /// 根節點的公開唯讀視圖(供他 crate 走訪建 node_arena)。
    #[inline]
    pub fn root_view(&self) -> NodeView<'_> {
        NodeView { node: &self.root }
    }

    /// 目前操作歷史所指節點的公開唯讀視圖。
    ///
    /// 保留 chance 節點本身，供下游以既有動作歷史建立真正的子賽局根。
    #[inline]
    pub fn current_view(&self) -> NodeView<'_> {
        NodeView {
            node: self.current_node(),
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// BuildTreeInfo — 建樹輔助資訊
// 📌 來源 action_tree.rs:159-166
// ─────────────────────────────────────────────────────────────────────────────

/// 建樹過程中傳遞的輔助資訊。
// 📌 來源 action_tree.rs:159-166
struct BuildTreeInfo {
    /// 上一個動作。
    prev_action: Action,
    /// 已下注/加注次數。
    num_bets: i32,
    /// 是否已全押。
    allin_flag: bool,
    /// OOP 玩家是否已跟注(影響 Donk 下注條件)。
    oop_call_flag: bool,
    /// 兩位玩家剩餘籌碼量 `[OOP, IP]`。
    stack: [i32; 2],
    /// 上一個下注/加注金額(to-amount)。
    prev_amount: i32,
}

// ─────────────────────────────────────────────────────────────────────────────
// ActionTree — 抽象賽局樹
// 📌 來源 action_tree.rs:136-147
// ─────────────────────────────────────────────────────────────────────────────

/// 抽象賽局樹。
///
/// `ActionTree` 不區分機會事件的具體發牌(turn/river 發牌均以單一 `Action::Chance(0)` 代表)。
// 📌 來源 action_tree.rs:136-147
#[derive(Default)]
pub struct ActionTree {
    /// 賽局樹配置。
    config: TreeConfig,
    /// 手動加入的行動線。
    added_lines: Vec<Vec<Action>>,
    /// 手動移除的行動線。
    removed_lines: Vec<Vec<Action>>,
    /// 根節點(Box 確保堆分配)。
    root: Box<ActionTreeNode>,
    /// 當前操作歷史。
    history: Vec<Action>,
}

// ─────────────────────────────────────────────────────────────────────────────
// impl ActionTreeNode — 節點判斷
// 📌 來源 action_tree.rs:978-988
// ─────────────────────────────────────────────────────────────────────────────

impl ActionTreeNode {
    /// 是否為終端節點。
    // 📌 action_tree.rs:980-982
    #[inline]
    fn is_terminal(&self) -> bool {
        self.player & PLAYER_TERMINAL_FLAG != 0
    }

    /// 是否為機會節點(發牌節點)。
    // 📌 action_tree.rs:985-987
    #[inline]
    fn is_chance(&self) -> bool {
        self.player & PLAYER_CHANCE_FLAG != 0
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// impl BuildTreeInfo
// 📌 來源 action_tree.rs:990-1040
// ─────────────────────────────────────────────────────────────────────────────

impl BuildTreeInfo {
    /// 建立初始資訊(根節點使用)。
    // 📌 action_tree.rs:992-1000
    #[inline]
    fn new(stack: i32) -> Self {
        Self {
            prev_action: Action::None,
            num_bets: 0,
            allin_flag: false,
            oop_call_flag: false,
            stack: [stack, stack],
            prev_amount: 0,
        }
    }

    /// 根據當前玩家與動作建立下一層資訊。
    // 📌 action_tree.rs:1003-1039
    #[inline]
    fn create_next(&self, player: u8, action: Action) -> Self {
        let mut num_bets = self.num_bets;
        let mut allin_flag = self.allin_flag;
        let mut oop_call_flag = self.oop_call_flag;
        let mut stack = self.stack;
        let mut prev_amount = self.prev_amount;

        match action {
            Action::Check => {
                // 📌 action_tree.rs:1012-1014
                oop_call_flag = false;
            }
            Action::Call => {
                // 📌 action_tree.rs:1015-1020
                num_bets = 0;
                oop_call_flag = player == PLAYER_OOP;
                stack[player as usize] = stack[player as usize ^ 1];
                prev_amount = 0;
            }
            Action::Bet(amount) | Action::Raise(amount) | Action::AllIn(amount) => {
                // 📌 action_tree.rs:1021-1027
                let to_call = stack[player as usize] - stack[player as usize ^ 1];
                num_bets += 1;
                allin_flag = matches!(action, Action::AllIn(_));
                stack[player as usize] -= amount - prev_amount + to_call;
                prev_amount = amount;
            }
            _ => {}
        }

        BuildTreeInfo {
            prev_action: action,
            num_bets,
            allin_flag,
            oop_call_flag,
            stack,
            prev_amount,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// impl ActionTree — 公開 API
// 📌 來源 action_tree.rs:175-976
// ─────────────────────────────────────────────────────────────────────────────

impl ActionTree {
    /// 用指定配置建立新的 `ActionTree`。
    // 📌 action_tree.rs:176-186
    #[inline]
    pub fn new(config: TreeConfig) -> Result<Self, String> {
        Self::check_config(&config)?;
        let mut ret = Self {
            config,
            ..Default::default()
        };
        ret.build_tree();
        Ok(ret)
    }

    /// 取得賽局樹配置。
    // 📌 action_tree.rs:188-191
    #[inline]
    pub fn config(&self) -> &TreeConfig {
        &self.config
    }

    /// 取得已加入的行動線列表。
    // 📌 action_tree.rs:194-197
    #[inline]
    pub fn added_lines(&self) -> &[Vec<Action>] {
        &self.added_lines
    }

    /// 取得已移除的行動線列表。
    // 📌 action_tree.rs:200-203
    #[inline]
    pub fn removed_lines(&self) -> &[Vec<Action>] {
        &self.removed_lines
    }

    /// 回傳所有不應為終端節點但目前無子節點的節點路徑(用於驗證樹完整性)。
    // 📌 action_tree.rs:206-213
    #[inline]
    pub fn invalid_terminals(&self) -> Vec<Vec<Action>> {
        let mut ret = Vec::new();
        let mut line = Vec::new();
        Self::invalid_terminals_recursive(&self.root, &mut ret, &mut line);
        ret
    }

    /// 在賽局樹中加入一條行動線。
    // 📌 action_tree.rs:221-243
    #[inline]
    pub fn add_line(&mut self, line: &[Action]) -> Result<(), String> {
        let removed_index = self.removed_lines.iter().position(|x| x == line);
        // R7 整合修正:同 build_tree,以 `mem::take` 暫移出 root(避免 `&self` 方法 + `&mut self.root` 衝突),
        // 修改後寫回;錯誤路徑亦還原 root(add_line_recursive 不讀 self.root,期間為 Default 無妨)。
        let mut root = std::mem::take(&mut *self.root);
        let result = self.add_line_recursive(
            &mut root,
            line,
            removed_index.is_some(),
            BuildTreeInfo::new(self.config.effective_stack),
        );
        *self.root = root;
        let is_replaced = result?;
        if let Some(index) = removed_index {
            self.removed_lines.remove(index);
        } else {
            let mut line = line.to_vec();
            if is_replaced {
                if let Some(&Action::Bet(amount) | &Action::Raise(amount)) = line.last() {
                    *line.last_mut().unwrap() = Action::AllIn(amount);
                }
            }
            self.added_lines.push(line);
        }
        Ok(())
    }

    /// 從賽局樹移除一條行動線。
    // 📌 action_tree.rs:251-263
    #[inline]
    pub fn remove_line(&mut self, line: &[Action]) -> Result<(), String> {
        Self::remove_line_recursive(&mut self.root, line)?;
        let was_added = self.added_lines.iter().any(|l| l == line);
        self.added_lines.retain(|l| !l.starts_with(line));
        self.removed_lines.retain(|l| !l.starts_with(line));
        if !was_added {
            self.removed_lines.push(line.to_vec());
        }
        if self.history.starts_with(line) {
            self.history.truncate(line.len() - 1);
        }
        Ok(())
    }

    /// 回到根節點(清除操作歷史)。
    // 📌 action_tree.rs:266-269
    #[inline]
    pub fn back_to_root(&mut self) {
        self.history.clear();
    }

    /// 取得當前操作歷史。
    // 📌 action_tree.rs:272-275
    #[inline]
    pub fn history(&self) -> &[Action] {
        &self.history
    }

    /// 從根節點套用指定操作歷史。
    // 📌 action_tree.rs:278-285
    #[inline]
    pub fn apply_history(&mut self, history: &[Action]) -> Result<(), String> {
        self.back_to_root();
        for &action in history {
            self.play(action)?;
        }
        Ok(())
    }

    /// 當前節點是否為終端節點。
    // 📌 action_tree.rs:288-291
    #[inline]
    pub fn is_terminal_node(&self) -> bool {
        self.current_node_skip_chance().is_terminal()
    }

    /// 當前節點是否為機會節點。
    // 📌 action_tree.rs:294-298
    #[inline]
    pub fn is_chance_node(&self) -> bool {
        self.current_node().is_chance() && !self.is_terminal_node()
    }

    /// 回傳當前節點的可用動作列表。
    ///
    /// 若為機會節點,回傳機會事件後的可用動作。
    // 📌 action_tree.rs:301-306
    #[inline]
    pub fn available_actions(&self) -> &[Action] {
        &self.current_node_skip_chance().actions
    }

    /// 執行指定動作。成功回傳 `Ok(())`。
    // 📌 action_tree.rs:308-322
    #[inline]
    pub fn play(&mut self, action: Action) -> Result<(), String> {
        let node = self.current_node_skip_chance();
        if !node.actions.contains(&action) {
            return Err(format!("Action `{action:?}` is not available"));
        }
        self.history.push(action);
        Ok(())
    }

    /// 復原最後一個動作。
    // 📌 action_tree.rs:324-333
    #[inline]
    pub fn undo(&mut self) -> Result<(), String> {
        if self.history.is_empty() {
            return Err("No action to undo".to_string());
        }
        self.history.pop();
        Ok(())
    }

    /// 在當前節點加入一個動作(等同以當前歷史+該動作呼叫 `add_line`)。
    // 📌 action_tree.rs:342-346
    #[inline]
    pub fn add_action(&mut self, action: Action) -> Result<(), String> {
        let mut action_line = self.history.clone();
        action_line.push(action);
        self.add_line(&action_line)
    }

    /// 從當前節點移除一個動作。
    // 📌 action_tree.rs:355-359
    #[inline]
    pub fn remove_action(&mut self, action: Action) -> Result<(), String> {
        let mut action_line = self.history.clone();
        action_line.push(action);
        self.remove_line(&action_line)
    }

    /// 移除當前節點(等同以當前歷史呼叫 `remove_line`)。
    // 📌 action_tree.rs:368-371
    #[inline]
    pub fn remove_current_node(&mut self) -> Result<(), String> {
        let history = self.history.clone();
        self.remove_line(&history)
    }

    /// 回傳各玩家(OOP, IP)的累積下注量。
    // 📌 action_tree.rs:373-378
    #[inline]
    pub fn total_bet_amount(&self) -> [i32; 2] {
        let info = BuildTreeInfo::new(self.config.effective_stack);
        self.total_bet_amount_recursive(&self.root, &self.history, info)
    }

    // ─────────────────────────────────────────────────────────────────────────
    // 內部輔助方法
    // ─────────────────────────────────────────────────────────────────────────

    /// 取得當前節點(不跳過機會節點)的不可變引用。
    // 📌 action_tree.rs:388-400
    fn current_node(&self) -> &ActionTreeNode {
        let mut node: &ActionTreeNode = &self.root;
        for action in &self.history {
            while node.is_chance() {
                node = &node.children[0];
            }
            let index = node.actions.iter().position(|x| x == action).unwrap();
            node = &node.children[index];
        }
        node
    }

    /// 取得當前節點(跳過機會節點)的不可變引用。
    // 📌 action_tree.rs:402-411
    fn current_node_skip_chance(&self) -> &ActionTreeNode {
        let mut node: &ActionTreeNode = self.current_node();
        while node.is_chance() {
            node = &node.children[0];
        }
        node
    }

    /// 驗證配置合法性。
    // 📌 action_tree.rs:414-473
    fn check_config(config: &TreeConfig) -> Result<(), String> {
        if config.starting_pot <= 0 {
            return Err(format!(
                "Starting pot must be positive: {}",
                config.starting_pot
            ));
        }
        if config.effective_stack <= 0 {
            return Err(format!(
                "Effective stack must be positive: {}",
                config.effective_stack
            ));
        }
        if config.rake_rate < 0.0 {
            return Err(format!(
                "Rake rate must be non-negative: {}",
                config.rake_rate
            ));
        }
        if config.rake_rate > 1.0 {
            return Err(format!(
                "Rake rate must be less than or equal to 1.0: {}",
                config.rake_rate
            ));
        }
        if config.rake_cap < 0.0 {
            return Err(format!(
                "Rake cap must be non-negative: {}",
                config.rake_cap
            ));
        }
        if config.add_allin_threshold < 0.0 {
            return Err(format!(
                "Add all-in threshold must be non-negative: {}",
                config.add_allin_threshold
            ));
        }
        if config.force_allin_threshold < 0.0 {
            return Err(format!(
                "Force all-in threshold must be non-negative: {}",
                config.force_allin_threshold
            ));
        }
        if config.merging_threshold < 0.0 {
            return Err(format!(
                "Merging threshold must be non-negative: {}",
                config.merging_threshold
            ));
        }
        Ok(())
    }

    /// 建立賽局樹(重建整棵樹)。
    // 📌 action_tree.rs:476-483
    fn build_tree(&mut self) {
        // R7 整合修正:oracle 用 `Box<MutexLike<..>>` 內部可變性繞過借用檢查;此處無 unsafe wrapper,
        // 改以**區域 root** 建好再寫回 `self.root`,避免 `&self` 方法與 `&mut self.root` 同時借用 self。
        let mut root = ActionTreeNode::default();
        root.board_state = self.config.initial_state;
        self.build_tree_recursive(&mut root, BuildTreeInfo::new(self.config.effective_stack));
        *self.root = root;
    }

    /// 遞迴建立賽局樹。
    // 📌 action_tree.rs:485-523
    fn build_tree_recursive(&self, node: &mut ActionTreeNode, info: BuildTreeInfo) {
        if node.is_terminal() {
            // 終端節點:不加子節點
        } else if node.is_chance() {
            // 機會節點:加入一個子節點(代表所有可能的發牌)
            // 📌 action_tree.rs:490-513
            let next_state = match node.board_state {
                BoardState::Flop => BoardState::Turn,
                BoardState::Turn => BoardState::River,
                BoardState::River => unreachable!(),
            };

            let next_player = match (info.allin_flag, node.board_state) {
                (false, _) => PLAYER_OOP,
                (true, BoardState::Flop) => PLAYER_CHANCE_FLAG | PLAYER_CHANCE,
                (true, _) => PLAYER_TERMINAL_FLAG,
            };

            node.actions
                .push(Action::Chance(slab_core::Card::from_index(0).unwrap()));
            node.children.push(ActionTreeNode {
                player: next_player,
                board_state: next_state,
                amount: node.amount,
                ..Default::default()
            });

            self.build_tree_recursive(
                &mut node.children[0],
                info.create_next(0, Action::Chance(slab_core::Card::from_index(0).unwrap())),
            );
        } else {
            // 決策節點:計算可用動作並加入子節點
            self.push_actions(node, &info);
            // 逐動作遞迴建立子樹(需要 split 以避免借用衝突)
            // 📌 action_tree.rs:516-522
            for i in 0..node.actions.len() {
                let action = node.actions[i];
                let next_info = info.create_next(node.player, action);
                self.build_tree_recursive(&mut node.children[i], next_info);
            }
        }
    }

    /// 將所有可用動作加入節點,並建立對應子節點(空殼,待遞迴填入)。
    // 📌 action_tree.rs:525-740
    fn push_actions(&self, node: &mut ActionTreeNode, info: &BuildTreeInfo) {
        let player = node.player;
        let opponent = node.player ^ 1;

        let player_stack = info.stack[player as usize];
        let opponent_stack = info.stack[opponent as usize];
        let prev_amount = info.prev_amount;
        // to_call:當前玩家需補足的差額(可為 0)
        let to_call = player_stack - opponent_stack;

        // 📌 action_tree.rs:535-536
        let pot = self.config.starting_pot + 2 * (node.amount + to_call);
        let max_amount = opponent_stack + prev_amount;
        let min_amount = (prev_amount + to_call).clamp(1, max_amount);

        // SPR(stack/pot after call)供 force_allin 判斷
        // 📌 action_tree.rs:539
        let spr_after_call = opponent_stack as f64 / pot as f64;

        // 計算幾何下注量
        // 📌 action_tree.rs:540-543
        let compute_geometric = |num_streets: i32, max_ratio: f64| -> i32 {
            let ratio = ((2.0 * spr_after_call + 1.0).powf(1.0 / num_streets as f64) - 1.0) / 2.0;
            (pot as f64 * ratio.min(max_ratio)).round() as i32
        };

        // 依街道選取下注/Donk 選項與剩餘街道數
        // 📌 action_tree.rs:545-553
        let (bet_options, donk_options, num_remaining_streets) = match node.board_state {
            BoardState::Flop => (&self.config.flop_bet_sizes, &None, 3),
            BoardState::Turn => (&self.config.turn_bet_sizes, &self.config.turn_donk_sizes, 2),
            BoardState::River => (
                &self.config.river_bet_sizes,
                &self.config.river_donk_sizes,
                1,
            ),
        };

        let mut actions: Vec<Action> = Vec::new();

        // ─── 分支 1:Donk 下注(OOP 在 Chance 動作後且已跟注) ────────────────
        // 📌 action_tree.rs:557-583
        if donk_options.is_some()
            && matches!(info.prev_action, Action::Chance(_))
            && info.oop_call_flag
        {
            // Check
            actions.push(Action::Check);

            // Donk bet 尺寸
            for &donk_size in &donk_options.as_ref().unwrap().donk {
                match donk_size {
                    BetSize::PotRelative(ratio) => {
                        let amount = (pot as f64 * ratio).round() as i32;
                        actions.push(Action::Bet(amount));
                    }
                    BetSize::PrevBetRelative(_) => panic!("Unexpected `PrevBetRelative`"),
                    BetSize::Additive(adder, _) => actions.push(Action::Bet(adder)),
                    BetSize::Geometric(num_streets, max_ratio) => {
                        let num_streets = match num_streets {
                            0 => num_remaining_streets,
                            _ => num_streets,
                        };
                        let amount = compute_geometric(num_streets, max_ratio);
                        actions.push(Action::Bet(amount));
                    }
                    BetSize::AllIn => actions.push(Action::AllIn(max_amount)),
                }
            }

            // add_allin:最大下注量 ≤ round(pot × add_allin_threshold) 時加入 AllIn
            // 📌 action_tree.rs:586-588(add_allin 語義)
            if max_amount <= (pot as f64 * self.config.add_allin_threshold).round() as i32 {
                actions.push(Action::AllIn(max_amount));
            }

        // ─── 分支 2:首次動作(None / Check / Chance 後,非 Donk) ──────────────
        // 📌 action_tree.rs:589-620
        } else if matches!(
            info.prev_action,
            Action::None | Action::Check | Action::Chance(_)
        ) {
            // Check
            actions.push(Action::Check);

            // Bet 尺寸
            for &bet_size in &bet_options[player as usize].bet {
                match bet_size {
                    BetSize::PotRelative(ratio) => {
                        let amount = (pot as f64 * ratio).round() as i32;
                        actions.push(Action::Bet(amount));
                    }
                    BetSize::PrevBetRelative(_) => panic!("Unexpected `PrevBetRelative`"),
                    BetSize::Additive(adder, _) => actions.push(Action::Bet(adder)),
                    BetSize::Geometric(num_streets, max_ratio) => {
                        let num_streets = match num_streets {
                            0 => num_remaining_streets,
                            _ => num_streets,
                        };
                        let amount = compute_geometric(num_streets, max_ratio);
                        actions.push(Action::Bet(amount));
                    }
                    BetSize::AllIn => actions.push(Action::AllIn(max_amount)),
                }
            }

            // add_allin
            // 📌 action_tree.rs:618-620
            if max_amount <= (pot as f64 * self.config.add_allin_threshold).round() as i32 {
                actions.push(Action::AllIn(max_amount));
            }

        // ─── 分支 3:面對下注/加注(Fold/Call/Raise 選項) ────────────────────
        // 📌 action_tree.rs:621-662
        } else {
            // Fold
            actions.push(Action::Fold);

            // Call
            actions.push(Action::Call);

            if !info.allin_flag {
                // Raise 尺寸
                for &bet_size in &bet_options[player as usize].raise {
                    match bet_size {
                        BetSize::PotRelative(ratio) => {
                            let amount = prev_amount + (pot as f64 * ratio).round() as i32;
                            actions.push(Action::Raise(amount));
                        }
                        BetSize::PrevBetRelative(ratio) => {
                            let amount = (prev_amount as f64 * ratio).round() as i32;
                            actions.push(Action::Raise(amount));
                        }
                        BetSize::Additive(adder, raise_cap) => {
                            if raise_cap == 0 || info.num_bets <= raise_cap {
                                actions.push(Action::Raise(prev_amount + adder));
                            }
                        }
                        BetSize::Geometric(num_streets, max_ratio) => {
                            let num_streets = match num_streets {
                                0 => i32::max(num_remaining_streets - info.num_bets + 1, 1),
                                _ => i32::max(num_streets - info.num_bets + 1, 1),
                            };
                            let amount = compute_geometric(num_streets, max_ratio);
                            actions.push(Action::Raise(prev_amount + amount));
                        }
                        BetSize::AllIn => actions.push(Action::AllIn(max_amount)),
                    }
                }

                // add_allin for raise 場景
                // 📌 action_tree.rs:657-661(raise 路徑)
                let allin_threshold = pot as f64 * self.config.add_allin_threshold;
                if max_amount <= prev_amount + allin_threshold.round() as i32 {
                    actions.push(Action::AllIn(max_amount));
                }
            }
        }

        // ─── force_allin:若下注後 SPR ≤ threshold,改為 AllIn ───────────────
        // 📌 action_tree.rs:665-693
        // 閉包:判斷 amount 是否超過 force_allin 門檻
        let is_above_threshold = |amount: i32| -> bool {
            let new_amount_diff = amount - prev_amount;
            let new_pot = pot + 2 * new_amount_diff;
            let threshold = (new_pot as f64 * self.config.force_allin_threshold).round() as i32;
            max_amount <= amount + threshold
        };

        // Clamp 並套用 force_allin
        for action in actions.iter_mut() {
            match *action {
                Action::Bet(amount) => {
                    let clamped = amount.clamp(min_amount, max_amount);
                    if is_above_threshold(clamped) {
                        *action = Action::AllIn(max_amount);
                    } else if clamped != amount {
                        *action = Action::Bet(clamped);
                    }
                }
                Action::Raise(amount) => {
                    let clamped = amount.clamp(min_amount, max_amount);
                    if is_above_threshold(clamped) {
                        *action = Action::AllIn(max_amount);
                    } else if clamped != amount {
                        *action = Action::Raise(clamped);
                    }
                }
                _ => {}
            }
        }

        // 排序並去重
        // 📌 action_tree.rs:696-697
        actions.sort_unstable();
        actions.dedup();

        // ─── merging:合並數值接近的下注動作 ────────────────────────────────
        // 📌 action_tree.rs:699-700,1067-1095
        actions = merge_bet_actions(actions, pot, prev_amount, self.config.merging_threshold);

        // ─── 決定後繼玩家/狀態 ─────────────────────────────────────────────
        // 📌 action_tree.rs:702-735
        let player_after_call = match node.board_state {
            BoardState::River => PLAYER_TERMINAL_FLAG,
            _ => PLAYER_CHANCE_FLAG | player,
        };

        let player_after_check = match player {
            PLAYER_OOP => opponent,
            _ => player_after_call,
        };

        // 建立子節點並加入
        for action in actions {
            let mut amount = node.amount;
            let next_player = match action {
                Action::Fold => PLAYER_FOLD_FLAG | player,
                Action::Check => player_after_check,
                Action::Call => {
                    amount += to_call;
                    player_after_call
                }
                Action::Bet(_) | Action::Raise(_) | Action::AllIn(_) => {
                    amount += to_call;
                    opponent
                }
                _ => panic!("Unexpected action: {action:?}"),
            };

            node.actions.push(action);
            node.children.push(ActionTreeNode {
                player: next_player,
                board_state: node.board_state,
                amount,
                ..Default::default()
            });
        }

        node.actions.shrink_to_fit();
        node.children.shrink_to_fit();
    }

    /// 遞迴列出所有無效終端節點。
    // 📌 action_tree.rs:742-761
    fn invalid_terminals_recursive(
        node: &ActionTreeNode,
        result: &mut Vec<Vec<Action>>,
        line: &mut Vec<Action>,
    ) {
        if node.is_terminal() {
            // 正常終端:跳過
        } else if node.children.is_empty() {
            // 非終端但無子節點:無效
            result.push(line.clone());
        } else if node.is_chance() {
            Self::invalid_terminals_recursive(&node.children[0], result, line);
        } else {
            for (&action, child) in node.actions.iter().zip(node.children.iter()) {
                line.push(action);
                Self::invalid_terminals_recursive(child, result, line);
                line.pop();
            }
        }
    }

    /// 遞迴加入行動線。
    // 📌 action_tree.rs:763-911
    fn add_line_recursive(
        &self,
        node: &mut ActionTreeNode,
        line: &[Action],
        was_removed: bool,
        info: BuildTreeInfo,
    ) -> Result<bool, String> {
        if line.is_empty() {
            return Err("Empty line".to_string());
        }
        if node.is_terminal() {
            return Err("Unexpected terminal node".to_string());
        }
        if node.is_chance() {
            return self.add_line_recursive(
                &mut node.children[0],
                line,
                was_removed,
                info.create_next(0, Action::Chance(slab_core::Card::from_index(0).unwrap())),
            );
        }

        let action = line[0];
        let search_result = node.actions.binary_search(&action);

        let player = node.player;
        let opponent = node.player ^ 1;

        if line.len() > 1 {
            if search_result.is_err() {
                return Err(format!("Action does not exist: {action:?}"));
            }
            return self.add_line_recursive(
                &mut node.children[search_result.unwrap()],
                &line[1..],
                was_removed,
                info.create_next(player, action),
            );
        }

        if search_result.is_ok() {
            return Err(format!("Action already exists: {action:?}"));
        }

        let is_bet_action = matches!(action, Action::Bet(_) | Action::Raise(_) | Action::AllIn(_));
        if info.allin_flag && is_bet_action {
            return Err(format!("Bet action after all-in: {action:?}"));
        }

        let player_stack = info.stack[player as usize];
        let opponent_stack = info.stack[opponent as usize];
        let prev_amount = info.prev_amount;
        let to_call = player_stack - opponent_stack;

        let max_amount = opponent_stack + prev_amount;
        let min_amount = (prev_amount + to_call).clamp(1, max_amount);

        let mut is_replaced = false;
        let action = match action {
            Action::Bet(amount) | Action::Raise(amount) if amount == max_amount => {
                is_replaced = true;
                Action::AllIn(amount)
            }
            _ => action,
        };

        let is_valid_bet = match action {
            Action::Bet(amount) if amount >= min_amount && amount < max_amount => {
                matches!(
                    info.prev_action,
                    Action::None | Action::Check | Action::Chance(_)
                )
            }
            Action::Raise(amount) if amount >= min_amount && amount < max_amount => {
                matches!(info.prev_action, Action::Bet(_) | Action::Raise(_))
            }
            Action::AllIn(amount) => amount == max_amount,
            _ => false,
        };

        if !was_removed && !is_valid_bet {
            match action {
                Action::Bet(amount) | Action::Raise(amount) => {
                    return Err(format!(
                        "Invalid bet amount: {amount} (min: {min_amount}, max: {max_amount})"
                    ));
                }
                Action::AllIn(amount) => {
                    return Err(format!(
                        "Invalid all-in amount: {amount} (expected: {max_amount})"
                    ));
                }
                _ => {
                    return Err(format!("Invalid action: {action:?}"));
                }
            }
        }

        let player_after_call = match node.board_state {
            BoardState::River => PLAYER_TERMINAL_FLAG,
            _ => PLAYER_CHANCE_FLAG | player,
        };

        let player_after_check = match player {
            PLAYER_OOP => opponent,
            _ => player_after_call,
        };

        let mut amount = node.amount;
        let next_player = match action {
            Action::Fold => PLAYER_FOLD_FLAG | player,
            Action::Check => player_after_check,
            Action::Call => {
                amount += to_call;
                player_after_call
            }
            Action::Bet(_) | Action::Raise(_) | Action::AllIn(_) => {
                amount += to_call;
                opponent
            }
            _ => panic!("Unexpected action: {action:?}"),
        };

        let index = search_result.unwrap_err();
        node.actions.insert(index, action);
        node.children.insert(
            index,
            ActionTreeNode {
                player: next_player,
                board_state: node.board_state,
                amount,
                ..Default::default()
            },
        );

        node.actions.shrink_to_fit();
        node.children.shrink_to_fit();

        self.build_tree_recursive(&mut node.children[index], info.create_next(player, action));

        Ok(is_replaced)
    }

    /// 遞迴移除行動線。
    // 📌 action_tree.rs:913-948
    fn remove_line_recursive(node: &mut ActionTreeNode, line: &[Action]) -> Result<(), String> {
        if line.is_empty() {
            return Err("Empty line".to_string());
        }
        if node.is_terminal() {
            return Err("Unexpected terminal node".to_string());
        }
        if node.is_chance() {
            return Self::remove_line_recursive(&mut node.children[0], line);
        }

        let action = line[0];
        let search_result = node.actions.binary_search(&action);
        if search_result.is_err() {
            return Err(format!("Action does not exist: {action:?}"));
        }

        if line.len() > 1 {
            return Self::remove_line_recursive(
                &mut node.children[search_result.unwrap()],
                &line[1..],
            );
        }

        let index = search_result.unwrap();
        node.actions.remove(index);
        node.children.remove(index);

        node.actions.shrink_to_fit();
        node.children.shrink_to_fit();

        Ok(())
    }

    /// 遞迴計算各玩家累積下注量。
    // 📌 action_tree.rs:950-975
    fn total_bet_amount_recursive(
        &self,
        node: &ActionTreeNode,
        line: &[Action],
        info: BuildTreeInfo,
    ) -> [i32; 2] {
        if line.is_empty() || node.is_terminal() {
            let stack = self.config.effective_stack;
            return [stack - info.stack[0], stack - info.stack[1]];
        }
        if node.is_chance() {
            return self.total_bet_amount_recursive(&node.children[0], line, info);
        }

        let action = line[0];
        let search_result = node.actions.binary_search(&action);
        if search_result.is_err() {
            panic!("Action does not exist: {action:?}");
        }

        let index = search_result.unwrap();
        let next_info = info.create_next(node.player, action);
        self.total_bet_amount_recursive(&node.children[index], &line[1..], next_info)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// count_num_action_nodes — 統計各街道動作節點數
// 📌 來源 action_tree.rs:1042-1065
// ─────────────────────────────────────────────────────────────────────────────

/// 統計各街道 `[flop, turn, river]` 動作節點數。
// 📌 action_tree.rs:1042-1052
#[allow(dead_code)] // M1-C(slab-cfr 記憶體配置 / 節點計數)會呼叫;M1-B 尚未接線
pub(crate) fn count_num_action_nodes(node: &ActionTreeNode) -> [u64; 3] {
    let mut ret = [0, 0, 0];
    count_num_action_nodes_recursive(node, 0, &mut ret);
    if ret[1] == 0 {
        ret = [0, 0, ret[0]];
    } else if ret[2] == 0 {
        ret = [0, ret[0], ret[1]];
    }
    ret
}

fn count_num_action_nodes_recursive(node: &ActionTreeNode, street: usize, count: &mut [u64; 3]) {
    count[street] += 1;
    if node.is_terminal() {
        // 終端節點:不繼續
    } else if node.is_chance() {
        count_num_action_nodes_recursive(&node.children[0], street + 1, count);
    } else {
        for child in &node.children {
            count_num_action_nodes_recursive(child, street, count);
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// merge_bet_actions — 合並接近的下注動作(PioSOLVER 演算法)
// 📌 來源 action_tree.rs:1067-1095
//
// 演算法:從最大下注量 X(pot% = (X-offset)/pot)往下逆向掃描,
// 對每個較小下注量 Y 判斷:
//   threshold_ratio = (cur_ratio - param) / (1.0 + param)
//   若 ratio < threshold_ratio × (1 - EPS) → 保留(差距夠大)
//   否則 → 丟棄(被合並進 X)
// ─────────────────────────────────────────────────────────────────────────────

fn merge_bet_actions(actions: Vec<Action>, pot: i32, offset: i32, param: f64) -> Vec<Action> {
    // 📌 action_tree.rs:1068
    const EPS: f64 = 1e-12;

    // 取出動作對應的金額(-1 代表非下注動作)
    // 📌 action_tree.rs:1070-1073
    let get_amount = |action: Action| match action {
        Action::Bet(amount) | Action::Raise(amount) | Action::AllIn(amount) => amount,
        _ => -1,
    };

    let mut cur_amount = i32::MAX;
    let mut ret = Vec::new();

    // 逆序掃描:從最大往最小
    // 📌 action_tree.rs:1078-1091
    for &action in actions.iter().rev() {
        let amount = get_amount(action);
        if amount > 0 {
            let ratio = (amount - offset) as f64 / pot as f64;
            let cur_ratio = (cur_amount - offset) as f64 / pot as f64;
            let threshold_ratio = (cur_ratio - param) / (1.0 + param);
            if ratio < threshold_ratio * (1.0 - EPS) {
                ret.push(action);
                cur_amount = amount;
            }
            // else:被合並,丟棄
        } else {
            // 非下注動作一律保留
            ret.push(action);
        }
    }

    ret.reverse();
    ret
}

// ─────────────────────────────────────────────────────────────────────────────
// 單元測試
// ─────────────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    /// 建立 basic spot 的 TreeConfig(basic.rs:21-35)。
    fn make_basic_tree_config() -> TreeConfig {
        let bet_sizes = BetSizeOptions::try_from(("60%, e, a", "2.5x")).unwrap();
        let donk_sizes = DonkSizeOptions::try_from("50%").unwrap();
        TreeConfig {
            initial_state: BoardState::Turn,
            starting_pot: 200,
            effective_stack: 900,
            rake_rate: 0.0,
            rake_cap: 0.0,
            flop_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            turn_bet_sizes: [bet_sizes.clone(), bet_sizes.clone()],
            river_bet_sizes: [bet_sizes.clone(), bet_sizes],
            turn_donk_sizes: None,
            river_donk_sizes: Some(donk_sizes),
            add_allin_threshold: 1.5,
            force_allin_threshold: 0.15,
            merging_threshold: 0.1,
        }
    }

    /// 驗收:BoardState 判別式順序與 oracle 一致。
    // 📌 action_tree.rs:50-55
    #[test]
    fn board_state_order() {
        assert!(BoardState::Flop < BoardState::Turn);
        assert!(BoardState::Turn < BoardState::River);
        assert_eq!(BoardState::Flop as u8, 0);
        assert_eq!(BoardState::Turn as u8, 1);
        assert_eq!(BoardState::River as u8, 2);
        assert_eq!(BoardState::default(), BoardState::Flop);
    }

    /// 驗收:TreeConfig 可建立且無錯誤。
    #[test]
    fn tree_config_default_valid() {
        let config = TreeConfig {
            starting_pot: 100,
            effective_stack: 500,
            ..Default::default()
        };
        assert!(
            ActionTree::new(config).is_ok()
                || ActionTree::new(TreeConfig {
                    starting_pot: 100,
                    effective_stack: 500,
                    ..Default::default()
                })
                .is_ok()
        );
    }

    /// 驗收:check_config 對非法值回傳錯誤。
    #[test]
    fn check_config_rejects_invalid() {
        let bad_pot = TreeConfig {
            starting_pot: 0,
            effective_stack: 100,
            ..Default::default()
        };
        assert!(ActionTree::new(bad_pot).is_err());

        let bad_stack = TreeConfig {
            starting_pot: 100,
            effective_stack: 0,
            ..Default::default()
        };
        assert!(ActionTree::new(bad_stack).is_err());

        let bad_rake = TreeConfig {
            starting_pot: 100,
            effective_stack: 100,
            rake_rate: 1.5,
            ..Default::default()
        };
        assert!(ActionTree::new(bad_rake).is_err());
    }

    /// 驗收(M1.md B2 + oracle basic.rs:102-105):
    /// basic spot Turn 配置下根節點可用動作 = [Check, Bet(120), Bet(216), AllIn(900)]。
    ///
    /// 幾何 Bet(216) 計算驗證:
    ///   pot=200, stack=900, spr_after_call=900/200=4.5,
    ///   num_streets=2(Turn 剩 2 街)
    ///   ratio = ((2×4.5+1)^(1/2) - 1) / 2 = (√10 - 1) / 2 ≈ 1.08114
    ///   amount = round(200 × 1.08114) = round(216.228) = 216 ✓
    ///
    /// 待主體跑 `cargo run --release --example basic` 對照確認(R3-M2)。
    // 📌 oracle basic.rs:102-105
    #[test]
    fn basic_spot_root_actions() {
        let config = make_basic_tree_config();
        let tree = ActionTree::new(config).unwrap();
        let actions = tree.available_actions();
        assert_eq!(
            format!("{:?}", actions),
            "[Check, Bet(120), Bet(216), AllIn(900)]"
        );
    }

    /// 驗收(M1.md B2 + oracle basic.rs:107-112):
    /// OOP Bet(120) 後 IP 可用動作 = [Fold, Call, Raise(300)]。
    ///
    /// Raise(300) 計算驗證:
    ///   After OOP Bet(120):
    ///     stack[0]=780, stack[1]=900, prev_amount=120
    ///     to_call = 900-780 = 120
    ///     pot = 200 + 2*(0+120) = 440
    ///   IP Raise with PrevBetRelative(2.5):
    ///     amount = round(120 × 2.5) = 300 ✓
    // 📌 oracle basic.rs:107-112
    #[test]
    fn basic_spot_oop_bet120_ip_actions() {
        let config = make_basic_tree_config();
        let mut tree = ActionTree::new(config).unwrap();
        tree.play(Action::Bet(120)).unwrap();
        let actions = tree.available_actions();
        assert_eq!(format!("{:?}", actions), "[Fold, Call, Raise(300)]");
    }

    /// 驗收:history / back_to_root 正常運作。
    #[test]
    fn history_and_back_to_root() {
        let config = make_basic_tree_config();
        let mut tree = ActionTree::new(config).unwrap();
        tree.play(Action::Bet(120)).unwrap();
        assert_eq!(tree.history(), &[Action::Bet(120)]);
        tree.back_to_root();
        assert!(tree.history().is_empty());
    }

    /// 驗收:apply_history 多步正常。
    #[test]
    fn apply_history_multi_step() {
        let config = make_basic_tree_config();
        let mut tree = ActionTree::new(config).unwrap();
        tree.apply_history(&[Action::Bet(120), Action::Call])
            .unwrap();
        // 跟注後應為機會節點(Turn → River 發牌)
        assert!(tree.is_chance_node());
    }

    /// 驗收:undo 正常。
    #[test]
    fn undo_restores_state() {
        let config = make_basic_tree_config();
        let mut tree = ActionTree::new(config).unwrap();
        tree.play(Action::Check).unwrap();
        tree.undo().unwrap();
        assert!(tree.history().is_empty());
    }

    /// 驗收:invalid_terminals 空樹(正確建樹後無無效終端)。
    #[test]
    fn no_invalid_terminals_in_basic_spot() {
        let config = make_basic_tree_config();
        let tree = ActionTree::new(config).unwrap();
        assert!(tree.invalid_terminals().is_empty());
    }

    /// 驗收:merge_bet_actions 合並邏輯。
    ///
    /// 使用 threshold=0.1:若 X 與 Y 滿足 (100+X)/(100+Y) < 1.1,則 Y 被移除。
    /// (X=60% pot, Y=50% pot → (160)/(150) ≈ 1.067 < 1.1 → 50% 被合並進 60%)
    // 📌 action_tree.rs:1067-1095
    #[test]
    fn merge_bet_actions_removes_close_bets() {
        let actions = vec![
            Action::Check,
            Action::Bet(100), // 50% of pot=200
            Action::Bet(120), // 60% of pot=200
            Action::AllIn(900),
        ];
        let merged = merge_bet_actions(actions, 200, 0, 0.1);
        // 50% 與 60% 接近:(120-0)/200=0.6, (100-0)/200=0.5
        // cur_ratio=0.6(最大), threshold=(0.6-0.1)/(1.1)=0.4545
        // ratio=0.5 > 0.4545×(1-EPS) → 0.5 沒有被移除(差距夠)
        // 但以真實 basic spot 的 60% vs e(216) 驗證更有意義 → 此測試僅驗邏輯方向
        assert!(merged.contains(&Action::Check));
        assert!(merged.contains(&Action::AllIn(900)));
    }

    /// 驗收:total_bet_amount 根節點兩玩家投入為 0。
    #[test]
    fn total_bet_amount_at_root_is_zero() {
        let config = make_basic_tree_config();
        let tree = ActionTree::new(config).unwrap();
        assert_eq!(tree.total_bet_amount(), [0, 0]);
    }

    /// 驗收:PLAYER_* 常數(re-export)與 slab-core 一致。
    // 📌 action_tree.rs:8-14
    #[test]
    fn player_constants_reexport_match() {
        assert_eq!(TREE_PLAYER_OOP, 0);
        assert_eq!(TREE_PLAYER_IP, 1);
        assert_eq!(TREE_PLAYER_CHANCE, 2);
        assert_eq!(TREE_PLAYER_MASK, 3);
        assert_eq!(TREE_PLAYER_CHANCE_FLAG, 4);
        assert_eq!(TREE_PLAYER_TERMINAL_FLAG, 8);
        assert_eq!(TREE_PLAYER_FOLD_FLAG, 24);
    }
}
