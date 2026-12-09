# slab-tree — 下注尺寸語言 + 賽局動作樹

> 上層導覽:[../../codemap.md](../../codemap.md) | 計畫:[改造計畫/M1.md(B)](../../改造計畫/M1.md)
> 狀態:✅ **M1-B 完成**。

---

## 架構

**職責**:① 解析下注尺寸「迷你語言」(`60%`/`2.5x`/`e`/`a`…);② 由 `TreeConfig` 建出 HU 後翻**動作樹**(誰行動、可用動作、子樹),供 slab-cfr 走訪建完整 node_arena。

**設計要點**:
- **near-verbatim port** from oracle `action_tree.rs` / `bet_size.rs`。
- **動作樹 ≠ 完整賽局樹**:此樹只含下注/加注/check/call/fold 的動作分支;發牌(turn/river chance)以單一 `Action::Chance` 佔位代表,**不展開具體牌**(具體發牌與牌力在 slab-cfr）。
- **建樹借用模型**:`root: Box<ActionTreeNode>`(取代 oracle `MutexLike`);R7 整合修正 `&self` 方法 + `&mut self.root` 借用衝突 → 改用**區域 root / `mem::take`**(見 build_tree / add_line 註)。
- **跨 crate 走訪(R7 / Phase 1c')**:`ActionTreeNode` 為 `pub(crate)`(封裝),對外提供公開唯讀 **`NodeView` + `ActionTree::{root_view,current_view}`**；前者建完整樹，後者保留目前 action history 的節點，供 slab-cfr 建真正下游子賽局，**不外洩內部結構**。
- 門檻語義逐字照搬:`add_allin`(`max_amount ≤ round(pot*threshold)`)、`force_allin`(SPR)、`merging`(PioSOLVER 式)。

**驗收**:basic spot(turn,pot200,stack900,bets `60%,e,a`/raise `2.5x`)→ root 可用動作 `[Check, Bet(120), Bet(216), AllIn(900)]`、OOP `Bet(120)` 後 IP `[Fold, Call, Raise(300)]`,**對 oracle `examples/basic.rs` 自身斷言逐一致**。

---

## 模塊(`crates/slab-tree/src/`)

| 檔案 | 公開 API | 說明 |
|------|---------|------|
| **lib.rs** | `pub use action_tree::{ActionTree,BoardState,TreeConfig}`、`bet_size::{BetSize,BetSizeOptions,DonkSizeOptions}` | crate 入口。 |
| **bet_size.rs** | `BetSize{PotRelative,PrevBetRelative,Additive,Geometric,AllIn}`、`BetSizeOptions{bet,raise}`、`DonkSizeOptions{donk}`、`TryFrom<(&str,&str)>`/`TryFrom<&str>`、`bet_size_from_str`(pub(crate)) | 下注尺寸迷你語言;後綴 `%`(底池比)/ `x`(前注比,bets 不可用)/ `c`(加注)/ `(c+r)` / `a`(全下);**Geometric**:`e`(街數 0=自動)/ `Ne`(街數 N)/ `eF%`(最大 F%)/ `NeF%`(街數 N + 最大 F%);大小寫不敏感。測試移植 oracle 解析例。 |
| **action_tree.rs** | `BoardState{Flop,Turn,River}`、`TreeConfig`(13 欄)、`ActionTree`、`NodeView<'a>`;`ActionTree::new/config/add_line/remove_line/added_lines/removed_lines/invalid_terminals/add_action/remove_action/remove_current_node/play/undo/back_to_root/available_actions/history/apply_history/is_terminal_node/is_chance_node/total_bet_amount/**root_view/current_view**`;`NodeView::player/board_state/amount/is_terminal/is_chance/num_children/child/actions_and_children` | 建樹核心 + 互動式遍歷 cursor + 公開唯讀 `NodeView`。`current_view` 保留 cursor 所指節點（含 chance），供 Phase 1c' 依完整 history 建真實 subtree；`ActionTreeNode` 仍為 `pub(crate)`。re-export `slab_core::PLAYER_*` 為 `TREE_PLAYER_*`。`count_num_action_nodes` 標 `#[allow(dead_code)]`(M1-C 用)。 |

> 變更同步:`NodeView` 或建樹語義異動時,須同步 slab-cfr 的 `build_node_arena`(它是唯一消費者)。
