//! `slab-cli` JSON 資料契約(M4-A)+ 指令分派。
//!
//! 🔒 **隔離鐵律**:本檔只依賴 `slab-*` crate,**不** import pokersolver / TexasSolver。
//! 此 CLI 是**進程邊界**:消費端(study UI 前端 / pokersolver live)以子進程 + 逐行 JSON 驅動。
//!
//! ## 協定(一行一個 JSON 物件,request → response)
//! Request 以 `"cmd"` 標籤分派:
//!   - `{"cmd":"ping"}` → 健康檢查。
//!   - `{"cmd":"solve", ...SpotConfig}` → 建樹 + 解 + finalize;回 SolveResult(可剝削度/手牌數/賽局價值/root 動作)。
//!   - `{"cmd":"navigate","history":[i,...]}` → 從 root 套用動作序列;回 NodeInfo。
//!   - `{"cmd":"reset"}` → 回 root;回 NodeInfo。
//!   - `{"cmd":"node"}` → 當前節點資訊(board/玩家/可用動作/history)。
//!   - `{"cmd":"strategy"}` → 當前**決策**節點行動方的平均策略 grid([action][hand])。
//!   - `{"cmd":"values","player":p}` → 當前節點 player 的**逐手 EV + equity**(+ 手牌清單)。
//!   - `{"cmd":"estimate_gpu","spot":{...}}` → GPU 記憶體預估(建樹不解;bytes/分項/free/total VRAM;
//!     gpu build 限定)。
//! Response:`{"ok":true,"result":...}` 或 `{"ok":false,"error":"..."}`。
//!
//! **範圍(M4-A)**:非-bunching 同構導覽已支援(M4-3);bunching 解可建可解,但**導覽穿過發牌**待 M4-3b。

use serde::{Deserialize, Serialize};
use slab_bunching::BunchingData;
use slab_cfr::game::{CardConfig, SlabGame};
use slab_core::game::Game; // num_private_hands trait 方法
use slab_core::{Action, Card, Range, Rank, Suit};
use slab_tree::action_tree::{ActionTree, BoardState, TreeConfig};
use slab_tree::bet_size::{BetSizeOptions, DonkSizeOptions};

// ─────────────────────────────────────────────────────────────────────────────
// 牌 / 手牌 字串轉換
// ─────────────────────────────────────────────────────────────────────────────

fn rank_from_char(c: char) -> Option<u8> {
    Some(match c.to_ascii_uppercase() {
        '2' => 0, '3' => 1, '4' => 2, '5' => 3, '6' => 4, '7' => 5, '8' => 6, '9' => 7,
        'T' => 8, 'J' => 9, 'Q' => 10, 'K' => 11, 'A' => 12,
        _ => return None,
    })
}

fn suit_from_char(c: char) -> Option<u8> {
    Some(match c.to_ascii_lowercase() {
        'c' => 0, 'd' => 1, 'h' => 2, 's' => 3,
        _ => return None,
    })
}

/// "Td" → Card。
pub fn parse_card(s: &str) -> Result<Card, String> {
    let s = s.trim();
    let mut it = s.chars();
    let rc = it.next().ok_or_else(|| "空牌字串".to_string())?;
    let sc = it.next().ok_or_else(|| format!("牌 '{s}' 缺花色"))?;
    let r = rank_from_char(rc).ok_or_else(|| format!("非法點數 '{rc}'"))?;
    let su = suit_from_char(sc).ok_or_else(|| format!("非法花色 '{sc}'"))?;
    Card::from_index(r * 4 + su).ok_or_else(|| format!("非法牌 '{s}'"))
}

/// "Td9d6h" 或 "Td 9d 6h" → 牌向量。
fn parse_cards(s: &str) -> Result<Vec<Card>, String> {
    let compact: String = s.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.is_empty() {
        return Ok(Vec::new());
    }
    if !compact.chars().count().is_multiple_of(2) {
        return Err(format!("牌字串長度須為偶數: '{s}'"));
    }
    let chars: Vec<char> = compact.chars().collect();
    chars
        .chunks(2)
        .map(|p| parse_card(&p.iter().collect::<String>()))
        .collect()
}

fn parse_flop(s: &str) -> Result<[Card; 3], String> {
    let v = parse_cards(s)?;
    if v.len() != 3 {
        return Err(format!("flop 須 3 張牌,got {} ('{s}')", v.len()));
    }
    Ok([v[0], v[1], v[2]])
}

/// Card → "Td"。
pub fn card_to_string(c: Card) -> String {
    let idx = c.index();
    let r = Rank::from_u8(idx / 4).map(|r| r.to_char()).unwrap_or('?');
    let s = Suit::from_u8(idx % 4).map(|s| s.to_char()).unwrap_or('?');
    format!("{r}{s}")
}

/// 一手 2 張牌 → 13×13 grid 標籤("AA" / "AKs" / "AKo")。
fn hand_label(c1: Card, c2: Card) -> String {
    let (r1, s1) = (c1.index() / 4, c1.index() % 4);
    let (r2, s2) = (c2.index() / 4, c2.index() % 4);
    let (hi, lo) = if r1 >= r2 { (r1, r2) } else { (r2, r1) };
    let hc = Rank::from_u8(hi).map(|r| r.to_char()).unwrap_or('?');
    let lc = Rank::from_u8(lo).map(|r| r.to_char()).unwrap_or('?');
    if hi == lo {
        format!("{hc}{lc}")
    } else if s1 == s2 {
        format!("{hc}{lc}s")
    } else {
        format!("{hc}{lc}o")
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// JSON 型別
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
// clippy:`Solve(SpotConfig)` 變體較大,但這是 JSON 協定 enum、SpotConfig 刻意內聯(免 Box 增加協定複雜度)→ 允許。
#[allow(clippy::large_enum_variant)]
pub enum Request {
    Ping,
    Solve(SpotConfig),
    Navigate { history: Vec<usize> },
    Reset,
    Node,
    Strategy,
    Values { player: usize },
    // 解庫(lib-build):build = 解 spot + 寫方案檔;lookup = 載方案檔成常駐 state(後續 navigate/strategy/values 重用)。
    Build { spot: SpotConfig, path: String },
    Lookup { path: String },
    // 節點鎖定(study UI):lock = 導覽至 history 後鎖定該節點策略(row-major [action][hand],
    // 每手欄正規化);unlock = 解除;resolve = 以鎖定重解(未鎖節點 fresh 歸零 + 重跑 CPU solve)。
    Lock { history: Vec<usize>, strategy: Vec<f32> },
    Unlock { history: Vec<usize> },
    Resolve {
        #[serde(default = "default_iters")]
        iterations: u32,
        #[serde(default)]
        target_exploitability: f32,
    },
    /// GPU 記憶體預估(study UI 解算前提示):建樹(不解)→ 配置公式加總 + 裝置 free/total VRAM。
    EstimateGpu { spot: SpotConfig },
}

/// study UI 友善的 spot 輸入(bet sizes 字串套用全街/雙方)。
/// `Serialize`+`Clone`:解庫(lib-build)把 spot 當 header 寫進方案檔(`solution_store`)。
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SpotConfig {
    pub oop_range: String,
    pub ip_range: String,
    pub flop: String,
    #[serde(default)]
    pub turn: Option<String>,
    #[serde(default)]
    pub river: Option<String>,
    pub pot: i32,
    pub stack: i32,
    #[serde(default)]
    pub rake_rate: f64,
    #[serde(default)]
    pub rake_cap: f64,
    #[serde(default = "default_bet")]
    pub bet_sizes: String,
    #[serde(default)]
    pub raise_sizes: String,
    #[serde(default)]
    pub turn_donk: Option<String>,
    #[serde(default)]
    pub river_donk: Option<String>,
    #[serde(default = "default_allin")]
    pub add_allin_threshold: f64,
    #[serde(default)]
    pub force_allin_threshold: f64,
    #[serde(default = "default_merging")]
    pub merging_threshold: f64,
    #[serde(default = "default_initial")]
    pub initial_state: String,
    #[serde(default = "default_iters")]
    pub iterations: u32,
    #[serde(default)]
    pub target_exploitability: f32,
    #[serde(default)]
    pub bunching_fold_ranges: Vec<String>,
    #[serde(default)]
    pub compression: bool,
}

fn default_bet() -> String { "50%".into() }
fn default_allin() -> f64 { 1.5 }
fn default_merging() -> f64 { 0.1 }
fn default_initial() -> String { "flop".into() }
fn default_iters() -> u32 { 1000 }

#[derive(Debug, Serialize)]
pub struct ActionJson {
    pub kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub amount: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub card: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct HandJson {
    pub c1: String,
    pub c2: String,
    pub label: String,
}

#[derive(Debug, Serialize)]
pub struct SolveResult {
    pub exploitability: f32,
    pub num_oop_hands: usize,
    pub num_ip_hands: usize,
    pub game_value_oop: f32,
    pub game_value_ip: f32,
    pub root_actions: Vec<ActionJson>,
    pub memory_bytes: usize,
}

#[derive(Debug, Serialize)]
pub struct NodeInfo {
    pub board: Vec<String>,
    pub board_idx: Vec<u8>,
    /// 0=OOP / 1=IP;終端或機會節點 = -1。
    pub current_player: i64,
    pub is_terminal: bool,
    pub is_chance: bool,
    pub available_actions: Vec<ActionJson>,
    pub history: Vec<usize>,
    /// 當前節點是否已鎖定(node locking)。
    pub locked: bool,
    /// 全樹鎖定節點總數(UI 顯示「以鎖定重解」徽章)。
    pub locked_count: usize,
    /// 當前節點鎖定手數(per-hand 部分鎖定;未鎖 = 0)。
    pub locked_hands: usize,
}

#[derive(Debug, Serialize)]
pub struct StrategyResult {
    /// 行動方(0/1)。
    pub player: usize,
    pub num_actions: usize,
    pub num_hands: usize,
    pub actions: Vec<ActionJson>,
    pub hands: Vec<HandJson>,
    /// row-major `[action][hand]`,平均策略機率。
    pub strategy: Vec<f32>,
}

#[derive(Debug, Serialize)]
pub struct ValuesResult {
    pub player: usize,
    pub num_hands: usize,
    pub hands: Vec<HandJson>,
    /// 逐手 EV(籌碼,絕對值含 pot 分額)。
    pub ev: Vec<f32>,
    /// 逐手 equity(0..1)。
    pub equity: Vec<f32>,
}

// ─────────────────────────────────────────────────────────────────────────────
// 轉換 helper
// ─────────────────────────────────────────────────────────────────────────────

pub(crate) fn action_json(a: Action) -> ActionJson {
    let (kind, amount, card) = match a {
        Action::None => ("none", None, None),
        Action::Fold => ("fold", None, None),
        Action::Check => ("check", None, None),
        Action::Call => ("call", None, None),
        Action::Bet(x) => ("bet", Some(x), None),
        Action::Raise(x) => ("raise", Some(x), None),
        Action::AllIn(x) => ("allin", Some(x), None),
        Action::Chance(c) => ("chance", None, Some(card_to_string(c))),
    };
    ActionJson { kind: kind.into(), amount, card }
}

fn hands_json(game: &SlabGame, player: usize) -> Vec<HandJson> {
    game.private_cards[player]
        .iter()
        .map(|&(c1, c2)| HandJson {
            c1: card_to_string(c1),
            c2: card_to_string(c2),
            label: hand_label(c1, c2),
        })
        .collect()
}

pub(crate) fn node_info(game: &SlabGame) -> NodeInfo {
    let board_idx = game.current_board();
    let board = board_idx
        .iter()
        .map(|&i| Card::from_index(i).map(card_to_string).unwrap_or_else(|| "??".into()))
        .collect();
    let is_terminal = game.is_terminal_node();
    let is_chance = game.is_chance_node();
    let current_player = if is_terminal || is_chance {
        -1
    } else {
        game.current_player() as i64
    };
    let available_actions = game.available_actions().into_iter().map(action_json).collect();
    NodeInfo {
        board,
        board_idx,
        current_player,
        is_terminal,
        is_chance,
        available_actions,
        history: game.history().to_vec(),
        locked: game.current_node_locked(),
        locked_count: game.locked_node_count(),
        locked_hands: game.current_node_locked_hand_count(),
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// spot → 引擎
// ─────────────────────────────────────────────────────────────────────────────

/// `spot_tree` 回傳:(下注樹, flop, turn?, river?)。
pub(crate) type SpotTree = (ActionTree, [Card; 3], Option<Card>, Option<Card>);

/// spot → 牌面 + ActionTree(純下注樹,毫秒級;**不**建 SlabGame)。
/// `build_game` 與 GPU 記憶體預估(`gpu_estimate`,免 34s 建樹)共用,確保兩者同一棵樹。
pub(crate) fn spot_tree(spot: &SpotConfig) -> Result<SpotTree, String> {
    let flop = parse_flop(&spot.flop)?;
    let parse_opt = |o: &Option<String>| -> Result<Option<Card>, String> {
        match o {
            Some(s) if !s.trim().is_empty() => Ok(Some(parse_card(s)?)),
            _ => Ok(None),
        }
    };
    let turn = parse_opt(&spot.turn)?;
    let river = parse_opt(&spot.river)?;

    let initial_state = match spot.initial_state.to_lowercase().as_str() {
        "flop" => BoardState::Flop,
        "turn" => BoardState::Turn,
        "river" => BoardState::River,
        other => return Err(format!("initial_state 須 flop/turn/river,got '{other}'")),
    };
    let bet = BetSizeOptions::try_from((spot.bet_sizes.as_str(), spot.raise_sizes.as_str()))
        .map_err(|e| format!("bet_sizes: {e}"))?;
    let mk_donk = |o: &Option<String>| -> Result<Option<DonkSizeOptions>, String> {
        match o {
            Some(s) if !s.trim().is_empty() => {
                Ok(Some(DonkSizeOptions::try_from(s.as_str()).map_err(|e| format!("donk: {e}"))?))
            }
            _ => Ok(None),
        }
    };
    let tree_config = TreeConfig {
        initial_state,
        starting_pot: spot.pot,
        effective_stack: spot.stack,
        rake_rate: spot.rake_rate,
        rake_cap: spot.rake_cap,
        flop_bet_sizes: [bet.clone(), bet.clone()],
        turn_bet_sizes: [bet.clone(), bet.clone()],
        river_bet_sizes: [bet.clone(), bet.clone()],
        turn_donk_sizes: mk_donk(&spot.turn_donk)?,
        river_donk_sizes: mk_donk(&spot.river_donk)?,
        add_allin_threshold: spot.add_allin_threshold,
        force_allin_threshold: spot.force_allin_threshold,
        merging_threshold: spot.merging_threshold,
    };
    let action_tree = ActionTree::new(tree_config).map_err(|e| format!("action tree: {e}"))?;
    Ok((action_tree, flop, turn, river))
}

pub(crate) fn build_game(spot: &SpotConfig) -> Result<SlabGame, String> {
    let oop: Range = spot.oop_range.parse().map_err(|e| format!("OOP range: {e}"))?;
    let ip: Range = spot.ip_range.parse().map_err(|e| format!("IP range: {e}"))?;
    let (action_tree, flop, turn, river) = spot_tree(spot)?;
    let card_config = CardConfig { range: [oop, ip], flop, turn, river };
    let mut game = SlabGame::new(card_config, action_tree).map_err(|e| format!("game: {e}"))?;
    if spot.compression {
        game.set_compression(true);
    }
    if !spot.bunching_fold_ranges.is_empty() {
        let fr: Result<Vec<Range>, String> = spot
            .bunching_fold_ranges
            .iter()
            .map(|s| s.parse::<Range>().map_err(|e| format!("fold range: {e}")))
            .collect();
        let mut data = BunchingData::new(&fr?, flop).map_err(|e| format!("bunching: {e}"))?;
        data.process();
        game.set_bunching_effect(&data).map_err(|e| format!("set bunching: {e}"))?;
    }
    Ok(game)
}

// ─────────────────────────────────────────────────────────────────────────────
// 指令分派(回 serde_json::Value 給上層包成 Response)
// ─────────────────────────────────────────────────────────────────────────────

/// 處理一個 request,改動 `state`(常駐引擎),回 result JSON 或錯誤訊息。
pub fn handle(state: &mut Option<SlabGame>, req: Request) -> Result<serde_json::Value, String> {
    match req {
        Request::Ping => Ok(serde_json::json!("pong")),
        Request::Solve(spot) => {
            let mut game = build_game(&spot)?;
            let exploitability = game.solve(spot.iterations, spot.target_exploitability);
            game.back_to_root();
            let ev = game.current_ev();
            let root_actions = game.available_actions().into_iter().map(action_json).collect();
            let result = SolveResult {
                exploitability,
                num_oop_hands: game.num_private_hands(0),
                num_ip_hands: game.num_private_hands(1),
                game_value_oop: ev[0],
                game_value_ip: ev[1],
                root_actions,
                memory_bytes: game.memory_usage(),
            };
            *state = Some(game);
            serde_json::to_value(result).map_err(|e| e.to_string())
        }
        Request::Navigate { history } => {
            let game = state.as_mut().ok_or("尚未 solve(無常駐引擎)")?;
            game.apply_history(&history);
            game.cache_normalized_weights();
            serde_json::to_value(node_info(game)).map_err(|e| e.to_string())
        }
        Request::Reset => {
            let game = state.as_mut().ok_or("尚未 solve")?;
            game.back_to_root();
            game.cache_normalized_weights();
            serde_json::to_value(node_info(game)).map_err(|e| e.to_string())
        }
        Request::Node => {
            let game = state.as_ref().ok_or("尚未 solve")?;
            serde_json::to_value(node_info(game)).map_err(|e| e.to_string())
        }
        Request::Strategy => {
            let game = state.as_ref().ok_or("尚未 solve")?;
            if game.is_terminal_node() || game.is_chance_node() {
                return Err("終端 / 機會節點無策略".into());
            }
            let player = game.current_player();
            let actions: Vec<ActionJson> =
                game.available_actions().into_iter().map(action_json).collect();
            let result = StrategyResult {
                player,
                num_actions: actions.len(),
                num_hands: game.num_private_hands(player),
                actions,
                hands: hands_json(game, player),
                strategy: game.strategy(),
            };
            serde_json::to_value(result).map_err(|e| e.to_string())
        }
        Request::Values { player } => {
            if player > 1 {
                return Err(format!("player 須 0/1,got {player}"));
            }
            let game = state.as_mut().ok_or("尚未 solve")?;
            if game.is_chance_node() {
                return Err("機會節點 EV 待 M4(cfvalues_chance);請導覽到決策/終端節點".into());
            }
            game.cache_normalized_weights();
            let result = ValuesResult {
                player,
                num_hands: game.num_private_hands(player),
                hands: hands_json(game, player),
                ev: game.expected_values(player),
                equity: game.equity(player),
            };
            serde_json::to_value(result).map_err(|e| e.to_string())
        }
        // 解庫:解 spot + 序列化方案寫檔(校準迭代由 spot.iterations/target_exploitability 決定)。
        Request::Build { spot, path } => {
            let (exploitability, blob) = crate::solution_store::solve_spot(&spot)?;
            let bytes = crate::solution_store::serialize_solution(&spot, &blob)?;
            std::fs::write(&path, &bytes).map_err(|e| format!("寫方案檔 {path}: {e}"))?;
            Ok(serde_json::json!({
                "exploitability": exploitability,
                "path": path,
                "blob_len": blob.len(),
                "file_bytes": bytes.len(),
            }))
        }
        // 節點鎖定:導覽至 history → 鎖定該節點策略(slab-cfr 驗證 + per-hand 正規化)→ 回 node info。
        Request::Lock { history, strategy } => {
            let game = state.as_mut().ok_or("尚未 solve(無常駐引擎)")?;
            game.apply_history(&history);
            game.lock_current_node_strategy(&strategy)?;
            game.cache_normalized_weights();
            serde_json::to_value(node_info(game)).map_err(|e| e.to_string())
        }
        Request::Unlock { history } => {
            let game = state.as_mut().ok_or("尚未 solve(無常駐引擎)")?;
            game.apply_history(&history);
            game.unlock_current_node()?;
            game.cache_normalized_weights();
            serde_json::to_value(node_info(game)).map_err(|e| e.to_string())
        }
        // 以鎖定重解:未鎖節點 fresh 歸零 → 重跑 CPU solve(鎖定節點策略固定)。
        Request::Resolve { iterations, target_exploitability } => {
            let game = state.as_mut().ok_or("尚未 solve(無常駐引擎)")?;
            game.reset_for_resolve()?;
            let exploitability = game.solve(iterations, target_exploitability);
            game.back_to_root();
            let ev = game.current_ev();
            let root_actions = game.available_actions().into_iter().map(action_json).collect();
            let result = SolveResult {
                exploitability,
                num_oop_hands: game.num_private_hands(0),
                num_ip_hands: game.num_private_hands(1),
                game_value_oop: ev[0],
                game_value_ip: ev[1],
                root_actions,
                memory_bytes: game.memory_usage(),
            };
            serde_json::to_value(result).map_err(|e| e.to_string())
        }
        // GPU 記憶體預估:ActionTree 分析式(毫秒級;**不**建 SlabGame —— 寬範圍 flop spot
        // SlabGame::new 要 ~34s 配置數百萬節點儲存,會卡死單執行緒 HTTP 迴圈)。
        Request::EstimateGpu { spot } => {
            #[cfg(feature = "gpu")]
            {
                crate::gpu_estimate::estimate_spot(&spot)
            }
            #[cfg(not(feature = "gpu"))]
            {
                let _ = spot;
                Err("此 build 無 GPU 後端(無法預估;請以 --features gpu 編譯)".into())
            }
        }
        // 解庫:載方案檔重建查表 game 成常駐 state(後續 navigate/strategy/values 重用,無需重解)。
        Request::Lookup { path } => {
            let bytes = std::fs::read(&path).map_err(|e| format!("讀方案檔 {path}: {e}"))?;
            let (spot, blob) = crate::solution_store::deserialize_solution(&bytes)?;
            let mut game = crate::solution_store::load_solution_game(&spot, &blob)?;
            game.back_to_root();
            game.cache_normalized_weights();
            let ev = game.current_ev();
            let root_actions = game.available_actions().into_iter().map(action_json).collect();
            let result = SolveResult {
                exploitability: f32::NAN, // 查表:方案檔不存 expl(重解才有);NaN 表「載自庫」
                num_oop_hands: game.num_private_hands(0),
                num_ip_hands: game.num_private_hands(1),
                game_value_oop: ev[0],
                game_value_ip: ev[1],
                root_actions,
                memory_bytes: game.memory_usage(),
            };
            *state = Some(game);
            serde_json::to_value(result).map_err(|e| e.to_string())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_card_roundtrip() {
        for idx in 0u8..52 {
            let c = Card::from_index(idx).unwrap();
            let s = card_to_string(c);
            assert_eq!(parse_card(&s).unwrap().index(), idx, "roundtrip {s}");
        }
    }

    #[test]
    fn flop_parse() {
        let f = parse_flop("Td9d6h").unwrap();
        assert_eq!(card_to_string(f[0]), "Td");
        assert_eq!(card_to_string(f[2]), "6h");
    }

    #[test]
    fn labels() {
        // offsuit:Ah + Ks(花色不同)→ AKo
        assert_eq!(hand_label(parse_card("Ah").unwrap(), parse_card("Ks").unwrap()), "AKo");
        // suited:Ah + Kh(同 hearts)→ AKs
        assert_eq!(hand_label(parse_card("Ah").unwrap(), parse_card("Kh").unwrap()), "AKs");
        // 低牌在前也要正規化:Kh + Ah → AKs
        assert_eq!(hand_label(parse_card("Kh").unwrap(), parse_card("Ah").unwrap()), "AKs");
        // 對子:Kd + Kh → KK
        assert_eq!(hand_label(parse_card("Kd").unwrap(), parse_card("Kh").unwrap()), "KK");
    }

    #[test]
    fn request_parses() {
        let r: Request = serde_json::from_str(r#"{"cmd":"ping"}"#).unwrap();
        assert!(matches!(r, Request::Ping));
        let r: Request = serde_json::from_str(r#"{"cmd":"values","player":1}"#).unwrap();
        assert!(matches!(r, Request::Values { player: 1 }));
        let r: Request =
            serde_json::from_str(r#"{"cmd":"navigate","history":[0,1,2]}"#).unwrap();
        assert!(matches!(r, Request::Navigate { .. }));
    }

    #[test]
    fn lock_requests_parse() {
        let r: Request =
            serde_json::from_str(r#"{"cmd":"lock","history":[1],"strategy":[0.5,0.5]}"#).unwrap();
        assert!(matches!(r, Request::Lock { .. }));
        let r: Request = serde_json::from_str(r#"{"cmd":"unlock","history":[]}"#).unwrap();
        assert!(matches!(r, Request::Unlock { .. }));
        // resolve:iterations/target 可省略(預設 1000 / 0.0)
        let r: Request = serde_json::from_str(r#"{"cmd":"resolve"}"#).unwrap();
        assert!(matches!(r, Request::Resolve { iterations: 1000, .. }));
        let r: Request =
            serde_json::from_str(r#"{"cmd":"resolve","iterations":50,"target_exploitability":0.5}"#)
                .unwrap();
        assert!(matches!(r, Request::Resolve { iterations: 50, .. }));
    }

    #[test]
    fn estimate_gpu_request_parses() {
        let r: Request = serde_json::from_str(
            r#"{"cmd":"estimate_gpu","spot":{"oop_range":"AA","ip_range":"KK","flop":"Td9d6h","pot":100,"stack":900}}"#,
        )
        .unwrap();
        assert!(matches!(r, Request::EstimateGpu { .. }));
    }

    // 預估 = 分項和、非零、free/total 欄存在(gpu build 才有 handle 實作)。
    #[cfg(feature = "gpu")]
    #[test]
    fn estimate_gpu_handle_sane() {
        let spot: SpotConfig = serde_json::from_str(
            r#"{"oop_range":"AA,KK","ip_range":"QQ,JJ","flop":"Td9d6h","turn":"Qc","river":"2c",
                "pot":100,"stack":900,"initial_state":"river","bunching_fold_ranges":["AA"]}"#,
        )
        .unwrap();
        let mut state = None;
        let v = handle(&mut state, Request::EstimateGpu { spot }).unwrap();
        let b = v["bytes"].as_u64().unwrap();
        let sum: u64 = ["strategy_regrets", "scratch", "terminal_tables", "bunching", "other"]
            .iter()
            .map(|k| v["breakdown"][k].as_u64().unwrap())
            .sum();
        assert_eq!(b, sum, "bytes 應 = 分項和");
        assert!(b > 0);
        assert!(v["breakdown"]["bunching"].as_u64().unwrap() > 0, "帶 bunching → arena 投影非零");
        assert!(v.get("free").is_some() && v.get("total").is_some());
    }
}
