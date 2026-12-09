//! GPU 記憶體**分析式**預估(study UI 解算前提示;gpu feature 限定)。
//!
//! 🔒 隔離鐵律:只依賴 `slab-*`,不 import pokersolver / TexasSolver。
//!
//! **為何不建 SlabGame**:寬範圍 flop spot 的 `SlabGame::new` 需 ~34s(8.5M 節點儲存配置),
//! 會卡死 `slab serve` 單執行緒 HTTP 迴圈、也不能當即時提示。改走 **ActionTree(純下注樹,
//! 毫秒級)+ Range 組合數**,以乘數展開推算 game 樹節點數:
//! - 決策/終端節點:乘數 m 累加;chance 邊:m × 發牌支數。
//! - **發牌支數折花色同構**(兩範圍皆花色對稱時):支數 = Σ_rank 可發牌的**花色等價類**數
//!   (等價類 = board 上 rank 集相同的花色;同 SlabGame 同構條件)。錨點:Th8h5h+2h 單花
//!   板 → 22(= x2 oracle 代表子數)、Td9d6hQc 4 花 → 48(= e2_turn,gate 驗與
//!   `SlabGame::estimate_gpu_mem` **節點數/strat_total 完全一致**)。flop 起始的 **river 層**
//!   每個 turn 分支板不同 → 固定 48 上限(殘餘 ~1.2× 高估,warn 偏保守);範圍非花色對稱 →
//!   同構本就停用 = 精確。
//! - 配置公式對齊 `river_cfr.cu::slab_river_init`(B=1),同 [`slab_cfr::gpu_export`] 的
//!   SlabGame 版預估;終端表/bunching arena 以「全 h 上限」近似 valid set(佔比小/偏保守)。

use crate::protocol::SpotConfig;
use slab_core::{Card, Range};
use slab_tree::action_tree::{BoardState, NodeView};

/// 發牌支數(折花色同構上限):Σ_rank 可發牌的花色等價類數。
/// 等價類 = board 上「該花色的 rank 集」相同的花色(類內花色可互換 → 取一代表)。
fn class_fanout(board: &[Card]) -> u64 {
    let mut sig = [0u16; 4]; // 各花色在 board 上的 rank 位元集
    for c in board {
        sig[(c.index() % 4) as usize] |= 1 << (c.index() / 4);
    }
    let mut fanout = 0u64;
    for r in 0..13 {
        let mut seen: Vec<u16> = Vec::with_capacity(4);
        for &sig_s in &sig {
            if sig_s & (1 << r) != 0 {
                continue; // 該牌已在板上(類內花色 sig 相同 → 一致跳過)
            }
            if !seen.contains(&sig_s) {
                seen.push(sig_s);
                fanout += 1;
            }
        }
    }
    fanout
}

/// 範圍是否花色對稱(同構適用前提):任一花色對換下逐 combo 權重不變(對換生成 S4 全群)。
///
/// ⚠️ **刻意用 `board_mask=0`(整副牌、含撞板 combo),勿改成 board-filtered**:
/// 這裡要的是「折同構是否成立」的**充分**條件,而非剛好條件。class_fanout 只折
/// board 簽章相同的花色(其置換 ⊆ board 的穩定子群 Stab(B))。若 R 在**全 S4** 下不變,
/// 則對任一 π∈Stab(B),扣板後的有效範圍 R|_B 仍在 π 下不變(R 不變 ⇒ 子集 R∩{不撞板} 不變,
/// 因 π(B)=B ⇒ {不撞板} 為 π 不變集)→ 折同構必然合法 ⇒ **預估不會低估**。
/// 用 `board_mask=0` 只會讓判定**更嚴**(多了撞板 combo 的對稱約束):最壞是 false-negative
/// (本可折卻判不對稱 → 用 49 全支數 → **高估**,安全方向),絕不會 false-positive 造成低估。
fn range_suit_symmetric(r: &Range) -> bool {
    let (hands, weights) = r.get_hands_weights(0);
    let mut w = std::collections::HashMap::with_capacity(hands.len());
    for (h, wt) in hands.iter().zip(&weights) {
        w.insert((h.0.index(), h.1.index()), *wt);
    }
    let get = |a: u8, b: u8| -> f32 {
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        *w.get(&(lo, hi)).unwrap_or(&0.0)
    };
    for s1 in 0..4u8 {
        for s2 in (s1 + 1)..4 {
            let swap = |c: u8| -> u8 {
                let (rk, s) = (c / 4, c % 4);
                rk * 4 + if s == s1 { s2 } else if s == s2 { s1 } else { s }
            };
            for a in 0..52u8 {
                for b in (a + 1)..52 {
                    if (get(a, b) - get(swap(a), swap(b))).abs() > 1e-6 {
                        return false;
                    }
                }
            }
        }
    }
    true
}

/// 乘數展開的累加器。
#[derive(Default)]
struct Walk {
    nodes: u64,
    terminals: u64,
    strat_total: u64,
    h: [u64; 2],
    turn_fanout: u64,
    river_fanout: u64,
}

fn walk(v: NodeView<'_>, m: u64, w: &mut Walk) {
    w.nodes += m;
    if v.is_terminal() {
        w.terminals += m;
        return;
    }
    if v.is_chance() {
        // chance 在 ActionTree 為單一抽象子節點;game 樹展開成每張可發牌一個子樹。
        let child = v.child(0);
        let fanout =
            if child.board_state() == BoardState::Turn { w.turn_fanout } else { w.river_fanout };
        walk(child, m * fanout, w);
        return;
    }
    let p = (v.player() & 1) as usize;
    w.strat_total += m * (v.num_children() as u64) * w.h[p];
    for i in 0..v.num_children() {
        walk(v.child(i), m, w);
    }
}

/// spot → GPU 記憶體預估 JSON(bytes/分項/free/total VRAM)。毫秒級。
pub(crate) fn estimate_spot(spot: &SpotConfig) -> Result<serde_json::Value, String> {
    let (tree, flop, turn, river) = crate::protocol::spot_tree(spot)?;
    let mut board_mask = 0u64;
    for c in flop {
        board_mask |= 1u64 << c.index();
    }
    if let Some(c) = turn {
        board_mask |= 1u64 << c.index();
    }
    if let Some(c) = river {
        board_mask |= 1u64 << c.index();
    }
    let oop: Range = spot.oop_range.parse().map_err(|e| format!("OOP range: {e}"))?;
    let ip: Range = spot.ip_range.parse().map_err(|e| format!("IP range: {e}"))?;
    // 同 SlabGame private_cards:權重 >0 且不撞已知公共牌。
    let h = [
        oop.get_hands_weights(board_mask).0.len() as u64,
        ip.get_hands_weights(board_mask).0.len() as u64,
    ];
    let max_h = h[0].max(h[1]);
    let fp16 = max_h > slab_cfr::game::FP16_HAND_THRESHOLD as u64; // 共用門檻(同 serve/lib_build)
    let esz: u64 = if fp16 { 2 } else { 4 };

    // 發牌支數:範圍花色對稱 → 折等價類;否則同構停用 → 全支數(精確)。
    let symmetric = range_suit_symmetric(&oop) && range_suit_symmetric(&ip);
    let turn_fanout = if symmetric { class_fanout(&flop) } else { 49 };
    let river_fanout = match turn {
        Some(t) if symmetric => {
            let b4 = [flop[0], flop[1], flop[2], t];
            class_fanout(&b4)
        }
        Some(_) => 48,
        None => 48, // flop 起始:river 板隨 turn 分支而異 → 固定上限
    };
    let mut w = Walk { h, turn_fanout, river_fanout, ..Default::default() };
    walk(tree.root_view(), 1, &mut w);

    let strategy_regrets = 2 * 4 * w.strat_total;
    let scratch = 2 * esz * w.nodes * max_h;
    // 可達 (turn,river) 牌對數(終端表 CSR 的非空段上限)。
    let pairs: u64 = match (turn, river) {
        (None, _) => 49 * 48 / 2, // flop 起始:C(49,2) = 1176
        (Some(_), None) => 48,
        (Some(_), Some(_)) => 1,
    };
    // 終端表(valid u16 + strength 4B,以全 h 上限近似 valid set)+ CSR off + 單表。
    let terminal_tables: u64 = (0..2)
        .map(|p: usize| pairs * h[p] * 6 + (1327 + 1327 + 53) * 4 + h[p] * 14)
        .sum();
    // 節點/topo/terminal-ids/tiles;sd_cap ≈ max_h(上限)→ >256 配 global showdown scratch。
    let gpu_node_sz = std::mem::size_of::<slab_cfr::gpu_export::GpuNode>() as u64;
    let mut other = w.nodes * (gpu_node_sz + 4) + w.terminals * 12;
    if max_h > 256 {
        let grid = slab_cfr::gpu_export::wave_occupancy(max_h as u32)
            .map(|occupancy| occupancy.grid_x as u64)
            .unwrap_or(4096); // 查詢失敗 → 高估保守值
        other += grid * max_h * 30; // double pref(8)+ cardCfr(16)+ str(2)+ cardStr(4)
    }
    // bunching compact int16 arena 投影(turn-fold by turn card:flop 起始 49 / turn 起始 1)。
    let mut bunching = 0u64;
    if !spot.bunching_fold_ranges.is_empty() {
        let turn_boards: u64 = if turn.is_none() { 49 } else { 1 };
        for p in 0..2usize {
            let cross = h[p] * h[p ^ 1];
            bunching += 2 * cross * (pairs + turn_boards + 1) + 2 * pairs * h[p] + (1327 + 1327 + 53) * 4;
        }
    }

    let bytes = strategy_regrets + scratch + terminal_tables + bunching + other;
    // 查詢失敗 / 無 CUDA → None → JSON null;與「裝置存在但 VRAM 滿(free=0)」明確區分
    //(前端據此:null = 不顯示超標守門/顯示「無法查詢」;0 = 滿載 → 仍須觸發超標警告)。
    let mem = slab_cfr::gpu_export::cuda_mem_info().ok();
    let (free, total) = (mem.map(|m| m.0), mem.map(|m| m.1));
    Ok(serde_json::json!({
        "bytes": bytes,
        "free": free,    // null = 無法查詢/無 CUDA;0 = 裝置存在但 VRAM 已滿
        "total": total,
        "fp16": fp16,
        "num_nodes": w.nodes,
        "max_hands": max_h,
        "upper_bound": true, // 不折同構 → 上限(花色對稱範圍實際更小)
        "breakdown": {
            "strategy_regrets": strategy_regrets,
            "scratch": scratch,
            "terminal_tables": terminal_tables,
            "bunching": bunching,
            "other": other,
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::build_game;

    fn river_spot() -> SpotConfig {
        serde_json::from_str(
            r#"{"oop_range":"66+,A8s+,A5s-A4s,AJo+,K9s+,KQo,QTs+,JTs,96s+,85s+,75s+,65s,54s",
                "ip_range":"QQ-22,AQs-A2s,ATo+,K5s+,KJo+,Q8s+,J8s+,T7s+,96s+,86s+,75s+,64s+,53s+",
                "flop":"Td9d6h","turn":"Qc","river":"2c","pot":200,"stack":900,
                "bet_sizes":"60%","raise_sizes":"2.5x","initial_state":"river"}"#,
        )
        .unwrap()
    }

    fn turn_spot() -> SpotConfig {
        let mut s = river_spot();
        s.river = None;
        s.initial_state = "turn".into();
        s
    }

    // **交叉驗證 gate**:分析式(ActionTree 乘數展開)vs SlabGame 版(真 node_arena)。
    // e2 river(無 chance)與 e2 turn(Td9d6hQc 4 花無同構、river-deal 48 子)兩 spot 的
    // 節點數 / strat_total 應**完全一致**;總 bytes 在 [1×, 1.4×](終端表上限近似 ≥ 真值)。
    #[test]
    fn analytic_estimate_matches_slabgame_on_no_iso_spots() {
        for spot in [river_spot(), turn_spot()] {
            let v = estimate_spot(&spot).unwrap();
            let game = build_game(&spot).unwrap();
            let fp16 = game.auto_fp16();
            let exact = game.estimate_gpu_mem(fp16, false);
            assert_eq!(
                v["num_nodes"].as_u64().unwrap(),
                exact.num_nodes as u64,
                "無同構 spot 節點數應一致({})",
                spot.initial_state
            );
            let analytic_strat = v["breakdown"]["strategy_regrets"].as_u64().unwrap() / 8;
            assert_eq!(analytic_strat, exact.strat_total, "strat_total 應一致");
            // 主導項(節點/strat)上面已驗逐一相等;總 bytes 容許小表差(SlabGame 版含
            // 恆建 flop 單表/strength 哨兵 → 分析式可略低;終端表上限近似 → 可略高)。
            let (a, e) = (v["bytes"].as_u64().unwrap() as f64, exact.bytes as f64);
            assert!(a >= e * 0.95 && a <= e * 1.4, "分析式 {a} 應在 SlabGame 版 {e} 的 [0.95×,1.4×]");
        }
    }

    // 等價類發牌支數錨點:單花板 = x2 oracle 代表子數;4 花板 = 無同構全支數。
    #[test]
    fn class_fanout_anchors() {
        let c = |s: &str| crate::protocol::parse_card(s).unwrap();
        assert_eq!(class_fanout(&[c("Th"), c("8h"), c("5h"), c("2h")]), 22, "單花板(x2)");
        assert_eq!(class_fanout(&[c("Td"), c("9d"), c("6h")]), 36, "兩鑽一紅 → c/s 合併");
        assert_eq!(class_fanout(&[c("Td"), c("9d"), c("6h"), c("Qc")]), 48, "4 花板無同構");
        assert!(range_suit_symmetric(&"66+,A8s+,AJo+".parse::<Range>().unwrap()));
    }

    // bunching 投影非零 + 分項和 = 總和。
    #[test]
    fn analytic_estimate_bunching_and_sum() {
        let mut spot = river_spot();
        spot.bunching_fold_ranges = vec!["AA".into()];
        let v = estimate_spot(&spot).unwrap();
        assert!(v["breakdown"]["bunching"].as_u64().unwrap() > 0);
        let sum: u64 = ["strategy_regrets", "scratch", "terminal_tables", "bunching", "other"]
            .iter()
            .map(|k| v["breakdown"][k].as_u64().unwrap())
            .sum();
        assert_eq!(v["bytes"].as_u64().unwrap(), sum);
    }
}
