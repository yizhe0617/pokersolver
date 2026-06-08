//! Preflop chart 查表/顯示 —— 載入 CV 轉錄的 `charts.json`(免費 PokerCoaching PDF;9-handed full-ring 100bb+ante
//! **簡化單動作/手** chart,非 mixed-frequency)。**不解算,純查表** → 任意位置/對位節點的 13×13
//! raise/call/3bet/4bet 頻率 grid + 逐手查詢(live「我這手該怎麼打」)。
//!
//! 🔒 隔離鐵律:只依賴 `slab-*` + serde。資料來源見 `preflop_charts/`(CV 擷取 pipeline,Python)。
//!
//! ## 用法
//! ```text
//! slab preflop <charts.json>                  # 列出全部節點(依 spot 分組)
//! slab preflop <charts.json> BTN_RFI          # 印該節點 13×13 grid + 動作占比
//! slab preflop <charts.json> UTG_vs_LJ_3bet AKs   # 查單手在該節點的動作
//! ```

use serde::Deserialize;
use std::collections::BTreeMap;

const RANKS: [char; 13] = ['A', 'K', 'Q', 'J', 'T', '9', '8', '7', '6', '5', '4', '3', '2'];

#[derive(Deserialize)]
struct Charts {
    nodes: BTreeMap<String, Node>,
}
#[derive(Deserialize)]
struct Node {
    spot: String,
    title: String,
    actions: BTreeMap<String, String>,
}

/// (r,c) → 手類別 label(與擷取器一致:對角=對子、上三角=同花、下三角=非同花)。
fn cell_label(r: usize, c: usize) -> String {
    if r == c {
        format!("{}{}", RANKS[r], RANKS[r])
    } else if r < c {
        format!("{}{}s", RANKS[r], RANKS[c])
    } else {
        format!("{}{}o", RANKS[c], RANKS[r])
    }
}
fn combos(lab: &str) -> u32 {
    if lab.len() == 2 {
        6
    } else if lab.ends_with('s') {
        4
    } else {
        12
    }
}
/// 動作 → ANSI 顏色(red=value-aggression、blue=bluff、green=call、cyan=limp、grey=fold)。
fn color(action: &str) -> &'static str {
    match action {
        "fold" => "\x1b[90m",
        "call" => "\x1b[32m",
        "limp" => "\x1b[36m",
        a if a.ends_with("bluff") => "\x1b[94m",
        _ => "\x1b[91m", // raise / 3bet_value / 4bet_value
    }
}
const RESET: &str = "\x1b[0m";

fn load(path: &str) -> Result<Charts, String> {
    let b = std::fs::read(path).map_err(|e| format!("讀 {path}: {e}"))?;
    serde_json::from_slice(&b).map_err(|e| format!("charts.json 解析: {e}"))
}

/// CLI 入口:`slab preflop <charts.json> [node] [hand]`。
pub fn run_cli(args: &[&str]) -> Result<(), String> {
    let path = *args
        .first()
        .ok_or("用法:slab preflop <charts.json> [node] [hand]")?;
    let ch = load(path)?;
    match (args.get(1), args.get(2)) {
        (None, _) => list_nodes(&ch),
        (Some(node), None) => print_grid(node, node_of(&ch, node)?),
        (Some(node), Some(hand)) => {
            let nd = node_of(&ch, node)?;
            let act = nd.actions.get(*hand).map(String::as_str).unwrap_or("fold(不在範圍)");
            println!("\x1b[1m{}\x1b[0m @ {} ({}):  {}{}{}", hand, nd.title, nd.spot, color(act), act, RESET);
            Ok(())
        }
    }
}

fn node_of<'a>(ch: &'a Charts, node: &str) -> Result<&'a Node, String> {
    ch.nodes
        .get(node)
        .ok_or_else(|| format!("節點 '{node}' 不在庫({} 節點;`slab preflop <json>` 看全部)", ch.nodes.len()))
}

fn list_nodes(ch: &Charts) -> Result<(), String> {
    let mut by_spot: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (k, n) in &ch.nodes {
        by_spot.entry(n.spot.as_str()).or_default().push(k.as_str());
    }
    println!("preflop 節點({} 個,依 spot 分組):", ch.nodes.len());
    for (spot, keys) in &by_spot {
        println!("\n── {spot} ({} 個)──", keys.len());
        for chunk in keys.chunks(4) {
            println!("  {}", chunk.join("   "));
        }
    }
    Ok(())
}

fn print_grid(key: &str, nd: &Node) -> Result<(), String> {
    println!("\x1b[1m{}\x1b[0m  [{}]  (節點 key: {key})", nd.title, nd.spot);
    // 13×13 grid:每格 = 手類別 label,依動作上色。
    for r in 0..13 {
        let mut line = String::new();
        for c in 0..13 {
            let lab = cell_label(r, c);
            let act = nd.actions.get(&lab).map(String::as_str).unwrap_or("fold");
            line.push_str(&format!("{}{:<4}{}", color(act), lab, RESET));
        }
        println!("{line}");
    }
    // 動作占比(combo 加權)。
    let mut agg: BTreeMap<&str, u32> = BTreeMap::new();
    let mut tot = 0u32;
    for (lab, act) in &nd.actions {
        let n = combos(lab);
        *agg.entry(act.as_str()).or_default() += n;
        tot += n;
    }
    let mut parts: Vec<String> = agg
        .iter()
        .map(|(a, v)| format!("{}{}{} {:.1}%", color(a), a, RESET, 100.0 * *v as f64 / tot as f64))
        .collect();
    parts.sort();
    println!("\n占比(combo 加權): {}", parts.join("  |  "));
    println!("色:\x1b[91mvalue/raise\x1b[0m \x1b[94mbluff\x1b[0m \x1b[32mcall\x1b[0m \x1b[36mlimp\x1b[0m \x1b[90mfold\x1b[0m");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cell_labels() {
        // 對角=對子、上三角=同花、下三角=非同花(與擷取器一致)。
        assert_eq!(cell_label(0, 0), "AA");
        assert_eq!(cell_label(0, 1), "AKs");
        assert_eq!(cell_label(1, 0), "AKo");
        assert_eq!(cell_label(12, 12), "22");
        assert_eq!(cell_label(11, 12), "32s");
        assert_eq!(cell_label(12, 11), "32o");
        // 169 格全異。
        let mut set = std::collections::HashSet::new();
        for r in 0..13 {
            for c in 0..13 {
                set.insert(cell_label(r, c));
            }
        }
        assert_eq!(set.len(), 169);
    }

    #[test]
    fn combo_counts() {
        assert_eq!(combos("AA"), 6);
        assert_eq!(combos("AKs"), 4);
        assert_eq!(combos("AKo"), 12);
        // 全 169 類 combo 總和 = 1326。
        let mut tot = 0;
        for r in 0..13 {
            for c in 0..13 {
                tot += combos(&cell_label(r, c));
            }
        }
        assert_eq!(tot, 1326);
    }

    #[test]
    fn parse_and_query() {
        let j = r#"{"meta":{},"nodes":{"BTN_RFI":{"page":3,"spot":"RFI","title":"Button",
            "actions":{"AA":"raise","A5s":"raise","72o":"fold"}}}}"#;
        let ch: Charts = serde_json::from_str(j).expect("parse");
        let nd = ch.nodes.get("BTN_RFI").expect("node");
        assert_eq!(nd.spot, "RFI");
        assert_eq!(nd.actions.get("AA").map(String::as_str), Some("raise"));
        assert_eq!(nd.actions.get("72o").map(String::as_str), Some("fold"));
        // 顏色映射(value/bluff/call/fold 分色 → 極化可視)。
        assert_eq!(color("fold"), "\x1b[90m");
        assert_eq!(color("call"), "\x1b[32m");
        assert_eq!(color("4bet_bluff"), "\x1b[94m");
        assert_eq!(color("4bet_value"), "\x1b[91m");
        assert_eq!(color("raise"), "\x1b[91m");
    }
}
