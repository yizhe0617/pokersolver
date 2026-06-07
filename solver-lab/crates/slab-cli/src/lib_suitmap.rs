//! 解庫 **非-canonical flop 查表(花色置換)** —— 完整 flop 解庫只存 1755 canonical flops
//! (前提:範圍**花色對稱**),任意 flop 的解 = 其 canonical 解經全域花色置換 σ。
//!
//! 🔒 隔離鐵律:只依賴 `slab-*`。
//!
//! ## 原理
//! 設 σ 為把 actual flop 花色重貼標到 canonical 幀的置換([`suit_perm_to_canonical`],與
//! [`crate::lib_build::canonical_flop`] 的 lex-min 代表一致)。對**花色對稱範圍**,σ 是 actual↔canonical
//! 兩 spot 的精確同構:betting 樹花色無關 ⇒ 樹結構逐節點相同,只有**手(private_cards)以 σ 重排**。
//!
//! - **聚合 13×13 grid(依 label)花色置換不變**:σ 保 label(AKs→AKs、QJo→QJo)⇒ 任一 flop 的
//!   grid = 其 canonical 解 grid。study UI 對任意 flop 只需 [`lookup_flop`] 找代表 + 板面 σ⁻¹ 重貼標顯示。
//! - **逐 combo / 逐節點翻譯**(river-initial,無 chance 發牌 ⇒ 樹逐節點對應):由
//!   [`hand_index_perm`] 算手索引置換 π,經 `SlabGame::load_translated_strategy_blob` 把 canonical blob
//!   翻譯注入 actual-board game。flop/turn-initial 因同構縮減逐節點可能不對應 → 逐節點翻譯不適用
//!   (留待後續 board-frame 翻譯;查表仍可用 grid-不變性呈現)。

use crate::lib_build::{open_library, perms4, LibEntry, LibIndex};
use crate::protocol::{build_game, parse_card};
use crate::solution_store::deserialize_solution;
use slab_cfr::game::SlabGame;
use slab_core::Card;
use std::path::Path;

/// 套花色置換 σ 於單張牌(rank 不動,suit s → σ[s])。
#[inline]
pub fn apply_suit_perm_card(c: Card, sigma: &[u8; 4]) -> Card {
    let idx = c.index();
    Card::from_index((idx / 4) * 4 + sigma[(idx % 4) as usize]).expect("perm 後 idx < 52")
}

/// σ⁻¹(canonical 幀 → actual 幀)。
#[inline]
pub fn invert_perm(sigma: &[u8; 4]) -> [u8; 4] {
    let mut inv = [0u8; 4];
    for (s, &t) in sigma.iter().enumerate() {
        inv[t as usize] = s as u8;
    }
    inv
}

/// 找把 `flop` 重貼標到其 canonical 代表的花色置換 σ + canonical flop。
/// 與 [`canonical_flop`] 一致(試 24 排列、取 lex-min sorted card-index 三元組);多個 σ 達 min 時
/// 取 **σ 本身字典序最小**(決定性)。回 `(σ, canonical_flop)`;σ[s] = actual 花色 s 在 canonical 幀的花色。
pub fn suit_perm_to_canonical(flop: [Card; 3]) -> ([u8; 4], [Card; 3]) {
    let mut best_triple = [u8::MAX; 3];
    let mut best_perm = [0u8, 1, 2, 3];
    for p in perms4() {
        let mut t = [0u8; 3];
        for (i, c) in flop.iter().enumerate() {
            let idx = c.index();
            t[i] = (idx / 4) * 4 + p[(idx % 4) as usize];
        }
        t.sort_unstable();
        if t < best_triple || (t == best_triple && p < best_perm) {
            best_triple = t;
            best_perm = p;
        }
    }
    let canon = best_triple.map(|i| Card::from_index(i).expect("canonical idx < 52"));
    (best_perm, canon)
}

/// 手索引置換 π:**本(actual)game** player p 第 h 手 → 經 σ 後在 **canonical game** 的對應手索引。
/// 前提:範圍花色對稱 ⇒ σ 後手牌仍在 canonical range(雙射)。回 `[Vec<usize>; 2]`(player→map),
/// 供 `SlabGame::load_translated_strategy_blob`(`dst[a][h] = src[a][π[player][h]]`)。
/// 任一手 σ 後不在 canonical range → `Err`(範圍非花色對稱,或 σ 與板不一致)。
pub fn hand_index_perm(
    actual: &SlabGame,
    canonical: &SlabGame,
    sigma: &[u8; 4],
) -> Result<[Vec<usize>; 2], String> {
    let mut maps: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    for (p, m_out) in maps.iter_mut().enumerate() {
        // canonical 手 (lo_idx, hi_idx) → 索引。
        let mut lut = std::collections::HashMap::with_capacity(canonical.private_cards[p].len());
        for (i, &(c1, c2)) in canonical.private_cards[p].iter().enumerate() {
            lut.insert((c1.index(), c2.index()), i);
        }
        let mut m = Vec::with_capacity(actual.private_cards[p].len());
        for &(c1, c2) in &actual.private_cards[p] {
            let a = apply_suit_perm_card(c1, sigma).index();
            let b = apply_suit_perm_card(c2, sigma).index();
            let key = if a <= b { (a, b) } else { (b, a) }; // private_cards 以 lo<hi 存
            let idx = *lut.get(&key).ok_or_else(|| {
                format!("σ 後手牌 ({},{}) 不在 canonical range(範圍非花色對稱?)", key.0, key.1)
            })?;
            m.push(idx);
        }
        *m_out = m;
    }
    Ok(maps)
}

/// **全樹 board-frame 翻譯(flop/turn-initial)**:把 actual-frame 導覽歷史導覽 `gc`(canonical 解 game)
/// 到對應節點。`actual_history` 慣例(同 `SlabGame::play`):**player 節點 = action index**(花色無關 → 不變)、
/// **chance 節點 = actual 發牌 card index**(σ 映到 canonical 幀後送 gc)。沿 gc 走訪辨識 chance/player
/// (betting 樹花色無關 → gc 與 actual 樹 chance/player 序相同);chance 發牌 σ-map。完成後 gc 停在目標節點
/// (可讀 `strategy`/`current_board`/`expected_values`)。回傳實際送 gc 的 canonical 歷史(發牌已 σ-map)。
///
/// **原理**:範圍花色對稱 ⇒ σ 為 actual↔canonical 兩 spot 的精確同構。發牌的 σ-map 讓 gc 走到 actual 線的
/// 同構像;gc 內部 M1-X2/M4-3 機制自行處理 σ(發牌)落在同構消去牌的情形(記 turn_swap/river_swap)。
/// 聚合 13×13 grid(依 label)花色置換**不變**(任何 suit swap 保 label)→ gc 在此節點的 by-label grid =
/// actual 的 by-label grid;板面以 σ⁻¹ 重貼標即得 actual 幀(見 [`board_canonical_to_actual`])。
pub fn navigate_actual_on_canonical(gc: &mut SlabGame, actual_history: &[usize], sigma: &[u8; 4]) -> Vec<usize> {
    gc.back_to_root();
    let mut canon_history = Vec::with_capacity(actual_history.len());
    for &entry in actual_history {
        if gc.is_chance_node() {
            let c_actual = Card::from_index(entry as u8).expect("actual 發牌 card index < 52");
            let c_canon = apply_suit_perm_card(c_actual, sigma).index() as usize;
            gc.play(c_canon);
            canon_history.push(c_canon);
        } else {
            gc.play(entry);
            canon_history.push(entry);
        }
    }
    canon_history
}

/// canonical 幀 board(`gc.current_board()` 的 card index)→ actual 幀(套 σ⁻¹)。顯示用。
pub fn board_canonical_to_actual(canon_board: &[u8], sigma: &[u8; 4]) -> Vec<u8> {
    let inv = invert_perm(sigma);
    canon_board
        .iter()
        .map(|&i| apply_suit_perm_card(Card::from_index(i).expect("board idx < 52"), &inv).index())
        .collect()
}

/// 任意 flop → 庫中 canonical entry + σ(actual→canonical 幀)+ canonical flop。
/// 庫須含該 canonical flop 的 entry(完整 flop 庫即含全 1755);`initial_state` 需相符(大小寫不敏感)。
/// 回 `(entry, σ, canonical_flop)`;找不到 → `Err`。
pub fn lookup_flop<'a>(
    index: &'a LibIndex,
    flop: [Card; 3],
    initial_state: &str,
) -> Result<(&'a LibEntry, [u8; 4], [Card; 3]), String> {
    let (sigma, canon) = suit_perm_to_canonical(flop);
    let canon_str = format!("{}{}{}", canon[0], canon[1], canon[2]);
    // O(1) flop_index 取候選 → 依 initial_state 篩(同一 flop 可能多 entry)。
    let entry = index
        .entries_for_flop(&canon_str)
        .into_iter()
        .map(|i| &index.entries[i])
        .find(|e| e.initial_state.eq_ignore_ascii_case(initial_state))
        .ok_or_else(|| {
            format!(
                "canonical flop {canon_str}({initial_state})不在庫(庫共 {} 筆;範圍須花色對稱)",
                index.entries.len()
            )
        })?;
    Ok((entry, sigma, canon))
}

/// CLI 入口(`slab lookup-flop <out_dir> <flop> [initial_state] [line]`):任意 flop → 庫中 canonical 代表 + σ。
/// 開庫 → [`lookup_flop`] → 載 canonical spot/解 → 重建 actual-flop game → [`hand_index_perm`] 算手映射 →
/// 印 canonical entry / σ / actual↔canonical 板對照 / 手映射抽樣。
/// 聚合 13×13 grid(依 label)花色置換不變 → canonical 解 grid 即任意 flop 的答案;σ/π 供板與具體 combo 重貼標。
/// **`line`(選填,逗號分隔)**:actual-frame 導覽線 —— player 節點填 action index(整數)、chance 節點填
/// **actual 發牌**(2 字元牌如 `Td`)→ [`navigate_actual_on_canonical`] σ-map 導覽到深街節點,印 actual 板 +
/// 當前玩家 + 策略 grid 摘要(全樹 board-frame 翻譯:任意 flop 之 turn/river 策略亦可查表)。
pub fn run_lookup_flop_cli(
    out_dir: &str,
    flop_str: &str,
    initial_state: Option<&str>,
    line: Option<&str>,
) -> Result<(), String> {
    let cards = parse_flop3(flop_str)?;
    let state = initial_state.unwrap_or("flop");
    let out = Path::new(out_dir);
    let idx = open_library(out)?;
    let (entry, sigma, canon) = lookup_flop(&idx, cards, state)?;
    let inv = invert_perm(&sigma);

    // 讀 canonical 方案檔 → spot + blob;重建 canonical 解 game(讀 EV)+ actual-flop game(算手映射)。
    let bytes = std::fs::read(out.join(&entry.file)).map_err(|e| format!("讀 {}: {e}", entry.file))?;
    let (canon_spot, canon_blob) = deserialize_solution(&bytes)?;
    let mut gc = crate::solution_store::load_solution_game(&canon_spot, &canon_blob)?;
    gc.back_to_root();
    let ev = gc.current_ev();

    // actual-flop game:複製 canonical spot,板面套 σ⁻¹(canonical→actual);非壓縮重建。
    let mut actual_spot = canon_spot.clone();
    actual_spot.compression = false;
    actual_spot.flop = format!("{}{}{}", cards[0], cards[1], cards[2]);
    let relabel_opt = |o: &Option<String>| -> Result<Option<String>, String> {
        match o {
            Some(s) if !s.trim().is_empty() => {
                Ok(Some(apply_suit_perm_card(parse_card(s)?, &inv).to_string()))
            }
            _ => Ok(None),
        }
    };
    actual_spot.turn = relabel_opt(&canon_spot.turn)?;
    actual_spot.river = relabel_opt(&canon_spot.river)?;
    let ga = build_game(&actual_spot)?;
    let perm = hand_index_perm(&ga, &gc, &sigma)?;

    println!(
        "查表命中(花色置換):actual flop={}{}{} → canonical={}{}{} | σ(actual→canon)={sigma:?} σ⁻¹={inv:?}",
        cards[0], cards[1], cards[2], canon[0], canon[1], canon[2]
    );
    println!(
        "  canonical entry:{} | EV=[{:.4},{:.4}] | blob={} 元素 | key={}",
        entry.flop, ev[0], ev[1], entry.blob_len, entry.key
    );
    println!(
        "  手映射:OOP {} 手 / IP {} 手(actual↔canonical 雙射)",
        perm[0].len(), perm[1].len()
    );
    if let (Some(&(c1, c2)), Some(&j)) = (ga.private_cards[0].first(), perm[0].first()) {
        let (k1, k2) = gc.private_cards[0][j];
        println!("    例:actual OOP[0]={c1}{c2} → canonical[{j}]={k1}{k2}");
    }
    println!("  注:聚合 13×13 grid(依 label)花色置換不變 → 上述 canonical 解 grid 即此 flop 的答案;σ/π 供板與具體 combo 重貼標。");

    // 深街導覽(選填 line):actual-frame 線 → σ-map 導覽 gc → 印 actual 板 + 玩家 + 策略整體混合。
    if let Some(line_str) = line {
        let actual_history = parse_actual_line(line_str)?;
        navigate_actual_on_canonical(&mut gc, &actual_history, &sigma);
        let actual_board = board_canonical_to_actual(&gc.current_board(), &sigma);
        let board_disp: Vec<String> = actual_board
            .iter()
            .map(|&i| Card::from_index(i).map(|c| c.to_string()).unwrap_or_else(|| "??".into()))
            .collect();
        println!("  深街導覽(全樹 board-frame):actual 板=[{}]", board_disp.join(" "));
        if gc.is_terminal_node() {
            println!("    → 終端節點(無策略)");
        } else if gc.is_chance_node() {
            println!("    → 機會(發牌)節點");
        } else {
            let player = gc.current_player();
            let nacts = gc.available_actions().len();
            let strat = gc.strategy();
            let nh = gc.private_cards[player].len();
            let mut freqs = vec![0.0f32; nacts];
            for (a, f) in freqs.iter_mut().enumerate() {
                for h in 0..nh {
                    *f += strat[a * nh + h];
                }
                *f /= nh.max(1) as f32;
            }
            let rounded: Vec<f32> = freqs.iter().map(|f| (f * 1000.0).round() / 1000.0).collect();
            println!(
                "    → 玩家={player}(0=OOP/1=IP)動作數={nacts} | 整體混合(over combos)={rounded:?}"
            );
        }
    }
    Ok(())
}

/// 解析 actual-frame 導覽線(逗號分隔):牌(如 `Td`)→ actual 發牌 card index;整數 → player action index。
fn parse_actual_line(line: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for tok in line.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(c) = parse_card(t) {
            out.push(c.index() as usize); // chance 發牌(actual card index)
        } else if let Ok(n) = t.parse::<usize>() {
            out.push(n); // player action index
        } else {
            return Err(format!("line token 非法(須牌如 Td 或整數 action index):'{t}'"));
        }
    }
    Ok(out)
}

/// "AsKsQh"/"As Ks Qh" → 3 張牌(lookup-flop CLI 用)。
fn parse_flop3(flop_str: &str) -> Result<[Card; 3], String> {
    let compact: String = flop_str.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.chars().count() != 6 {
        return Err(format!("flop 須 3 張牌(6 字元),got '{flop_str}'"));
    }
    let ch: Vec<char> = compact.chars().collect();
    Ok([
        parse_card(&ch[0..2].iter().collect::<String>())?,
        parse_card(&ch[2..4].iter().collect::<String>())?,
        parse_card(&ch[4..6].iter().collect::<String>())?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lib_build::canonical_flop;
    use crate::protocol::SpotConfig;

    /// σ 與 canonical_flop 一致 + 套 σ 於 flop sorted == canonical(覆蓋全 22100 raw flop)。
    #[test]
    fn suit_perm_agrees_with_canonical_flop() {
        for i in 0..52u8 {
            for j in (i + 1)..52u8 {
                for k in (j + 1)..52u8 {
                    let flop = [
                        Card::from_index(i).unwrap(),
                        Card::from_index(j).unwrap(),
                        Card::from_index(k).unwrap(),
                    ];
                    let (sigma, canon) = suit_perm_to_canonical(flop);
                    // 與 canonical_flop 同代表。
                    let cf = canonical_flop(flop);
                    assert_eq!(
                        [canon[0].index(), canon[1].index(), canon[2].index()],
                        [cf[0].index(), cf[1].index(), cf[2].index()],
                        "suit_perm_to_canonical 代表須 == canonical_flop"
                    );
                    // 套 σ 於 flop、排序 == canon(card-index 升序)。
                    let mut t: Vec<u8> = flop.iter().map(|c| apply_suit_perm_card(*c, &sigma).index()).collect();
                    t.sort_unstable();
                    assert_eq!(
                        t,
                        vec![canon[0].index(), canon[1].index(), canon[2].index()],
                        "σ(flop) 排序須 == canonical"
                    );
                    // σ 為合法置換(4 花色各現一次)。
                    let mut seen = [false; 4];
                    for &s in &sigma {
                        assert!(!seen[s as usize], "σ 須為置換(花色不重複)");
                        seen[s as usize] = true;
                    }
                }
            }
        }
    }

    /// canonical flop 為其自身代表 → σ = 恆等。
    #[test]
    fn canonical_flop_maps_to_identity() {
        // Td9d6h 之 canonical(由列舉)應為自身或某代表;取其 canonical 再驗 σ=id。
        let f = canonical_flop([
            Card::from_index(0).unwrap(),
            Card::from_index(5).unwrap(),
            Card::from_index(10).unwrap(),
        ]);
        let (sigma, canon) = suit_perm_to_canonical(f);
        assert_eq!(sigma, [0, 1, 2, 3], "canonical flop 之 σ 應為恆等");
        assert_eq!(
            [canon[0].index(), canon[1].index(), canon[2].index()],
            [f[0].index(), f[1].index(), f[2].index()]
        );
    }

    /// **逐節點 / 逐 combo 翻譯**(river-initial,花色對稱範圍):
    /// actual board B → σ(B)=canon board;兩者各自解 → 把 canonical blob 經 π 翻譯注入 actual game →
    /// 翻譯後可剝削度 ≈ canonical 自身(花色置換不改解,純機制驗證,免受多重均衡非唯一性影響),
    /// 且與「直接解 actual」同等低。證 σ / π / `load_translated_strategy_blob` 正確。
    #[test]
    fn suit_swap_river_translation_reproduces_solve() {
        // actual board:As Ks(兩黑桃)+ Qh + Jd + 2c — 非 canonical(spades=3 為高花色)。
        let actual_flop = [
            parse_card("As").unwrap(),
            parse_card("Ks").unwrap(),
            parse_card("Qh").unwrap(),
        ];
        let (sigma, canon_flop) = suit_perm_to_canonical(actual_flop);
        // 確認真的非 canonical(否則沒驗到置換)。
        assert_ne!(
            [actual_flop[0].index(), actual_flop[1].index(), actual_flop[2].index()],
            [canon_flop[0].index(), canon_flop[1].index(), canon_flop[2].index()],
            "測試 flop 須非 canonical"
        );

        // 花色對稱範圍(標準寫法,不指定具體花色)。
        let oop = "AA,KK,QQ,AKs,AKo,QJs";
        let ip = "JJ,TT,AQs,AQo,KQs,T9s";
        // river-initial:固定 turn/river,σ 同步套到全板。
        let actual_turn = parse_card("Jd").unwrap();
        let actual_river = parse_card("2c").unwrap();
        let canon_turn = apply_suit_perm_card(actual_turn, &sigma);
        let canon_river = apply_suit_perm_card(actual_river, &sigma);

        let mk = |flop: [Card; 3], turn: Card, river: Card| -> SpotConfig {
            serde_json::from_str(&format!(
                r#"{{"oop_range":"{oop}","ip_range":"{ip}","flop":"{}{}{}","turn":"{}","river":"{}",
                    "pot":60,"stack":100,"bet_sizes":"50%, a","raise_sizes":"2.5x, a",
                    "initial_state":"river","iterations":600,"target_exploitability":0.0}}"#,
                flop[0], flop[1], flop[2], turn, river
            ))
            .unwrap()
        };
        let actual_spot = mk(actual_flop, actual_turn, actual_river);
        let canon_spot = mk(canon_flop, canon_turn, canon_river);

        // 直接解 actual(對照)。
        let mut ga_direct = build_game(&actual_spot).unwrap();
        let _ = ga_direct.solve(actual_spot.iterations, 0.0);
        let expl_direct = ga_direct.compute_exploitability();

        // 解 canonical → 取 blob。
        let mut gc = build_game(&canon_spot).unwrap();
        let _ = gc.solve(canon_spot.iterations, 0.0);
        let canon_blob = gc.strategy_blob();
        let expl_canon = gc.compute_exploitability();

        // 翻譯注入 actual-board game。
        let ga = build_game(&actual_spot).unwrap(); // 全新(未解)
        let perm = hand_index_perm(&ga, &gc, &sigma).expect("hand_index_perm");
        // 手數一致(花色對稱 → σ 雙射)。
        assert_eq!(ga.private_cards[0].len(), gc.private_cards[0].len(), "OOP 手數一致");
        assert_eq!(ga.private_cards[1].len(), gc.private_cards[1].len(), "IP 手數一致");
        let mut ga = ga;
        ga.load_translated_strategy_blob(&canon_blob, &perm);
        let expl_translated = ga.compute_exploitability();

        // 主硬 gate:翻譯後可剝削度 == canonical 自身(花色置換不改解;FP 僅來自 best-response 累加序)。
        assert!(
            (expl_translated - expl_canon).abs() < 1e-2,
            "翻譯後可剝削度須重現 canonical:translated={expl_translated} canon={expl_canon}"
        );
        // 翻譯解與直接解同等低(皆為 actual board 的有效近似均衡)。
        assert!(
            expl_translated < expl_direct + 1e-2,
            "翻譯解須與直接解同等低:translated={expl_translated} direct={expl_direct}"
        );
        // 翻譯後 root 平均策略 == canonical root 策略經 π 重排(正規化保序;逐位元自洽)。
        let root_player = {
            let mut g = build_game(&actual_spot).unwrap();
            g.back_to_root();
            g.current_player()
        };
        let ra = ga.root_average_strategy();
        let rc = gc.root_average_strategy();
        let nh = perm[root_player].len();
        let na = ra.len().checked_div(nh).unwrap_or(0);
        let mut maxdiff = 0.0f32;
        for a in 0..na {
            for h in 0..nh {
                let d = (ra[a * nh + h] - rc[a * nh + perm[root_player][h]]).abs();
                if d > maxdiff {
                    maxdiff = d;
                }
            }
        }
        assert!(maxdiff < 1e-6, "翻譯 root 策略須 == canonical 經 π 重排(逐位元),maxdiff={maxdiff}");

        println!(
            "suit-swap river 翻譯:expl direct={expl_direct:.5} canon={expl_canon:.5} translated={expl_translated:.5} | σ={sigma:?} | root 自洽 maxdiff={maxdiff:.2e}"
        );
    }

    /// `lookup_flop`:非 canonical flop → 庫中 canonical entry + σ。建一個 mock index 驗查表 plumbing。
    #[test]
    fn lookup_flop_resolves_noncanonical() {
        let actual_flop = [
            parse_card("As").unwrap(),
            parse_card("Ks").unwrap(),
            parse_card("Qh").unwrap(),
        ];
        let (_sigma, canon) = suit_perm_to_canonical(actual_flop);
        let canon_str = format!("{}{}{}", canon[0], canon[1], canon[2]);
        // mock 庫:一筆 canonical entry(LibIndex::new 建好 O(1) 查表 map)。
        let index = LibIndex::new(
            1,
            vec![LibEntry {
                key: "k".into(),
                file: "spot_0000.slabsol".into(),
                flop: canon_str.clone(),
                turn: None,
                river: None,
                oop_range: "AA".into(),
                ip_range: "KK".into(),
                initial_state: "flop".into(),
                pot: 60,
                stack: 100,
                iterations: 200,
                exploitability: f32::NAN,
                blob_len: 0,
            }],
        );
        let (entry, sigma, canon2) = lookup_flop(&index, actual_flop, "flop").expect("lookup hit");
        assert_eq!(entry.flop, canon_str, "命中 canonical entry");
        assert_eq!([canon2[0].index(), canon2[1].index(), canon2[2].index()],
                   [canon[0].index(), canon[1].index(), canon[2].index()]);
        // σ⁻¹∘σ = id。
        let inv = invert_perm(&sigma);
        for s in 0..4u8 {
            assert_eq!(inv[sigma[s as usize] as usize], s, "σ⁻¹∘σ = 恆等");
        }
        // 找不到 → Err。
        assert!(lookup_flop(&index, actual_flop, "river").is_err(), "initial_state 不符 → Err");
    }

    /// 當前(player)節點策略 → **by-label 聚合 grid**(key=(hi_rank, lo_rank, suited);花色置換不變)。
    /// 每 label 取該標籤所有 combo 的動作頻率簡單平均。**跳過與當前 board 衝突的 combo**
    /// (被發牌阻擋者 reach≈0、累積策略為任意噪聲 → 兩獨立解不會一致;σ 保證雙方跳過同 label 集)。
    fn grid_by_label(game: &SlabGame) -> std::collections::BTreeMap<(u8, u8, bool), Vec<f32>> {
        let player = game.current_player();
        let strat = game.strategy();
        let hands = &game.private_cards[player];
        let nh = hands.len();
        let na = strat.len().checked_div(nh).unwrap_or(0);
        let board_mask: u64 = game.current_board().iter().fold(0u64, |m, &i| m | (1u64 << i));
        let mut acc: std::collections::BTreeMap<(u8, u8, bool), (Vec<f32>, u32)> =
            std::collections::BTreeMap::new();
        for (h, &(c1, c2)) in hands.iter().enumerate() {
            let (i1, i2) = (c1.index(), c2.index());
            if (board_mask >> i1) & 1 == 1 || (board_mask >> i2) & 1 == 1 {
                continue; // 與 board 衝突 → 跳過
            }
            let (r1, s1) = (i1 / 4, i1 % 4);
            let (r2, s2) = (i2 / 4, i2 % 4);
            let key = if r1 >= r2 { (r1, r2, s1 == s2) } else { (r2, r1, s1 == s2) };
            let e = acc.entry(key).or_insert((vec![0.0; na], 0));
            for a in 0..na {
                e.0[a] += strat[a * nh + h];
            }
            e.1 += 1;
        }
        acc.into_iter()
            .map(|(k, (v, c))| (k, v.iter().map(|x| x / c as f32).collect()))
            .collect()
    }

    /// 沿 `game` 走訪建參考線:player 節點 play(0)、chance 節點發 `deal` 牌,直到 board 達 `target_board_len`
    /// 張且停在 player 節點。回 actual_history(player→0、chance→deal.index())。
    fn build_ref_line(game: &mut SlabGame, deal: &[Card], target_board_len: usize) -> Vec<usize> {
        game.back_to_root();
        let mut hist = Vec::new();
        let mut di = 0usize;
        for _ in 0..32 {
            if game.current_board().len() >= target_board_len && !game.is_chance_node() && !game.is_terminal_node() {
                break;
            }
            if game.is_terminal_node() {
                break;
            }
            if game.is_chance_node() {
                let c = deal[di];
                di += 1;
                hist.push(c.index() as usize);
                game.play(c.index() as usize);
            } else {
                hist.push(0);
                game.play(0);
            }
        }
        hist
    }

    /// 比對兩 by-label grid:回最大逐動作差(key 集合須相同)。
    fn grid_maxdiff(
        a: &std::collections::BTreeMap<(u8, u8, bool), Vec<f32>>,
        b: &std::collections::BTreeMap<(u8, u8, bool), Vec<f32>>,
    ) -> f32 {
        assert_eq!(a.len(), b.len(), "by-label grid key 數須相同(actual vs canonical)");
        let mut md = 0.0f32;
        for (k, va) in a {
            let vb = b.get(k).unwrap_or_else(|| panic!("canonical grid 缺 label {k:?}"));
            assert_eq!(va.len(), vb.len(), "label {k:?} 動作數須相同");
            for (x, y) in va.iter().zip(vb) {
                md = md.max((x - y).abs());
            }
        }
        md
    }

    /// **全樹 board-frame 翻譯(turn-initial,river 發牌)**:actual board=flop+turn(非 canonical)→ σ(board)=
    /// canonical;兩者各自解 → actual 線(turn check-check + river 發牌 + river 決策)經 `navigate_actual_on_canonical`
    /// σ-map 導覽 canonical 解 → 驗 ① **板面 σ⁻¹ 往返 == actual 板(含發出的 river)**、② 同玩家/同動作數、
    /// ③ **by-label 聚合 grid 與直接解 actual 一致**(花色置換不變的端到端驗證)。
    #[test]
    fn board_frame_turn_initial_river_deal_translation() {
        // actual:As Ks Qh(非 canonical)+ turn Js;花色對稱小範圍。
        let actual_flop = [parse_card("As").unwrap(), parse_card("Ks").unwrap(), parse_card("Qh").unwrap()];
        let (sigma, canon_flop) = suit_perm_to_canonical(actual_flop);
        assert_ne!(
            [actual_flop[0].index(), actual_flop[1].index(), actual_flop[2].index()],
            [canon_flop[0].index(), canon_flop[1].index(), canon_flop[2].index()],
            "測試 flop 須非 canonical"
        );
        let actual_turn = parse_card("Js").unwrap();
        let canon_turn = apply_suit_perm_card(actual_turn, &sigma);
        let actual_river = parse_card("Td").unwrap(); // 不在 actual 板
        let inv = invert_perm(&sigma);

        let oop = "AKs,QQ,JTs";
        let ip = "AQs,KK,T9s";
        let mk = |flop: [Card; 3], turn: Card| -> SpotConfig {
            serde_json::from_str(&format!(
                r#"{{"oop_range":"{oop}","ip_range":"{ip}","flop":"{}{}{}","turn":"{}",
                    "pot":40,"stack":80,"bet_sizes":"50%","raise_sizes":"",
                    "initial_state":"turn","iterations":250,"target_exploitability":0.0}}"#,
                flop[0], flop[1], flop[2], turn
            ))
            .unwrap()
        };
        let actual_spot = mk(actual_flop, actual_turn);
        let canon_spot = mk(canon_flop, canon_turn);

        let mut ga = build_game(&actual_spot).unwrap();
        let _ = ga.solve(actual_spot.iterations, 0.0);
        let mut gc = build_game(&canon_spot).unwrap();
        let _ = gc.solve(canon_spot.iterations, 0.0);

        // 參考線:在 ga 走到 river 決策(board 5 張)。
        let actual_history = build_ref_line(&mut ga, &[actual_river], 5);
        assert!(!ga.is_chance_node() && !ga.is_terminal_node(), "ga 應停在 river 決策節點");
        let ga_board = ga.current_board();
        assert_eq!(ga_board.len(), 5, "ga 應已發到 river(5 張)");

        // σ-map 導覽 canonical 解。
        navigate_actual_on_canonical(&mut gc, &actual_history, &sigma);

        // ① 板面 σ⁻¹ 往返 == actual 板(flop 為集合〔canonical flop 已排序、actual 為輸入序〕;turn/river 位置性)。
        let sorted3 = |b: &[u8]| -> Vec<u8> {
            let mut v = b[0..3].to_vec();
            v.sort_unstable();
            v
        };
        let gc_board_as_actual = board_canonical_to_actual(&gc.current_board(), &sigma);
        assert_eq!(sorted3(&gc_board_as_actual), sorted3(&ga_board), "σ⁻¹(canonical flop) 集合須 == actual flop");
        assert_eq!(&gc_board_as_actual[3..], &ga_board[3..], "σ⁻¹(canonical turn/river) 位置須 == actual(含發出的 river)");
        // 同時驗 canonical 板 = σ(actual 板):flop 集合 + turn/river 位置。
        let sig_board: Vec<u8> =
            ga_board.iter().map(|&i| apply_suit_perm_card(Card::from_index(i).unwrap(), &sigma).index()).collect();
        assert_eq!(sorted3(&gc.current_board()), sorted3(&sig_board), "canonical flop 須 = σ(actual flop) 集合");
        assert_eq!(&gc.current_board()[3..], &sig_board[3..], "canonical turn/river 須 = σ(actual turn/river)");

        // ② 同玩家、同動作數。
        assert_eq!(gc.current_player(), ga.current_player(), "深街節點玩家須一致");
        assert_eq!(gc.available_actions().len(), ga.available_actions().len(), "動作數須一致");

        // ③ by-label 聚合 grid 一致(花色置換不變)。
        let grid_a = grid_by_label(&ga);
        let grid_c = grid_by_label(&gc);
        let md = grid_maxdiff(&grid_a, &grid_c);
        assert!(md < 2e-2, "by-label grid(actual vs σ-導覽 canonical)須在容差內,maxdiff={md}");

        println!(
            "board-frame turn-initial:actual 板={:?} σ={sigma:?} σ⁻¹={inv:?} | 深街玩家={} | by-label grid maxdiff={md:.2e}",
            ga_board, ga.current_player()
        );
    }

    /// **全樹 board-frame 翻譯(flop-initial,turn+river 兩層發牌)**:同上但 flop-initial → 走 turn 發牌 +
    /// river 發牌兩層 chance,驗深街(river 決策)板面往返 + by-label grid。重(2 層 chance × 兩次 flop-initial 解)
    /// → `#[ignore]`,以 `--release -- --ignored` 跑。
    #[test]
    #[ignore = "heavy: flop-initial 2 層 chance × 2 次解;--release -- --ignored"]
    fn board_frame_flop_initial_two_layer_translation() {
        let actual_flop = [parse_card("As").unwrap(), parse_card("Ks").unwrap(), parse_card("Qh").unwrap()];
        let (sigma, canon_flop) = suit_perm_to_canonical(actual_flop);
        let actual_turn = parse_card("Js").unwrap();
        let actual_river = parse_card("Td").unwrap();

        let oop = "AKs,QQ";
        let ip = "AQs,KK";
        let mk = |flop: [Card; 3]| -> SpotConfig {
            serde_json::from_str(&format!(
                r#"{{"oop_range":"{oop}","ip_range":"{ip}","flop":"{}{}{}",
                    "pot":40,"stack":80,"bet_sizes":"50%","raise_sizes":"",
                    "initial_state":"flop","iterations":120,"target_exploitability":0.0}}"#,
                flop[0], flop[1], flop[2]
            ))
            .unwrap()
        };
        let actual_spot = mk(actual_flop);
        let canon_spot = mk(canon_flop);

        let mut ga = build_game(&actual_spot).unwrap();
        let _ = ga.solve(actual_spot.iterations, 0.0);
        let mut gc = build_game(&canon_spot).unwrap();
        let _ = gc.solve(canon_spot.iterations, 0.0);

        // 參考線:flop check-check → turn 發 Js → turn check-check → river 發 Td → river 決策(board 5 張)。
        let actual_history = build_ref_line(&mut ga, &[actual_turn, actual_river], 5);
        let ga_board = ga.current_board();
        assert_eq!(ga_board.len(), 5, "ga 應已發到 river");
        assert!(!ga.is_chance_node() && !ga.is_terminal_node());

        navigate_actual_on_canonical(&mut gc, &actual_history, &sigma);

        let sorted3 = |b: &[u8]| -> Vec<u8> {
            let mut v = b[0..3].to_vec();
            v.sort_unstable();
            v
        };
        let gc_board_as_actual = board_canonical_to_actual(&gc.current_board(), &sigma);
        assert_eq!(sorted3(&gc_board_as_actual), sorted3(&ga_board), "σ⁻¹(canonical flop) 集合 == actual flop(2 層發牌)");
        assert_eq!(&gc_board_as_actual[3..], &ga_board[3..], "σ⁻¹(canonical turn/river) 位置 == actual(turn+river 兩層發牌)");
        assert_eq!(gc.current_player(), ga.current_player(), "玩家一致");
        assert_eq!(gc.available_actions().len(), ga.available_actions().len(), "動作數一致");

        let md = grid_maxdiff(&grid_by_label(&ga), &grid_by_label(&gc));
        assert!(md < 3e-2, "flop-initial by-label grid maxdiff={md}");
        println!("board-frame flop-initial(2 層):actual 板={ga_board:?} σ={sigma:?} | by-label grid maxdiff={md:.2e}");
    }
}
