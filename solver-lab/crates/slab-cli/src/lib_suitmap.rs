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

/// CLI 入口(`slab lookup-flop <out_dir> <flop> [initial_state]`):任意 flop → 庫中 canonical 代表 + σ。
/// 開庫 → [`lookup_flop`] → 載 canonical spot/解 → 重建 actual-flop game → [`hand_index_perm`] 算手映射 →
/// 印 canonical entry / σ / actual↔canonical 板對照 / 手映射抽樣。
/// 聚合 13×13 grid(依 label)花色置換不變 → canonical 解 grid 即任意 flop 的答案;σ/π 供板與具體 combo 重貼標。
pub fn run_lookup_flop_cli(out_dir: &str, flop_str: &str, initial_state: Option<&str>) -> Result<(), String> {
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
    Ok(())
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
}
