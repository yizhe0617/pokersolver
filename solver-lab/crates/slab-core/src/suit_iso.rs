//! 花色同構(suit isomorphism)原語 —— **純函式**,只依賴 [`Card`],不依賴賽局樹 / `SlabGame`。
//!
//! 隔離平行專案;只供 `slab-*` 復用。原本這組邏輯散在 `slab-cli::lib_suitmap`(binary crate +
//! 需 `SlabGame` 入參),函式庫 crate(如 Tier B 的 `slab-nn`)無法依賴 → **M-B0 gate A** 把
//! **SlabGame-free 的核心**上抽至此:`apply_suit_perm_card` / `invert_perm` / `perms4` /
//! `suit_perm_to_canonical` / [`hand_index_perm_from_combos`]。`slab-cli::lib_suitmap` 改為
//! re-export 本模組 + 一層薄 `SlabGame` wrapper(`hand_index_perm`),行為逐位元不變。
//!
//! σ(sigma):`[u8; 4]`,把 actual 花色 `s` 重貼標到 `σ[s]`(rank 不動)。對**花色對稱範圍**,σ 是
//! actual↔canonical 兩 spot 的精確同構(betting 樹花色無關 → 樹結構逐節點相同,只有手以 σ 重排)。

use crate::card::Card;
use std::collections::HashMap;

/// 套花色置換 σ 於單張牌(rank 不動,suit `s` → `σ[s]`)。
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

/// 4 花色的全部 24 個置換(`[0,1,2,3]` 的排列)。順序不影響 [`suit_perm_to_canonical`] 結果
/// (該函式以「lex-min 三元組、再 lex-min 置換」明確 tie-break,與列舉序無關)。
pub fn perms4() -> Vec<[u8; 4]> {
    let mut out = Vec::with_capacity(24);
    for a in 0..4u8 {
        for b in 0..4u8 {
            if b == a {
                continue;
            }
            for c in 0..4u8 {
                if c == a || c == b {
                    continue;
                }
                for d in 0..4u8 {
                    if d == a || d == b || d == c {
                        continue;
                    }
                    out.push([a, b, c, d]);
                }
            }
        }
    }
    out
}

/// 找把 `flop` 重貼標到其 canonical 代表的花色置換 σ + canonical flop。
/// 試 24 排列、各重貼標 + 排序 card-index,取 **lex-min 三元組**(暴力但顯然正確);多個 σ 達 min 時
/// 取 **σ 本身字典序最小**(決定性)。回 `(σ, canonical_flop)`;`σ[s]` = actual 花色 s 在 canonical 幀的花色。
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

/// **手索引置換 π(SlabGame-free 核心)**:`actual_combos` 第 `h` 手 → 經 σ 後在 `canonical_combos`
/// 的對應索引。兩個 combo 清單皆為 `(Card, Card)`(慣例:canonical 以 `lo<hi`〔card-index〕存,
/// 與 `Range::get_hands_weights` / `SlabGame::private_cards` 的列舉序一致);actual 查表時自行正規化為
/// `lo<hi`。前提:範圍花色對稱 ⇒ σ 後手牌仍在 canonical 清單(雙射)。
///
/// 回 `Vec<usize>`(長度 = `actual_combos.len()`),供 `SlabGame::load_translated_strategy_blob`
/// (`dst[a][h] = src[a][π[h]]`)。任一手 σ 後不在 canonical 清單 → `Err`(範圍非花色對稱,或 σ 與板不一致)。
pub fn hand_index_perm_from_combos(
    actual_combos: &[(Card, Card)],
    canonical_combos: &[(Card, Card)],
    sigma: &[u8; 4],
) -> Result<Vec<usize>, String> {
    let mut lut = HashMap::with_capacity(canonical_combos.len());
    for (i, &(c1, c2)) in canonical_combos.iter().enumerate() {
        lut.insert((c1.index(), c2.index()), i);
    }
    let mut m = Vec::with_capacity(actual_combos.len());
    for &(c1, c2) in actual_combos {
        let a = apply_suit_perm_card(c1, sigma).index();
        let b = apply_suit_perm_card(c2, sigma).index();
        let key = if a <= b { (a, b) } else { (b, a) }; // canonical 以 lo<hi 存
        let idx = *lut.get(&key).ok_or_else(|| {
            format!("σ 後手牌 ({},{}) 不在 canonical combos(範圍非花色對稱?)", key.0, key.1)
        })?;
        m.push(idx);
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// σ⁻¹∘σ = 恆等;σ 為合法置換(4 花色各現一次)。
    #[test]
    fn invert_perm_roundtrip() {
        for p in perms4() {
            let inv = invert_perm(&p);
            for s in 0..4u8 {
                assert_eq!(inv[p[s as usize] as usize], s, "σ⁻¹∘σ = 恆等");
            }
            let mut seen = [false; 4];
            for &s in &p {
                assert!(!seen[s as usize], "perms4 須為合法置換");
                seen[s as usize] = true;
            }
        }
        assert_eq!(perms4().len(), 24, "4 花色應有 24 個置換");
    }

    /// apply_suit_perm_card:rank 不動、suit 套 σ;σ 與 σ⁻¹ 互逆還原原牌。
    #[test]
    fn apply_then_invert_recovers_card() {
        let sigma = [2u8, 3, 0, 1];
        let inv = invert_perm(&sigma);
        for idx in 0..52u8 {
            let c = Card::from_index(idx).unwrap();
            let mapped = apply_suit_perm_card(c, &sigma);
            assert_eq!(mapped.index() / 4, idx / 4, "rank 不變");
            assert_eq!(mapped.index() % 4, sigma[(idx % 4) as usize], "suit 套 σ");
            assert_eq!(apply_suit_perm_card(mapped, &inv), c, "σ⁻¹ 還原原牌");
        }
    }

    /// 恆等 σ → hand_index_perm = 恆等映射。
    #[test]
    fn hand_index_perm_identity() {
        let combos: Vec<(Card, Card)> = (0..52u8)
            .flat_map(|i| ((i + 1)..52u8).map(move |j| (Card::from_index(i).unwrap(), Card::from_index(j).unwrap())))
            .collect();
        let id = [0u8, 1, 2, 3];
        let m = hand_index_perm_from_combos(&combos, &combos, &id).unwrap();
        assert_eq!(m.len(), combos.len());
        for (h, &mapped) in m.iter().enumerate() {
            assert_eq!(mapped, h, "恆等 σ 下手索引不變");
        }
    }

    /// 真實 σ(swap):actual combos 經 σ 後須對應到 canonical combos 的雙射;
    /// 用 σ⁻¹ 由 canonical 生成 actual,驗每手映回正確 canonical 索引。
    #[test]
    fn hand_index_perm_bijection_under_swap() {
        let sigma = [1u8, 0, 2, 3]; // 交換花色 0↔1
        let inv = invert_perm(&sigma);
        // canonical：全 1326 combo(lo<hi）。
        let canonical: Vec<(Card, Card)> = (0..52u8)
            .flat_map(|i| ((i + 1)..52u8).map(move |j| (Card::from_index(i).unwrap(), Card::from_index(j).unwrap())))
            .collect();
        // actual：canonical 各手套 σ⁻¹（lo<hi 重排）→ 經 σ 應映回原 canonical 索引。
        let actual: Vec<(Card, Card)> = canonical
            .iter()
            .map(|&(c1, c2)| {
                let a = apply_suit_perm_card(c1, &inv);
                let b = apply_suit_perm_card(c2, &inv);
                if a.index() <= b.index() { (a, b) } else { (b, a) }
            })
            .collect();
        let m = hand_index_perm_from_combos(&actual, &canonical, &sigma).unwrap();
        for (h, &mapped) in m.iter().enumerate() {
            assert_eq!(mapped, h, "actual[h] 經 σ 應映回 canonical[h]");
        }
    }

    /// σ 後手牌不在 canonical 清單 → Err。
    #[test]
    fn hand_index_perm_missing_combo_errors() {
        let sigma = [1u8, 0, 2, 3];
        let actual = vec![(Card::from_index(0).unwrap(), Card::from_index(4).unwrap())];
        let canonical: Vec<(Card, Card)> = vec![]; // 空 canonical → 必找不到
        assert!(hand_index_perm_from_combos(&actual, &canonical, &sigma).is_err());
    }

    /// canonical flop 之 σ = 恆等(自身代表）。
    #[test]
    fn suit_perm_canonical_is_identity_for_canonical_flop() {
        // 由任意 flop 取 canonical 再驗 σ=id。
        let f = [
            Card::from_index(0).unwrap(),
            Card::from_index(5).unwrap(),
            Card::from_index(10).unwrap(),
        ];
        let (_s0, canon) = suit_perm_to_canonical(f);
        let (sigma, canon2) = suit_perm_to_canonical(canon);
        assert_eq!(sigma, [0, 1, 2, 3], "canonical flop 之 σ 應為恆等");
        assert_eq!(
            [canon2[0].index(), canon2[1].index(), canon2[2].index()],
            [canon[0].index(), canon[1].index(), canon[2].index()]
        );
    }
}
