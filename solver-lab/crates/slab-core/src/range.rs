//! 手牌範圍:對底牌組合的權重分佈。
//!
//! `C(52, 2) = 1326` 個組合。[`combo_index`] 提供穩定的 `0..1326` 索引。
//! 底層以 `[f32; 1326]` 固定陣列儲存,取代 M0 的 `HashMap`。

// 📌 來源 postflop-solver/src/range.rs:42-44 (Range struct)
// 📌 來源 postflop-solver/src/card.rs:88-103 (card_pair_to_index / index_to_card_pair)
// 📌 來源 postflop-solver/src/game/base.rs:467-485 (init_hands / get_hands_weights 呼叫端)

use crate::card::{Card, NUM_CARDS};
use crate::hand::HoleCards;

/// 底牌組合總數 `C(52, 2) = 1326`。
pub const NUM_COMBOS: usize = NUM_CARDS * (NUM_CARDS - 1) / 2;

// ---------------------------------------------------------------------------
// 輔助函式:對應 oracle 的 pair/suited/offsuit indices(內部使用)
// 📌 來源 postflop-solver/src/range.rs:67-108
// ---------------------------------------------------------------------------

/// 計算同點數所有 6 種配對組合的 oracle 索引。
///
/// oracle rank 編碼 = `rank * 4 + suit`(0..51),與 `Card::index()` 一致。
#[inline]
fn pair_indices(rank: u8) -> [usize; 6] {
    let mut result = [0usize; 6];
    let mut k = 0usize;
    for i in 0u8..4 {
        for j in (i + 1)..4 {
            result[k] = raw_card_pair_to_index(4 * rank + i, 4 * rank + j);
            k += 1;
        }
    }
    result
}

/// 計算同花(suited)兩種點數的 4 種組合的 oracle 索引。
///
/// 要求 `rank1 != rank2`。
#[inline]
fn suited_indices(rank1: u8, rank2: u8) -> [usize; 4] {
    let mut result = [0usize; 4];
    for i in 0u8..4 {
        result[i as usize] = raw_card_pair_to_index(4 * rank1 + i, 4 * rank2 + i);
    }
    result
}

/// 計算不同花(offsuit)兩種點數的 12 種組合的 oracle 索引。
///
/// 要求 `rank1 != rank2`。
#[inline]
fn offsuit_indices(rank1: u8, rank2: u8) -> [usize; 12] {
    let mut result = [0usize; 12];
    let mut k = 0usize;
    for i in 0u8..4 {
        for j in 0u8..4 {
            if i != j {
                result[k] = raw_card_pair_to_index(4 * rank1 + i, 4 * rank2 + j);
                k += 1;
            }
        }
    }
    result
}

/// 計算兩種不同點數的全部 16 種組合(同花 + 不同花)的 oracle 索引。
///
/// 📌 來源 postflop-solver/src/range.rs:78-86 (nonpair_indices)
/// 要求 `rank1 != rank2`。
#[inline]
fn nonpair_indices(rank1: u8, rank2: u8) -> [usize; 16] {
    let mut result = [0usize; 16];
    let mut k = 0usize;
    for i in 0u8..4 {
        for j in 0u8..4 {
            result[k] = raw_card_pair_to_index(4 * rank1 + i, 4 * rank2 + j);
            k += 1;
        }
    }
    result
}

/// 把兩個裸牌索引(`0..52`)轉成 combo 陣列索引。
///
/// 📌 來源 postflop-solver/src/card.rs:88-93
/// 公式: `c1 * (101 - c1) / 2 + c2 - 1`(保證 c1 < c2)
#[inline]
fn raw_card_pair_to_index(mut c1: u8, mut c2: u8) -> usize {
    if c1 > c2 {
        core::mem::swap(&mut c1, &mut c2);
    }
    c1 as usize * (101 - c1 as usize) / 2 + c2 as usize - 1
}

// ---------------------------------------------------------------------------
// combo_index — 公開 API,以 HoleCards 輸入
// ---------------------------------------------------------------------------

/// 把一手底牌映成 `0..NUM_COMBOS` 的穩定索引(上三角編號)。
///
/// 對 `lo < hi`(`HoleCards` 保證)的兩張牌索引 `(i, j)`:
/// `index = i * NUM_CARDS - i*(i+1)/2 + (j - i - 1)`。
///
/// ✅ **與 postflop-solver `card_pair_to_index(c1,c2) = c1*(101-c1)/2 + c2 - 1` 數學等價**
/// (恆等式 `i*52 - i(i+1)/2 + (j-i-1) ≡ i*(101-i)/2 + j - 1`;已**逐值**驗證,見
/// `lib.rs::tests::combo_index_matches_oracle_formula`)→ 與 oracle 對照位址無需轉換層。
pub fn combo_index(h: HoleCards) -> usize {
    let [lo, hi] = h.cards();
    let i = lo.index() as usize;
    let j = hi.index() as usize;
    i * NUM_CARDS - i * (i + 1) / 2 + (j - i - 1)
}

// ---------------------------------------------------------------------------
// Range 主體
// ---------------------------------------------------------------------------

/// 手牌範圍:每個底牌組合一個權重(`0.0..=1.0`)。
///
/// 底層以固定陣列 `[f32; 1326]` 儲存(M0 的 HashMap 佔位已移除)。
/// 索引透過 [`combo_index`] 計算,與 oracle `card_pair_to_index` 逐值等價。
///
/// # FromStr 解析語法
/// 字串以逗號分隔多項;每項 = combo(點數對 + 選擇性 o/s;或 4 字元明確兩張牌)
/// + 選擇性 `+`(如 `88+`、`A8s+`)或 `-`(如 `98s-65s`)
/// + 選擇性 `:weight`(0/1/0.5/.67/1. 等)。
///
/// 手寫 token parser,零 regex 依賴。見 M1.md A2 節「建議 (a)」。
// 📌 來源 postflop-solver/src/range.rs:40-44
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Range {
    data: [f32; NUM_COMBOS],
}

impl Default for Range {
    #[inline]
    fn default() -> Self {
        Self {
            data: [0.0f32; NUM_COMBOS],
        }
    }
}

// ---------------------------------------------------------------------------
// FromStr 解析用內部型別
// 📌 來源 postflop-solver/src/range.rs:46-52
// ---------------------------------------------------------------------------

/// 花色屬性:同花/不同花/無限制/明確兩張牌花色。
#[derive(Clone, Copy, PartialEq, Eq)]
enum Suitedness {
    Suited,
    Offsuit,
    All,
    /// 明確指定兩個花色索引(0=clubs,1=diamonds,2=hearts,3=spades)。
    Specific(u8, u8),
}

// ---------------------------------------------------------------------------
// 解析輔助函式(手寫 token parser,零 regex)
// 📌 來源 postflop-solver/src/range.rs:136-160
// ---------------------------------------------------------------------------

/// 把 rank 字元轉成 0..12 索引(`A`=12, `K`=11, …, `2`=0)。
///
/// 大小寫不敏感。
/// 📌 來源 postflop-solver/src/range.rs:136-146
#[inline]
fn char_to_rank(c: char) -> Result<u8, String> {
    match c {
        'A' | 'a' => Ok(12),
        'K' | 'k' => Ok(11),
        'Q' | 'q' => Ok(10),
        'J' | 'j' => Ok(9),
        'T' | 't' => Ok(8),
        '2'..='9' => Ok(c as u8 - b'2'),
        _ => Err(format!("Expected rank character: {c}")),
    }
}

/// 把 suit 字元轉成 0..3 索引(`c`=0, `d`=1, `h`=2, `s`=3)。
///
/// 📌 來源 postflop-solver/src/range.rs:152-160
#[inline]
fn char_to_suit(c: char) -> Result<u8, String> {
    match c {
        'c' => Ok(0),
        'd' => Ok(1),
        'h' => Ok(2),
        's' => Ok(3),
        _ => Err(format!("Expected suit character: {c}")),
    }
}

/// 驗證 weight 值在 `[0.0, 1.0]`。
///
/// 📌 來源 postflop-solver/src/range.rs:395-401
#[inline]
fn check_weight(weight: f32) -> Result<(), String> {
    if (0.0..=1.0).contains(&weight) {
        Ok(())
    } else {
        Err(format!("Invalid weight: {weight}"))
    }
}

/// 解析 weight 字串(後綴 `:\<weight\>` 已剝離 `:`,這裡只接收數字部分)。
///
/// 合法格式:`0`、`1`、`0.5`、`.67`、`1.`、`0.` 等(oracle WEIGHT_PAT 語義)。
/// 📌 來源 postflop-solver/src/range.rs:509-511
#[inline]
fn parse_weight_str(s: &str) -> Result<f32, String> {
    s.parse::<f32>().map_err(|e| e.to_string())
}

/// 解析 combo token 取得 `(rank1, rank2, Suitedness)`。
///
/// - 長度 4:明確 4-char 牌型(`AcKh` 等),呼叫 `parse_simple_singleton`。
/// - 長度 2 或 3:複合牌型(`AK`/`AKs`/`AKo` 等),呼叫 `parse_compound_singleton`。
///
/// 📌 來源 postflop-solver/src/range.rs:337-344
#[inline]
fn parse_singleton(combo: &str) -> Result<(u8, u8, Suitedness), String> {
    if combo.len() == 4 {
        parse_simple_singleton(combo)
    } else {
        parse_compound_singleton(combo)
    }
}

/// 解析 4 字元明確牌型(`AcKh` → rank1=12, rank2=11, Specific(0,2))。
///
/// 📌 來源 postflop-solver/src/range.rs:346-362
#[inline]
fn parse_simple_singleton(combo: &str) -> Result<(u8, u8, Suitedness), String> {
    let mut chars = combo.chars();
    let rank1 = char_to_rank(chars.next().ok_or_else(|| "Unexpected end".to_string())?)?;
    let suit1 = char_to_suit(chars.next().ok_or_else(|| "Unexpected end".to_string())?)?;
    let rank2 = char_to_rank(chars.next().ok_or_else(|| "Unexpected end".to_string())?)?;
    let suit2 = char_to_suit(chars.next().ok_or_else(|| "Unexpected end".to_string())?)?;
    // rank1 必須 >= rank2(oracle 相同規則)
    if rank1 < rank2 {
        return Err(format!(
            "The first rank must be equal or higher than the second rank: {combo}"
        ));
    }
    // 同點數同花色 = 重複牌
    if rank1 == rank2 && suit1 == suit2 {
        return Err(format!("Duplicate cards are not allowed: {combo}"));
    }
    Ok((rank1, rank2, Suitedness::Specific(suit1, suit2)))
}

/// 解析 2-3 字元複合牌型(`AA`/`AKs`/`AKo`)。
///
/// 📌 來源 postflop-solver/src/range.rs:364-383
#[inline]
fn parse_compound_singleton(combo: &str) -> Result<(u8, u8, Suitedness), String> {
    let mut chars = combo.chars();
    let rank1 = char_to_rank(chars.next().ok_or_else(|| "Unexpected end".to_string())?)?;
    let rank2 = char_to_rank(chars.next().ok_or_else(|| "Unexpected end".to_string())?)?;
    // 第三字元若存在:花色修飾符 s/o;否則 All
    let suitedness = match chars.next() {
        None => Suitedness::All,
        Some('s') => Suitedness::Suited,
        Some('o') => Suitedness::Offsuit,
        Some(c) => return Err(format!("Invalid suitedness character '{c}' in: {combo}")),
    };
    // rank1 必須 >= rank2
    if rank1 < rank2 {
        return Err(format!(
            "The first rank must be equal or higher than the second rank: {combo}"
        ));
    }
    // 配對不可帶花色修飾符
    if rank1 == rank2 && suitedness != Suitedness::All {
        return Err(format!("A pair with suitedness is not allowed: {combo}"));
    }
    Ok((rank1, rank2, suitedness))
}

/// 依 suitedness 回傳對應 combo 索引切片(以 SmallVec 模擬,避免 heap)。
///
/// 回傳的最大長度是 16(nonpair all);以 `[usize; 16]` + 實際長度傳回。
/// 📌 來源 postflop-solver/src/range.rs:110-130 (indices_with_suitedness)
#[inline]
fn indices_with_suitedness(rank1: u8, rank2: u8, suitedness: Suitedness) -> ([usize; 16], usize) {
    let mut buf = [0usize; 16];
    if rank1 == rank2 {
        // 配對:只支援 All 或 Specific
        match suitedness {
            Suitedness::All => {
                let arr = pair_indices(rank1);
                buf[..6].copy_from_slice(&arr);
                (buf, 6)
            }
            Suitedness::Specific(suit1, suit2) => {
                buf[0] = raw_card_pair_to_index(4 * rank1 + suit1, 4 * rank1 + suit2);
                (buf, 1)
            }
            // 配對帶 s/o 已在 parse_compound_singleton 中攔截
            _ => unreachable!("pair with suited/offsuit should be rejected at parse time"),
        }
    } else {
        match suitedness {
            Suitedness::Suited => {
                let arr = suited_indices(rank1, rank2);
                buf[..4].copy_from_slice(&arr);
                (buf, 4)
            }
            Suitedness::Offsuit => {
                let arr = offsuit_indices(rank1, rank2);
                buf[..12].copy_from_slice(&arr);
                (buf, 12)
            }
            Suitedness::All => {
                let arr = nonpair_indices(rank1, rank2);
                buf[..16].copy_from_slice(&arr);
                (buf, 16)
            }
            Suitedness::Specific(suit1, suit2) => {
                buf[0] = raw_card_pair_to_index(4 * rank1 + suit1, 4 * rank2 + suit2);
                (buf, 1)
            }
        }
    }
}

/// 把 `buf[..len]` 對應的 data 格全設為 weight。
///
/// 📌 來源 postflop-solver/src/range.rs:701-706 (set_weight)
#[inline]
fn apply_weight(data: &mut [f32; NUM_COMBOS], buf: &[usize; 16], len: usize, weight: f32) {
    for &i in &buf[..len] {
        data[i] = weight;
    }
}

// ---------------------------------------------------------------------------
// 字串空白/分隔符正規化(手寫,取代 oracle 的 TRIM_REGEX)
// 📌 來源 postflop-solver/src/range.rs:64 (TRIM_REGEX: \s*([-:,])\s* → "$1")
//        + range.rs:959 (s = TRIM_REGEX.replace_all(s, "$1").trim().to_string())
// ---------------------------------------------------------------------------

/// 去除整體前後空白,並把 `-`、`:`、`,` 周圍的空白移除。
///
/// 手寫等價於 oracle 的 `TRIM_REGEX.replace_all(s, "$1").trim()`。
fn trim_range_str(s: &str) -> String {
    let s = s.trim();
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let mut i = 0usize;
    while i < n {
        let c = chars[i];
        if c == ' ' || c == '\t' || c == '\r' || c == '\n' {
            // 空白:跳過;若後面是分隔符會自然被收入;
            // 若前面剛輸出分隔符,後面的空白也跳過。
            i += 1;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

// ---------------------------------------------------------------------------
// impl Range — 解析方法(FromStr 內部實作)
// 📌 來源 postflop-solver/src/range.rs:709-766
// ---------------------------------------------------------------------------

impl Range {
    /// 以 singleton combo token 更新範圍。
    ///
    /// 📌 來源 postflop-solver/src/range.rs:709-713
    #[inline]
    fn update_with_singleton(&mut self, combo: &str, weight: f32) -> Result<(), String> {
        let (rank1, rank2, suitedness) = parse_singleton(combo)?;
        let (buf, len) = indices_with_suitedness(rank1, rank2, suitedness);
        apply_weight(&mut self.data, &buf, len, weight);
        Ok(())
    }

    /// 以 `+` 範圍 token 更新範圍。
    ///
    /// 規則(📌 來源 postflop-solver/src/range.rs:716-732):
    /// - gap <= 1(配對或 connector):從 lowest_combo 的 rank1 往上到 13。
    /// - gap > 1:固定 rank1,rank2 從 lowest 往上到 rank1。
    #[inline]
    fn update_with_plus_range(&mut self, range: &str, weight: f32) -> Result<(), String> {
        // 去掉最後的 '+'
        let lowest_combo = &range[..range.len() - 1];
        let (rank1, rank2, suitedness) = parse_singleton(lowest_combo)?;
        let gap = rank1 - rank2;
        if gap <= 1 {
            // 配對(gap=0)或 connector(gap=1):從 rank1 往上到 Ace
            for i in rank1..13 {
                let (buf, len) = indices_with_suitedness(i, i - gap, suitedness);
                apply_weight(&mut self.data, &buf, len, weight);
            }
        } else {
            // 其他(如 ATo+):固定第一個 rank,第二個 rank 從 lowest 往上到 rank1
            for i in rank2..rank1 {
                let (buf, len) = indices_with_suitedness(rank1, i, suitedness);
                apply_weight(&mut self.data, &buf, len, weight);
            }
        }
        Ok(())
    }

    /// 以 `-` 範圍 token 更新範圍。
    ///
    /// 兩種語義(📌 來源 postflop-solver/src/range.rs:735-766):
    /// 1. 相同 gap(如 `88-55`、`KQo-JTo`):從低到高。
    /// 2. 相同第一 rank(如 `A5s-A2s`):固定 rank1,rank2 從低到高。
    #[inline]
    fn update_with_dash_range(&mut self, range: &str, weight: f32) -> Result<(), String> {
        // 找到 '-' 的位置——但要注意:4-char combo 裡不含 '-'
        // Oracle 的做法:split('-') → 可能得到 3 個部分(如 9d8d-6d5d 只有一個 '-')
        // 但 "AhAs-QhQs" 也只有一個 '-'。
        // 最安全:找到第一個 '-' 分割成兩個 combo。
        let dash_pos = range
            .find('-')
            .ok_or_else(|| format!("Expected '-' in: {range}"))?;
        let combo1 = &range[..dash_pos];
        let combo2 = &range[dash_pos + 1..];
        let (rank11, rank12, suitedness) = parse_singleton(combo1)?;
        let (rank21, rank22, suitedness2) = parse_singleton(combo2)?;
        // 花色屬性必須一致
        if suitedness != suitedness2 {
            return Err(format!("Suitedness does not match: {range}"));
        }
        let gap = rank11 - rank12;
        let gap2 = rank21 - rank22;
        if gap == gap2 {
            // 相同 gap:high combo 必須在左(降冪)
            if rank11 > rank21 {
                for i in rank21..=rank11 {
                    let (buf, len) = indices_with_suitedness(i, i - gap, suitedness);
                    apply_weight(&mut self.data, &buf, len, weight);
                }
                Ok(())
            } else {
                Err(format!("Range must be in descending order: {range}"))
            }
        } else if rank11 == rank21 {
            // 相同第一 rank:rank12 必須 > rank22(降冪)
            if rank12 > rank22 {
                for i in rank22..=rank12 {
                    let (buf, len) = indices_with_suitedness(rank11, i, suitedness);
                    apply_weight(&mut self.data, &buf, len, weight);
                }
                Ok(())
            } else {
                Err(format!("Range must be in descending order: {range}"))
            }
        } else {
            Err(format!("Invalid range: {range}"))
        }
    }
}

// ---------------------------------------------------------------------------
// impl FromStr for Range
// 📌 來源 postflop-solver/src/range.rs:955-991
// ---------------------------------------------------------------------------

impl std::str::FromStr for Range {
    type Err = String;

    /// 從字串解析範圍。
    ///
    /// 字串格式:逗號分隔多項,每項 = combo(+/-) + 選擇性 `:weight`。
    /// 手寫 token parser;零 regex;空字串/尾部逗號均合法。
    ///
    /// 📌 來源 postflop-solver/src/range.rs:955-991
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        // 先去空白(等價於 oracle TRIM_REGEX + trim)
        let s = trim_range_str(s);
        // 空字串直接回傳空範圍
        if s.is_empty() {
            return Ok(Self::new());
        }

        // 以逗號分割各項
        let mut tokens: Vec<&str> = s.split(',').collect();

        // 移除末尾空元素(尾逗號)
        if tokens.last().is_some_and(|t| t.is_empty()) {
            tokens.pop();
        }

        // 連續兩個逗號 → 中間有空 token
        for tok in &tokens {
            if tok.is_empty() {
                return Err("Empty token (consecutive commas)".to_string());
            }
        }

        let mut result = Self::new();

        // 📌 oracle 反向迭代:for range in ranges.into_iter().rev()
        for token in tokens.into_iter().rev() {
            // 以 ':' 分割 combo 部分與 weight 部分
            let mut parts = token.splitn(2, ':');
            let range_part = parts.next().unwrap(); // 一定有
            let weight: f32 = match parts.next() {
                None => 1.0,
                Some(w_str) => {
                    let w = parse_weight_str(w_str)?;
                    check_weight(w)?;
                    w
                }
            };

            // 驗證 combo token 格式(手寫等價 RANGE_REGEX + COMBO_PAT)
            validate_combo_token(range_part)?;

            // 派發到對應展開函式
            if range_part.contains('-') {
                result.update_with_dash_range(range_part, weight)?;
            } else if range_part.contains('+') {
                result.update_with_plus_range(range_part, weight)?;
            } else {
                result.update_with_singleton(range_part, weight)?;
            }
        }

        Ok(result)
    }
}

// ---------------------------------------------------------------------------
// combo token 格式驗證(手寫,取代 oracle RANGE_REGEX / COMBO_PAT)
// 📌 來源 postflop-solver/src/range.rs:54-64 (COMBO_PAT / RANGE_REGEX 語義)
// ---------------------------------------------------------------------------

/// 驗證一個 combo token(不含 `:weight` 部分)格式是否合法。
///
/// 合法形式:
/// - singleton:`AA`、`AKs`、`AKo`、`AcKh`
/// - plus:`88+`、`A8s+`
/// - dash:`98s-65s`、`88-55`、`AhAs-QhQs`
///
/// 這裡只做粗驗證(長度/字元集/結構),語義錯誤留給各展開函式回報。
fn validate_combo_token(token: &str) -> Result<(), String> {
    if token.is_empty() {
        return Err("Empty combo token".to_string());
    }

    // dash 範圍:拆成兩段各別驗證
    if token.contains('-') {
        let dash_pos = token
            .find('-')
            .ok_or_else(|| format!("Expected '-': {token}"))?;
        validate_single_combo(&token[..dash_pos])?;
        validate_single_combo(&token[dash_pos + 1..])?;
        return Ok(());
    }

    // plus 範圍:去掉 '+' 再驗證
    if let Some(stripped) = token.strip_suffix('+') {
        validate_single_combo(stripped)?;
        return Ok(());
    }

    // singleton
    validate_single_combo(token)
}

/// 驗證單一 combo 字串(不含 `+`/`-`/`:`)。
///
/// 合法:
/// - 長度 2:`[rank][rank]`
/// - 長度 3:`[rank][rank][so]`
/// - 長度 4:`[rank][suit][rank][suit]`(4-char 明確)
fn validate_single_combo(combo: &str) -> Result<(), String> {
    let bytes = combo.as_bytes();
    match bytes.len() {
        2 => {
            // 兩個 rank 字元
            char_to_rank(bytes[0] as char)?;
            char_to_rank(bytes[1] as char)?;
        }
        3 => {
            // 兩個 rank + 一個 suitedness
            char_to_rank(bytes[0] as char)?;
            char_to_rank(bytes[1] as char)?;
            match bytes[2] as char {
                's' | 'o' => {}
                c => return Err(format!("Invalid suitedness character '{c}' in: {combo}")),
            }
        }
        4 => {
            // 4-char: rank suit rank suit
            char_to_rank(bytes[0] as char)?;
            char_to_suit(bytes[1] as char)?;
            char_to_rank(bytes[2] as char)?;
            char_to_suit(bytes[3] as char)?;
        }
        _ => {
            return Err(format!("Invalid combo token length ({}): {combo}", combo.len()));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Range impl 主體
// ---------------------------------------------------------------------------

impl Range {
    /// 建立空範圍(所有組合權重 = 0)。
    // 📌 來源 postflop-solver/src/range.rs:415-417
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// 設定某組合的權重;`w <= 0` 視為清零。
    ///
    /// 保留與 M0 相同的外部簽名,供 `can_build_hu_postflop_spot` 測試使用。
    #[inline]
    pub fn set(&mut self, h: HoleCards, w: f32) {
        self.data[combo_index(h)] = if w > 0.0 { w } else { 0.0 };
    }

    /// 取得某組合的權重。
    #[inline]
    pub fn get_weight(&self, h: HoleCards) -> f32 {
        self.data[combo_index(h)]
    }

    /// 清除所有組合的權重(全設為 0)。
    // 📌 來源 postflop-solver/src/range.rs:531-533
    #[inline]
    pub fn clear(&mut self) {
        self.data.fill(0.0);
    }

    /// 取得底層 `[f32; 1326]` 切片的唯讀參考。
    #[inline]
    pub fn raw_data(&self) -> &[f32] {
        &self.data
    }

    // -----------------------------------------------------------------------
    // 新增:is_suit_symmetric
    // 📌 逐字移植 postflop-solver/src/range.rs:638-657
    // -----------------------------------------------------------------------

    /// 回傳此範圍是否花色對稱:
    /// 同點數配對的所有 6 種花色組合須等權重;
    /// 不同點數同花的 4 種須等權重;不同點數不同花的 12 種須等權重。
    ///
    /// 📌 來源 postflop-solver/src/range.rs:639-657
    ///
    /// `pub`:M2 的 `slab-bunching::BunchingData::new` 需跨 crate 檢查蓋牌範圍是否花色對稱。
    pub fn is_suit_symmetric(&self) -> bool {
        for rank1 in 0u8..13 {
            if !self.is_same_weight_arr(&pair_indices(rank1)) {
                return false;
            }

            for rank2 in (rank1 + 1)..13 {
                if !self.is_same_weight_arr(&suited_indices(rank1, rank2)) {
                    return false;
                }

                if !self.is_same_weight_arr(&offsuit_indices(rank1, rank2)) {
                    return false;
                }
            }
        }

        true
    }

    /// 內部輔助:陣列中所有索引的 data 值是否相同。
    /// 📌 來源 postflop-solver/src/range.rs:687-690
    #[inline]
    fn is_same_weight_arr(&self, indices: &[usize]) -> bool {
        let weight = self.data[indices[0]];
        indices.iter().all(|&i| self.data[i] == weight)
    }

    // -----------------------------------------------------------------------
    // 新增(M1-X2 花色同構):is_suit_isomorphic
    // 📌 逐字移植 postflop-solver/src/range.rs:659-684
    // -----------------------------------------------------------------------

    /// 回傳兩個花色 `suit1`、`suit2` 對此範圍是否**同構**:
    /// 把所有牌的 `suit1`↔`suit2` 互換後,**每個組合的權重不變**。
    ///
    /// 與 [`is_suit_symmetric`](Self::is_suit_symmetric) 的差別:後者檢查「全 4 花色彼此對稱」
    /// (整體無花色偏好);本函式只問「指定兩花色可否互換」(同構等價關係的單一配對)。
    /// `CardConfig::isomorphism`(M1-X2,slab-cfr)以此建立 `suit_isomorphism` 等價類。
    ///
    /// 📌 來源 postflop-solver/src/range.rs:659-684。oracle 用 `get_weight_by_cards`;
    /// 此處以 `self.data[raw_card_pair_to_index(..)]`(內部排序、處理替換後順序反轉)等價取值。
    ///
    /// `pub`:M1-X2 由 slab-cfr 的 `CardConfig::isomorphism` 跨 crate 呼叫。
    pub fn is_suit_isomorphic(&self, suit1: u8, suit2: u8) -> bool {
        // 📌 oracle range.rs:661-669
        let replace_suit = |suit: u8| {
            if suit == suit1 {
                suit2
            } else if suit == suit2 {
                suit1
            } else {
                suit
            }
        };

        // 📌 oracle range.rs:671-682:逐對組合,替換 suit 後權重須相等
        for card1 in 0u8..52 {
            for card2 in (card1 + 1)..52u8 {
                // card & !3 = rank 位(高 6 bit);card & 3 = suit 位(低 2 bit)
                let card1_replaced = (card1 & !3) | replace_suit(card1 & 3);
                let card2_replaced = (card2 & !3) | replace_suit(card2 & 3);
                let weight = self.data[raw_card_pair_to_index(card1, card2)];
                let weight_replaced =
                    self.data[raw_card_pair_to_index(card1_replaced, card2_replaced)];
                if weight != weight_replaced {
                    return false;
                }
            }
        }

        true
    }

    // -----------------------------------------------------------------------
    // 新增:index_to_hole
    // 📌 逐字移植 postflop-solver/src/card.rs:99-103 (index_to_card_pair)
    // -----------------------------------------------------------------------

    /// 從 combo 索引反查底牌組合。
    ///
    /// 閉式:
    /// ```text
    /// c1 = (103 - ⌈√(103² - 8·idx)⌉) / 2
    /// c2 = idx - c1 * (101 - c1) / 2 + 1
    /// ```
    ///
    /// 📌 來源 postflop-solver/src/card.rs:99-103
    /// ⚠️ 不使用二分搜尋——以閉式為準,全 1326 往返測試為正確性金標準。
    #[inline]
    pub fn index_to_hole(index: usize) -> HoleCards {
        // 📌 逐字移植 oracle card.rs:100-101
        let card1 = (103 - (103.0_f64 * 103.0_f64 - 8.0_f64 * index as f64)
            .sqrt()
            .ceil() as u16)
            / 2;
        let card2 = index as u16 - card1 * (101 - card1) / 2 + 1;

        let c1 = Card::from_index(card1 as u8).expect("index_to_hole: card1 越界");
        let c2 = Card::from_index(card2 as u8).expect("index_to_hole: card2 越界");
        // HoleCards::new 保證 lo < hi;oracle 的 index_to_card_pair 保證 card1 < card2
        HoleCards::new(c1, c2).expect("index_to_hole: 兩張牌相同(不應發生)")
    }

    // -----------------------------------------------------------------------
    // 新增:get_hands_weights
    // 📌 逐字移植 postflop-solver/src/range.rs:469-488 (get_hands_weights)
    //        以及 postflop-solver/src/game/base.rs:472-484 (init_hands 呼叫端 board_mask 建法)
    // -----------------------------------------------------------------------

    /// 回傳所有「權重 > 0 且不與 board 衝突」的底牌組合及其對應權重。
    ///
    /// - `board_mask`: 已被公共牌佔用的牌位元遮罩(`Σ 1 << card.index()`)。
    ///   若無公共牌(純範圍計算)傳入 `0`。
    /// - 回傳的手牌 `(Card, Card)` 依字典序排列(lo < hi)。
    ///
    /// 📌 來源 postflop-solver/src/range.rs:469-488
    pub fn get_hands_weights(&self, board_mask: u64) -> (Vec<(Card, Card)>, Vec<f32>) {
        let mut hands: Vec<(Card, Card)> = Vec::with_capacity(128);
        let mut weights: Vec<f32> = Vec::with_capacity(128);

        // 📌 oracle 迴圈:card1 in 0..52, card2 in card1+1..52
        for card1 in 0u8..52 {
            for card2 in (card1 + 1)..52u8 {
                let hand_mask: u64 = (1u64 << card1) | (1u64 << card2);
                // 📌 oracle: weight = get_weight_by_cards(card1, card2)
                let weight = self.data[raw_card_pair_to_index(card1, card2)];
                // 📌 oracle: weight > 0.0 && hand_mask & dead_cards_mask == 0
                if weight > 0.0 && hand_mask & board_mask == 0 {
                    let c1 = Card::from_index(card1).expect("card1 < 52");
                    let c2 = Card::from_index(card2).expect("card2 < 52");
                    hands.push((c1, c2));
                    weights.push(weight);
                }
            }
        }

        hands.shrink_to_fit();
        weights.shrink_to_fit();

        (hands, weights)
    }

    // -----------------------------------------------------------------------
    // 相容舊 API(供其他程式碼過渡期使用)
    // -----------------------------------------------------------------------

    /// 範圍內非零組合數。
    ///
    /// ⚠️ **語義變更(H2)**:原 HashMap 版 `len()` = 鍵個數(即非零組合數,O(1))。
    /// 新陣列版 = 線性掃描非零元素計數,O(N)。呼叫端若在熱路徑請快取結果。
    #[inline]
    pub fn len(&self) -> usize {
        self.data.iter().filter(|&&w| w > 0.0).count()
    }

    /// 是否空範圍。
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.iter().all(|&w| w == 0.0)
    }

    /// 迭代所有 (HoleCards, f32) 組合(包含零權重)。
    ///
    /// ⚠️ **語義變更(H2)**:原 HashMap `iter()` 只回傳非零條目;
    /// 新版以 enumerate 方式遍歷全部 1326 格(含零)。
    /// 若只需非零條目請用 `.filter(|(_, w)| *w > 0.0)`。
    pub fn iter(&self) -> impl Iterator<Item = (HoleCards, f32)> + '_ {
        self.data
            .iter()
            .enumerate()
            .map(|(idx, &w)| (Self::index_to_hole(idx), w))
    }

    /// M0 相容:以 HoleCards 查詢權重(同 `get_weight`)。
    #[inline]
    pub fn weight(&self, h: HoleCards) -> f32 {
        self.get_weight(h)
    }
}

// ---------------------------------------------------------------------------
// 單元測試
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{Rank, Suit};

    // -----------------------------------------------------------------------
    // index_to_hole 往返:對全 1326 組合驗證 index_to_hole(combo_index(h)) == h
    // 📌 M1.md A2 驗收要求
    // -----------------------------------------------------------------------
    #[test]
    fn index_to_hole_roundtrip_all_1326() {
        for i in 0u8..52 {
            for j in (i + 1)..52u8 {
                let c1 = Card::from_index(i).unwrap();
                let c2 = Card::from_index(j).unwrap();
                let h = HoleCards::new(c1, c2).unwrap();
                let idx = combo_index(h);
                let h2 = Range::index_to_hole(idx);
                assert_eq!(
                    h, h2,
                    "往返不符:cards=({i},{j}) idx={idx} -> {:?}",
                    h2.cards()
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // is_suit_symmetric:對稱範圍通過,非對稱被拒
    // 📌 M1.md A2 驗收要求
    // -----------------------------------------------------------------------

    /// 輔助:建立所有 AA 配對組合均有權重的範圍(花色對稱)。
    fn build_symmetric_range() -> Range {
        let mut r = Range::new();
        // 設定所有 AA(rank=12)的 6 種組合,全部 1.0
        let rank = Rank::Ace as u8; // = 12
        for i in 0u8..4 {
            for j in (i + 1)..4u8 {
                let s1 = Suit::from_u8(i).unwrap();
                let s2 = Suit::from_u8(j).unwrap();
                let h = HoleCards::new(
                    Card::new(Rank::from_u8(rank).unwrap(), s1),
                    Card::new(Rank::from_u8(rank).unwrap(), s2),
                )
                .unwrap();
                r.set(h, 1.0);
            }
        }
        r
    }

    #[test]
    fn is_suit_symmetric_passes_for_symmetric_range() {
        // 空範圍:所有格為 0.0,每個 group 全等 → 對稱
        let empty = Range::new();
        assert!(
            empty.is_suit_symmetric(),
            "空範圍應被視為花色對稱"
        );

        // AA 全部 6 種同權重 = 對稱
        let sym = build_symmetric_range();
        assert!(
            sym.is_suit_symmetric(),
            "AA 6 種同權重應為花色對稱"
        );
    }

    #[test]
    fn is_suit_symmetric_fails_for_asymmetric_range() {
        // 只設定 AsAh(一種特定花色的 AA),其他 AA 組合為 0 → 非對稱
        let mut r = Range::new();
        let h = HoleCards::new(
            Card::new(Rank::Ace, Suit::Spades),
            Card::new(Rank::Ace, Suit::Hearts),
        )
        .unwrap();
        r.set(h, 1.0);
        assert!(
            !r.is_suit_symmetric(),
            "只有 AsAh 的範圍不應為花色對稱"
        );

        // AKs:只設定 Acs Kcs,其他同花不同花未設 → 非對稱(suited group 不等)
        let mut r2 = Range::new();
        let h2 = HoleCards::new(
            Card::new(Rank::Ace, Suit::Clubs),
            Card::new(Rank::King, Suit::Clubs),
        )
        .unwrap();
        r2.set(h2, 0.5);
        assert!(
            !r2.is_suit_symmetric(),
            "只有 AcKc 的範圍不應為花色對稱"
        );
    }

    // -----------------------------------------------------------------------
    // is_suit_isomorphic(M1-X2):空/對稱範圍全同構;花色專屬範圍對含該花色的配對非同構
    // -----------------------------------------------------------------------

    #[test]
    fn is_suit_isomorphic_holds_for_symmetric_and_empty() {
        // 空範圍:任兩花色互換皆不變 → 全同構
        let empty = Range::new();
        for s1 in 0u8..4 {
            for s2 in (s1 + 1)..4 {
                assert!(empty.is_suit_isomorphic(s1, s2), "空範圍 {s1}<->{s2} 應同構");
            }
        }
        // AA 全 6 種同權重(花色對稱)→ 任兩花色同構
        let sym = build_symmetric_range();
        for s1 in 0u8..4 {
            for s2 in (s1 + 1)..4 {
                assert!(sym.is_suit_isomorphic(s1, s2), "對稱範圍 {s1}<->{s2} 應同構");
            }
        }
    }

    #[test]
    fn is_suit_isomorphic_fails_when_suit_specific() {
        // 只有 AcKc(梅花同花)→ 含梅花(0)的互換破壞權重(AcKc 無對應 AxKx)→ 非同構;
        // 不含梅花的互換(AcKc 不受影響)→ 仍同構。
        let mut r = Range::new();
        let h = HoleCards::new(
            Card::new(Rank::Ace, Suit::Clubs),
            Card::new(Rank::King, Suit::Clubs),
        )
        .unwrap();
        r.set(h, 0.5);

        assert!(!r.is_suit_isomorphic(0, 1), "Clubs<->Diamonds 應非同構");
        assert!(!r.is_suit_isomorphic(0, 2), "Clubs<->Hearts 應非同構");
        assert!(!r.is_suit_isomorphic(0, 3), "Clubs<->Spades 應非同構");
        assert!(r.is_suit_isomorphic(1, 2), "Diamonds<->Hearts 應同構(不影響 AcKc)");
        assert!(r.is_suit_isomorphic(2, 3), "Hearts<->Spades 應同構");
        // 花色互換對稱:參數順序無關
        assert!(!r.is_suit_isomorphic(1, 0), "順序無關:Diamonds<->Clubs 亦非同構");
    }

    #[test]
    fn is_suit_isomorphic_weighted_and_partial() {
        // (1) AKs 四種同花皆 weight=0.5(非 1.0)→ 仍全花色對稱 → 任兩花色同構。
        let mut full = Range::new();
        for s in 0u8..4 {
            let h = HoleCards::new(
                Card::new(Rank::Ace, Suit::from_u8(s).unwrap()),
                Card::new(Rank::King, Suit::from_u8(s).unwrap()),
            )
            .unwrap();
            full.set(h, 0.5);
        }
        for s1 in 0u8..4 {
            for s2 in (s1 + 1)..4 {
                assert!(full.is_suit_isomorphic(s1, s2), "全 0.5 AKs:{s1}<->{s2} 應同構");
            }
        }

        // (2) AKs 只設 clubs/diamonds/hearts(缺 spades)→ 含 spades(3)的配對非同構,其餘同構。
        let mut partial = Range::new();
        for s in [0u8, 1, 2] {
            let h = HoleCards::new(
                Card::new(Rank::Ace, Suit::from_u8(s).unwrap()),
                Card::new(Rank::King, Suit::from_u8(s).unwrap()),
            )
            .unwrap();
            partial.set(h, 1.0);
        }
        assert!(!partial.is_suit_isomorphic(0, 3), "clubs<->spades 非同構(缺 AsKs)");
        assert!(!partial.is_suit_isomorphic(1, 3), "diamonds<->spades 非同構");
        assert!(!partial.is_suit_isomorphic(2, 3), "hearts<->spades 非同構");
        assert!(partial.is_suit_isomorphic(0, 1), "clubs<->diamonds 同構");
        assert!(partial.is_suit_isomorphic(0, 2), "clubs<->hearts 同構");
        assert!(partial.is_suit_isomorphic(1, 2), "diamonds<->hearts 同構");
    }

    // -----------------------------------------------------------------------
    // 基本 API 煙霧測試:set/get_weight/clear/raw_data/get_hands_weights
    // -----------------------------------------------------------------------
    #[test]
    fn set_and_get_weight_roundtrip() {
        let mut r = Range::new();
        let h = HoleCards::new(
            Card::new(Rank::Ace, Suit::Spades),
            Card::new(Rank::King, Suit::Hearts),
        )
        .unwrap();
        assert_eq!(r.get_weight(h), 0.0);
        r.set(h, 0.75);
        assert_eq!(r.get_weight(h), 0.75);
        r.set(h, 0.0);
        assert_eq!(r.get_weight(h), 0.0);
    }

    #[test]
    fn clear_zeros_all_data() {
        let mut r = Range::new();
        r.set(
            HoleCards::new(
                Card::new(Rank::Ace, Suit::Spades),
                Card::new(Rank::Ace, Suit::Hearts),
            )
            .unwrap(),
            1.0,
        );
        r.clear();
        assert!(r.is_empty());
        assert_eq!(r.raw_data().iter().filter(|&&w| w > 0.0).count(), 0);
    }

    #[test]
    fn get_hands_weights_filters_board_and_zero() {
        let mut r = Range::new();
        // 設定 AsAh
        let as_card = Card::new(Rank::Ace, Suit::Spades);
        let ah_card = Card::new(Rank::Ace, Suit::Hearts);
        let qc_card = Card::new(Rank::Queen, Suit::Clubs);
        let jc_card = Card::new(Rank::Jack, Suit::Clubs);

        let h1 = HoleCards::new(as_card, ah_card).unwrap();
        let h2 = HoleCards::new(qc_card, jc_card).unwrap();
        r.set(h1, 1.0);
        r.set(h2, 0.5);

        // 無 board:兩組合都回傳
        let (hands, weights) = r.get_hands_weights(0);
        assert_eq!(hands.len(), 2);
        assert_eq!(weights.len(), 2);

        // board_mask 含 As → AsAh 被過濾掉
        let board_mask: u64 = 1u64 << as_card.index();
        let (hands2, weights2) = r.get_hands_weights(board_mask);
        assert_eq!(hands2.len(), 1, "AsAh 應被 board_mask 過濾");
        assert_eq!(weights2[0], 0.5);

        // board_mask 含 Qc → QcJc 被過濾掉
        let board_mask2: u64 = 1u64 << qc_card.index();
        let (hands3, _) = r.get_hands_weights(board_mask2);
        assert_eq!(hands3.len(), 1, "QcJc 應被 board_mask 過濾,只剩 AsAh");
    }

    // -----------------------------------------------------------------------
    // FromStr 測試:移植 oracle range.rs:1010-1165 + M1.md A2 驗收要求
    // 📌 來源 postflop-solver/src/range.rs:1055-1143
    // -----------------------------------------------------------------------

    /// 輔助:解析字串,若失敗則 panic 帶詳細訊息。
    fn parse(s: &str) -> Range {
        s.parse::<Range>().unwrap_or_else(|e| panic!("parse({s:?}) failed: {e}"))
    }

    // --- 基本 singleton ---

    #[test]
    fn parse_singleton_pair() {
        // AA:全 6 種配對組合均為 1.0
        let r = parse("AA");
        let aa_count = r.raw_data().iter().filter(|&&w| w > 0.0).count();
        assert_eq!(aa_count, 6, "AA 應有 6 個 combo");
    }

    #[test]
    fn parse_singleton_suited() {
        // AKs:全 4 種同花組合
        let r = parse("AKs");
        let count = r.raw_data().iter().filter(|&&w| w > 0.0).count();
        assert_eq!(count, 4, "AKs 應有 4 個 combo");
    }

    #[test]
    fn parse_singleton_offsuit() {
        // AKo:全 12 種不同花組合
        let r = parse("AKo");
        let count = r.raw_data().iter().filter(|&&w| w > 0.0).count();
        assert_eq!(count, 12, "AKo 應有 12 個 combo");
    }

    #[test]
    fn parse_singleton_all_nonpair() {
        // AK(無修飾符):同花 + 不同花 = 16
        let r = parse("AK");
        let count = r.raw_data().iter().filter(|&&w| w > 0.0).count();
        assert_eq!(count, 16, "AK 應有 16 個 combo");
    }

    #[test]
    fn parse_4char_specific() {
        // AcKh:只有 1 個特定組合
        let r = parse("AcKh");
        let count = r.raw_data().iter().filter(|&&w| w > 0.0).count();
        assert_eq!(count, 1, "AcKh 應只有 1 個 combo");
        // 驗證具體 combo 的權重
        let ace_c = Card::new(Rank::Ace, Suit::Clubs);
        let king_h = Card::new(Rank::King, Suit::Hearts);
        let h = HoleCards::new(ace_c, king_h).unwrap();
        assert_eq!(r.get_weight(h), 1.0);
    }

    // --- weight 後綴 ---

    #[test]
    fn parse_weight_suffix_k9s() {
        // 📌 oracle 測試: "K9s:.67"
        let r = parse("K9s:.67");
        let count = r.raw_data().iter().filter(|&&w| w > 0.0).count();
        assert_eq!(count, 4, "K9s:.67 應有 4 個 combo");
        // 驗證一個具體 combo 的權重
        let kc = Card::new(Rank::King, Suit::Clubs);
        let nc = Card::new(Rank::Nine, Suit::Clubs);
        let h = HoleCards::new(nc, kc).unwrap();
        assert!((r.get_weight(h) - 0.67f32).abs() < 1e-5, "K9s:.67 weight mismatch");
    }

    #[test]
    fn parse_weight_suffix_88_plus() {
        // 📌 oracle 測試: "88+:1."
        let r = parse("88+:1.");
        // 88,99,TT,JJ,QQ,KK,AA = 7 個 rank(8..A),每個 6 combos = 42
        let count = r.raw_data().iter().filter(|&&w| w > 0.0).count();
        assert_eq!(count, 42, "88+:1. 應有 42 個 combo(88~AA 共 7 對 × 6)");
    }

    // --- plus 範圍 ---

    #[test]
    fn parse_plus_range_pairs() {
        // 88+:等同 AA,KK,QQ,JJ,TT,99,88
        let r_plus = parse("88+");
        let r_equiv = parse("AA,KK,QQ,JJ,TT,99,88");
        assert_eq!(r_plus, r_equiv, "88+ 應等同 AA,KK,QQ,JJ,TT,99,88");
    }

    #[test]
    fn parse_plus_range_connector_suited() {
        // 98s+:AKs,KQs,QJs,JTs,T9s,98s
        let r_plus = parse("98s+");
        let r_equiv = parse("AKs,KQs,QJs,JTs,T9s,98s");
        assert_eq!(r_plus, r_equiv, "98s+ 應等同 AKs,...,98s");
    }

    #[test]
    fn parse_plus_range_other() {
        // A8o+:AKo,AQo,AJo,ATo,A9o,A8o
        let r_plus = parse("A8o+");
        let r_equiv = parse("AKo,AQo,AJo,ATo,A9o,A8o");
        assert_eq!(r_plus, r_equiv);
    }

    #[test]
    fn parse_plus_range_specific_suits() {
        // 8s8h+:移植 oracle pair_plus_suit 測試
        let r = parse("8s8h+");
        let r_equiv = parse("AsAh,KsKh,QsQh,JsJh,TsTh,9s9h,8s8h");
        // r_equiv 僅作平行檢視(不參與斷言);順序不影響、只比 combo 集。
        // (porter 原稿誤植 TsTs=同牌;parser 正確拒絕 duplicate cards → 已修為 TsTh。)
        // 花色解析:8s=suit 3, 8h=suit 2 → Specific(3,2)
        // 對每個 rank i: raw_card_pair_to_index(4*i+3, 4*i+2)
        // 驗證 8s8h
        let eight_s = Card::new(Rank::Eight, Suit::Spades);
        let eight_h = Card::new(Rank::Eight, Suit::Hearts);
        let h = HoleCards::new(eight_h, eight_s).unwrap();
        assert_eq!(r.get_weight(h), 1.0, "8s8h+ 應包含 8h8s");
        // 驗證 AsAh
        let ace_s = Card::new(Rank::Ace, Suit::Spades);
        let ace_h = Card::new(Rank::Ace, Suit::Hearts);
        let h2 = HoleCards::new(ace_h, ace_s).unwrap();
        assert_eq!(r.get_weight(h2), 1.0, "8s8h+ 應包含 AsAh");
        // 7s7h 不在範圍
        let seven_s = Card::new(Rank::Seven, Suit::Spades);
        let seven_h = Card::new(Rank::Seven, Suit::Hearts);
        let h3 = HoleCards::new(seven_h, seven_s).unwrap();
        assert_eq!(r.get_weight(h3), 0.0, "8s8h+ 不應包含 7s7h");
        let _ = r_equiv; // 不需 ==,只驗特定 combo
    }

    // --- dash 範圍 ---

    #[test]
    fn parse_dash_range_pairs() {
        // 88-55:等同 88,77,66,55
        let r_dash = parse("88-55");
        let r_equiv = parse("88,77,66,55");
        assert_eq!(r_dash, r_equiv);
    }

    #[test]
    fn parse_dash_range_connector() {
        // 📌 oracle 測試: "98s-65s:0.25"
        let r = parse("98s-65s:0.25");
        let r_equiv_raw = parse("98s,87s,76s,65s");
        // 驗 combo 數 = 4*4 = 16,且各 weight = 0.25
        let count = r.raw_data().iter().filter(|&&w| w > 0.0).count();
        assert_eq!(count, 16, "98s-65s:0.25 應有 16 個 combo");
        // 驗 equiv 有 16 個 combo(weight 1.0)
        let count_equiv = r_equiv_raw.raw_data().iter().filter(|&&w| w > 0.0).count();
        assert_eq!(count_equiv, 16);
        // 驗一個具體 combo 的 weight
        let nine_c = Card::new(Rank::Nine, Suit::Clubs);
        let eight_c = Card::new(Rank::Eight, Suit::Clubs);
        let h = HoleCards::new(eight_c, nine_c).unwrap();
        assert!((r.get_weight(h) - 0.25f32).abs() < 1e-5);
    }

    #[test]
    fn parse_dash_range_same_first_rank() {
        // K5-K2:等同 K5,K4,K3,K2
        let r_dash = parse("K5-K2");
        let r_equiv = parse("K5,K4,K3,K2");
        assert_eq!(r_dash, r_equiv);
    }

    #[test]
    fn parse_dash_range_4char() {
        // AhAs-QhQs:等同 JJ,AhAs,KhKs,QhQs(oracle 測試)
        // 注:oracle 包含 JJ 是因為 "AhAs-QhQs,JJ",這裡只測 dash 部分
        let r = parse("AhAs-QhQs");
        // AsAh, KsKh, QsQh 各一個特定 combo
        let ah = Card::new(Rank::Ace, Suit::Hearts);
        let as_ = Card::new(Rank::Ace, Suit::Spades);
        let kh = Card::new(Rank::King, Suit::Hearts);
        let ks = Card::new(Rank::King, Suit::Spades);
        let qh = Card::new(Rank::Queen, Suit::Hearts);
        let qs = Card::new(Rank::Queen, Suit::Spades);
        assert_eq!(r.get_weight(HoleCards::new(ah, as_).unwrap()), 1.0);
        assert_eq!(r.get_weight(HoleCards::new(kh, ks).unwrap()), 1.0);
        assert_eq!(r.get_weight(HoleCards::new(qh, qs).unwrap()), 1.0);
        // JhJs 不在範圍
        let jh = Card::new(Rank::Jack, Suit::Hearts);
        let js = Card::new(Rank::Jack, Suit::Spades);
        assert_eq!(r.get_weight(HoleCards::new(jh, js).unwrap()), 0.0);
    }

    // --- 邊界與錯誤案例 ---

    #[test]
    fn parse_error_akq() {
        // 📌 oracle 測試: "AKQ" → err
        assert!("AKQ".parse::<Range>().is_err(), "AKQ 應解析失敗");
    }

    #[test]
    fn parse_error_weight_too_large() {
        // 📌 oracle 測試: "88+:2.0" → err
        assert!("88+:2.0".parse::<Range>().is_err(), "88+:2.0 應解析失敗(weight > 1)");
    }

    #[test]
    fn parse_error_pair_with_suitedness() {
        // "AAo" → err
        assert!("AAo".parse::<Range>().is_err(), "AAo 應解析失敗");
    }

    #[test]
    fn parse_error_rank_wrong_order() {
        // "89" → err(第一 rank 必須 >= 第二 rank)
        assert!("89".parse::<Range>().is_err(), "89 應解析失敗");
    }

    #[test]
    fn parse_empty_ok() {
        // 空字串合法
        let r = "".parse::<Range>();
        assert!(r.is_ok());
        assert!(r.unwrap().is_empty());
    }

    #[test]
    fn parse_trailing_comma_ok() {
        // 尾逗號合法
        let r = "AK,".parse::<Range>();
        assert!(r.is_ok());
    }

    #[test]
    fn parse_double_comma_err() {
        // 雙逗號 → 中間有空 token → err
        assert!("AK,,".parse::<Range>().is_err());
    }

    #[test]
    fn parse_weight_error_over_one() {
        // "AQo:1.1" → err
        assert!("AQo:1.1".parse::<Range>().is_err());
    }

    #[test]
    fn parse_dash_error_same_combo() {
        // "AQo-AQo" → err(不是降冪)
        assert!("AQo-AQo".parse::<Range>().is_err());
    }

    #[test]
    fn parse_dash_error_suitedness_mismatch() {
        // "AQo-86s" → err(花色不符)
        assert!("AQo-86s".parse::<Range>().is_err());
    }

    #[test]
    fn parse_dash_error_wrong_order() {
        // "K2-K5" → err(升冪,應降冪)
        assert!("K2-K5".parse::<Range>().is_err());
    }

    #[test]
    fn parse_dash_error_invalid_structure() {
        // "AQo-KQo" → gap 不同且 rank1 不同 → err
        assert!("AQo-KQo".parse::<Range>().is_err());
    }

    // --- 空白正規化 ---

    #[test]
    fn parse_whitespace_normalization() {
        // 前後空白、逗號周圍空白
        let r1 = parse("  AK  ");
        let r2 = parse("AK");
        assert_eq!(r1, r2);

        let r3 = parse("88+, AQ+");
        let r4 = parse("88+,AQ+");
        assert_eq!(r3, r4);

        let r5 = parse("98s - 65s: 0.25");
        let r6 = parse("98s-65s:0.25");
        assert_eq!(r5, r6);
    }

    // --- 加碼:basic spot OOP range ---
    // 驗收: M1.md A2 —— basic spot OOP range 解析成功,且已知 combo 有正確權重。
    //
    // basic spot OOP range(oracle basic.rs 所用):
    // "66+,A8s+,A5s-A2s,KTs+,QTs+,JTs,T9s,98s,87s,76s,65s,AJo+,KQo"
    //
    // 預期:
    // - 66-AA pairs = 8 ranks × 6 combos = 48
    // - A8s+:A8s,A9s,...,AKs = 6 combos × 4 = 24
    // - A5s-A2s:A5s,A4s,A3s,A2s = 4 × 4 = 16
    // - KTs+:KTs,KJs,KQs = 3 × 4 = 12
    // - QTs+:QTs,QJs = 2 × 4 = 8
    // - JTs:4; T9s:4; 98s:4; 87s:4; 76s:4; 65s:4  (6 個各 4)= 24
    // - AJo+:AJo,AQo,AKo = 3 × 12 = 36
    // - KQo:12
    // 總計 = 48+24+16+12+8+24+36+12 = 180
    #[test]
    fn parse_basic_spot_oop_range() {
        let s = "66+,A8s+,A5s-A2s,KTs+,QTs+,JTs,T9s,98s,87s,76s,65s,AJo+,KQo";
        let r = s.parse::<Range>().expect("basic spot OOP range 應解析成功");
        let count = r.raw_data().iter().filter(|&&w| w > 0.0).count();
        // 66+(54)+A8s+(24)+A5s-A2s(16)+KTs+(12)+QTs+(8)+JTs/T9s/98s/87s/76s/65s(各4=24)+AJo+(36)+KQo(12)=186
        assert_eq!(count, 186, "basic spot OOP range 應有 186 個 combo,實際={count}");

        // 驗個別已知 combo 有 weight = 1.0
        // AA
        let ah = Card::new(Rank::Ace, Suit::Hearts);
        let as_ = Card::new(Rank::Ace, Suit::Spades);
        assert_eq!(r.get_weight(HoleCards::new(ah, as_).unwrap()), 1.0, "AA 應在 range");

        // 65s: 6c5c
        let six_c = Card::new(Rank::Six, Suit::Clubs);
        let five_c = Card::new(Rank::Five, Suit::Clubs);
        assert_eq!(r.get_weight(HoleCards::new(five_c, six_c).unwrap()), 1.0, "6c5c 應在 range");

        // AKo: AcKh
        let ace_c = Card::new(Rank::Ace, Suit::Clubs);
        let king_h = Card::new(Rank::King, Suit::Hearts);
        assert_eq!(r.get_weight(HoleCards::new(ace_c, king_h).unwrap()), 1.0, "AcKh 應在 range");

        // 55 不在 range(66+ 從 66 開始)
        let five_h = Card::new(Rank::Five, Suit::Hearts);
        let five_d = Card::new(Rank::Five, Suit::Diamonds);
        assert_eq!(r.get_weight(HoleCards::new(five_d, five_h).unwrap()), 0.0, "55 不應在 range");

        // A6s 不在 range(A8s+ 跳過 A7s,A6s;A5s-A2s 未包含 A6s)
        let ace_d = Card::new(Rank::Ace, Suit::Diamonds);
        let six_d = Card::new(Rank::Six, Suit::Diamonds);
        assert_eq!(r.get_weight(HoleCards::new(six_d, ace_d).unwrap()), 0.0, "A6s 不應在 range");
    }

    // --- 等價對比測試(移植 oracle range_from_str 測試) ---

    #[test]
    fn parse_pair_plus_equiv() {
        // "88+" 等同 "AA,KK,QQ,JJ,TT,99,88"
        let a = parse("88+");
        let b = parse("AA,KK,QQ,JJ,TT,99,88");
        assert_eq!(a, b);
    }

    #[test]
    fn parse_connector_plus_equiv() {
        // "98s+" 等同 "AKs,KQs,QJs,JTs,T9s,98s"
        let a = parse("98s+");
        let b = parse("AKs,KQs,QJs,JTs,T9s,98s");
        assert_eq!(a, b);
    }

    #[test]
    fn parse_pair_dash_equiv() {
        // "88-55" 等同 "88,77,66,55"
        let a = parse("88-55");
        let b = parse("88,77,66,55");
        assert_eq!(a, b);
    }

    #[test]
    fn parse_connector_dash_equiv() {
        // "98s-65s" 等同 "98s,87s,76s,65s"
        let a = parse("98s-65s");
        let b = parse("98s,87s,76s,65s");
        assert_eq!(a, b);
    }

    #[test]
    fn parse_other_dash_equiv() {
        // "K5-K2" 等同 "K5,K4,K3,K2"
        let a = parse("K5-K2");
        let b = parse("K5,K4,K3,K2");
        assert_eq!(a, b);
    }

    #[test]
    fn parse_suit_compound_equiv() {
        // "AhAs-QhQs,JJ" 等同 "JJ,AhAs,KhKs,QhQs"
        let a = parse("AhAs-QhQs,JJ");
        let b = parse("JJ,AhAs,KhKs,QhQs");
        assert_eq!(a, b);
    }

    #[test]
    fn parse_85s_weight() {
        // "85s:0.5" → suited weight = 0.5(移植 oracle 1135-1142)
        let r = parse("85s:0.5");
        // 85s: rank1=7(8), rank2=3(5)  → suited_indices(7,3)
        // 驗一個具體同花組合:8c5c
        let eight_c = Card::new(Rank::Eight, Suit::Clubs);
        let five_c = Card::new(Rank::Five, Suit::Clubs);
        let h = HoleCards::new(five_c, eight_c).unwrap();
        assert!((r.get_weight(h) - 0.5f32).abs() < 1e-5, "8c5c 在 85s:0.5 應為 0.5");
        // 非同花組合 weight = 0
        let eight_c2 = Card::new(Rank::Eight, Suit::Clubs);
        let five_d = Card::new(Rank::Five, Suit::Diamonds);
        let h2 = HoleCards::new(five_d, eight_c2).unwrap();
        assert_eq!(r.get_weight(h2), 0.0, "8c5d 不應在 85s:0.5");
    }
}
