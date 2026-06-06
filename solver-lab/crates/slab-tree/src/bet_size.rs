// 📌 來源 postflop-solver/src/bet_size.rs:62-292
// 機械級移植:BetSize 迷你語言,手寫解析,零新依賴。
// 所有語義、後綴規則、邊界條件逐字保留。
// 繁體中文註解。

// ─────────────────────────────────────────────
// BetSize enum
// 📌 來源 bet_size.rs:59-81
// ─────────────────────────────────────────────

/// 單一下注尺寸規格。
///
/// - `PotRelative(f64)`    — 底池百分比,例:"70%" → `PotRelative(0.70)`。
/// - `PrevBetRelative(f64)`— 對手前次下注的倍數,僅限 raise。例:"2.5x" → `PrevBetRelative(2.5)`。
/// - `Additive(i32, i32)` — 固定金額(第一欄)+ raise 上限(第二欄,0=無上限)。例:"100c100r" → `Additive(100,100)`。
/// - `Geometric(i32, f64)` — 幾何尺寸:i32 剩餘街數(0=自動),f64 底池相對最大倍(INF=無限制)。
/// - `AllIn`               — 全下。
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub enum BetSize {
    /// 底池相對尺寸(百分比)。若第二欄為 0 則無 raise 上限。
    PotRelative(f64),

    /// 對手前次下注倍數(僅 raise 合法)。
    PrevBetRelative(f64),

    /// 固定金額;第二元素為 raise 上限(0 = 無上限,FLHE 用)。
    Additive(i32, i32),

    /// 幾何尺寸:i32 剩餘街數(0 = 自動),f64 底池相對上限(INF = 無限制)。
    Geometric(i32, f64),

    /// 全下。
    AllIn,
}

// ─────────────────────────────────────────────
// BetSizeOptions
// 📌 來源 bet_size.rs:40-48
// ─────────────────────────────────────────────

/// 首次下注與 raise 的尺寸集合。
///
/// 使用 `TryFrom<(&str, &str)>` 從逗號分隔字串建構。
/// 第一個 `&str` 為 bet 尺寸,第二個為 raise 尺寸。
/// 各元素後綴:% x c (c+r) e/Xe/XeY% a。
///
/// # 範例
/// ```
/// use slab_tree::bet_size::{BetSize::*, BetSizeOptions};
///
/// let opts = BetSizeOptions::try_from(("50%, 100c, 2e, a", "2.5x")).unwrap();
/// assert_eq!(opts.bet, vec![PotRelative(0.5), Additive(100,0), Geometric(2,f64::INFINITY), AllIn]);
/// assert_eq!(opts.raise, vec![PrevBetRelative(2.5)]);
/// ```
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BetSizeOptions {
    /// 首次下注尺寸列表。
    pub bet: Vec<BetSize>,
    /// Raise 尺寸列表。
    pub raise: Vec<BetSize>,
}

// ─────────────────────────────────────────────
// DonkSizeOptions
// 📌 來源 bet_size.rs:50-57
// ─────────────────────────────────────────────

/// Donk bet 尺寸集合。
///
/// 使用 `TryFrom<&str>` 從逗號分隔字串建構。
/// `x` 後綴(PrevBetRelative)不合法(等同 bet 而非 raise)。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DonkSizeOptions {
    /// Donk bet 尺寸列表。
    pub donk: Vec<BetSize>,
}

// ─────────────────────────────────────────────
// TryFrom<(&str, &str)> for BetSizeOptions
// 📌 來源 bet_size.rs:83-117
// ─────────────────────────────────────────────

impl TryFrom<(&str, &str)> for BetSizeOptions {
    type Error = String;

    /// 從逗號分隔字串組建 BetSizeOptions。
    /// 末尾空元素自動忽略(支援尾端逗號)。
    fn try_from((bet_str, raise_str): (&str, &str)) -> Result<Self, Self::Error> {
        // 📌 bet_size.rs:90-116
        let mut bet_sizes = bet_str.split(',').map(str::trim).collect::<Vec<_>>();
        let mut raise_sizes = raise_str.split(',').map(str::trim).collect::<Vec<_>>();

        // 末尾空元素(尾端逗號)自動移除
        if bet_sizes.last().unwrap().is_empty() {
            bet_sizes.pop();
        }
        if raise_sizes.last().unwrap().is_empty() {
            raise_sizes.pop();
        }

        let mut bet = Vec::new();
        let mut raise = Vec::new();

        for s in bet_sizes {
            bet.push(bet_size_from_str(s, false)?);
        }
        for s in raise_sizes {
            raise.push(bet_size_from_str(s, true)?);
        }

        // 解析後排序(partial_cmp 對 BetSize 定義了偏序)
        bet.sort_unstable_by(|l, r| l.partial_cmp(r).unwrap());
        raise.sort_unstable_by(|l, r| l.partial_cmp(r).unwrap());

        Ok(BetSizeOptions { bet, raise })
    }
}

// ─────────────────────────────────────────────
// TryFrom<&str> for DonkSizeOptions
// 📌 來源 bet_size.rs:119-142
// ─────────────────────────────────────────────

impl TryFrom<&str> for DonkSizeOptions {
    type Error = String;

    /// 從逗號分隔字串建構 DonkSizeOptions。
    fn try_from(donk_str: &str) -> Result<Self, Self::Error> {
        // 📌 bet_size.rs:125-141
        let mut donk_sizes = donk_str.split(',').map(str::trim).collect::<Vec<_>>();

        if donk_sizes.last().unwrap().is_empty() {
            donk_sizes.pop();
        }

        let mut donk = Vec::new();
        for s in donk_sizes {
            donk.push(bet_size_from_str(s, false)?);
        }

        donk.sort_unstable_by(|l, r| l.partial_cmp(r).unwrap());

        Ok(DonkSizeOptions { donk })
    }
}

// ─────────────────────────────────────────────
// 內部輔助:parse_float
// 📌 來源 bet_size.rs:144-150
// 手寫版本:不允許 +/-/字母,純浮點字串。
// ─────────────────────────────────────────────

/// 嚴格解析浮點字串:不允許 `+`/`-` 號或字母。
fn parse_float(s: &str) -> Option<f64> {
    // 📌 bet_size.rs:145-149
    if s.contains('+') || s.contains('-') || s.contains(|c: char| c.is_ascii_alphabetic()) {
        None
    } else {
        s.parse::<f64>().ok()
    }
}

// ─────────────────────────────────────────────
// 核心解析函式:bet_size_from_str
// 📌 來源 bet_size.rs:152-251
// ─────────────────────────────────────────────

/// 將單一尺寸字串解析為 `BetSize`。
///
/// `is_raise` 為 `true` 時允許 `x`(PrevBetRelative)與 raise-cap(`c+r`);
/// 否則禁用。
///
/// 後綴規則(大小寫不分):
/// - `%`  → PotRelative
/// - `x`  → PrevBetRelative(僅 raise)
/// - `c`  → Additive(固定金額);後可接 `<n>r` 作 raise 上限(僅 raise)
/// - `e`  → Geometric;前可有整數街數、後可有 `<f>%` 最大尺寸
/// - `a`  → AllIn
pub(crate) fn bet_size_from_str(s: &str, is_raise: bool) -> Result<BetSize, String> {
    // 📌 bet_size.rs:153-251
    let s_lower = s.to_lowercase();
    let err_msg = format!("Invalid bet size: {s}");

    if let Some(prev_bet_rel) = s_lower.strip_suffix('x') {
        // ── PrevBetRelative:僅 raise 合法 ──────────────────────────────
        // 📌 bet_size.rs:156-169
        if !is_raise {
            let err_msg = format!("Relative size to the previous bet is not allowed: {s}");
            Err(err_msg)
        } else {
            let float = parse_float(prev_bet_rel).ok_or(&err_msg)?;
            if float <= 1.0 {
                let err_msg = format!("Multiplier must be greater than 1.0: {s}");
                Err(err_msg)
            } else {
                Ok(BetSize::PrevBetRelative(float))
            }
        }
    } else if s_lower.contains('c') {
        // ── Additive ───────────────────────────────────────────────────
        // 📌 bet_size.rs:170-207
        let mut split = s_lower.split('c');
        let add_str = split.next().ok_or(&err_msg)?;
        let cap_str = split.next().ok_or(&err_msg)?;

        // 固定金額必須是整數
        let add = parse_float(add_str).ok_or(&err_msg)?;
        if add.trunc() != add {
            return Err(format!("Additional size must be an integer: {s}"));
        }
        if add > i32::MAX as f64 {
            return Err(format!("Additional size must be less than 2^31: {s}"));
        }

        let cap = if cap_str.is_empty() {
            0
        } else {
            // raise cap:僅 raise 合法
            if !is_raise {
                let err_msg = format!("Raise cap is not allowed: {s}");
                return Err(err_msg);
            }
            let float_str = cap_str.strip_suffix('r').ok_or(&err_msg)?;
            let float = parse_float(float_str).ok_or(&err_msg)?;
            if float.trunc() != float || float == 0.0 {
                let err_msg = format!("Raise cap must be a positive integer: {s}");
                return Err(err_msg);
            } else if float > 100.0 {
                let err_msg = format!("Raise cap must be less than or equal to 100: {s}");
                return Err(err_msg);
            }
            float as i32
        };

        // 不允許多個 'c'
        if split.next().is_some() {
            Err(err_msg)
        } else {
            Ok(BetSize::Additive(add as i32, cap))
        }
    } else if s_lower.contains('e') {
        // ── Geometric ──────────────────────────────────────────────────
        // 📌 bet_size.rs:208-239
        let mut split = s_lower.split('e');
        let num_streets_str = split.next().ok_or(&err_msg)?;
        let max_pot_rel_str = split.next().ok_or(&err_msg)?;

        // 街數:空字串 → 0(自動),否則必須為正整數且 ≤ 100
        let num_streets = if num_streets_str.is_empty() {
            0
        } else {
            let float = parse_float(num_streets_str).ok_or(&err_msg)?;
            if float.trunc() != float || float == 0.0 {
                let err_msg = format!("Number of streets must be a positive integer: {s}");
                return Err(err_msg);
            } else if float > 100.0 {
                let err_msg = format!("Number of streets must be less than or equal to 100: {s}");
                return Err(err_msg);
            }
            float as i32
        };

        // 最大底池相對尺寸:空字串 → INFINITY,否則必須為 `<f>%` 格式
        let max_pot_rel = if max_pot_rel_str.is_empty() {
            f64::INFINITY
        } else {
            let pct_str = max_pot_rel_str.strip_suffix('%').ok_or(&err_msg)?;
            parse_float(pct_str).ok_or(&err_msg)? / 100.0
        };

        // 不允許多個 'e'
        if split.next().is_some() {
            Err(err_msg)
        } else {
            Ok(BetSize::Geometric(num_streets, max_pot_rel))
        }
    } else if let Some(pot_rel) = s_lower.strip_suffix('%') {
        // ── PotRelative(必須在 Geometric 之後判斷) ─────────────────────
        // 📌 bet_size.rs:240-243
        let float = parse_float(pot_rel).ok_or(&err_msg)?;
        Ok(BetSize::PotRelative(float / 100.0))
    } else if s_lower == "a" {
        // ── AllIn ──────────────────────────────────────────────────────
        // 📌 bet_size.rs:244-246
        Ok(BetSize::AllIn)
    } else {
        // 解析失敗
        Err(err_msg)
    }
}

// ─────────────────────────────────────────────
// 單元測試
// 📌 來源 bet_size.rs:253-352
// ─────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::BetSize::*;
    use super::*;

    /// 移植 bet_size.rs:259-292 — 單一字串解析正例與錯誤例。
    #[test]
    fn test_bet_size_from_str() {
        // 📌 bet_size.rs:260-277 正例
        let tests = [
            ("0%",       PotRelative(0.0)),
            ("75%",      PotRelative(0.75)),
            ("112.5%",   PotRelative(1.125)),
            ("1.001x",   PrevBetRelative(1.001)),
            ("3.5X",     PrevBetRelative(3.5)),
            ("0c",       Additive(0, 0)),
            ("123C",     Additive(123, 0)),
            ("0c1r",     Additive(0, 1)),
            ("100C100R", Additive(100, 100)),
            ("e",        Geometric(0, f64::INFINITY)),
            ("E",        Geometric(0, f64::INFINITY)),
            ("2e",       Geometric(2, f64::INFINITY)),
            ("E37.5%",   Geometric(0, 0.375)),
            ("100e.5%",  Geometric(100, 0.005)),
            ("a",        AllIn),
            ("A",        AllIn),
        ];

        for (s, expected) in tests {
            assert_eq!(
                bet_size_from_str(s, true),
                Ok(expected),
                "failed to parse {:?}",
                s
            );
        }

        // 📌 bet_size.rs:283-291 錯誤例
        let error_tests = [
            "", "0", "1.23", "%", "+42%", "-30%", "x", "0x", "1x", "c", "12.3c", "10c10", "42cr",
            "c3r", "0c0r", "123c101r", "1c2r3", "12c3.4r", "0e", "2.7e", "101e", "3e7", "E%",
            "1e2e3", "bet", "1a", "a1",
        ];

        for s in error_tests {
            assert!(
                bet_size_from_str(s, true).is_err(),
                "expected error for {:?} but got Ok",
                s
            );
        }
    }

    /// 任務指定的六個典型測試值。
    #[test]
    fn test_canonical_examples() {
        assert_eq!(bet_size_from_str("75%",     false), Ok(PotRelative(0.75)));
        assert_eq!(bet_size_from_str("2.5x",    true),  Ok(PrevBetRelative(2.5)));
        assert_eq!(bet_size_from_str("100c100r", true),  Ok(Additive(100, 100)));
        assert_eq!(bet_size_from_str("2e",       false), Ok(Geometric(2, f64::INFINITY)));
        assert_eq!(bet_size_from_str("E37.5%",   false), Ok(Geometric(0, 0.375)));
        assert_eq!(bet_size_from_str("a",        false), Ok(AllIn));
    }

    /// 移植 bet_size.rs:294-323 — BetSizeOptions 解析測試。
    #[test]
    fn test_bet_sizes_from_str() {
        let tests = [
            (
                "40%, 70%",
                "",
                BetSizeOptions {
                    bet: vec![PotRelative(0.4), PotRelative(0.7)],
                    raise: Vec::new(),
                },
            ),
            (
                "50c, e, a,",
                "25%, 2.5x, e200%",
                BetSizeOptions {
                    bet:   vec![Additive(50, 0), Geometric(0, f64::INFINITY), AllIn],
                    raise: vec![PotRelative(0.25), PrevBetRelative(2.5), Geometric(0, 2.0)],
                },
            ),
        ];

        for (bet, raise, expected) in tests {
            assert_eq!(
                BetSizeOptions::try_from((bet, raise)),
                Ok(expected),
                "BetSizeOptions::try_from(({:?}, {:?}))",
                bet,
                raise
            );
        }

        // x 後綴不允許用在 bet
        assert!(BetSizeOptions::try_from(("2.5x", "")).is_err());
        // 頭部空元素應錯誤
        assert!(BetSizeOptions::try_from((",", "")).is_err());
    }

    /// 移植 bet_size.rs:326-352 — DonkSizeOptions 解析測試。
    #[test]
    fn test_donk_sizes_from_str() {
        let tests = [
            (
                "40%, 70%",
                DonkSizeOptions {
                    donk: vec![PotRelative(0.4), PotRelative(0.7)],
                },
            ),
            (
                "50c, e, a,",
                DonkSizeOptions {
                    donk: vec![Additive(50, 0), Geometric(0, f64::INFINITY), AllIn],
                },
            ),
        ];

        for (donk_str, expected) in tests {
            assert_eq!(
                DonkSizeOptions::try_from(donk_str),
                Ok(expected),
                "DonkSizeOptions::try_from({:?})",
                donk_str
            );
        }

        assert!(DonkSizeOptions::try_from("2.5x").is_err());
        assert!(DonkSizeOptions::try_from(",").is_err());
    }
}
