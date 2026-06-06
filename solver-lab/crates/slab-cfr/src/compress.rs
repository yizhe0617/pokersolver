//! int16/u16 壓縮儲存的 encode/decode kernel(Phase D;block floating-point per-slice scale)。
//!
//! 📌 near-verbatim port from postflop-solver `utility.rs:123-228`
//!    (`slice_absolute_max` / `slice_nonnegative_max` / `encode_signed_slice` / `encode_unsigned_slice`)。
//!
//! # 模型(block floating-point)
//! 每個 slice 存為「整數陣列 + 單一 f32 `scale`(= 該 slice 的絕對值最大)」。
//! 有號用 i16(遺憾/cfvalue 可正可負)、無號用 u16(累積策略 ≥0)。
//! `scale` 每次 encode 重算 → 追蹤量值成長 → 每快照相對精度恆 ~2⁻¹⁵(i16)/ ~2⁻¹⁶(u16)。
//!
//! # 誤差界(證明軌 wf_b9d43dd9 dim1,sonnet 逐條駁確立)
//! - 有號往返:`|decode(encode(x)) − x| ≤ scale/65534 ≈ 1.526e-5·scale`。
//! - 無號往返:`≤ scale/131070 ≈ 7.63e-6·scale`。
//! - 跨迭代(DCFR+,worst-case 同號)相對誤差 O(T·2⁻¹⁵);RMS(隨機符號)~√T·2⁻¹⁵。
//!   → int16 為**選用模式**,無法保 f32 路徑的逐位元 gate;以容差 gate 驗收(< 1e-3 相對)。
//!
//! # 與 oracle 的偏差(安全強化,對有限資料逐位元一致)
//! oracle 用 `unsafe { (s*enc).round().to_int_unchecked::<i32>() as i16 }`(無飽和 → 邊界可能
//! round 到 32768 → `as i16` = −32768 符號翻轉,證明軌陷阱①)。本實作改用 Rust **飽和轉型**
//! `(s*enc).round() as i16`(1.45+:超界飽和、NaN→0)→ 對有限且 |s·enc|≤32767 的資料**與 oracle 逐位元相同**
//! (證明軌:abs-max 項經兩次 f32 捨入後 ∈[32767±0.004] → round 恆得 32767,不越界),同時消除 UB 與符號翻轉。
//! 無號保留 oracle 的 `trunc(·+0.49999997)` 語義(陷阱②:**不得改成 round()**;0.49999997 = f32 中 0.5 的前驅
//! 0.5−2⁻²⁵,保證 0.5 邊界向下捨入不 overflow);本實作以 `(s*enc + 0.49999997) as u16`(非負 → 飽和截斷)達成。

/// `i16::MAX` 的 f32 形式(有號編碼器分母)。
pub const I16_MAX_F: f32 = i16::MAX as f32; // 32767.0
/// `u16::MAX` 的 f32 形式(無號編碼器分母)。
pub const U16_MAX_F: f32 = u16::MAX as f32; // 65535.0
/// oracle 無號截斷常數(= f32 中 0.5 的前驅,0.5 − 2⁻²⁵)。📌 utility.rs:223。
pub const UNSIGNED_ROUND_BIAS: f32 = 0.49999997;

/// slice 絕對值最大(空 / 全零 → 0.0)。📌 utility.rs:124-140(非-wasm scalar 分支)。
/// 對**有限值**,max 與順序無關 → 與 oracle 8-wide chunked 版逐位元一致。
#[inline]
pub fn slice_absolute_max(slice: &[f32]) -> f32 {
    slice.iter().fold(0.0f32, |a, &x| if a > x.abs() { a } else { x.abs() })
}

/// 非負 slice 最大(空 → 0.0)。📌 utility.rs:187-203。
#[inline]
pub fn slice_nonnegative_max(slice: &[f32]) -> f32 {
    slice.iter().fold(0.0f32, |a, &x| if a > x { a } else { x })
}

/// 把 f32 slice 編碼進 i16 slice,回傳 scale(= 絕對值最大)。📌 utility.rs:207-215。
/// 前置:`dst.len() == slice.len()`。
///
/// 注意(壓縮路徑相對 f32 的已知偏差):小負遺憾 `|r| < scale/32767` 量化後 i16=0,
/// 在 DCFR+ 遺憾更新的符號分派處會被當「≥0」走 α(而非 β)係數,最大額外偏差 ≤ (α−β)·scale/32767。
/// 屬 int16 量化噪聲的一部分(已涵蓋於模組誤差界),非結構錯誤。
#[inline]
pub fn encode_signed_slice(dst: &mut [i16], slice: &[f32]) -> f32 {
    debug_assert_eq!(dst.len(), slice.len(), "encode_signed_slice: dst/slice 長度須相等");
    let scale = slice_absolute_max(slice);
    let scale_nonzero = if scale == 0.0 { 1.0 } else { scale };
    let encoder = I16_MAX_F / scale_nonzero;
    for (d, &s) in dst.iter_mut().zip(slice) {
        *d = (s * encoder).round() as i16; // 飽和轉型:對 |s·enc|≤32767 與 oracle 逐位元同
    }
    scale
}

/// 把 f32 slice(**非負**)編碼進 u16 slice,回傳 scale(= 非負最大)。📌 utility.rs:219-228。
/// 前置:`dst.len() == slice.len()`、`slice[i] ≥ 0`。
#[inline]
pub fn encode_unsigned_slice(dst: &mut [u16], slice: &[f32]) -> f32 {
    debug_assert_eq!(dst.len(), slice.len(), "encode_unsigned_slice: dst/slice 長度須相等");
    let scale = slice_nonnegative_max(slice);
    let scale_nonzero = if scale == 0.0 { 1.0 } else { scale };
    let encoder = U16_MAX_F / scale_nonzero;
    for (d, &s) in dst.iter_mut().zip(slice) {
        // 截斷 + 0.49999997(非 round();見模組註解陷阱②)。非負 → `as u16` 飽和截斷。
        *d = (s * encoder + UNSIGNED_ROUND_BIAS) as u16;
    }
    scale
}

/// i16 → f32 解碼寫入 `dst`(`dst[i] = src[i] · scale/32767`)。scale=0 → 全 0(不除零)。
#[inline]
pub fn decode_signed_into(dst: &mut [f32], src: &[i16], scale: f32) {
    let decoder = scale / I16_MAX_F; // 乘法式:scale=0 → 0(陷阱④:不得寫成除法)
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = s as f32 * decoder;
    }
}

/// u16 → f32 解碼寫入 `dst`(`dst[i] = src[i] · scale/65535`)。
#[inline]
pub fn decode_unsigned_into(dst: &mut [f32], src: &[u16], scale: f32) {
    let decoder = scale / U16_MAX_F;
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = s as f32 * decoder;
    }
}

/// i16 → 新 `Vec<f32>`(便利版;熱路徑用 `_into`)。
#[inline]
pub fn decode_signed_vec(src: &[i16], scale: f32) -> Vec<f32> {
    let decoder = scale / I16_MAX_F;
    src.iter().map(|&s| s as f32 * decoder).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_err_signed(scale: f32) -> f32 {
        // 證明軌確立:有號往返 ≤ scale/65534(加 f32 算術 ~0.78% 餘量)。
        scale / 65534.0 * 1.05
    }

    #[test]
    fn signed_round_trip_within_bound() {
        let vals: Vec<f32> = vec![0.0, 1.0, -1.0, 0.5, -0.3333, 123.4, -0.0001, 99.999, -50.0];
        let mut enc = vec![0i16; vals.len()];
        let scale = encode_signed_slice(&mut enc, &vals);
        assert!((scale - 123.4).abs() < 1e-3, "scale = abs max, got {scale}");
        let mut dec = vec![0.0f32; vals.len()];
        decode_signed_into(&mut dec, &enc, scale);
        let bound = max_err_signed(scale);
        for (i, (&v, &d)) in vals.iter().zip(&dec).enumerate() {
            assert!((v - d).abs() <= bound, "idx{i}: |{v}-{d}| > {bound}");
        }
    }

    #[test]
    fn unsigned_round_trip_within_bound() {
        let vals: Vec<f32> = vec![0.0, 1.0, 0.5, 0.3333, 123.4, 0.0001, 99.999, 50.0];
        let mut enc = vec![0u16; vals.len()];
        let scale = encode_unsigned_slice(&mut enc, &vals);
        assert!((scale - 123.4).abs() < 1e-3);
        let mut dec = vec![0.0f32; vals.len()];
        decode_unsigned_into(&mut dec, &enc, scale);
        let bound = scale / 131070.0 * 1.05;
        for (i, (&v, &d)) in vals.iter().zip(&dec).enumerate() {
            assert!((v - d).abs() <= bound, "idx{i}: |{v}-{d}| > {bound}");
        }
    }

    #[test]
    fn all_zero_gives_zero_scale_and_zero_decode() {
        let vals = vec![0.0f32; 5];
        let mut es = vec![0i16; 5];
        let s = encode_signed_slice(&mut es, &vals);
        assert_eq!(s, 0.0);
        assert!(es.iter().all(|&x| x == 0));
        let mut ds = vec![9.9f32; 5];
        decode_signed_into(&mut ds, &es, s); // scale=0 → 不除零、全 0
        assert!(ds.iter().all(|&x| x == 0.0), "scale=0 decode 應全 0(無 NaN)");

        let mut eu = vec![7u16; 5];
        let su = encode_unsigned_slice(&mut eu, &vals);
        assert_eq!(su, 0.0);
        assert!(eu.iter().all(|&x| x == 0));
    }

    #[test]
    fn max_entry_encodes_to_full_scale_no_overflow() {
        // 陷阱①:abs-max 項必須 round 到 ±32767,不可越界翻轉成 −32768。
        let vals = vec![-7.5f32, 3.2, 7.5, -2.0]; // abs max = 7.5(兩個 ±7.5)
        let mut es = vec![0i16; vals.len()];
        let s = encode_signed_slice(&mut es, &vals);
        assert_eq!(s, 7.5);
        assert_eq!(es[0], -32767, "−abs-max → −32767");
        assert_eq!(es[2], 32767, "+abs-max → +32767");
        assert!(es.iter().all(|&x| x != i16::MIN), "不得出現 −32768(符號翻轉)");

        // 無號 max 項 → 65535,不 overflow 成 0(陷阱②)。
        let uv = vec![7.5f32, 0.0, 3.2];
        let mut eu = vec![0u16; uv.len()];
        let su = encode_unsigned_slice(&mut eu, &uv);
        assert_eq!(su, 7.5);
        assert_eq!(eu[0], 65535, "max → 65535,不得 overflow 成 0");
    }

    #[test]
    fn unsigned_bias_max_no_overflow() {
        // 0.49999997 的關鍵保護:max 項(=scale)enc 後恰 65535、**不** overflow 成 0(陷阱②)。
        let uv = vec![1.0f32, 0.5, 0.25];
        let mut eu = vec![0u16; uv.len()];
        let su = encode_unsigned_slice(&mut eu, &uv);
        assert_eq!(su, 1.0);
        assert_eq!(eu[0], 65535, "max → 65535,不 overflow");
        // 0.5·65535 + 0.49999997 = 32767.99999997,因 32768 附近 f32 ulp≈0.0039 → 捨入 32768.0 → 截斷 32768。
        // 與 oracle 同樣 f32 算術 → 逐位元相同(1-LSB 量化差,非錯誤)。
        assert_eq!(eu[1], 32768, "0.5·scale(f32 捨入近 32768)");
    }
}
