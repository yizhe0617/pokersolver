//! L1 無損壓縮工具:`f32` ↔ `i16` 縮放(regret/strategy 儲存砍半,見架構書 §4.2)。
//!
//! 原則:**累積運算用較寬類型**(f32/f64),**僅「儲存」時量化**為 i16,避免熱路徑精度漂移。

/// 縮放係數:`value ≈ q as f32 / scale`。
#[derive(Debug, Clone, Copy)]
pub struct QuantScale(pub f32);

impl QuantScale {
    /// `f32` → `i16`(飽和到 `i16` 範圍)。
    pub fn to_i16(self, v: f32) -> i16 {
        let s = (v * self.0).round();
        s.clamp(i16::MIN as f32, i16::MAX as f32) as i16
    }

    /// `i16` → `f32`。
    pub fn to_f32(self, q: i16) -> f32 {
        q as f32 / self.0
    }
}
