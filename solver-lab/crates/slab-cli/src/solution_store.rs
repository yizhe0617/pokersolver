//! 解庫(lib-build)方案儲存 —— 把「解好的 spot」序列化成 compact 二進位、可重載查表。
//!
//! 🔒 隔離鐵律:只依賴 `slab-*`。**v1 = 序列化基元 + 批次驅動**(列舉/canonical-flop 為其上後續層)。
//!
//! ## 格式(自有,無脆弱 dep —— bincode 2.x 於本 repo 已知破壞)
//! ```text
//! [magic "SLABSOL1" 8B][u32 LE json_len][json(SpotConfig) bytes][u32 LE blob_len][blob: blob_len × f32 LE]
//! ```
//! - **header = SpotConfig**(JSON;重載時 `build_game` 由它**決定性重建樹** → 不需存樹結構)。
//! - **blob = `SlabGame::strategy_blob()`**(全決策節點正規化平均策略 flat,= 該 spot GTO 解)。
//! 重載 = `build_game(spot)`(非壓縮)+ `load_strategy_blob(blob)` → 可直接 navigate/strategy/values。
//!
//! ## 求解迭代(校準)
//! 收斂曲線(`lib_flop_bunching_convergence_curve`)實測:100 迭代達 0.36% pot、200 達 0.10%(高品質)
//! → 建庫用**校準固定迭代 ~200**(非舊 500-1000)= 免費 2.5-10× build 加速。`SpotConfig.iterations`/
//! `target_exploitability` 透傳 `game.solve`(CPU 端已支援 target 早停;GPU 批次驅動延後)。

use crate::protocol::{build_game, SpotConfig};
use slab_cfr::SlabGame;

const MAGIC: &[u8; 8] = b"SLABSOL1"; // f32 raw 累積策略(逐位元重現)
const MAGIC_I16: &[u8; 8] = b"SLABSOI1"; // int16 正規化機率定點(blob 減半;量化容差 ~1e-4)
/// int16 定點滿刻度:機率 p ∈ [0,1] → `round(p·32767)`(i16 正半;查表端再正規化還原)。
const I16_FULLSCALE: f32 = 32767.0;

/// 解一個 spot(CPU `game.solve`,校準迭代由 `spot.iterations`/`target_exploitability` 決定)→
/// 回 `(exploitability, strategy_blob)`。blob = 該 spot 的 GTO 解(查表/序列化用)。
pub fn solve_spot(spot: &SpotConfig) -> Result<(f32, Vec<f32>), String> {
    let mut game = build_game(spot)?;
    let expl = game.solve(spot.iterations, spot.target_exploitability);
    Ok((expl, game.strategy_blob()))
}

/// 序列化:`SpotConfig`(JSON header)+ `blob`(f32 LE)→ 自描述二進位。
pub fn serialize_solution(spot: &SpotConfig, blob: &[f32]) -> Result<Vec<u8>, String> {
    let json = serde_json::to_vec(spot).map_err(|e| format!("spot 序列化: {e}"))?;
    let mut out = Vec::with_capacity(8 + 4 + json.len() + 4 + blob.len() * 4);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(&json);
    out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
    for &v in blob {
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

/// **int16 壓縮序列化**:`SpotConfig`(JSON header)+ `normalized_blob`(per-hand 機率 ∈ [0,1],
/// `SlabGame::normalized_strategy_blob()` 佈局)量化為 i16 定點(`round(p·32767)`)。blob 部分**減半**
/// (i16 vs f32)。查表端 [`deserialize_solution`] 反量化為 `q as f32`,經 [`load_solution_game`] 注回 + 讀取端
/// 再正規化 → 還原機率(量化容差 ~1e-4)。magic = `SLABSOI1`。
pub fn serialize_solution_i16(spot: &SpotConfig, normalized_blob: &[f32]) -> Result<Vec<u8>, String> {
    let json = serde_json::to_vec(spot).map_err(|e| format!("spot 序列化: {e}"))?;
    let mut out = Vec::with_capacity(8 + 4 + json.len() + 4 + normalized_blob.len() * 2);
    out.extend_from_slice(MAGIC_I16);
    out.extend_from_slice(&(json.len() as u32).to_le_bytes());
    out.extend_from_slice(&json);
    out.extend_from_slice(&(normalized_blob.len() as u32).to_le_bytes());
    for &p in normalized_blob {
        // p ∈ [0,1](正規化機率);clamp 防 FP 微溢 → i16 正半。
        let q = (p.clamp(0.0, 1.0) * I16_FULLSCALE).round() as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    Ok(out)
}

/// 把 raw 累積策略 blob(CPU/GPU 皆可,[`SlabGame::strategy_blob`] 佈局)轉成**正規化機率 blob**
/// (int16 壓縮存入用):非壓縮重建 game → 注回 raw → `normalized_strategy_blob`。後端無關。
pub fn normalize_blob_for_spot(spot: &SpotConfig, raw_blob: &[f32]) -> Result<Vec<f32>, String> {
    let mut s = spot.clone();
    s.compression = false;
    let mut game = build_game(&s)?;
    game.load_strategy_blob(raw_blob);
    Ok(game.normalized_strategy_blob())
}

/// 檢查方案檔位元組是否為 int16 格式(`SLABSOI1`);false = f32(`SLABSOL1`)或非方案檔。
/// 續解(resume)用:既有檔格式須與本次請求(`--i16`)相符,否則重解覆寫(避免同庫混格式)。
pub fn is_i16_format(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && &bytes[0..8] == MAGIC_I16
}

/// 反序列化:回 `(SpotConfig, blob)`。magic 自描述格式:`SLABSOL1`(f32 raw 累積)或 `SLABSOI1`
/// (int16 正規化定點 → 反量化為 `q as f32`)。兩者皆可直接餵 [`load_solution_game`](注回後讀取端正規化)。
pub fn deserialize_solution(bytes: &[u8]) -> Result<(SpotConfig, Vec<f32>), String> {
    let rd_u32 = |b: &[u8], at: usize| -> Result<usize, String> {
        let s = b.get(at..at + 4).ok_or("檔案截斷(u32)")?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
    };
    if bytes.len() < 8 {
        return Err("檔案截斷(magic)".into());
    }
    let is_i16 = &bytes[0..8] == MAGIC_I16;
    if &bytes[0..8] != MAGIC && !is_i16 {
        return Err("magic 不符(非 SLABSOL1 / SLABSOI1 方案檔)".into());
    }
    let json_len = rd_u32(bytes, 8)?;
    let json_end = 12 + json_len;
    let json = bytes.get(12..json_end).ok_or("檔案截斷(header)")?;
    let spot: SpotConfig = serde_json::from_slice(json).map_err(|e| format!("spot 反序列化: {e}"))?;
    let blob_len = rd_u32(bytes, json_end)?;
    let blob_start = json_end + 4;
    let elem = if is_i16 { 2 } else { 4 };
    let blob_bytes = bytes
        .get(blob_start..blob_start + blob_len * elem)
        .ok_or("檔案截斷(blob)")?;
    let blob: Vec<f32> = if is_i16 {
        // i16 定點反量化:回 `q as f32`(整數計數;load 後正規化除以 per-hand 總和 ≈ 32767 → 機率)。
        blob_bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32)
            .collect()
    } else {
        blob_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    Ok((spot, blob))
}

/// 查表:由方案檔重建可導覽的解 game(**非壓縮**重建 + 注入策略)。注後 `back_to_root`/`navigate`/
/// `strategy`/`expected_values` 直接重現原解 —— 樹由 `SpotConfig` 決定性重建,blob 注回節點策略。
pub fn load_solution_game(spot: &SpotConfig, blob: &[f32]) -> Result<SlabGame, String> {
    // 查表 game 須非壓縮(load_strategy_blob 注入 f32);clone spot 關 compression 重建。
    let mut s = spot.clone();
    s.compression = false;
    let mut game = build_game(&s)?;
    game.load_strategy_blob(blob);
    Ok(game)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 小 spot 解 → strategy_blob → 序列化 → 反序列化 → 重建+注入 → **策略 blob 逐位元相同、game value 重現**。
    /// CPU 解(無 GPU)→ 快、CI 可跑。證序列化往返保真 + 重建查表正確。
    #[test]
    fn solution_store_roundtrip_reproduces_solve() {
        // river-initial 小 spot(快)。
        let json = r#"{
            "oop_range":"AhKh,QsQd,7c6c,5h4h",
            "ip_range":"AsAd,KsKd,JhTh,9c8c",
            "flop":"Td9d6h","turn":"Qc","river":"2s",
            "pot":60,"stack":100,
            "bet_sizes":"50%, a","raise_sizes":"2.5x, a",
            "initial_state":"river","iterations":200,"target_exploitability":0.0
        }"#;
        let spot: SpotConfig = serde_json::from_str(json).expect("parse spot");
        let (expl, blob) = solve_spot(&spot).expect("solve");
        assert!(!blob.is_empty(), "blob 非空");
        assert!(expl < 5.0, "river 小 spot 200 迭代應收斂,expl={expl}");

        // 序列化往返。
        let bytes = serialize_solution(&spot, &blob).expect("serialize");
        let (spot2, blob2) = deserialize_solution(&bytes).expect("deserialize");
        assert_eq!(blob2.len(), blob.len(), "blob 長度往返一致");
        let diff = blob.iter().zip(&blob2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(diff, 0, "blob 序列化往返**逐位元相同**(diff={diff})");
        assert_eq!(spot2.flop, spot.flop, "spot header 往返(flop)");
        assert_eq!(spot2.pot, spot.pot, "spot header 往返(pot)");

        // 重建查表 game → 重現原解(root 平均策略 + game value 逐位元相同)。
        let mut orig = build_game(&spot).expect("build orig");
        let _ = orig.solve(spot.iterations, spot.target_exploitability);
        orig.back_to_root();
        let orig_root = orig.root_average_strategy();
        let orig_ev = orig.current_ev();

        let mut looked = load_solution_game(&spot2, &blob2).expect("load");
        looked.back_to_root();
        let look_root = looked.root_average_strategy();
        let look_ev = looked.current_ev();

        assert_eq!(look_root.len(), orig_root.len(), "root 策略長度一致");
        let rdiff = orig_root.iter().zip(&look_root).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        assert_eq!(rdiff, 0, "查表 root 平均策略應與原解**逐位元相同**(diff={rdiff})");
        assert!((orig_ev[0] - look_ev[0]).abs() < 1e-3, "查表 game value 重現:orig={} look={}", orig_ev[0], look_ev[0]);
        println!(
            "solution_store 往返:blob={} 元素、檔 {} bytes、expl={expl:.4}、EV=[{:.4},{:.4}] → 重建查表逐位元重現",
            blob.len(), bytes.len(), orig_ev[0], orig_ev[1]
        );
    }

    /// **int16 壓縮往返**:同 spot 之 f32(raw)與 i16(正規化定點)兩格式 → 載回 →
    /// (1) i16 檔 blob 部分 ≈ f32 一半;(2) i16 查表 root 平均策略 / game value 與 f32 在量化容差內;
    /// (3) i16 還原策略為合法分布(per-hand 和 ≈ 1)。
    #[test]
    fn solution_store_i16_roundtrip_within_tolerance() {
        let json = r#"{
            "oop_range":"AhKh,QsQd,7c6c,5h4h","ip_range":"AsAd,KsKd,JhTh,9c8c",
            "flop":"Td9d6h","turn":"Qc","river":"2s","pot":60,"stack":100,
            "bet_sizes":"50%, a","raise_sizes":"2.5x, a",
            "initial_state":"river","iterations":300,"target_exploitability":0.0
        }"#;
        let spot: SpotConfig = serde_json::from_str(json).expect("parse spot");
        let (_expl, raw_blob) = solve_spot(&spot).expect("solve");

        // f32 參照:重建查表 game。
        let f32_bytes = serialize_solution(&spot, &raw_blob).expect("ser f32");
        let (sf, bf) = deserialize_solution(&f32_bytes).expect("de f32");
        let mut g_f32 = load_solution_game(&sf, &bf).expect("load f32");
        g_f32.back_to_root();
        let root_f32 = g_f32.root_average_strategy();
        let ev_f32 = g_f32.current_ev();

        // i16 路徑:raw → 正規化 → i16 序列化 → 反序列化 → 載回。
        let normalized = normalize_blob_for_spot(&spot, &raw_blob).expect("normalize");
        let i16_bytes = serialize_solution_i16(&spot, &normalized).expect("ser i16");
        let (si, bi) = deserialize_solution(&i16_bytes).expect("de i16");
        let mut g_i16 = load_solution_game(&si, &bi).expect("load i16");
        g_i16.back_to_root();
        let root_i16 = g_i16.root_average_strategy();
        let ev_i16 = g_i16.current_ev();

        // (1) i16 檔顯著小於 f32(blob 部分減半;header 相同)。
        assert!(
            i16_bytes.len() < f32_bytes.len(),
            "i16 檔須小於 f32:i16={} f32={}",
            i16_bytes.len(), f32_bytes.len()
        );
        let blob_f32 = raw_blob.len() * 4;
        let blob_i16 = normalized.len() * 2;
        assert_eq!(blob_i16 * 2, blob_f32, "blob i16 部分須恰為 f32 一半");

        // (2) root 平均策略 / game value 在量化容差內。
        assert_eq!(root_i16.len(), root_f32.len(), "root 策略長度一致");
        let mut maxdiff = 0.0f32;
        for (a, b) in root_f32.iter().zip(&root_i16) {
            maxdiff = maxdiff.max((a - b).abs());
        }
        assert!(maxdiff < 2e-3, "i16 root 策略須在量化容差內,maxdiff={maxdiff}");
        assert!((ev_f32[0] - ev_i16[0]).abs() < 5e-2, "i16 game value 量化容差內:f32={} i16={}", ev_f32[0], ev_i16[0]);

        // (3) i16 還原 root 策略為合法分布(per-hand 動作和 ≈ 1)。
        let num_actions = {
            let mut g = build_game(&spot).unwrap();
            g.back_to_root();
            g.available_actions().len()
        };
        let nh = root_i16.len() / num_actions;
        for h in 0..nh {
            let s: f32 = (0..num_actions).map(|a| root_i16[a * nh + h]).sum();
            assert!((s - 1.0).abs() < 1e-3, "i16 還原 hand {h} 動作和須 ≈ 1,got {s}");
        }
        println!(
            "int16 壓縮往返:blob={} 元素 | f32 檔 {} B → i16 檔 {} B(blob {}→{} B,減半)| root maxdiff={maxdiff:.2e} | EV f32={:.4} i16={:.4}",
            raw_blob.len(), f32_bytes.len(), i16_bytes.len(), blob_f32, blob_i16, ev_f32[0], ev_i16[0]
        );
    }
}
