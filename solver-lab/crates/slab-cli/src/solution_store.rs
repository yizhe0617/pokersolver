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

const MAGIC: &[u8; 8] = b"SLABSOL1";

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

/// 反序列化:回 `(SpotConfig, blob)`。magic/長度不符 → `Err`。
pub fn deserialize_solution(bytes: &[u8]) -> Result<(SpotConfig, Vec<f32>), String> {
    let rd_u32 = |b: &[u8], at: usize| -> Result<usize, String> {
        let s = b.get(at..at + 4).ok_or("檔案截斷(u32)")?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
    };
    if bytes.len() < 8 || &bytes[0..8] != MAGIC {
        return Err("magic 不符(非 SLABSOL1 方案檔)".into());
    }
    let json_len = rd_u32(bytes, 8)?;
    let json_end = 12 + json_len;
    let json = bytes.get(12..json_end).ok_or("檔案截斷(header)")?;
    let spot: SpotConfig = serde_json::from_slice(json).map_err(|e| format!("spot 反序列化: {e}"))?;
    let blob_len = rd_u32(bytes, json_end)?;
    let blob_start = json_end + 4;
    let blob_bytes = bytes.get(blob_start..blob_start + blob_len * 4).ok_or("檔案截斷(blob)")?;
    let blob: Vec<f32> = blob_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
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
}
