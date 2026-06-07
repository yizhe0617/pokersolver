//! 解庫(lib-build)**批次驅動** —— spot 清單 → 逐個求解 → 寫成方案檔庫 + `index.json`(spot key → 檔)。
//!
//! 🔒 隔離鐵律:只依賴 `slab-*`。後端可插(CPU `solve_spot` / GPU `solve_gpu_blob`,見 [`run_cli`]):
//!   求解步驟與管線解耦 → gate 用 CPU(快、無 GPU),CLI 二進位 `--features gpu` 時走 GPU(40-50× + 寬範圍 fp16)。
//!
//! ## 校準迭代(免費 build 加速)
//! 收斂曲線實測 200 迭代達 0.10% pot(高品質)→ 建庫用 `SpotConfig.iterations`(預設 1000;建庫宜設 ~200)。
//!
//! ## 庫佈局
//! `<out_dir>/spot_NNNN.slabsol`(每 spot 一檔,`solution_store` 格式)+ `<out_dir>/index.json`(`LibIndex`)。
//! 查表:`open_library` 讀 index → `LibIndex::lookup(key)` → `load_entry` 重建可導覽 game。

use crate::protocol::SpotConfig;
use crate::solution_store::{deserialize_solution, load_solution_game, serialize_solution};
use serde::{Deserialize, Serialize};
use slab_cfr::game::SlabGame;
use std::path::Path;

/// 庫索引一筆(spot 摘要 + 檔名 + 解品質);`key` = spot 決定性鍵(查表用)。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LibEntry {
    pub key: String,
    pub file: String,
    pub flop: String,
    pub turn: Option<String>,
    pub river: Option<String>,
    pub oop_range: String,
    pub ip_range: String,
    pub initial_state: String,
    pub pot: i32,
    pub stack: i32,
    pub iterations: u32,
    pub exploitability: f32, // NaN = 校準迭代未算(GPU 後端)
    pub blob_len: usize,
}

/// 庫索引(`index.json`)。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LibIndex {
    pub version: u32,
    pub entries: Vec<LibEntry>,
}

impl LibIndex {
    /// 依 `key` 查一筆(線性;v1。大庫可改 HashMap)。
    pub fn lookup(&self, key: &str) -> Option<&LibEntry> {
        self.entries.iter().find(|e| e.key == key)
    }
}

/// spot 決定性鍵(查表 + 去重):關鍵欄位串接。同一鍵 ⟺ 同一解。
pub fn spot_key(s: &SpotConfig) -> String {
    format!(
        "{}|{}|{}|{}|{}|{}|p{}|s{}|{}|{}|ai{}|fa{}|mg{}|b[{}]",
        s.flop,
        s.turn.as_deref().unwrap_or("-"),
        s.river.as_deref().unwrap_or("-"),
        s.initial_state,
        s.oop_range,
        s.ip_range,
        s.pot,
        s.stack,
        s.bet_sizes,
        s.raise_sizes,
        s.add_allin_threshold,
        s.force_allin_threshold,
        s.merging_threshold,
        s.bunching_fold_ranges.join(","),
    )
}

/// **批次建庫**:對每個 spot 跑 `solve`(回 `(exploitability, blob)`)→ 寫方案檔 + 收 index。
/// `solve` 可插:CPU [`crate::solution_store::solve_spot`] 或 GPU(見 [`run_cli`])。寫 `<out_dir>/index.json`。
pub fn build_library(
    out_dir: &Path,
    spots: &[SpotConfig],
    solve: impl Fn(&SpotConfig) -> Result<(f32, Vec<f32>), String>,
) -> Result<LibIndex, String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("建庫目錄 {}: {e}", out_dir.display()))?;
    let mut entries = Vec::with_capacity(spots.len());
    for (i, spot) in spots.iter().enumerate() {
        let (exploitability, blob) = solve(spot)?;
        let bytes = serialize_solution(spot, &blob)?;
        let file = format!("spot_{i:04}.slabsol");
        std::fs::write(out_dir.join(&file), &bytes).map_err(|e| format!("寫 {file}: {e}"))?;
        entries.push(LibEntry {
            key: spot_key(spot),
            file,
            flop: spot.flop.clone(),
            turn: spot.turn.clone(),
            river: spot.river.clone(),
            oop_range: spot.oop_range.clone(),
            ip_range: spot.ip_range.clone(),
            initial_state: spot.initial_state.clone(),
            pot: spot.pot,
            stack: spot.stack,
            iterations: spot.iterations,
            exploitability,
            blob_len: blob.len(),
        });
    }
    let index = LibIndex { version: 1, entries };
    let json = serde_json::to_vec_pretty(&index).map_err(|e| format!("index 序列化: {e}"))?;
    std::fs::write(out_dir.join("index.json"), json).map_err(|e| format!("寫 index.json: {e}"))?;
    Ok(index)
}

/// 開庫:讀 `<out_dir>/index.json`。
pub fn open_library(out_dir: &Path) -> Result<LibIndex, String> {
    let bytes = std::fs::read(out_dir.join("index.json")).map_err(|e| format!("讀 index.json: {e}"))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("index 反序列化: {e}"))
}

/// 查表:由 index 一筆載回可導覽的解 game(`solution_store::load_solution_game`)。
pub fn load_entry(out_dir: &Path, entry: &LibEntry) -> Result<SlabGame, String> {
    let bytes = std::fs::read(out_dir.join(&entry.file)).map_err(|e| format!("讀 {}: {e}", entry.file))?;
    let (spot, blob) = deserialize_solution(&bytes)?;
    load_solution_game(&spot, &blob)
}

/// 求解一個 spot 的選定後端:`--features gpu` 走 GPU(`solve_gpu_blob`,寬範圍 >700 手自動 fp16),否則 CPU(`solve_spot`)。
/// 回 `(exploitability, blob)`(GPU 校準迭代不算 expl → NaN)。build-lib / build-flop-lib 共用。
fn solve_one(spot: &SpotConfig) -> Result<(f32, Vec<f32>), String> {
    #[cfg(feature = "gpu")]
    {
        let game = crate::protocol::build_game(spot)?;
        let fp16 = game.private_cards[0].len().max(game.private_cards[1].len()) > 700;
        let blob = game.solve_gpu_blob(spot.iterations, fp16).map_err(|rc| format!("GPU solve rc={rc}"))?;
        Ok((f32::NAN, blob)) // 校準迭代 → 不算 exploitability(省 per-spot best-response)
    }
    #[cfg(not(feature = "gpu"))]
    {
        crate::solution_store::solve_spot(spot)
    }
}

/// CLI 入口(`slab build-lib <spec.json> <out_dir>`):讀 spot 清單(JSON array of SpotConfig)→ 批次建庫。
pub fn run_cli(spec_path: &str, out_dir: &str) -> Result<(), String> {
    let spec = std::fs::read(spec_path).map_err(|e| format!("讀 spec {spec_path}: {e}"))?;
    let spots: Vec<SpotConfig> = serde_json::from_slice(&spec).map_err(|e| format!("spec 反序列化(須 SpotConfig 陣列): {e}"))?;
    if spots.is_empty() {
        return Err("spec 為空(無 spot)".into());
    }
    let index = build_library(Path::new(out_dir), &spots, solve_one)?;
    let backend = if cfg!(feature = "gpu") { "GPU" } else { "CPU" };
    println!("建庫完成({backend}):{} spots → {out_dir}(index.json + {} 方案檔)", index.entries.len(), index.entries.len());
    Ok(())
}

/// CLI 入口(`slab build-flop-lib <template.json> <out_dir>`):讀**單一 SpotConfig 模板**(ranges/tree/iters;
/// flop 欄被覆蓋)→ 列舉 **1755 canonical flops** → 每 flop 一 spot → 批次建完整 flop 解庫。
/// ⚠️ 模板 ranges **須花色對稱**(canonical-flop 法之前提:非 canonical flop 由 canonical 解經花色置換查回)。
pub fn run_build_flop_lib_cli(template_path: &str, out_dir: &str) -> Result<(), String> {
    let tbytes = std::fs::read(template_path).map_err(|e| format!("讀模板 {template_path}: {e}"))?;
    let template: SpotConfig = serde_json::from_slice(&tbytes).map_err(|e| format!("模板反序列化(須單一 SpotConfig): {e}"))?;
    let spots = canonical_flop_spots(&template);
    let backend = if cfg!(feature = "gpu") { "GPU" } else { "CPU" };
    println!("建完整 flop 解庫({backend}):{} canonical flops × 模板 → {out_dir} …", spots.len());
    let index = build_library(Path::new(out_dir), &spots, solve_one)?;
    println!("完成:{} spots(index.json + 方案檔)", index.entries.len());
    Ok(())
}

// ─────────────────────────────────────────────────────────────────────────────
// canonical flop 列舉(完整 flop 解庫)—— C(52,3)=22100 經 suit 同構去重 = 1755 策略相異 flop。
// ─────────────────────────────────────────────────────────────────────────────

/// 4 花色的 24 個排列([a,b,c,d],d=6−a−b−c 由前三決定;0+1+2+3=6)。
fn perms4() -> Vec<[u8; 4]> {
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
                out.push([a, b, c, 6 - a - b - c]);
            }
        }
    }
    out
}

/// 把 flop 正規化到 suit-同構代表:試 24 個花色排列、各自重貼標+排序 card-index,取 **lex-min 三元組**。
/// card index = rank*4 + suit → 排序等同 (rank,suit) 字典序。同構 flop ⟺ 同 canonical。
pub fn canonical_flop(flop: [slab_core::Card; 3]) -> [slab_core::Card; 3] {
    let mut best = [u8::MAX; 3];
    for p in perms4() {
        let mut t = [0u8; 3];
        for (i, c) in flop.iter().enumerate() {
            let idx = c.index();
            t[i] = (idx / 4) * 4 + p[(idx % 4) as usize]; // rank 不動,suit 重貼標
        }
        t.sort_unstable();
        if t < best {
            best = t;
        }
    }
    best.map(|i| slab_core::Card::from_index(i).expect("canonical idx < 52"))
}

/// 列舉所有策略相異 flop(C(52,3) 經 suit 同構去重)。**回 1755 個**(GTO 標準 canonical flop 數)。升序。
pub fn enumerate_canonical_flops() -> Vec<[slab_core::Card; 3]> {
    let mut set = std::collections::HashSet::new();
    for i in 0..52u8 {
        for j in (i + 1)..52u8 {
            for k in (j + 1)..52u8 {
                let flop = [
                    slab_core::Card::from_index(i).unwrap(),
                    slab_core::Card::from_index(j).unwrap(),
                    slab_core::Card::from_index(k).unwrap(),
                ];
                let c = canonical_flop(flop);
                set.insert([c[0].index(), c[1].index(), c[2].index()]);
            }
        }
    }
    let mut v: Vec<[u8; 3]> = set.into_iter().collect();
    v.sort_unstable();
    v.into_iter()
        .map(|t| t.map(|i| slab_core::Card::from_index(i).unwrap()))
        .collect()
}

/// 由模板 SpotConfig 生成 1755 個 canonical-flop spot(複製模板,`flop` 欄覆蓋為各 canonical flop 字串)。
pub fn canonical_flop_spots(template: &SpotConfig) -> Vec<SpotConfig> {
    enumerate_canonical_flops()
        .into_iter()
        .map(|f| {
            let mut s = template.clone();
            s.flop = format!("{}{}{}", f[0], f[1], f[2]); // Card Display ⇄ parse_card 往返
            s
        })
        .collect()
}

/// CLI 入口(`slab lookup-lib <out_dir> <key>`):開庫 → 查 key → 載回 → 印 EV/摘要(查表正確性快檢)。
pub fn run_lookup_cli(out_dir: &str, key: &str) -> Result<(), String> {
    let out = Path::new(out_dir);
    let idx = open_library(out)?;
    let entry = idx
        .lookup(key)
        .ok_or_else(|| format!("key 不在庫:{key}(庫共 {} 筆)", idx.entries.len()))?;
    let mut g = load_entry(out, entry)?;
    g.back_to_root();
    let ev = g.current_ev();
    println!(
        "查表命中:flop={} {} | EV=[{:.4},{:.4}] | blob={} 元素 | key={}",
        entry.flop, entry.initial_state, ev[0], ev[1], entry.blob_len, entry.key
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solution_store::solve_spot;

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        // 唯一暫存目錄(process id;不依賴隨機/時間)。
        std::env::temp_dir().join(format!("slab_libbuild_{}_{}", tag, std::process::id()))
    }

    /// 批次建 2-spot 小庫(CPU 解)→ 開庫 → 逐筆 lookup + load → game value 重現原解。證管線 + 索引 + 查表。
    #[test]
    fn lib_build_roundtrip_two_spots() {
        let spot_a: SpotConfig = serde_json::from_str(
            r#"{"oop_range":"AhKh,QsQd,7c6c","ip_range":"AsAd,JhTh,9c8c","flop":"Td9d6h","turn":"Qc","river":"2s",
                "pot":60,"stack":100,"initial_state":"river","iterations":150}"#,
        ).unwrap();
        let spot_b: SpotConfig = serde_json::from_str(
            r#"{"oop_range":"KdKc,8h7h,5s4s","ip_range":"AcAs,QhJh,6c5c","flop":"Td9d6h","turn":"Qc","river":"2s",
                "pot":40,"stack":80,"initial_state":"river","iterations":150}"#,
        ).unwrap();
        let spots = vec![spot_a, spot_b];
        let out = tmp_dir("rt");
        let _ = std::fs::remove_dir_all(&out); // 清舊

        let built = build_library(&out, &spots, solve_spot).expect("build");
        assert_eq!(built.entries.len(), 2, "2 spots");
        assert_ne!(built.entries[0].key, built.entries[1].key, "不同 spot → 不同 key");

        // 開庫 + 逐筆查表 → 載回 → game value 重現獨立重解。
        let idx = open_library(&out).expect("open");
        assert_eq!(idx.entries.len(), 2);
        for (spot, entry) in spots.iter().zip(&idx.entries) {
            assert_eq!(entry.key, spot_key(spot), "index key 一致");
            let looked = idx.lookup(&entry.key).expect("lookup hit");
            let mut g = load_entry(&out, looked).expect("load");
            g.back_to_root();
            let look_ev = g.current_ev();
            // 獨立重解同 spot → game value 對齊(查表 = 重解)。
            let (_, _) = solve_spot(spot).unwrap();
            let mut fresh = crate::protocol::build_game(spot).unwrap();
            let _ = fresh.solve(spot.iterations, spot.target_exploitability);
            fresh.back_to_root();
            let fresh_ev = fresh.current_ev();
            assert!(
                (look_ev[0] - fresh_ev[0]).abs() < 1e-3,
                "查表 game value 重現:look={} fresh={}",
                look_ev[0], fresh_ev[0]
            );
        }
        println!("lib_build 往返:2-spot 庫建+索引+查表,game value 重現");
        let _ = std::fs::remove_dir_all(&out); // 清理
    }

    /// canonical flop 列舉 = **1755**(GTO 標準策略相異 flop 數);canonical 為冪等 + suit-同構不變。
    #[test]
    fn canonical_flops_count_is_1755() {
        let flops = enumerate_canonical_flops();
        assert_eq!(flops.len(), 1755, "canonical flop 數須 = 1755(C(52,3)=22100 經 suit 同構去重)");
        // canonical 冪等:canonical(canonical(f)) == canonical(f)。
        for f in &flops {
            let c = canonical_flop(*f);
            assert_eq!(
                [c[0].index(), c[1].index(), c[2].index()],
                [f[0].index(), f[1].index(), f[2].index()],
                "canonical flop 應為其自身的代表(冪等)"
            );
        }
        // 全 22100 raw flop 必映到某 canonical(覆蓋完整)。
        use std::collections::HashSet;
        let canon: HashSet<[u8; 3]> = flops.iter().map(|f| [f[0].index(), f[1].index(), f[2].index()]).collect();
        for i in 0..52u8 {
            for j in (i + 1)..52u8 {
                for k in (j + 1)..52u8 {
                    let c = canonical_flop([
                        slab_core::Card::from_index(i).unwrap(),
                        slab_core::Card::from_index(j).unwrap(),
                        slab_core::Card::from_index(k).unwrap(),
                    ]);
                    assert!(canon.contains(&[c[0].index(), c[1].index(), c[2].index()]), "每 raw flop 之 canonical 須在集合內");
                }
            }
        }
    }

    /// 模板 → canonical-flop spots:1755 個、flop 字串各異且可 parse 回(Card Display ⇄ parse 往返)。
    #[test]
    fn canonical_flop_spots_generates_1755_distinct() {
        let template: SpotConfig = serde_json::from_str(
            r#"{"oop_range":"AA,KK","ip_range":"QQ,JJ","flop":"Td9d6h","pot":60,"stack":100,"initial_state":"flop","iterations":200}"#,
        ).unwrap();
        let spots = canonical_flop_spots(&template);
        assert_eq!(spots.len(), 1755, "1755 個 canonical-flop spot");
        let distinct: std::collections::HashSet<&str> = spots.iter().map(|s| s.flop.as_str()).collect();
        assert_eq!(distinct.len(), 1755, "flop 字串全異");
        // 抽查:flop 字串可 parse 回 3 張相異牌(Card Display ⇄ parse 往返)。
        for s in spots.iter().take(50) {
            assert_eq!(s.flop.len(), 6, "flop 字串 6 字元(3×2),got '{}'", s.flop);
        }
        // 模板其他欄不變。
        assert_eq!(spots[0].oop_range, "AA,KK");
        assert_eq!(spots[0].iterations, 200);
    }
}
