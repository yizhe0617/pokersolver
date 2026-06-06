// storage.rs — per-node 儲存模型說明文件模組
//
// 本模組不含可執行程式碼,僅以文件與常數說明 slab-cfr 採用的儲存模型。
//
// # 採用模型:per-node Vec<f32>(deviation from oracle)
//
// oracle `PostFlopGame` 以**全域** `storage1/storage2: Vec<u8>` + `*mut u8` raw pointer 管理
// 策略/遺憾/反事實值;每個 `PostFlopNode` 存的是進入全域 Vec 的裸指標 + 元素數。
//
// slab-cfr 採「每節點自有 Vec<f32>」方案:
//   - `SlabNode.strategy: Vec<f32>` 大小 = `num_actions * num_private_hands(player)`
//   - `SlabNode.regrets: Vec<f32>` 同上
//   - `SlabNode.cfvalues: Vec<f32>` 同上(視節點類型)
//   - `GameNode::strategy_mut()` = `&mut self.strategy`(直接切片,零 raw pointer)
//
// # 優點
// - 零 unsafe、零 RefCell、零全域別名
// - 借用模型安全:solver 遍歷 `&mut node_arena[i]` 不持跨節點 `&mut`
// - 結構清晰:記憶體生命週期 = 節點生命週期
//
// # 與 oracle 的差異(deviation 錨點:M1.md C1)
// oracle:全域 storage Vec<u8> + offset(R5-H2 / R7-RUST-2 標記的問題來源)
// slab-cfr:per-node Vec<f32>(此即任務書「★ 關鍵:儲存與借用模型」指定方案)
//
// # int16 壓縮(Phase D — 已實作,選用模式)
// `SlabNode` 加 `strategy_c: CompCell<u16>` / `regrets_c: CompCell<i16>` / `cfvalues_c: CompCell<i16>`
// (`CompCell<T>` = `UnsafeCell<Vec<T>>` + `UnsafeCell<f32> scale`,block-FP per-node scale)。
// `SlabGame.compression_enabled`(預設 false)+ `set_compression(bool)` 切換;allocate_memory 依旗標
// 配 f32 或壓縮陣列。encode/decode kernel 見 `compress.rs`(near-verbatim port from oracle utility.rs)。
// **效果(measured)**:記憶體**砍半**(讓 4-size 大樹塞得下的硬前提);速度 **~−17%**(encode/decode
// 逐迭代開銷 > 頻寬節省,且終端 inclusion-exclusion 不碰壓縮陣列)→ **容量模式,非加速**。
// 有量化噪聲地板(高 T 時 exploitability 不再趨近 f32,但遠低於實用門檻)。f32 為預設高精度路徑(逐位元 gate)。
//
// # X3 平行化前置
// solver 熱路徑已透過 `arena index + &mut node_arena[idx]` 存取,
// 不持多個跨節點 `&mut SlabNode`;
// X3 rayon 化只需 `par_iter_mut()` 或 `rayon::scope` 切分 arena slice 即可,不必改 trait。

/// per-node Vec<f32> 儲存模型版本標記。
#[allow(dead_code)]
pub const STORAGE_MODEL: &str = "per-node-vec-f32-v1";
