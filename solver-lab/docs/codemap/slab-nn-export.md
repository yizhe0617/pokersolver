# slab-nn-export — Tier B CFVnet 訓練資料產線

> 上層導覽:[../../codemap.md](../../codemap.md) | 設計層:[TierB-CFVnet-架構設計.md](../TierB-CFVnet-架構設計.md)(draft-0.5)
> 狀態:🟢 **M-B1**。把**已解子博弈**的 root 轉成 NN 訓練樣本並落盤(純 Rust;CPU `solve` 或 opt-in `gpu` feature `solve_gpu_blob`)+ **rayon 跨 spot 平行生成** + **memmap 串流訓練器**(`python/train_cfvnet.py`)。**1M 訓練集(22GB)→ CFVnet val 相對 RMSE:random-range 0.68 → in-dist 0.107**(資料量瓶頸坐實:random-range 10k 1.0 → 300k 0.85 → 1M 0.68;**改 in-dist range〔接 charts.json 真範圍〕同超參 1M=0.107、6.4× 改善、TB-2 複量 GO**)。
> 🔒 **隔離**:依賴 `slab-core`/`slab-cfr`/`slab-nn`/`slab-tree`;**不在 workspace `default-members`** → bare `cargo build` / `cargo test` 不編此 crate(僅 `-p slab-nn-export` 或 `--workspace`)。

---

## 架構

**職責**:Tier B(DDLS + CFVnet)的離線資料產線 —— 把一個 solved subgame 的 root,轉成一筆 `(X=PBS, Y=雙方 root CFV)` 訓練樣本,並以**自描述 flat 二進位 + JSON manifest** 落盤供 PyTorch/numpy 讀取。**不含** NN 訓練(PyTorch,離線)、不含推論後端(`ort`/ONNX,slab-nn 的後續 feature)、不含多 spot 取樣分佈(= 研究決策,待定)。

**設計要點(對齊設計書 draft-0.5 的兩個 grounding 結論)**:
- **gate C(訓練標籤來源)**:標籤取自子博弈 **root**;`expected_value_per_hand`(`slab-cfr/solver.rs:2038`)回傳的就是 root 的 **raw per-hand CFV**(籌碼、無偏置、E2 oracle 驗到 6 位小數)→ **直接當 Y、無需 de-bias wrapper**。`expected_values_detail`(`:2142`,含 `pot/2+node_amount+bias+reweight`)是 study UI 顯示用,**禁止**當訓練標籤(M2 量綱坑)。
- **索引對齊(private_cards ↔ 1326 canonical)**:`expected_value_per_hand` / `initial_weights` 皆以 **private_cards 順序**(`num_hands`,board 篩過)定址;PBS reach 與 NN 輸出皆為 **1326 canonical 佈局**。以 [`slab_core::combo_index`] 把兩者 scatter 到 1326(board 阻擋的 combo 自然留 0)。
- **Y 正規化用真除法**:`Y = expected_value_per_hand ÷ starting_pot`(非乘倒數)→ 與 go/no-go 的「RMSE ≤ 0.5% pot」逐位元同單位(`scatter_div`)。
- **落盤免 HDF5**:守最小依賴紀律 → 自有 flat LE-f32 `.bin` + serde JSON manifest,避開 `hdf5` crate 的 libhdf5 系統依賴(Windows 痛點);numpy/torch `np.fromfile('<f4').reshape(-1, RECORD_FLOATS)` 即讀。

**資料流**:
```
canonical river spot → SlabGame::new → solve(iters)
   ├─ X: initial_weights/board/pot/stack → scatter→1326 + pbs_features → x[2920]
   └─ Y: expected_value_per_hand(0/1) ÷pot → scatter→1326 → y_oop[1326] / y_ip[1326]
        → append_pair（flat LE-f32, x++y_oop++y_ip = RECORD_FLOATS）→ <prefix>.bin
        → write_manifest_file（Manifest serde JSON）        → <prefix>.json
```

---

## 模塊(`crates/slab-nn-export/src/`)

| 檔案 | 公開 API | 說明 |
|------|---------|------|
| **lib.rs** | `TrainingPair{x,y_oop,y_ip}`、`extract_training_pair(&mut SlabGame)->TrainingPair`、`append_pair<W:Write>`、`Manifest`(serde)+ `Manifest::new`、`write_manifest_file`、`RECORD_FLOATS`;**取樣器**:`SplitMix64`、`sample_range`、`sample_river_game`、`sample_river_game_seeded`(per-index 決定性、rayon 平行用)、`solve_for_export`(CPU `solve` / `gpu` feature `solve_gpu_blob`+`load_strategy_blob`) | 可測試核心。`extract_training_pair`:phase 1 不可變讀 → X(`pbs_features`),phase 2 `&mut` 讀 → Y(`expected_value_per_hand`,`save=false` 不改解狀態);street/board 由 `card_config` 自適應 flop/turn/river。**取樣器(DeepStack 式隨機子博弈)**:`SplitMix64`(自帶 PRNG、無依賴、seed 可重現)+ `sample_range`(隨機 keep_prob+權重)+ `sample_river_game`(隨機 5 牌 board + 2 range,衝突回 None);**spot 分佈=研究槓桿、可調基線**(bet/pot/stack 固定,變異來自 board×range)。含 **9 測試**(維度 / **Y 逐位元==evph÷pot** / X reach 段==scatter initial_weights+質量守恆 / 決定性 / byte 長度+roundtrip / manifest roundtrip / SplitMix 決定性 / 隨機盤可抽可解 / **同 seed 端到端逐位元相同**)。 |
| **main.rs** | `bin: slab-nn-export <out_prefix> [iters] [spots] [seed]` | CLI 驅動。**省略 `spots`** → 單一 canonical **E2 river spot**(flop Td9d6h / turn Qc / river 2c,與 slab-cfr e2_river / oracle gate 同盤)。**`spots`≥1** → **rayon 跨 spot 平行**取樣 `spots` 個 river spot(`seed` 預設 0;分塊 ≤4096 pair 駐記憶體、循序寫保決定性順序;per-index 獨立 seed → 與緒序無關、可重現)。`gpu` feature 時 solve 走 GPU(`solve_for_export`)。寫 `<prefix>.bin`+`<prefix>.json`,印進度/維度/落盤路徑。 |

**常數**:`RECORD_FLOATS = PBS_INPUT_DIM + 2·NUM_COMBOS = 2920 + 2·1326 = 5572`(編譯期 assert 自證)。每筆 `.bin` = `5572 × 4 = 22288` bytes。

### `python/`(訓練骨架,非 Rust;不入 cargo build)
| 檔案 | 說明 |
|------|------|
| **python/train_cfvnet.py** | PyTorch 訓練 + ONNX 匯出**骨架**(讀 `.bin`/`.json` → 訓練 river CFVnet → `<out>.pt`/`.onnx`)。MLP(LayerNorm+GELU);**de-standardization bake 進模型** → ONNX 直接輸出 CFV 尺度(`cfv[:1326]`=Y_oop、`[1326:]`=Y_ip);印**相對 RMSE**(÷標籤 std,訓練進度信號);含可選 `zero_sum_project`(§3.1.4 均勻純量,預設不啟用)。**memmap 串流**(`np.memmap` 惰性映射 + 標準化統計分塊串流 float64 + 每 batch 按需 gather + index split 不複製)→ 支援 **>RAM 資料集**(1M=22GB 不 OOM)。**實跑(RTX 5070 Ti/CUDA 12.8/torch 2.8)**:10k→val 相對 RMSE 1.0(均值預測器)、300k/25ep→0.85、**1M/200ep→0.68(random-range)/0.107(in-dist)**(`data/cfvnet_1m{,_indist}.{pt,onnx}`;ONNX-vs-PyTorch 2e-07,每-epoch ~14s 為 I/O+gather 受限非 GPU 算力 → 加速槓桿:大 batch / pinned-prefetch)。**go/no-go 看 Rust 端 TB-2 exploitability,非此 RMSE**。跑需 `pip install torch numpy onnx onnxruntime`。**cp950 修正(2026-06-17)**:腳本頂強制 `sys.stdout/stderr.reconfigure(utf-8)` —— Windows console 預設 cp950 → 中文輸出亂碼 + 訓練末行 `'«'` print `UnicodeEncodeError` 致 exit 1(模型其實已落地、純 cosmetic;根治後可重跑)。 |

> 變更同步:本檔在 slab-nn-export 公開 API 異動時更新;對應 changelog 見 [README.md](../../README.md)。多 spot 取樣器 + PyTorch 訓練骨架**皆已建**。**go/no-go 裁決(2026-06-16)= exploitability-based(TB-2,非裸 RMSE)**。**剩餘下一步**:① ✅ `train_cfvnet.py` 已實跑(1M→val 相對 RMSE 0.68;`cfvnet_1m.onnx` 已出)、② ✅ `slab-nn` `ort` 推論後端(`inference` feature)已建;③ **§M10 PBS reach 語意定案(range belief vs ÷44 cfreach)→ 完整 `ddls_recursive` 整合(reach 逐層傳播 + DCFR+ 自我遞迴 + 接 net)→ 把 `cfvnet_1m.onnx` 推論接回 river DDLS 量 TB-2 可剝削度的 go/no-go**(主關卡);(資料分佈擴充 pot/stack/bet/turn/flop + 訓練加速槓桿〔大 batch / pinned-prefetch DataLoader〕為平行可調項)。
