# M3 Phase 1 — river-only 全 CFR on GPU 原型(短規格,待審視)

> 來源:設計 workflow `wf_f16a6d0f-210`(map → 3 設計 panel → 逐設計對抗驗證)。
> 選定 = **設計 D2(megakernel / 每手一 thread,全 CFR on GPU)**(對抗分 5/10,套用修正後 7.5/10),
> 嫁接 D1/D3 的修正。**不動已驗證的 CPU 引擎**(留作 oracle/對照);新碼全在 `slab-equity-cuda`。

---

## 0. 目標與(修正後的)go/no-go

**目標**:把 **river-only** 的完整 DCFR+ 迭代迴圈跑在 GPU 上(狀態常駐 GPU、每迭代零 PCIe),對 oracle/CPU 的 E2 river 解一致。

**⚠️ gate 重新定義(對抗 panel 的關鍵結論)**:原訂「GPU 在 river 贏過 rayon CPU」**很可能給出誤導性 no-go** —— river 樹太小(246 手 ≈ 2 warp ≈ 1/70 SM,佔用率 ~0.1%),GPU 算力用不上;WDDM 啟動開銷會主導。**故 Phase 1 gate 改為**:
- **主 gate(go/no-go)= 正確性 + 基建**:GPU 全-CFR 迴圈重現 oracle E2 解(exploitability/EV/頻率在容差內)+ 證明「狀態常駐、每迭代零 PCIe、持久 kernel」可行。**這證明最難的 GPU CFR 機制成立。**
- **速度 = 量測但「解讀」**:用持久 kernel 量 GPU vs rayon CPU。river 是 GPU 最不利場景 → **打平或小輸亦視為 GO**(真正的速度裁決留 Phase 2 的 turn/flop,樹夠大才餵飽 GPU)。只有「持久 kernel 後仍大幅落後」才需在進 Phase 2 前查因。

---

## 1. 架構(D2 + 修正)

- **平行軸**:**一 GPU thread = 一個 hero 私手**,獨立走完整棵 27 節點 river 樹(深度 5,用暫存器堆疊)。每手的 regret-matching/strategy 更新只依賴該手自己的 regrets + 全域(對手聚合)cfreach → **跨手無依賴**(per-hand 獨立,已對 `regret_matching_into` 證實)。
- **唯一跨手 reduction** = 終端的對手 cfreach 聚合(`cfreach_sum` + `cfreach_minus[52]`),每終端每迭代算一次,之後每手 O(1)。
- **SoA GPU 佈局**(一次 `cudaMalloc` slab,常駐):
  - `d_strategy[player][node_rank][action][hand]`、`d_regrets[...]`(f32,row-major,**最後維 = hand** → 不同 thread 寫不同 hand,**天然無 write race**)。E2 約 2×59KB。
  - 靜態表(一次上傳、永不改):strength(sorted+sentinel)、cards、player/opponent indices、same_hand_index、initial_weights。
  - 樹拓樸 `GpuNode[27]` 進 `__constant__`(player_flags/num_actions/amount/children_start/node_rank/is_terminal/terminal_type/terminal_index)。
  - `d_terminal_agg[17][·]` 終端聚合 scratch(每迭代重用)。
  - **cfreach 堆疊以 `[node_id][hand]` 索引(D3 修正)**,不可用 `[depth][hand]`(同深兄弟動作會互相覆蓋)。

## 2. Kernel 切分

| kernel | 做什麼 |
|---|---|
| `cfr_reduce_terminal` | 每終端聚合對手 cfreach(fold 1-pass / showdown 2-pass sorted),寫 `d_terminal_agg`。**用 smem `atomicAdd` 累 `cfreach_minus[52]`**(多手共用同張牌 → 非原子加會靜默算錯,D2/D3 共識)。**用 f64 累加器**(對齊 CPU 的 f64;sm_120 原生支援 f64 atomic;只累加階段用 f64,成本可控)。 |
| `cfr_hero_walk` | 主 CFR kernel。一 thread 一 hero 手,走樹:hero 決策節點→regret-match+更新 strategy/regrets;對手節點→**本地**算對手 sigma(per-hand)×cfreach 下傳;終端→讀 `d_terminal_agg` O(1) 算 CFV。player 0、player 1 兩趟。 |
| `cfr_solve_persistent` | **持久 kernel(關鍵效能修正,非選配)**:單次 launch 內跑 T 迭代:`loop { reduce(p0); walk(p0); reduce(p1); walk(p1) }`,phase 間用 cooperative-groups `grid.sync()`(或裝置層 barrier)。discount params 用裝置端逐迭代算或一次上傳 `d_discount[T]` 表。**8000+ launch → ~1 launch**,消 WDDM 開銷。(若 grid.sync 不可行 → fallback 逐迭代 launch,兩者都量。) |
| `cfr_exploitability_reduce` | best-response 走訪(hero 取 max、對手用平均策略)→ 每手 best-cfv → 加權和 MES。每 ~10 迭代或末尾;D2H 只 2 個 f32。 |

## 3. CPU↔GPU 邊界(零 per-iter PCIe)

- 一次性上傳:靜態表 + 拓樸 ~130KB H2D。
- 每迭代:**0 cudaMemcpy**(discount 3 個 f32 走 kernel 參數 / 裝置端算)。
- **單一 stream、兩玩家趟序列執行**(對抗共識:**嚴禁**多 stream「overlap」—— player1 讀 player0 剛更新的 regrets,分流會 race 出靜默錯解)。
- 末尾一次:D2H `d_strategy` ~60KB 供 CPU 驗證/finalize。

## 4. 必修正的正確性陷阱(實作前定案)

1. **smem `atomicAdd`**(非「predicated add」)累 `cfreach_minus[52]` —— 否則多手共牌靜默算錯。
2. **f64 終端累加器** —— 對齊 CPU f64,使 Layer-1 容差 1e-4 可過(否則 f32 累加偏差 ~3-5e-4 > 1e-4,假失敗)。
3. **單 stream、序列兩趟** —— 不可分流。
4. **cfreach 堆疊 `[node_id][hand]`** —— 不可 `[depth][hand]`。
5. **strategy 讀回 = 原始累積格式**(`cum=cum*gamma+sigma`),非每迭代正規化後的 sigma —— 否則 CPU `compute_exploitability` 會二次正規化算錯。

## 5. 驗證階梯(對 oracle/CPU)

- **L0**:SoA 抽取正確(27/10/17/0 節點、167/246 手、strength sentinel)—— 純 CPU 比對 SlabGame 欄位。
- **L1 單迭代**:GPU 跑 1 迭代 vs CPU `solve_iteration(0)`,`d_regrets`/`d_strategy` 逐元素 |Δ|<1e-4(f64 終端)。證 kernel 邏輯。
- **L2 收斂(主 gate,重用 `e2_oracle_river_cross_validation` 常數)**:GPU 2000 迭代 → 下載 strategy → CPU `compute_exploitability`(= oracle 路徑)。斷言 expl<1.0、EV_OOP≈−7.226583(<1.0)、零和<0.05、root [Check,Bet120,AllIn900] 頻率±2%。
- **速度量測**:GPU(持久)vs rayon CPU 2000 迭代;記錄倍數,**依 §0 解讀**(打平亦 GO)。

## 6. 切分步驟(有序、可逐步測)

> 進度:**✅ S1–S8 全完成(實機 RTX 5070 Ti)**。S7 主 go/no-go = **GO**;S5 持久 kernel機制正確但單 block 版對 river 非速度優化(S8 量得反更慢,結構性=樹太小);S8 速度結論見 §0(river GPU 輸 CPU、如預期、不翻轉 GO)。⬜ 僅剩 S9 文件收尾。
>
> ## 🟢 結果:Phase 1 正確性 go/no-go = **GO**(2026-06-06)
> **S7 `s7_gpu_convergence_matches_oracle`**:GPU 全-CFR 跑 2000 迭代 → 下載累積策略 → 寫回 CPU game → CPU `compute_exploitability`/`current_ev`/`root_average_strategy` 對 **e2 river oracle**:
> - exploitability = **0.003013134**(oracle 0.003013)
> - EV = **[−7.2265816, +7.2265825]**(oracle ∓7.226583,零和)
> - root 頻率 = **[0.69123, 0.30877, 0]**(oracle [0.691226, 0.308774, 0])
>
> **≈6 位小數重現 oracle** → 「狀態常駐 GPU、每迭代零 PCIe、完整 DCFR+ 在 GPU」最難的機制**成立**。
>
> ## ⏱ S8 速度量測 + S5 持久 kernel(2026-06-06,release,同 e2 river、各 2000 迭代)
>
> | 路徑 | 時間 | µs/it | speedup(CPU/GPU) |
> |---|---|---|---|
> | GPU 逐迭代 launch | 297–307 ms | ~150 | **0.21–0.23×** |
> | **GPU 持久 kernel(單 block)** | **1788 ms** | **894** | **0.04×** |
> | rayon CPU 引擎 | 66–69 ms | ~34 | 1× |
>
> **發現 1 — 逐迭代 launch-bound**:8 kernel launch + 1 sync/迭代,150µs/8 ≈ **19 µs/launch**(WDDM 量級)≫ 246-thread 微秒算力 → 印證規格「WDDM launch 開銷會主導」。
> **發現 2 —(反直覺)單 block 持久 kernel 反而慢 6×**:把整解塞進 **1 block = 1 SM(8 warps)** → ①17 終端被序列化(逐迭代版用 17 blocks 平行)②down/up 僅 246 thread、記憶體延遲無法被夠多 warp 隱藏 → 占用率/延遲拖垮,**比 launch 開銷更糟**。**∴「持久 kernel 一定救 river」假設被否證(單 block 版)**。
> **結論(已「查因」)**:**river(246 手≈2 warp)根本太小、無論持久與否都餵不飽 GPU** —— 正是規格 §0 預測。**多 block cooperative-groups grid.sync 持久 kernel 留 Phase 2**(turn/flop 樹夠大才有 SM 可填 + 才需跨 block barrier)。**速度裁決:river GPU 輸 CPU(如預期)→ 依規格 §0 不翻轉正確性 GO**;真正速度裁決留 Phase 2。
> **⚠️ 自我更正**:稍早曾誤把 S7 測試 0.38s 讀成「WDDM 未主導/S5 低價值」=錯(S8 證 WDDM 主導);但隨後「S5 持久=river 速度對策」也被 S8 量測**部分否證**(單 block 持久反更慢)——river 的速度問題是結構性(樹太小),非 launch 開銷單一因素可解。
>
> **S5 狀態**:持久 kernel **機制正確**(`s5_persistent_matches_per_launch` 對逐迭代 <1e-4 過、複用相同 device fn)+ **單次 launch 跑完 N 迭代成立**;但**單 block 版對 river 非速度優化**。保留作 Phase 2 多 block 版的基礎。
>
> **註(S4 完成後的重排)**:S6 的 `run_iteration`/`download` FFI 已於 S4 實作。主 go/no-go(正確性)= GO;S5/S8 為速度,結論見上。

1. ✅ **S1 SoA 抽取**(Rust,no GPU):`extract_gpu_upload_data(&SlabGame)`→ flat `GpuUploadData` + `GpuNode[27]`(by node_id)+ 各表 offset。測:斷言節點/手數、逐元素比對 SlabGame。
2. **S2 GpuSolverState 生命週期**(Rust+CUDA):`init_river_solver`(cudaMalloc slab + H2D + `cudaMemcpyToSymbol` 拓樸)/`free`(Drop→cudaFree)。測:init/free 無 CUDA error。
3. ✅ **S3 `cfr_reduce_terminal`** → 單一終端 per-hand CFV。測(L0/L1):合成 cfreach vs CPU `terminal_fold`/`terminal_showdown_norake`,**player 0/1 × fold/showdown 皆 max|Δ|<1e-4**(實機 RTX 5070 Ti 跑通)。
   **⚠️ 對規格 §2/§4 的刻意偏離(已驗證等價)**:改採「**每 hero 手一 thread、直接 O(N) 去牌分類**」而非 smem f64-atomicAdd 共享 `cfreach_minus[52]` 掃描。理由:CPU 的去牌包含-排除 `reach = cfreach_sum (+ same_hand) − minus[c1] − minus[c2]` **數學恆等於**「Σ_{對手手不含 c1/c2} cfreach」(同手項是對 (c1,c2) 對手的 incl-excl 修正,該手必含 c1 → 去牌跳過即自然抵銷;showdown 同手強度相等 → 兩趟皆排除)。直接法消除 atomic/前綴掃描/哨兵累加的錯誤面,f64 累加器仍對齊 CPU。river 終端 N≤246、17 終端 → O(N²) 可忽略;若 Phase 2(turn/flop 大樹)量測顯示終端 reduce 佔比上升,再回頭評估共享聚合優化。**pitfall #1/#2 因不走共享聚合而不適用**;#3/#4/#5 仍於 S4/S5 生效。
4. ✅ **S4 完整一迭代**(實機 RTX 5070 Ti 跑通)。測:1 迭代 vs CPU `solve_iteration(0)` **strategy+regrets max|Δ|<1e-4**;加強 8 迭代 **max|Δ|≈1.2e-6(近位元同)**。
   **實作(對規格「register-stack 單 thread 走整棵樹」的具體化/修正)**:river-only(**0 chance 節點**)→ 把 CFR 遞迴拆成 **3 個拓樸序 sweep**,每 sweep 一 thread = 一個手欄、拓樸序保證欄內依賴 → 跨 thread 無依賴、**單 sweep 內免 grid.sync**:
   - **down-sweep**(一 thread = 一 opp 手,拓樸序):opp 節點 regret-match σ 乘進 reach 下傳、hero 節點 reach 原樣 → 填 `d_cfreach[node][opp_hand]`(pitfall #4)。
   - **terminal-reduce**(reuse S3 device fn):讀 `d_cfreach` 行 → 寫 `d_cfv` 行(無效 hero 手由 cfv 歸零保持 0)。
   - **up-sweep**(一 thread = 一 hero 手,**反拓樸序**):hero 節點 node CFV=Σσ·child + DCFR+ 累積策略(`cum·γ+σ`)/遺憾(`cum·(α|β)+cfv[a]−nodeCFV`)更新;opp 節點 node CFV=Σ child;單動作節點 passthrough 不更新。
   兩玩家趟 + 各 sweep **單一(預設)stream 序列**(pitfall #3);α/β/γ 由 Rust `DiscountParams`(已驗證 CPU 端)算好傳入,折扣排程不重寫。拓樸序以 host BFS 於 `slab_river_init` 建好上傳(`d_topo`/`d_terminal_ids`)。**chance/同構處理延後 Phase 2**(turn/flop)。pitfall #1/#2 因 S3 採直接法不適用;#5(strategy 讀回原始累積格式)於 S7 驗。
5. ✅ **S5 持久 kernel `rcfr_persistent`(單 block + `__syncthreads`,免 cooperative-groups)**:單次 launch 跑 N 迭代,phase 間 `__syncthreads` barrier,複用相同 _hand/_node device fn。測 `s5_persistent_matches_per_launch`(對逐迭代 <1e-4 過)。**但 S8 量得單 block 版反慢 6×(894µs/it,占用率/序列化終端拖垮)→ 否證「持久救 river」、river 結構性太小;多 block grid.sync 版留 Phase 2**(見 §0)。
6. ✅ **S6 Rust FFI(於 S4 實作)**:`run_iteration(α,β,γ)`/`download_strategy_regrets`(`compute_exploitability` 由下載 strategy 寫回 CPU game 後走 CPU 路徑,見 S7)。測:S4 1 迭代對 CPU `solve_iteration(0)` <1e-4。
7. ✅ **S7 L2 收斂 gate** `s7_gpu_convergence_matches_oracle`:GPU 2000 迭代 → 下載累積策略 → 寫回 CPU game → CPU `compute_exploitability`/`current_ev`/`root_average_strategy` 對 e2 oracle。**主 go/no-go = GO**(expl 0.003013、EV ∓7.22658、root 頻率皆 ≈6 位小數中,見 §0 結果)。**非 ignored、release 0.38s**。
8. ✅ **S8 速度量測** `s8_bench_river_gpu_vs_cpu`(#[ignore]、release):**逐迭代 GPU ~150µs/it(0.21×)、持久單 block ~894µs/it(0.04×)、CPU ~34µs/it**(見 §0 表)。結論:river 太小、GPU 兩版皆輸 CPU(如預期)→ 不翻轉 GO,速度裁決留 Phase 2。
9. **S9 文件同步**:changelog/codemap/`docs/codemap/slab-equity-cuda.md`(架構/模塊),0 warning,**零 CPU 引擎改動**。

## 7. 前提 / 風險

- **前提**:Phase G 已證 nvcc(sm_120)+ FFI + cudart 全通(本機 RTX 5070 Ti / CUDA 13.1)。
- **最大風險(已知並有對策)**:river 太小 + WDDM 開銷 → 持久 kernel 是必要對策;即便如此 river 可能只打平 CPU(故 gate 改 §0)。
- **次要**:cooperative-groups `grid.sync()` 在 WDDM/該卡是否可靠 → S5 先驗,不行則 fallback 逐迭代 launch(并記錄開銷)。
- **f64 終端**:sm_120 f64 throughput 較低,但只用在「累加」階段(每終端 O(N))→ 影響有限;若量測顯著再評估混合精度。
- **工作量估**:~4-6 個聚焦工作日到 L2 gate(D2 估 3-5 天 + 持久 kernel/grid.sync 風險緩衝)。
