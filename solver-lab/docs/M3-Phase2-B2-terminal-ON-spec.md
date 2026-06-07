# M3 Phase 2 — B2:O(N) GPU 終端 reduce kernel 規格(取代 S3 O(N²) 直接法)

> 來源:設計 workflow `wf_ab97a27e-ca5`(4 並行設計 + 評審綜合)。完整綜合在 workflow 輸出。
> 動機:P4-B1 phase breakdown 證**終端 reduce 佔 turn-e2 96%**,因 GPU 用 O(N²) 直接法(每 hero 手掃全對手)
> 而 CPU 是 O(N) 去牌包含-排除。預估改 O(N) 後 GPU 比 CPU 快 4-10×。**不動已驗證 CPU 引擎**(留作 oracle)。

---

## 0. 對齊基準(逐行核對 `crates/slab-equity/src/evaluation.rs`)

**FOLD(`terminal_fold` 31-68)**:一次掃對手建 `cfreach_sum` + `cfreach_minus[52]`(僅 `cfreach_i!=0` 才累加),
再每 hero 手 O(1):`reach = cfreach_sum + cfreach_same − minus[c1] − minus[c2]`,`result[h]=payoff*reach`。
`cfreach_same = (same_i==u16::MAX)?0:cfreach[same_i]`(same_hand_index[hero][h],索引在**對手空間**)。f64 累加、末轉 f32。

**SHOWDOWN(`terminal_showdown_norake` 78-142)= 沿升冪強度的 2-pass streaming**:
- Pass1(forward,贏):只累加**嚴格較弱**對手到 partial `{sum, minus[52]}`,走到 hero 強度邊界用**當下** partial 算 `reach=sum−minus[c1]−minus[c2]`,`result=amount_win*reach`。
- Pass2(reverse,輸):清零後只累加**嚴格較強**對手,`result+=amount_lose*reach`。
- 平手(strength 相等)不計贏也不計輸(strict `<`/`>`)。**showdown 無 same_hand 修正**。
- **關鍵**:阻擋修正用「強度邊界當下的 **partial** minus」,**不是全域 minus**。

**哨兵**:每個 per-board strength CSR 含首尾 `{0,0}`/`{u16::MAX,...}`(`game.rs:891-893`)→ 迴圈 `k=1; k+1<len`、前綴只覆蓋 `[1, len-2]`。

**硬體**:`build.rs` 固定 `-arch=sm_120` → **原生 `atomicAdd(double*)`**(global + shared)。無需 fallback。

**兩提案的 showdown 都錯(評審揪出)**:純量前綴無法重建邊界 partial-minus;early-exit 漏算且仍 O(N²)。**fold 路徑兩案皆對**。

---

## 1. 設計總綱

**Two-Stage per-terminal,block-cooperative smem(不用 global minus 緩衝、不加第二次 grid.sync)**:
- wave 終端相由「flat grid-stride over (b×term×t)」改為「**grid-stride over (b×term) 的 block 指派 —— 一 block 獨佔一個 (b,terminal)**」,block 內 256 threads 協作。
- Stage A reduction 在 **block 內** `__syncthreads()`(免 grid atomic / 第二 barrier / global 緩衝)。
- **終端相維持「相內 `__syncthreads`、相後沿用既有單一 `grid.sync`」**(deadlock 面 0)。
- batch:`b = w / num_terminal`,cfreach/cfv 用 `b*spot_scratch` 偏移;tree/tables/same_hand 共用。B=1 退化單 spot(p1/p4b1 gate 保住)。

---

## 2. 演算法

### 2.1 FOLD(block-cooperative O(N))
- Stage A:thread0 清 smem `s_sum + s_minus[52]`;`__syncthreads`;`for k=tid; k<vol; k+=bd` 掃對手有效手,`cr!=0` 才 `atomicAdd(&s_sum,v)/&s_minus[oc1]/&s_minus[oc2]`;`__syncthreads`。
- Stage B:`for t=tid; t<vhl; t+=bd` 每 hero 手 `hh=vh[t]`:`same=(same_i==0xFFFF)?0:cfr_row[same_i]`;`reach=s_sum+same−s_minus[hc1]−s_minus[hc2]`;`cfv_row[hh]=(float)(payoff*reach)`。
- `payoff=(folded!=player)?amount_win:amount_lose`;CSR 三態選表沿用既有 `rcfr_terminal_one`(river_card/turn_card/flop)。

### 2.2 SHOWDOWN(O(N))
- **B2.2 先用 warp-序列備案**:block 內 warp0(或 thread0)序列重現 CPU 2-pass(O(N)/terminal,bit 最接近、零並行風險);block 間並行(batch×num_terminal blocks)足以餵滿 GPU;總 O(N·T) vs 舊 O(N²·T) = N× 加速。
- **B2.4 並行優化(視 profile)**:Stage A 並行建 `prefSum[k]`(排序強度前綴)+ per-card 對手手清單(含該卡、依強度);Stage B 每 hero 二分定 strict `<`/`>` 邊界 → `winSumAll=prefSum[k*]`,減「較弱中含 hc1/hc2」(掃 per-card 清單裁 `<s_h`)→ O(N+H·d)。

---

## 3. 實作順序(每步先 micro-assert 再 e2e gate)
1. **同上傳穿線**:`d_same_hand_index[2]` 加進 wave kernel 簽名 + args(目前缺)。
2. **fold O(N) 先落地**(showdown 暫留舊 per-hero O(N²)):block-per-terminal 改造 + §2.1 fold。跑 **river S7**(驗 fold incl-excl + same_hand + 去牌 + batch=1 與既有位元相容 p1/p4b1)。
3. **showdown O(N) warp-序列**:§2.2 備案。跑 river S7 + turn P2g + iso P2i + flop P3c 全 gate。
4. **(可選)showdown 並行前綴版**;每版與備案逐 terminal cfv 比對 + 全 gate。
5. **速度裁決**:`p4b1_phase_breakdown` 重量,turn/flop GPU vs CPU 取 4-10×。

---

## 4. Top 風險 + 雙驗
- **R1 showdown 用全域 minus(提案 1 錯)** → 必須 partial。驗:單 terminal 對 `terminal_showdown_norake` 逐手;造「hero 中強度 + 同卡對手分兩側」fixture;gate river S7。
- **R2 showdown early-exit 漏算(提案 2 錯)** → 不用 early-exit;前綴版用 strict 二分。驗:GPU showdown == warp-序列備案逐 terminal。
- **R3 same_hand 漏接** → fold 凡 hero 手在對手陣列有同 (c1,c2) 者 reach 少一份。驗:fold fixture 覆蓋 `same_i` 有效/0xFFFF 兩路;gate river S7。
- **R4 去牌守門 `cr!=0` 不一致** → 與 CPU 同款;全 0 cfreach 行 → cfv 全 0。
- **R5 `__syncthreads` 前 early-return → block hang** → sync 放 per-thread 迴圈**外**,`t>=len` thread 空跑不退出。
- **R6 batch 偏移 / CSR 三態選表 off-by-one** → 沿用既有選表碼;gate turn P2g(turn-fold)+ flop P3c(flop-fold 單表)。
- **R7 哨兵被當真手** → 迴圈/前綴跳 `[0]`/`[len-1]`。
- **R8 f64 atomic / smem 容量(flop 大 N)** → sm_120 atomic OK;前綴版 smem 超則退 global per-block scratch 或 warp-序列備案。
- **R9 整體加速未達(showdown 序列 block 內 underutilize)** → profile;必要時上並行前綴版。門檻 GPU/CPU ≥ 4×。

**主 gate**:river S7 → turn P2g + iso P2i → flop P3c(皆 exploitability+EV 對 oracle < pot×0.005);每關前先單 terminal GPU-vs-CPU 逐手 cfv micro-assert。

---

## 5. 會改的檔
- `crates/slab-equity-cuda/cuda/river_cfr.cu`:終端 device fn(新 fold O(N) + showdown)、wave 終端相 block-per-terminal 改造、wave 簽名/args 加 `d_same_hand_index`。
- `crates/slab-equity-cuda/src/river_cfr.rs`:wave kernel 已透過 state 取 same_hand(C 端),Rust 端無新 FFI(同上傳已在)。
- 新測:`crates/slab-cfr/src/gpu_export.rs`(單 terminal micro-assert + 沿用既有 oracle gate)。

---

## 6. 執行結果(2026-06-07,完成)= GPU 全-CFR 首度勝 CPU

**實作**:
- **FOLD**:`rcfr_fold_block`(block-cooperative)—— thread-0 序列建 smem `minus[52]+sum`(照 CPU 順序 → 決定性、對 CPU 位元精確)+ 每 hero O(1)。
- **SHOWDOWN**:`rcfr_showdown_seq`(thread-0 序列備案,決定性)+ **`rcfr_showdown_parallel`(全平行)** —— ① 平行 inclusive scan(Hillis-Steele)建 prefSum;② `ShowdownSmem`(~8KB)per-card opp 桶,**atomic 散射**;③ 每 hero 一 thread 二分 prefSum 邊界算 winSumAll/loseSumAll + 掃 cardOpp[hc1/hc2] 過濾強度減阻擋。`RCFR_MAX_SD=256`(sol-2>256 退序列)。
- **整合**:`rcfr_terminal_block` 統一入口(wave 傳 `&sd`→平行;per-launch/single-block 傳 `nullptr`→序列,作決定性參照);wave 終端相改「一 block 一 (batch,terminal)」;`d_same_hand_index` 穿 3 kernel。

**瓶頸定位驅動實作(`p4b1_phase_breakdown`)**:fold-only 時 GPU 已贏(turn 0.55×)→ showdown 是瓶頸 → 平行化 showdown:終端 **6066→2405µs**。**接著再平行化 fold Stage A**(thread-0→atomic 散射,`rcfr_fold_block` 的 `parallel` 旗標,wave 開):終端 **2405→705µs**(turn)。

**速度裁決(乾淨 GPU、release;⚠ 量速度務必關遊戲,遊戲搶算力使數字偏慢 ~1.7×;顯存逼爆是遊戲非 bench)**:

| spot | 單-spot(B=1) | 批次(B≥64) |
|------|-------------|-----------|
| turn-e2 167/250 | **3.64×** | **4.23×**(B=128) |
| flop-mono 22/22 | **1.57×** | **~1.69×**(B=64) |

→ **GPU 全-CFR 大幅勝過 CPU rayon 引擎**(O(N²) 直接法時 turn 輸 0.64×)。throughput 隨 batch 趨穩(turn ~4.2×、flop ~1.7×)→ 建解庫主場。fold parallel 旗標僅 wave 開(`sd!=null`);per-launch/single-block 留 thread-0 序列(決定性參照)。

**正確性**:oracle 收斂 gate 全過(turn ∓8.0387/expl 0.0099、x2-iso ∓2.1094/0.0018、mono-flop ∓1.2401/0.0033)。

**代價 = 非決定性**:平行 showdown 的 atomic 散射使桶內順序非規格決定(同 launch 實務可重現;與序列法/異 launch 有 f64-order 差,經 DCFR+ 放大)→ `p2f/p2h/p3b` 由「wave==per-launch 位元同」改 **wave 收斂檢查**(`wave_exploitability`);`p4b1`/`p1`(river 穩定)容差化。完整正確性由 oracle 收斂 gate(p2g/p2i/p3c)承擔。

**品質**:`slab-cfr --features gpu` 53 passed/0 failed/27 ignored、編輯檔 clippy 乾淨(含 `--tests`)、gpu-off 0 warning、CPU 引擎未動。

**fold Stage A 亦已平行化**(atomic 散射,wave 路徑)→ 終端 705µs、turn 3.64-4.23×。

**批次吞吐曲線(乾淨 GPU,fully-parallel 終端)**:turn-e2 B1 3.6× → **峰 ~4.2×(B64-128)** → B256 3.83×(250-手 stride,per-spot 大、較早飽和);flop-mono B1 1.57× → **B256 1.86×(續爬)**(22-手 stride,per-spot 小、batch 愈大愈填滿)。→ 不同 spot 飽和點不同,但批次皆是 GPU 主場(建解庫)。

**`sol` 與 `RCFR_MAX_SD=256` 的意義**:`sol−2` = 對手在某 board 的有效手數;smem 版平行 showdown(`ShowdownSmem`)上限 256。**`sol−2 ≤ 256`(手少)→ smem 全平行(最快);> 256(寬範圍 spot)→ §7 global scratch 全平行**。窄/中範圍走 smem 快路;真實寬範圍(>256 手/board)走 global 路(仍 O(N) 全平行)。**未來②**:批次建解庫管線。

## 7. 大sol 泛化(2026-06-07,完成)= 寬範圍(>256 手/board)也全平行

**動機**:§6 的平行 showdown 受 `ShowdownSmem`(smem)的 `RCFR_MAX_SD=256` 上限;真實跟注範圍每板常數百~千手(>256)→ 舊碼退 thread-0 序列(占用率飢餓、慢)。本步移除上限,讓寬範圍也全平行。

**實作**(僅動 `river_cfr.cu` + 1 個測試,FFI/上傳格式/CPU 引擎不動):
- **`GpuShowdownScratch`**(4 個已加 per-block 偏移的 global 指標:`pref[cap]`、`cardCfr[2·cap]`、`str[cap]`、`cardStr[2·cap]`)。
- **`rcfr_showdown_parallel_global`**:與 smem 版同數學/同結果語義,但 M-尺寸大陣列放 global;以 **chunked block-wide inclusive scan**(每 thread 連續區段序列 scan → chunk-total 的 Hillis-Steele exclusive scan → 回補整段)支援 **M > blockDim**;小固定陣列(`cardOff/cardCnt/cardPos[53]` + chunk-total scratch 借 `sd->pref`)續用 smem。`rcfr_showdown_parallel` 在 `M > RCFR_MAX_SD` 時轉呼叫它(**取代** 舊 thread-0 序列備案)。
- **scratch 生命週期**:`slab_river_init` 由 `term_strength_river_off`(len 1327)掃出 `sd_cap = max(sol−2)`;`run_wave_impl` 算出 grid 後配 `grid×cap` 四陣列(僅當 `sd_cap > 256`,否則 nullptr → 窄/中範圍零額外配置),launch 後釋放。per-launch/single-block 路(`sd=nullptr`)不受影響,仍走決定性序列 showdown 作參照。

**正確性**:新 gate `b2_wide_river_*`(100% 範圍 river-only,**M=1081 ≫256** → 確實走 global 路)。CI-fast wave 300 迭代 exploitability **0.005**;release 主 go/no-go(`b2_wide_river_convergence_global_showdown`,2000 迭代)exploitability **0.00019**、EV ∓2.0017 零和。exploitability 由 CPU 獨立 best-response 算(不碰 GPU 終端)→ 收斂到 Nash 即證 global chunked-scan showdown 端到端正確。既有 smem 路 oracle gate(p2g/p2i/p3c)+ 全 CPU 交叉驗證 gate 全過 → 無回歸。

**速度裁決(`b2_wide_bench_gpu_vs_cpu`,寬範圍 M>256 → global 路)**:**wide-turn(100% 範圍、1128 手、48-river fanout + 每板 M=1081 showdown)GPU 1439µs/it vs CPU 2249µs/it = 1.56×(GPU 勝)** —— 深樹 + chance fanout + 寬 showdown = GPU 主場,證 global-showdown 在真實寬範圍仍勝 CPU(narrow turn 走 smem 快路 3.64× 更高;global 走 global memory 故較低但仍 >1)。**wide-river(1081 手、river-only **小樹**)GPU 408µs/it vs CPU 56.5µs/it = 0.14×(輸)** —— 純 showdown 但 river-only 無 fanout、餵不飽 SM(同 river S8 結構性結論);**證寬範圍輸是樹太小、非 showdown 慢**(showdown 已全平行)。

**非決定性**:同 §6(atomic 散射;global 版亦然)→ 收斂檢查而非位元同。

**品質**:`slab-cfr --features gpu` 54 passed/0 failed/29 ignored、編輯檔 clippy 乾淨、gpu-off workspace 0 warning、CPU 引擎未動。

**現況**:GPU 全-CFR 三街對 oracle 收斂、turn/flop 大幅勝 CPU(單-spot 1.6-3.6×、批次至 ~4.2×),且**窄/中/寬範圍 showdown 皆全平行**(不再有 256-手 慢路)。剩:批次建解庫管線(未來②)。
