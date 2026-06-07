# M3 GPU equity kernel — 可行性 / ROI 評估(2026-06-06)

> 回應 [改造計畫/M3.md](../改造計畫/M3.md) 的 **G0-1(熱點實證 + CPU baseline + GPU 加速粗估)**。
> **唯讀評估**:本回合**不寫 CUDA 碼**;以「環境查證 + 實測瓶頸佔比 + back-of-envelope」給 go/no-go。
> 實測用臨時插樁(已還原,backend 0 動);方法與數字記於 §3 供日後重現。

---

## 0. 結論(TL;DR)

**計畫中的「equity kernel FFI offload」對單一 spot 延遲是低 ROI,建議暫緩;若要動 GPU,該換更高價值的用法(全 CFR on GPU,或多 board 批次吞吐),那是不同且更大的工程。**

三個硬事實撐這結論:
1. **環境就緒**:CUDA 13.1 + RTX 5070 Ti(sm_120 Blackwell / 16GB)+ nvcc 全可用 → 技術上**做得出來**,不是卡在環境。
2. **Amdahl 天花板 ≈ 2×**:實測終端 equity 只佔 solve 時間 **~40-46%**(river 39.8% / turn 46.1%,flop 外推 ~50%)→ 就算 GPU equity 是**瞬間完成**,整體 solve 最多快 **~2×**(另一半 CFR 遍歷仍在 CPU)。
3. **PCIe 很可能成瓶頸**:每迭代 cfreach/CFV 來回(turn 實測 ~17MB/iter,flop 外推 **數百 MB/iter**)在 ~20GB/s 有效頻寬下 ≈ 10-20ms/iter,**與它取代的計算同量級或更大** → GPU 未必贏過**現有 rayon 多核 CPU(已 3.4×)**。

→ **單一 spot 即時解算,多核 CPU(rayon)+ 早停 + 動作抽象 比 GPU-equity-offload 更划算**(見 §6)。

---

## 1. 環境查證(✅ M0 宣稱屬實)

| 項 | 實測值 |
|---|---|
| CUDA Toolkit | **13.1**(nvcc V13.1.80,2025-11) |
| GPU | **NVIDIA GeForce RTX 5070 Ti**(Blackwell) |
| Compute capability | **12.0**(sm_120) |
| VRAM | **16 GB**(16303 MiB) |
| Driver / CUDA UMD | 610.47 / 13.3,WDDM |

`nvcc -arch=sm_120` 可用;VS Build Tools(MSVC linker)M0 已驗。**M3.md 的 G0-2 工具鏈前提成立**。

---

## 2. 接點回顧(整合面,M3.md 已詳列)

- 要 offload 的熱點 = [`slab-cfr/src/solver.rs::evaluate_terminal`](../crates/slab-cfr/src/solver.rs)(分派到 `slab-equity` 的 `terminal_fold`/`terminal_showdown_norake`,bunching 走 `evaluate_terminal_bunching`)。
- 後端切換點 = `SlabGame::evaluate` 讀 `use_gpu` 旗標(`slab-equity` 不感知 GPU)。
- `slab-equity-cuda` 現為 **M0 空殼**(無 build.rs/kernel)。
- 設計鐵律(已在 M3.md):靜態表(`hand_strength` ~11MB)單次常駐 GPU;**`bunching_arena` 是 per-solve 產物 → 每新 spot 須重傳**;cfreach 變長 → meta-struct + flat buffer;兩遍 batch(forward 蒐集 → 一次送 GPU → backward 套用)避免高頻 FFI。

---

## 3. G0-1 實測:終端 equity 佔 solve 的比例(關鍵輸入)

**方法**:臨時在 `evaluate_terminal` 插 self-time 累計器(`Instant` 包住函式體),`RAYON_NUM_THREADS=1`(避免多執行緒混淆 wall vs 累計),跑 `solve()` 量 `equity_self / wall`。量完**已還原插樁**(backend 0 動、0 warning)。

| spot | 手數 | chance 層 | **equity 佔比** | 終端評估/iter | hand-eval/iter | cfreach 來回/iter |
|---|---|---|---|---|---|---|
| e2 river | 167/246 | 0 | **39.8%** | 38 | 7.8k | ~0.06 MB |
| e2 turn | 167/250 | 1(48 river) | **46.1%** | 10.2k | 2.1M | **~17 MB** |
| flop(外推) | ~200 | 2(49×48,iso 後 ~23×48) | **~50-55%** | ~250k | ~50M | **~400 MB** |

**趨勢**:chance 層越多 → 終端越密 → equity 佔比越高(river 40% → turn 46% → flop 估 ~50-55%)。但**始終是「約一半」**,因為另一半是 CFR 遍歷 + regret matching + 平均策略(這些 GPU-equity-offload **不碰**)。

> 註:單執行緒、插樁有 ~ns 級 timer 噪聲(對 ~640ns/eval 約 +幾%),故真實佔比可能略低於上表;不影響「約一半」的結論。

---

## 4. Amdahl 上限(offload equity-only)

`max_speedup = 1 / (1 − equity_fraction)`:

| equity 佔比 | 整體 solve 加速**上限**(GPU equity 視為瞬間、零傳輸) |
|---|---|
| 40%(river) | 1.67× |
| 46%(turn) | 1.85× |
| 50-55%(flop 估) | **2.0-2.2×** |

**這是理論天花板**(無限快 GPU + 零 PCIe)。實際遠低於此。

---

## 5. PCIe 傳輸分析(很可能是真瓶頸)

兩遍 batch 設計每迭代要把**所有終端的 cfreach 送上 GPU + CFV 收回**:

- turn 實測:2.1M f32/iter → **~17 MB/iter 來回**。
- flop 外推:~50M f32/iter → **~400 MB/iter 來回**。
- 有效頻寬(WDDM + pinned memory 樂觀 ~20 GB/s):flop ~400MB ÷ 20GB/s ≈ **20ms/iter 純傳輸**;1000 迭代 ≈ **20s 只在搬資料**。
- 對照:現行 flop 解(rayon + 同構)整套 5-gate 約 22s。**傳輸量級 ≈ 整個現行解算時間** → **PCIe-bound 風險高**(正是 M3.md G0-1 預警:「cfreach 傳輸時間 > kernel 計算時間 → PCIe 是瓶頸」)。
- 緩解(persistent kernel / unified memory / 只傳 delta)都會把工程量再往上推,且 WDDM(非 TCC)模式 unified memory 效益打折。

---

## 6. 與既有 rayon CPU 的對比(ROI 的致命點)

- **現況**:CPU 已有 **rayon 多核平行(實測 3.4×)**,而且它平行的是**整個 solve**(equity + 遍歷都分到各核)。
- **GPU-equity-offload**:只把那「約一半」的 equity 移到 GPU,CFR 遍歷仍在 CPU;且每迭代要付 PCIe 來回。
- **結果**:GPU-equity 要先**贏過 rayon 多核 CPU 的 equity 部分**(已被多核分攤 + 零 PCIe),才有淨收益。加上 PCIe 來回(§5),**在這台多核 + 5070 Ti 機器上,GPU-equity-offload 很可能打平或輸給現有 rayon CPU**。
- 換言之:**solver 領域 GPU 的真正大勝(如 TexasSolverGPU 的 10-50×)來自把「整個 CFR 迴圈」搬上 GPU,不是只 offload equity**。計畫中的 equity-FFI-offload 是 GPU 策略裡最弱的一種。

---

## 7. 工作量 + 風險

**工作量(M3.md 的 A→D + 5 個 G0 gate)**:build.rs/nvcc 整合、FFI ABI(meta-struct + flat buffer)、equity.cu kernel(2-pass 掃描 vs 矩陣形式需 benchmark)、兩遍 batch 驅動、GPU 常駐表生命週期(per-spot 刷新 bunching_arena)、no-CUDA fallback(feature-gate)。**粗估 ≈ M1-F+G 等級的一個大回合**,且含未知數(kernel 設計需實驗)。

**風險**:
1. **驗證方法論轉變**:GPU float 累加順序 ≠ CPU → **失去「對 oracle 逐位元」**。須改成「GPU 對已驗證的 CPU 後端容差比對」兩層驗證(可做,但這專案的核心紀律要調整)。
2. **PCIe-bound**(§5)可能讓加速 < 1×。
3. **build 複雜度 + 可攜性**:CUDA toolchain 綁定;no-CUDA 機器要 feature-gate fallback(M3.md 已列 DoD)。WDDM 模式延遲/unified-memory 受限。
4. **維護成本**:多一個語言(CUDA C++)+ FFI 邊界。

---

## 8. 建議

**對「單一 spot 即時解算」(最常見需求):暫緩計畫中的 equity-FFI-offload**——天花板 ~2×、實際很可能被 PCIe 吃掉、且未必贏現有 rayon CPU。ROI 不足以justify 一個大回合 + 驗證紀律轉變。

**若 GPU 仍是戰略目標,改評估這兩個高價值方向(擇一,另開評估)**:
- **(a) 全 CFR on GPU**:整個迭代迴圈(遍歷 + regret + equity)在 GPU,消除 PCIe 來回 → 才有 10-50× 潛力。**大改寫、不同架構**(arena + 遍歷要 GPU 化),工程量遠大於 M3.md。
- **(b) 多 board / 多 spot 批次吞吐**:一次在 GPU 解一整片 flop runout / 多個 spot(建解庫、preflop 用)→ GPU 甜區(大批次規則一致)。**對單一 spot 延遲無益**,但對「建資料庫」有大價值。

**對「CPU-only / 即時」用戶(你上一輪的關切),更划算的槓桿(多數 slab 已具備)**:
1. **動作抽象**(少下注尺寸,樹組合級縮小,10-100×、改變解)——即時解算實務首選。
2. **放寬早停 `target_exploitability`**(已支援,免開發)。
3. **rayon 多核**(已 3.4×)+ **HS-DCFR 快收斂**(`set_hs_dcfr` 已備)。
4. (可選)**RBP 剪枝**:river ~2-3× / **flop 僅 ~1.3-2×**(瓶頸在 chance fanout 的 equity,RBP 剪不到),與 GPU 互補;精確、可兩層驗證,但 flop 收益最小。

**下一步**:把本評估的 G0-1 結論回寫 [改造計畫/M3.md](../改造計畫/M3.md);M3 是否動工、走 (a)/(b)/暫緩 → **待你拍板**。
