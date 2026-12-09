# slab-equity-cuda — CUDA C++ kernel + 粗界面 FFI(Phase G 工具鏈 + Phase 1 river 全-CFR-on-GPU)

> 上層導覽:[../../codemap.md](../../codemap.md) | 計畫:[改造計畫/M3.md](../../改造計畫/M3.md) | 規格:[M3-Phase1-river-gpu-cfr-規格.md](../M3-Phase1-river-gpu-cfr-規格.md) | ROI:[M3-GPU-ROI評估.md](../M3-GPU-ROI評估.md)
> 狀態:🟢 **Phase 1 主 go/no-go = GO**(river 全-CFR-on-GPU 對 e2 oracle ≈6 位小數;S1–S8 全綠,實機 RTX 5070 Ti / sm_120 / CUDA 13.1)。🟢 **Phase 2 完成(P0–P5 + B2)= 正確性 GO、turn/flop 速度 GPU 勝 CPU**。P0 grid.sync de-risk、P1 BFS-wave、**P2 turn chance fanout + 花色同構**、**P3 flop 2 層 chance + (turn,river)-pair 終端索引泛化** → **river+turn+flop 三街全-CFR 對 oracle 收斂**(turn ∓8.0387/expl 0.0099、x2-iso ∓2.1094/0.0018、mono-flop ∓1.2401/0.0033)。**P4 速度裁決 + P4-B1 瓶頸定位**:phase breakdown 證終端 reduce 佔 96%、是唯一瓶頸(barrier 僅 1% → 非 barrier-bound;批次治不了 compute-bound);O(N²) 直接法下 turn 輸 0.64×。**B2 = O(N) 平行終端 reduce(去牌 incl-excl)**:fold + showdown **皆全平行**(fold Stage A atomic 散射建 minus;showdown prefSum 平行掃 + per-card atomic 散射 + 每 hero 平行查詢)→ 終端 6066→**705µs**(turn)→ **turn-e2 單-spot 3.64×/批次 B128 4.23×、flop 1.57×/~1.69× = GPU 大幅勝 CPU**。代價:atomic 散射 **非決定性**(oracle 收斂 gate 仍過;wave-vs-per-launch 位元同 gate 改收斂式)。🟢 **B2-大sol 泛化**:`rcfr_showdown_parallel_global`(global scratch + chunked block-wide scan)讓 **>256 手/board 的寬範圍 spot 也全平行**(取代舊 thread-0 序列慢路);gate `b2_wide_river`(100% 範圍 river,M=1081,2000 迭代 expl 0.00019、EV 零和),adversarial review 0 真實缺陷 → **窄/中/寬範圍 showdown 皆全平行**。

---

## 2026-08-03 Stage10 terminal metadata K-tile retired (NO-GO)

### 架構

The temporary `SLAB_GPU_TERMINAL_META_KTILE` branch was removed after one fixed start208 B16/500 pair. X/Y/topology/resource checks passed, but candidate core was `22.1485315 s` versus baseline `21.9929344 s` (`-0.707486764%` improvement), failing the `>=0.5%` speed gate. No Stage10 CUDA selector remains.

### 模塊

- `build.rs` and `cuda/river_cfr.cu`: Stage10 additions removed; Stage1-9 kernel paths remain the production source.
- Evidence: `../../data/stage10_terminal_meta_ktile_20260803/`; status is retired/no-go.

## 2026-08-03 fractional reach gate fix resource accounting

### Architecture

The fractional eligibility correction is host-only in `slab-nn-export` and
does not change CUDA kernels, solver state, FFI, ABI, buffers, or accepted
indices. CUDA resource reporting remains split between runtime user bytes and
the physical cubin reservation.

### Modules

- Runtime user accounting: `8752 static + 19320 dynamic = 28072 B`.
- Cubin physical accounting: `9776 static + 19320 dynamic = 29096 B`;
  the `1024 B` driver reserve is reported separately.
- Formal raw/identity evidence: `../../data/stage9_fractional_reach_gate_fix_20260803/`.

## 2026-08-03 Stage9 lb2_10k_v1 run2000_r3 completed, aggregate NO-GO

### Architecture

The locked Stage9 CUDA binary completed the raw 10,000-record workload without
rebuild or selector change. Runtime shared accounting remains separate from
physical cubin accounting; no CUDA or resource code changed.

### Modules

- `cuda/river_cfr.cu`: locked cubin SHA
  `0241105A028A9405F88A3FDBA543F6B1B5B05CE769A5EFE0B1DEFC3A0F73FE5A`,
  `126 regs/0 spill/912 stack/2 blocks-SM/grid140`.
- Runtime shared `8752/19320/28072`; physical shared `9776/19320/29096`.
- Raw correctness passed, but exporter aggregate status is **NO-GO** because
  `batch_workloads=0`; this is not a CUDA correctness PASS.
- Evidence: `../../data/stage9_lb2_10k_v1_20260803/run2000_r3/final-summary.json`.

## 2026-08-03 Stage7 -> Stage9 formal256 zero-code lineage gate PASS

### Architecture

The isolated baseline reused the existing persistent CUDA batch path and
formal256 contract. The sole selector difference was
`SLAB_GPU_UP_NA3_FASTPATH=0` versus Stage9 `=1`; no CUDA source,
ABI, buffer, or synchronization changed. Existing Stage9 raw output was
reused offline.

### Modules

- `cuda/river_cfr.cu`: cubins are baseline
  `94B64D3396640BF0FB2AF321FDD68EA60BB8740569158EFE8E1C7D01A282B7F3` and
  Stage9 `0241105A028A9405F88A3FDBA543F6B1B5B05CE769A5EFE0B1DEFC3A0F73FE5A`.
- Resource: `124 regs/0 spill/912 stack`, `2 blocks-SM/grid140`.
- Structural, X/Y bit-exact, finite, unreachable-zero, and zero-sum gates
  passed. CPU parity is diagnostic-only at `0.0020538307726383209`; optimizer
  regression is **PASS**. No 10k run.
- Evidence: `../../data/formal_stage7_stage9_lineage_gate_20260803/`.

## 2026-08-03 Record192 per-iteration entry-path state-divergence diagnostic

### Architecture

The r6 diagnostic reused the existing CUDA upload, iteration, state-download,
and scratch helpers through `GpuRiverSolver::run_iteration`. It did not enter
the formal256 batch path `solve_gpu_weight_batch_blobs -> run_persistent_wave`.
The locked cubin remained unchanged; the probe did not alter CUDA algorithm,
ABI, buffers, synchronization, gates, or tolerances.

### Modules

- `cuda/river_cfr.cu`: no production source change. Identity was
  `126 regs/912 stack/9776 shared`, with the locked occupancy evidence at
  `2 blocks-SM/grid140`.
- The first internal difference was a regret hash at checkpoint 1; the first
  mapped strategy difference was checkpoint 2, flat index 1241. The captured
  scratch hashes are diagnostic only because CPU has no matching scratch
  download API.
- Status: **PER_ITERATION_ENTRY_PATH_STATE_DIVERGENCE_DIAGNOSTIC**. Temporary
  probe plumbing was removed after the run. The r6 checkpoint-8 full-vector
  diagnostic `y_max_abs` was `0.00010634759382810444`; complete `root_y`
  arrays were not retained, so its max index cannot be independently
  recomputed. The canonical formal record192 gate remains **NO-GO** at
  `0.0020538307726383209`, flat2178/IP canonical hand852. Evidence:
  `../../data/formal_record192_state_probe_r6_20260803/aggregate-summary.md`.
- Record192 dynamic shared is `19200 B = 24*800`; the old `19320 B` value is
  superseded audit lineage, with correction at
  `../../data/formal_record192_state_probe_r6_20260803/dynamic-shared-correction.json`.

## 2026-08-03 Record192 state probe r6 identity ready

### Architecture

Fresh plain and temporary-test builds embed the locked Stage9 cubin under the
locked selector environment. Resource identity is `126 regs/912 stack/9776
shared`; no runtime test or CUDA kernel was launched.

### Modules

- `cuda/river_cfr.cu`: source SHA is recorded and unchanged by this identity
  step; no kernel or resource behavior was altered.
- Status: **RECORD192_STATE_PROBE_PRE_RUN_IDENTITY_READY**.
- Evidence: `../../data/formal_record192_state_probe_r6_identity/identity-summary.md`.

## 2026-08-03 Record192 internal-state probe NO-GO

### Architecture

The temporary state probe reused the existing CUDA upload, solver iteration,
strategy/regret download, and scratch helpers. Resource preflight stopped it
before solver construction: `140 regs/1 block-SM/grid70` was observed, while
the probe required `<=128 regs/2 blocks-SM/grid140`.

### Modules

- `cuda/river_cfr.cu`: no source change and no kernel launch.
- Temporary probe plumbing was removed; no FFI, ABI, buffer, algorithm, gate,
  or tolerance change remains.
- Status: **RECORD192_STATE_PROBE_NO_GO**. No first divergence exists.
- Evidence: `../../data/formal_record192_state_divergence_probe_20260803/gate-summary.md`.

## 2026-08-03 Stage9 formal parity root probe NO-GO

### Architecture

The existing CUDA formal probe ran once per locked A/B harness at start 96 and
192. The static/prefix/hero/dynamic, LB2 and event-off contract was unchanged;
no CUDA source or resource path changed.

### Modules

- `cuda/river_cfr.cu`: no source change. A/B X and Y stayed bit-exact at both
  target records and the Y hashes matched pilot/old-r2 GPU lineage.
- Structural/resource gates passed, but GPU-to-CPU Y exceeded the unchanged
  `2e-4` gate at `0.00020676851272583008` and `0.0020538307726383209`.
- Latest status: **PARITY_PROBE_NO_GO**. Evidence:
  `../../data/formal_stage9_parity_root_probe_20260803/aggregate-summary.md`.

## 架構

## 2026-08-03 Stage9 formal256 CLI pilot NO-GO

### Architecture

The real release CLI executed the full GPU batch path and checkpointed all 256
records. The pilot stopped at the formal CPU-parity gate; no additional CUDA
run or retry was allowed.

### Modules

- `cuda/river_cfr.cu`: no source change; resource identity remained locked.
- Correctness failure was CPU parity Y `0.00020676851` at record 96 and
  `0.0020538308` at record 192, above `2e-4`.
- Latest batch status: **PILOT_NO_GO**. Evidence:
  `../../data/stage9_batch_cli_ready_20260803/pilot/formal256_20260803_082333/summary.md`.

## 2026-08-03 Stage9 batch CLI ready

### Architecture

Fresh release CLI build produced the Stage9 candidate cubin with the locked
SASS/resource identity. A no-argument parser check reached CLI usage and did
not launch CUDA; no pilot timing is claimed.

### Modules

- `cuda/river_cfr.cu`: cubin SHA
  `0241105A028A9405F88A3FDBA543F6B1B5B05CE769A5EFE0B1DEFC3A0F73FE5A`.
- Resource: `126 regs/0 spill/912 stack`, `2 blocks-SM/grid140`, user shared
  `8752/19320/28072 B`, physical `29096 B`.
- Latest batch status: **CLI_READY**; GPU solver remains unrun.
- Evidence: `../../data/stage9_batch_cli_ready_20260803/summary.md`.

## 2026-08-03 Stage9 batch pilot identity gate

### Architecture

Preflight validated the locked Stage9 resource/compile evidence and found no
solver process. The supplied `release\deps` executable is a Rust test harness,
not the exporter CLI; the pilot stopped before any CUDA solve and has no
performance result.

### Modules

- `cuda/river_cfr.cu`: no source change or new kernel execution.
- Existing Stage9 resource evidence remains locked at `126 regs`, `0 spill`,
  `2 blocks-SM`, canonical shared `8752/19320/28072 B`, physical `29096 B`.
- Evidence: `../../data/stage9_batch_pilot_20260803/pilot_20260803_080813/`.

## 2026-08-03 Stage9 formal start208 adaptive result

### Architecture

The locked NA3=0/1 CUDA binaries completed the formal start208 fixed-topology
path in three paired orders. The kernel/data layout and ABI were unchanged
during execution. The formal result uses paired core timing; the embedded
legacy formal-driver threshold is recorded separately.

### Modules

- `cuda/river_cfr.cu`: the existing wave path supplied NA3 correctness; no new
  synchronization or buffer was introduced.
- Resource gate: A/B `124/126 regs`, `0 spill/912 stack`, `2 blocks/SM`,
  `grid140`, user shared `8752/19320/28072 B`, physical `29096 B`.
- Paired core median improvement is `2.779701%`; adaptive Stage9 speed is
  **GO**. B `126 regs` remains a P2 exception; legacy embedded formal-driver
  speed is **NO_GO** only because of its separate `<=0.55 sec/record` threshold.
- Evidence: `../../data/formal_start208_stage9_up_na3_fastpath_20260803/formal_r3_20260803_072716/aggregate-summary.md`.

## 2026-08-03 Stage9 na=3 CPU preflight

### Architecture

Stage9 used the existing formal start208 tree/topology and the two
`rcfr_up_node` pass-player semantics only to calculate a static work proxy.
No CUDA kernel, selector, FFI, ABI, or shared-memory layout changed. The
temporary histogram test was removed; `na=3` is `45.067497%` of decision
nodes and the proxy is `51.018809%` of static action work. Both are
unweighted/static estimates, not weighted visits.

### Modules

- `cuda/river_cfr.cu`: semantic reference only; no code change or CUDA build.
- `src/river_cfr.rs`: no Stage9 production change; OOP/IP proxy work is
  `8,380,768/8,380,768`, combined `16,761,536`.
- Evidence: `../../data/formal_start208_stage9_na3_preflight_20260803/histogram.md`.

## 2026-08-03 Stage9 r3 controlled GPU smoke

### Architecture

The existing CUDA wave path was exercised with the locked A/B binaries on the
wide `M=1081` descriptor and the small/fallback fixture. No kernel or buffer
layout change was made for this smoke.

### Modules

- `cuda/river_cfr.cu`: NA3=0/1 smoke kept identical wide exploitability
  `0.0049773455`; small fallback passed on both sides.
- Resource: A `124` and B `126` regs, both `0 spill/912 stack`, `2 blocks/SM`,
  `grid140`, user shared `8752/19320/28072 B`, physical `29096 B`.
- B `126 regs` remains a P2 exception; this is pre-formal smoke, not a speed
  approval.
- Evidence: `../../data/formal_start208_stage9_up_na3_fastpath_20260803/smoke_r3_20260803_071723/summary.md`.

## 2026-08-03 Stage9 up-sweep na=3 fast path pre-smoke

### Architecture

The Stage9 candidate is a strict default-off compile selector layered beside
Stage7 NA2. The CUDA change specializes only the existing `rcfr_up_node` na=3
owner branch and keeps the generic path, ordered f32 accumulation, player
mapping, barriers, and all existing buffers/ABI unchanged. Stage8 is not
revived and cache remains disabled. The CUDA source independently defaults
NA3 to 0, accepts only 0/1, and requires NA2=1 when enabled.

### Modules

- `build.rs` and `src/lib.rs`: mirrored NA3 flag validation and public compile
  capability.
- `cuda/river_cfr.cu`: explicit three-action same-order strategy/regret update;
  direct-nvcc fail-close guard; no new synchronization or shared memory.
- The linked preflight measured `na=3` at `45.067497%` of decision nodes and
  `51.018809%` of the unweighted static proxy; superseded incidents remain
  excluded from the pre-smoke result.
- Evidence: `../../data/formal_start208_stage9_up_na3_fastpath_20260803/aggregate-summary.md`.

## 2026-08-03 Stage7 fresh lock restored

### Architecture

Fresh native CUDA A/B relock smoke restored the Stage7 lock after Stage8 was
retired. STATIC/PREFIX/HERO remain enabled, FUSED/DYNAMIC/CACHE are 0/1/0,
and only `UP_NA2_FASTPATH` differs. Fresh executable SHA differences are
metadata-only because extracted cubin/SASS match the historical artifacts.

### Modules

- `cuda/river_cfr.cu`: wave kernel identity remains 124 regs, 912 stack, and
  8752/19320/28072 B user shared, 29096 B physical, 2 blocks/SM, grid 140.
- `src/river_cfr.rs`: resource and launch contract remains the Stage7 path;
  the retired Stage8 direct selector is absent.
- Evidence: `../../data/formal_start208_stage8_retirement_20260803/stage7-relock_20260803/gate-summary.md`.

## 2026-08-03 Stage8 retirement

### 架構

Stage8 direct bucket-hand 的 compile selector、CUDA table/state、FFI/upload、
validator 與 M>256 card-prep branch 已精準移除。Stage7
`UP_NA2_FASTPATH` 與 Stage1-7 既有路徑不變；Stage8 raw/data evidence 僅作
退休 lineage 保留。速度狀態為 **NO-GO / neutral；retired**。

### 模塊

- `cuda/river_cfr.cu`：移除 Stage8 direct hand buffer、validator、upload/free
  與 lookup branch，保留 bucket-rank/prefix/fallback。
- `src/river_cfr.rs`、`src/gpu_types.rs`：移除 Stage8 host/FFI 欄位，恢復
  Stage7 ABI layout。
- Evidence: `../../data/formal_start208_stage8_retirement_20260803/` 與
  `../../data/formal_start208_stage8_direct_bucket_hand_20260803_adaptive_20260803_052340/aggregate-summary.md`。

## 2026-08-03 Stage8 direct bucket-hand isolated adaptive formal

### Architecture

The locked native CUDA DIRECT=0/1 binaries completed three sequential formal
pairs with identical Stage5/Stage7 flags. The direct lookup and rank fallback
passed all correctness/resource gates; pair-median core improvement was
`0.751143%`, while the separate absolute-median-derived value was `0.866001%`.
Speed status is NO-GO/neutral and no large batch was run.

### Modules

- `cuda/river_cfr.cu`: formal runtime exercise of direct lookup and fallback.
- `src/river_cfr.rs`: unchanged upload/free contract and shared resource path.
- Evidence: `../../data/formal_start208_stage8_direct_bucket_hand_20260803_adaptive_20260803_052340/aggregate-summary.md`.

## 2026-08-03 Stage8 direct bucket-hand controlled GPU smoke

### Architecture

The locked r2-final native CUDA A/B binaries passed the controlled GPU smoke.
DIRECT=0 and DIRECT=1 shared the Stage5/Stage7 resource and topology flags;
the only selector difference was the direct hand companion layout. Wide
M>256 wave and M<=256 fallback smoke both passed. This is a reviewer-ready
smoke result, not a production solve or formal start208 run.

### Modules

- `cuda/river_cfr.cu`: exercised existing direct bucket-hand lookup,
  validation, and rank fallback paths without changing synchronization.
- `src/river_cfr.rs`: retained the existing FFI/upload/free contract.
- Resource gate: user `8752/19320/28072 B`, physical `29096 B`, `126 regs`,
  `0 spill`, `976 B` stack, `2 blocks/SM`, `grid=140` on both sides.
- Evidence: `../../data/formal_start208_stage8_direct_bucket_hand_20260803_r2/smoke_20260803_051240/summary.md`.

## 2026-08-03 Stage8 direct bucket-hand layout r2 P2 pre-smoke

### 架構

Stage8 r2 保留 direct-hand companion layout 與 producer equality，修正 CUDA
validator 使用既有 `h_oop/h_ip` hand count 先做上界檢查，並只在 `M>256` 分支
形成 direct pointer，消除 M=0 空 vector 的 null pointer arithmetic。兩側
資源一致但為 126 registers，因此是 P2 exception/pre-smoke，不是 Stage7
resource parity，也未宣稱 reviewer GO。

### 模塊

- `cuda/river_cfr.cu`：direct validator、M>256 pointer scope、既有 upload/free。
- `src/river_cfr.rs`：只整理 Stage8 direct descriptor rustfmt hunk。
- Evidence：[Stage8 r2 summary](../../data/formal_start208_stage8_direct_bucket_hand_20260803_r2/summary.md)。

## 2026-08-03 Stage8 terminal direct bucket-hand layout (pre-review NO-GO)

### 架構

Stage8 的 `SLAB_GPU_DIRECT_BUCKET_HAND` 是 default-off strict selector，沿用
static bucket rank 的 offset/length contract，僅在 M>256 的 static card-prep
路徑使用 direct hand index；selector 0、small-M、hero/fallback 與既有同步
保持不變。本輪只完成 build、CPU contract 與 occupancy query；persistent
wave 為 126 registers，超過 reviewer `<=124` 門檻，因此不能宣稱 GO。

### 模塊

- `build.rs`、`cuda/river_cfr.cu`、`src/river_cfr.rs`：selector、CUDA
  table/state upload/free、device validator 與 direct lookup。
- `src/gpu_types.rs`：`showdown_bucket_hand` host descriptor；selector 0
  保持空且不配置 device buffer。
- Evidence：`data/formal_start208_stage8_direct_bucket_hand_20260803_prereview/`。

## 2026-08-03 Stage7 up-sweep na==2 fast path

### 架構

The strict default-off `SLAB_GPU_UP_NA2_FASTPATH` selector specializes only
the existing owner-node `rcfr_up_node` path when `na==2`. The expanded branch
keeps the original child-CFV loads, regret clamp/denominator order, strategy
and regret update order, and `grid.sync` caller structure. Selector 0,
`na!=2`, chance, terminal, locked, and non-owner mapping remain on the prior
path. No FFI, buffer, shared-memory, or layout change is involved.

### 模塊

- `build.rs`: strict 0/1 parsing, rerun metadata, cfg publication, and
  opt-in CUDA fail-close behavior.
- `cuda/river_cfr.cu`: two-action local expansion inside `rcfr_up_node`; no
  new synchronization or caller.
- `src/lib.rs`: public capability mirror and formal compile/runtime/source
  metadata checks.
- Existing formal topology evidence records nodes/action totals but not an
  `na` histogram; the Stage7 preflight therefore records no direct ratio.
- P1 correction: the two-action branch retains the original `ncfv=0.0f`,
  `+= sig0*cv0`, then `+= sig1*cv1` order. Pre-P1 harnesses are superseded.
- P1 r2 baseline/candidate smoke both passed native CUDA, resource, wide
  `M=1081`, and fixed-topology X/Y gates; formal production was not run.
  Evidence: `data/formal_start208_stage7_up_na2_fastpath_20260803/r2_p1/`.
- P2 formatting cleanup was limited to the nn-export assertion; changed r3
  binaries were rechecked with resource, wide, and X/Y smoke, all passing.
- The isolated adaptive formal then completed three valid production pairs with
  the same resource contract. Baseline SHA
  `E7473DD2408A99B3216FC9A6785F28F0115ACC072E98D0244C8B6572FAF1CE93` and
  candidate SHA
  `4A7AAA091AD41F52AB32431EBF34BE5565075618B4E9D599864E4F83046BFADA` passed
  all correctness/resource gates; median core improvement was `2.890330642%`
  and adaptive speed is GO. Runtime evidence:
  `data/formal_start208_stage7_up_na2_fastpath_20260803_adaptive_20260803/`.

## 2026-08-03 Stage6 cache static bucket offsets formal adaptive result

### Architecture

The Stage6 cache selector has passed the formal isolated adaptive A/B run on
the existing Stage5 dynamic-shared path. Baseline and candidate share
`STATIC=1`, `PREFIX=1`, `HERO=1`, `FUSED=0`, `DYNAMIC=1`, and `LB2=2`; only
`SLAB_GPU_CACHE_BUCKET_OFF` differs. CUDA resource allocation and launch
contract are unchanged.

### Modules

- `river_cfr.cu`: retains the selector-gated shared `cardOff[53]` cache and
  existing barriers/formulas.
- `build.rs`: supplies the locked native CUDA selector metadata used by both
  formal profiles.
- Formal result: all three pairs passed SHA/resource/correctness gates;
  user static/dynamic/total was `8752/19320/28072`, physical total `29096`.
- Evidence:
  `data/formal_start208_stage6_cache_bucket_off_20260803_adaptive_20260803/`.
  Median core improvement was `0.251407%`; pair spread crossed zero.

## 2026-08-03 Stage6 r3 fused-off contract correction

### 架構

The dynamic-shared Stage6 path remains the existing Stage5 layout. Cache
selector 1 is valid only with fused card prefix 0, because the fused path does
not populate `ShowdownSmem.cardOff[53]`.

### 模塊

- `build.rs`: rejects cache plus fused compile opt-in before CUDA compilation.
- `river_cfr.cu`: remains unchanged; no algorithm, ABI, or shared layout change.
- R3 dynamic resource/correctness evidence:
  `data/formal_start208_stage6_cache_bucket_off_20260803_r3/`.

## 2026-08-03 Stage6 cache static bucket offsets

### 架構

Stage6 adds a strict default-off compile capability. For static bucket,
card-prefix, fused-off global calls with M>256, the first 53 threads cache
the existing local bucket offsets into ShowdownSmem.cardOff[53]. The
existing raw-fill barrier remains the publication point, and selector 0
retains the Stage5 path.

### 模塊

- Build capability: SLAB_GPU_CACHE_BUCKET_OFF is parsed, cfg-defined, and
  passed to CUDA with no-CUDA opt-in failure.
- Kernel: card prefix and hero query read the existing shared offsets only
  under selector 1; no FFI, device buffer, dynamic shared, or arithmetic
  contract changes.
- Range proof: the existing m <= u16::MAX contract bounds the copied
  2*m span below i32::MAX.
- Evidence: data/formal_start208_stage6_cache_bucket_off_20260803/.
- R2 validation evidence is in
  `data/formal_start208_stage6_cache_bucket_off_20260803_r2/`; selector0 and
  selector1 passed the offset/descriptor and minimal GPU correctness/resource
  smoke gates without changing static shared resource usage. Formal production
  start208 was not run.

## 2026-08-03 Stage5 dynamic shared showdown production isolated GO

### 架構

Stage5 production keeps the dynamic shared showdown layout strict opt-in.
For global M>256, the helper reports user static/dynamic/total bytes and
the physical total adds the 1024-byte driver reserve. Occupancy and launch
use the same checked byte contract.

### 模塊

- CUDA kernel: dynamic pref and cardCfr layout with the existing barriers
  and fused-off Stage4 path.
- Resource helper: separates user bytes from physical driver-reserved bytes.
- Evidence: data/formal_start208_stage5_dynamic_shared_20260803/.
- Three valid pairs passed; median core improved 4.441197% and wall improved
  3.953693%. Stage5 remains strict opt-in; formal speed threshold is separate.

## 2026-08-02 Stage5 dynamic shared showdown (build/test only)

### Architecture

`SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN=1` is a strict opt-in requiring static card
buckets and card prefix. The candidate keeps Stage4 hero=1/fused=0. For the
global `M>256` path, the persistent kernel declares 16-byte-aligned dynamic
shared storage and maps it to `f64 pref[sd_cap]` followed by
`f64 cardCfr[2*sd_cap]`; `str` and `cardStr` are null. The default path keeps
the existing per-block global scratch allocation. A single checked
`24*sd_cap` helper result is passed to occupancy and cooperative launch; an
overflow or capacity violation fails closed.

### Modules

- `build.rs` and `src/lib.rs`: strict flag, no-CUDA fail-close, cfg, and
  capability metadata.
- `cuda/river_cfr.cu`: dynamic shared declaration, layout mapping, helper,
  occupancy/launch wiring, and resource timing value.
- Evidence target: `data/formal_start208_stage5_dynamic_shared_*_20260802/`.

## 2026-08-02 Stage5 P1 dynamic shared preflight/resource correction (build/test only)

### Architecture

`slab_river_wave_occupancy` now receives the actual `sd_cap` and calls the
same dynamic-byte and safe-total helpers used by the persistent-wave launch.
Occupancy, grid, shared-block limit, and limiter mask therefore describe the
same static-plus-dynamic allocation; block, SM, and overflow violations fail
closed.

### Modules

- `cuda/river_cfr.cu`: shared-byte validation, occupancy outputs, and runtime
  static/dynamic/total resource profile.
- `src/river_cfr.rs`: synchronized FFI signature and typed occupancy result.
- Evidence target: `data/formal_start208_stage5_dynamic_shared_*_r2/`.

## 2026-08-03 Stage5 r2 A-B runtime gate stop

### Architecture

The single A baseline run reached the CUDA helper and reported actual
static/dynamic/total shared bytes `8744/0/8744`. The locked A resource
expectation was `9768/0/9768`, so the sequential runtime gate stopped before
candidate B. No kernel or ABI change was made in this run.

### Modules

- `cuda/river_cfr.cu`: the existing helper supplied the actual preflight
  resource values used for the gate.
- Evidence: `data/formal_start208_stage5_dynamic_shared_20260802/ab_run1_*`.

## 2026-08-02 Stage4 fused card prefix isolated A/B runtime

### Architecture

The matched native CUDA run used the same static card buckets, card prefix,
hero bounds, topology, and `whole` component semantics for fused=0 and fused=1.
The candidate preserved resource identity at 2 blocks/SM, 124 registers,
8744 static shared bytes, and 0 dynamic shared bytes, but was slower in this
single isolated spot.

### Modules

- `cuda/river_cfr.cu`: fused card prefix was exercised only in the candidate
  binary; no ABI or scratch change was observed.
- `src/lib.rs`: compile capability identity matched runtime `fused_card_prefix`.
- Evidence: `data/formal_start208_stage4_fused_card_prefix_20260802/ab_run1_*`.

## 2026-08-02 Stage4 fused card prefix (build/test only)

### Architecture

`SLAB_GPU_FUSED_CARD_PREFIX=1` is a strict opt-in requiring static card
buckets and card-bucket prefix. In `rcfr_showdown_parallel`, only the
static/prefix `M>256` path directly loads each existing bucket-rank CFR row,
accumulates f64 inclusive prefix values in `g.cardCfr`, skips the redundant
raw-fill/intermediate prefix barrier pair, and keeps the final unconditional
barrier. The fused flag is compile-time guarded and does not alter FFI, ABI,
buffers, scratch, or hero formulas.

### Modules

- `build.rs`: strict flag parsing, dependency gate, rerun metadata, and CUDA
  numeric define.
- `cuda/river_cfr.cu`: fused card prefix with the Stage3 path retained for
  `M<=256` and fused-off builds.
- `src/lib.rs`: public compile capability constant/function.
- Evidence: `data/formal_start208_stage4_fused_card_prefix_20260802/`.

## 2026-08-02 Stage3 runtime attribution phase/whole/hero (three-run GO)

### Architecture

Three native CUDA runs used the locked Stage3 harnesses and explicit LB2=2
environment gate. The raw event profile remains diagnostic; no spans or local
f values are added across selectors.

### Modules

- phase_r2 reports native phase event shares and four-wave block geometry.
- whole and hero_query report selector-specific total cycles, calls, spans,
  registers, shared memory, and topology.
- Evidence: data/formal_start208_stage3_runtime_attribution_20260802/.

## 2026-08-02 Stage3 profile attribution fresh build evidence (GPU not run)

### Architecture

The three Stage3 profile targets were freshly compiled through the CUDA build
path with CUDA 13.1, native sm_120 ptxas output, and launch-bound minimum two
blocks/SM. The phase/global selector settings are compile-time evidence; no
device workload was launched.

### Modules

- CUDA build evidence records no_cuda=false, ptxas register maximum, zero
  spills, and selector/profile flags for each target.
- Evidence: the three data/formal_start208_stage3_*_20260802/ directories.

## 2026-08-02 Stage3 r4 three-run aggregate

### Architecture

The CUDA runtime evidence repeats the same compiled A/B pair in reverse order
without changing the harness or env. All six resource and correctness gates
passed; the aggregate speed result is separate from the existing formal
threshold.

### Modules

- `river_cfr.cu` remains unchanged by the runtime experiment. Every run kept
  `124` registers, zero spills, two blocks/SM, grid `140`, and shared `8744`.
- Evidence and per-run preflights are under
  `data/formal_start208_stage3_hero_bounds_20260802_r4/`.

## 2026-08-02 Stage3 r4 isolated A-B runtime

### Architecture

The matched CUDA runtime exercised the Stage2 static/prefix path and the
corrected static/prefix/hero-bounds path once each. Both runs used the same
whole selector, profiles off, LB2 `2`, and native resource gate. No CUDA code
was changed by the experiment.

### Modules

- The heartbeat confirms A/B `124` registers, `0/0` spills, `2` blocks/SM,
  grid `140`, shared `8744`, and hero bounds bytes `0/0` versus
  `454344/454344` per player.
- X/topology/hash and Y correctness are recorded in
  `data/formal_start208_stage3_hero_bounds_20260802_r4/`; the formal speed
  threshold is a separate `NO_GO` diagnostic.

## 2026-08-02 Stage3 r3 rc995 root correction: empty pair segments

### Architecture

The shared CUDA init validator now follows the host `saturating_sub(2)` pair
contract. Segment lengths `0` and `>=2` are valid; only `1` fails closed.
The hero and opponent counts become zero for empty segments, and the related
strength/sentinel/bounds loops are skipped for that side. Opponent bucket
offsets and ranks still validate against the resulting count, including zero.

### Modules

- `cuda/river_cfr.cu`: minimal validator contract correction; no kernel
  algorithm, flat layout, ABI, or synchronization change.
- r2/r3 raw incident artifacts remain unchanged. Fresh r4 build/check lineage
  is under `data/formal_start208_stage3_hero_bounds_candidate_20260802_r4/`.
- r4 native CUDA fingerprint is
  `56003CE2287318ECE1BFBB528A5405E4E381825B7DE25AAB2F7E721CC8AEA301` with
  ptxas `124` registers and zero spill stores/loads; no `no_cuda` cfg was used.

## 2026-08-02 Stage3 r3 isolated A-B runtime

### Architecture

The corrected hero-bounds build was run once after the static/prefix baseline.
The baseline completed; the hero-bounds candidate stopped with CUDA `rc=995`
before solve output. No algorithm or synchronization change was made during
the runtime experiment.

### Modules

- The r3 candidate heartbeat proves compile/runtime `STATIC_HERO_BOUNDS=1`,
  topology preflight, `124` registers, `0` spills, and LB2 `2` before the stop.
- Evidence and the no-rerun decision are in
  `data/formal_start208_stage3_hero_bounds_20260802_r3/`.

## 2026-08-02 Stage3 incident correction: final bucket boundary

### Architecture

The CUDA init validator consumes the same per-pair static bucket layout as the
host builder and kernel: 53 offsets, 52 card buckets. Its validation loop now
stops at `card < 52`, so `off[card]` and `off[card+1]` are safe for the final
pair. No FFI, ABI, buffer, synchronization, or kernel arithmetic changed.

### Modules

- `cuda/river_cfr.cu`: one validator-bound correction from 53 to 52.
- Existing wide host/source checks provide the final `1326*53-1` boundary
  proof; r2 failed artifacts remain untouched.
- r3 build/check evidence: `data/formal_start208_stage3_hero_bounds_candidate_20260802_r3/`.

## 2026-08-02 Stage3 static hero bounds (GPU not run)

### Architecture

`SLAB_GPU_STATIC_HERO_BOUNDS` is a strict default-off compile flag. `1` is
accepted only with static card buckets and the in-place card prefix. The CUDA
build emits the numeric define and fails closed for opt-in CUDA/toolkit errors;
Rust and the formal driver retain the compiled capability and reject runtime
mismatch. The host upload appends two per-player pointer/length pairs. In the
existing `M>256` static+prefix global showdown path, each hero CSR item loads six
`u16` bounds instead of six binary searches. Existing f64 operations, tie and
two-card exclusion semantics, barriers, scratch, small-M, hero0, and default
paths are unchanged.

### Modules

- `build.rs` and `src/lib.rs`: strict flag parsing, rerun-if-env, CUDA define,
  public compile capability, and opt-in no-`no_cuda` behavior.
- `src/gpu_types.rs` and `src/river_cfr.rs`: flat host vector plus append-only
  FFI fields; hero0 null/0 and hero1 exact length checks; partial init cleanup
  follows the existing free path.
- `cuda/river_cfr.cu`: device allocation/free, opponent-relative CSR and bucket
  rank validation, and compile-selected hero bounds load in the existing global kernel.
- Evidence: `data/formal_start208_stage3_hero_bounds_20260802/` and r2
  correction evidence in `data/formal_start208_stage3_hero_bounds_20260802_r2/`; candidate
  ptxas persistent wave was `124 registers / 0 spill / LB2=2` with native CUDA
  and no `no_cuda` cfg. No GPU runtime was executed.

## 2026-08-02 Stage2 global component selector (GPU not run)

### Architecture

`SLAB_GPU_PROFILE_GLOBAL_COMPONENT` is a strict compile-time selector with
numeric values `whole=0`, `overall_prefix=1`, `card_prep=2`, and `hero_query=3`.
The default whole interval retains the existing function-entry/final-barrier
counter update. Component intervals use the same
`SlabGlobalShowdownBlockTiming` record and existing barrier boundaries; no new
barrier, runtime branch, FFI/ABI field, buffer, or numeric operation is added.

### Modules

- `build.rs`: reruns on selector changes, validates the selector and global
  dependency, and emits the numeric CUDA define. Opt-in CUDA compilation stays
  fail-closed.
- `cuda/river_cfr.cu`: records overall-prefix, card-prep, or hero-query timing
  at the existing function/barrier boundaries; whole remains the default.
- Resource evidence: all four fresh builds are native CUDA 13.1 with no
  `no_cuda` cfg, ptxas max `122` registers, `0` spill stores/loads, and LB2
  (`__launch_bounds__(256, 2)`). ptxas max shared memory was `424` bytes;
  global showdown scratch allocation and its ABI remain unchanged.
- Evidence: `data/formal_start208_stage2_global_component_*_20260802/`.

### 2026-08-02 Stage2 global component selector runtime

#### Architecture

The four compiled selector variants were run sequentially once each. The
existing global timing counter reported the selected interval only; no CUDA
source, synchronization, ABI, buffer, or numeric path was changed during the
runtime experiment. All variants retained `122 registers / 0 spill / 2
blocks-SM`, static shared `8776`, and dynamic shared `0`.

#### Modules

- `cuda/river_cfr.cu`: selected whole, overall-prefix, card-prep, and
  hero-query counter intervals at the already-defined boundaries.
- Evidence: `data/formal_start208_stage2_global_component_20260802/{whole,overall_prefix,card_prep,hero_query}/`;
  aggregate `aggregate-metrics.json` and `aggregate-summary.md`.

### 2026-08-02 Stage2 sequential A/B rounds 2 and 3

#### Architecture

No CUDA source or compile configuration changed during the additional formal
runs. The locked baseline remained `125 registers / 0 spill / 2 blocks-SM`;
the locked static-plus-prefix candidate remained `124 / 0 / 2`, with grid
`140` and `sd_cap=805`. All six reports retained the same board, chart, union,
slot, and topology hashes.

#### Modules

- The existing `cuda/river_cfr.cu` prefix path was exercised through the
  candidate harness only; no new kernel or ABI was introduced.
- Evidence is under `data/formal_start208_stage2_prefix_20260802/`, including
  the two round summaries, aggregate metrics, postflights, and artifact
  manifest.

### 2026-08-02 Stage2 static card-bucket inclusive prefix (GPU not run)

#### Architecture

`SLAB_GPU_CARD_BUCKET_PREFIX` is a strict `0|1` build flag with default `0`.
Prefix `1` is rejected unless static card buckets are also enabled, and the
Rust/CUDA opt-in path fails closed instead of using `no_cuda`. Only the
existing `M>256` static-descriptor global showdown path changes: after the
existing `cardCfr` fill barrier, 52 threads each walk one `[bucket_off[c],
bucket_off[c+1])` segment and write an f64 inclusive prefix in place, then one
new `__syncthreads()` releases the hero phase. Hero exclusion uses lower bound
`first >= hero_strength` and upper bound `first > hero_strength` over
`bucket_rank -> so[rank+1].strength`. Empty buckets return zero. No scratch,
host metadata, ABI, driver, warp scan, hero bounds, small-`M`, or f64 formula
change was introduced.

#### Modules

- `build.rs`: validates the new flag, emits `cfg(slab_gpu_card_bucket_prefix)`, reruns on the environment change, defines the CUDA macro, and makes prefix/static opt-ins fail closed on CUDA compilation failure.
- `src/lib.rs`: exposes the compile-time prefix capability query without changing the FFI ABI.
- `cuda/river_cfr.cu`: owns the guarded in-place prefix and binary-bound hero exclusion; the prefix-0 branch retains the Stage1 direct scan.
- Evidence: `data/formal_start208_stage2_prefix_20260802/summary.md` and `fingerprint.md` record the build matrix, harness identities, native CUDA/no-`no_cuda`, ptxas `124/0/0` candidate resource gate, scratch `24`/`30` contract, and host-only tests.

### 2026-08-02 Stage2 sequential A/B run1

#### Architecture

The approved static-off/static-plus-prefix binaries were exercised through the
existing formal matched-probe harness exactly once each. Both used native
CUDA 13.1, grid `140`, `sd_cap=805`, and LB2 `2`; candidate retained
`124/0/0` ptxas resources and baseline retained `125/0/0`.

#### Modules

- `cuda/river_cfr.cu`: executed the existing static-off baseline and Stage2 prefix candidate paths; no source change occurred during the run.
- Evidence: `data/formal_start208_stage2_prefix_20260802/ab_run1-summary.md`, `ab_run1_baseline/`, and `ab_run1_candidate/` contain command/env/log/exit/wall and raw probe artifacts.

### 2026-08-02 Stage2 phase attribution runtime

#### Architecture

The wave phase profile was enabled with global showdown profiling disabled.
Four event records covered waves `223..226`; every record retained 140 phase
blocks and 140 buffer blocks. The existing static-prefix scratch contract and
ABI were unchanged.

#### Modules

- `cuda/river_cfr.cu`: phase timing capture and per-block phase buffers.
- `src/river_cfr.rs`: phase profile ABI and resource fields.
- Evidence: `data/formal_start208_stage2_phase_attribution_20260802/` contains
  the E3 identity, runtime preflight, raw probe artifacts, postflight, and
  weighted attribution summary.

### 2026-08-02 Stage2 gate correction (GPU not run)

#### Architecture

This correction changes no CUDA data flow or arithmetic. It formats only the
static invalid-value build hunk, updates the compile-failure comment, and
revalidates that default-off failures may use `no_cuda` while any
profile/static/prefix opt-in failure is a hard build error.

#### Modules

- `build.rs`: independent invalid-static and fake-nvcc opt-in gates both exit `101`; fake-nvcc has no `no_cuda` cfg.
- Evidence: `data/formal_start208_stage2_prefix_20260802/gate-correction/` contains raw rejection logs, exit files, rustfmt residuals, and SHA recheck.

### 2026-07-30 Stage1 static card buckets (GPU not run)

#### 架構

`SLAB_GPU_STATIC_CARD_BUCKETS=1` is a strict compile-time opt-in. The Rust `SlabRiverInit` and CUDA `SlabRiverInit` append matching descriptor pointers and lengths after the existing fields; `GpuStrengthItem` size assertions guard the shared item ABI. `slab_river_init` uploads per-player `bucket_off` and `bucket_rank`, `make_term_tables` exposes them to the kernel, and `slab_river_free` releases the device allocations. With `0`, descriptors are empty and the legacy allocation/launch path remains active.

#### 模塊

- `build.rs`: validates `SLAB_GPU_STATIC_CARD_BUCKETS=0|1`, emits the candidate CUDA define, and rejects CUDA/nvcc/compile failures for any opt-in.
- `src/gpu_types.rs`, `src/river_cfr.rs`, `src/lib.rs`: own host descriptor storage, append-only FFI wiring, and the compile-time capability query.
- `cuda/river_cfr.cu`: for `M>256` candidate global showdown, reads CSR ranks through static buckets into `cardCfr`; it removes only the legacy card count/position atomics and static strength scatter. The prefix scan, hero lookup, barriers, small-`M` function, and numerical accumulation order are retained. Candidate workspace is `24*grid*sd_cap`; default is `30*grid*sd_cap`.
- `slab_river_init`: in static mode, the fixed `1326*53` offset length remains required and the final offset must equal `bucket_rank_len`; mismatch returns `995` before upload.
- Evidence: `data/formal_start208_static_buckets_20260730_r1/` contains fresh formal baseline/candidate harnesses, SHA-256, ptxas `125/0/0` and `124/0/0`, wide descriptor tests, mode/invalid tests, scoped check, and diff check. No GPU was run.

### Opt-in nvcc FMAD diagnostic (2026-07-29)

`build.rs` keeps the CUDA compilation path single-source and adds one validated opt-in environment switch: `SLAB_GPU_NVCC_FMAD=false` passes only `--fmad=false` to nvcc. The default/off path does not add the flag; Cargo reruns when the switch changes. The switch is intended for an independent target directory and does not alter kernel source, launch bounds, math, data layout, or production binaries.

**職責**:GPU 後端。**Phase G** 證 toolchain(nvcc/FFI/cudart 全鏈);**Phase 1** 把 **river-only 完整 DCFR+ 迭代迴圈**搬上 GPU(狀態常駐、每迭代零 PCIe),對**鎖定的 CPU 引擎/oracle 容差驗證**(GPU float ≠ 逐位元,容差 1e-4)。

**鐵律**:**不動已驗證的 CPU 引擎**(`slab-cfr`/`slab-equity` 留作 oracle/對照);GPU 為**平行重實作**。隔離:僅 `slab-*` + repo 外 `_refs/` oracle。`slab-equity`(data-only)**不**依賴本 crate;GPU 選用經 `slab-cfr` 的 `gpu` feature。

**no-CUDA fallback**:`build.rs` 偵測不到 CUDA → 輸出 `cfg(no_cuda)` + 編空 stub(FFI 回 `Err(-1)`),`cargo build --workspace` 在無 GPU 機器仍綠。

### Phase 1 — river 全-CFR-on-GPU(D2 megakernel 的具體化)

**前提**:river-only spot → **0 chance 節點**(無 chance fanout/同構;延後 Phase 2)。節點僅 hero-decision / opp-decision / terminal。

**對齊 CPU `solve_recursive`(非壓縮 f32 路徑)**:把 CFR 遞迴拆成 **3 個拓樸序 sweep**,每 sweep 一 thread = 一個「手欄」(column),拓樸序保證欄內依賴 → 跨 thread 無依賴、**單 sweep 內免 barrier**:

1. **down-sweep**(一 thread = 一 opp 手,拓樸序):opp 節點以 regret-match σ 乘進 reach 下傳、hero 節點 reach 原樣 → 填 `d_cfreach[node_id][opp_hand]`(規格 pitfall #4)。
2. **terminal-reduce**(複用 S3 device fn):讀 `d_cfreach` 行 → 寫 `d_cfv` 行;**直接 O(N) 去牌分類**(與 CPU `terminal_fold`/`terminal_showdown_norake` 的去牌包含-排除**數學等價**:`reach = Σ_{對手手不含 c1/c2} cfreach`;同手項對 (c1,c2) 對手的修正、該手必含 c1 → 去牌跳過自然抵銷;showdown 同手強度相等→兩趟皆排除)。f64 累加器對齊 CPU。無效 hero 手由 cfv 預歸零保持 0。
3. **up-sweep**(一 thread = 一 hero 手,**反拓樸序**):hero 節點 node CFV=Σσ·child + DCFR+ 累積策略(`cum·γ+σ`)/遺憾(`cum·(α|β)+cfv[a]−nodeCFV`,α|β 取舊 cum 符號)更新;opp 節點 node CFV=Σ child(σ 已折進 reach);單動作節點 passthrough 不更新。

**關鍵不變式 / 對齊細節**:
- **regret/strategy 行距 = owner 手數**(opp 節點 H_opp、hero 節點 H_hero),**非** cfreach/cfv 緩衝行距 `max_h`(兩者僅 246-手玩家巧合相等)→ device fn 以 `reg_stride` 區分。
- 兩玩家趟 + 各 sweep **單一(預設)stream 序列**(規格 pitfall #3,嚴禁分流 race)。
- **α/β/γ 由 Rust `DiscountParams`(已驗證 CPU 端)算好傳入**,GPU 不重寫折扣排程。
- 拓樸序 + 終端清單以 host BFS 於 `slab_river_init` 建好上傳(`d_topo`/`d_terminal_ids`)。
- 下載 = **原始累積格式**(`cum=cum·γ+σ`),CPU `compute_exploitability`/`current_ev` 再正規化(規格 pitfall #5)。

**S5 持久 kernel**(`rcfr_persistent`):單次 launch 跑 N 迭代,phase 間 `__syncthreads()` 當 grid-wide barrier。river 246 手 ≤ 256 threads → **1 block 足夠 → 免 cooperative-groups/grid.sync**(避開 WDDM 風險)。複用相同 `_hand`/`_node` device fn → 與逐迭代位元同(`s5_persistent_matches_per_launch`)。**但 S8 量得單 block 版反慢 6×**(1 SM/8 warps:序列化 17 終端、延遲無法隱藏)→ river 結構性太小、持久不救;**多 block cooperative-groups 版留 Phase 2**。

**驗證階梯(對 CPU/oracle)**:S1 SoA 抽取(節點/手數)、S3 終端 <1e-4、S4 1 迭代對 `solve_iteration(0)` <1e-4(+8 迭代 ≈1.2e-6)、**S7 主 gate**:GPU 2000 迭代 → 下載 → 寫回 CPU game → `compute_exploitability` 對 e2 oracle **≈6 位小數**(expl 0.003013、EV ∓7.22658、root 頻率)。

**速度(S8,release、2000 迭代)**:逐迭代 launch ~150µs/it(0.21×)、持久單 block ~894µs/it(0.04×)、CPU rayon ~34µs/it → river GPU 輸 CPU(launch-bound + 樹太小,如規格 §0 預測),不翻轉正確性 GO。

---

## 模塊

- `build.rs`: validates `SLAB_GPU_NVCC_FMAD` and adds nvcc `--fmad=false` only for the isolated opt-in diagnostic; default/off compilation remains unchanged.

### Rust(`crates/slab-equity-cuda/src/`)

| 檔案 | 公開 API | 說明 |
|------|---------|------|
| **lib.rs** | `trivial_vector_add`/`cuda_available`/**`cuda_mem_info`(free/total VRAM,GPU 預估提示用)**/`coop_grid_sync_probe`(P0 grid.sync 探針,回 `Result<(sum, blocks)>`);`pub use gpu_types::*`、`pub use river_cfr::GpuRiverSolver` | crate 入口 + Phase G/P0 FFI。 |
| **gpu_types.rs** | `GpuNode`/`GpuStrengthItem`(`#[repr(C)]`)、`GpuUploadData` | river 上傳資料的純資料型別(no_cuda 下亦可用);與 `.cu` 端 struct 同佈局。 |
| **river_cfr.rs** | `GpuRiverSolver`(RAII handle);`new`/`new_batched`(P4-B1 複本)/**`new_batched_spots(&[GpuUploadData])`(解庫 P0,per-slot 權重)**/`hand_counts`/`reduce_terminal_test`(S3)/`run_iteration`(S4)/`run_persistent`(S5)/`run_persistent_wave`(P1)/`download_strategy_regrets`/**`download_strategy_regrets_slot(slot)`(解庫 P0)**;診斷 `wave_occupancy()`、`bench_dense_terminal(...)`(M0 dense PoC microbench)、**`dense_terminal_eval(...)`(M1b dense 終端正確性 harness)** | 裝置狀態 RAII(Drop→`slab_river_free`)+ FFI 綁定(`#[repr(C)] SlabRiverInit`);no_cuda → `Err(-1)`。私有 `init_with_weights`(共用樹 + per-slot 串接權重)。 |
| **build.rs** | — | `cc`(cuda)→ `nvcc -arch=sm_120 -O3 -std=c++17 -Xcompiler=/utf-8`,編 `trivial.cu`+`river_cfr.cu`+`coop_probe.cu`、連 cudart;CUDA 偵測失敗 → `cfg(no_cuda)` stub。 |

`SlabGame::extract_gpu_upload_data()`(S1 抽取;P2 加 chance/iso/per-board 終端)在 **`slab-cfr/src/gpu_export.rs`**(`gpu` feature),非本 crate;gate `s1`–`s8`/`p1`/`p2a`/`p2b`(host 形狀)/`p2e`–`p2i`(turn+iso)/`p3a`–`p3c`(flop)/`p4`(速度)/`p4b1`(批次吞吐 + phase breakdown)/`p2f`/`p2h`/`p3b`(wave 收斂)/`b2_wide_river_*`(大sol global showdown 正確性)/`b2_wide_bench_gpu_vs_cpu`(大sol 速度)亦在該處。B2 平行終端由 oracle 收斂 gate(p2g/p2i/p3c/b2_wide_river_convergence)+ p2f/p2h/p3b/b2_wide_river_wave_converges(CI-fast 收斂)驗。

**解庫 dense 終端 R&D(M0→M1,取代 incl-excl 的演算法重設)**:M0 PoC(`bench_dense_terminal_t`/`bench_dense_tpr_t` + `slab_bench_dense_terminal`)證 **thread-per-hero-row + transposed arena `[v][h]` f32 = 非-bunching 5.2× / bunching 2.5×**(f64-acc 災難 ×1/64;warp-per-row 僅 1.3×;同板聚攏 L2 重用 grouped 36ms↔scattered 69ms 關鍵)。**M1b production kernel `dense_terminal_eval_k<Acc>` + FFI `slab_dense_terminal_eval`**:單板 thread-per-hero-row + transposed arena,FOLD=`payoff·Σreach·W`/SHOWDOWN=`Σreach·W·z`(z=win/lose/0 依強度),被阻擋英雄手整列 0→CFV=0。gate(在 `slab-cfr/src/gpu_dense_terminal.rs`)對 CPU `evaluate_*_bunching`:**f64-acc ~1e-7/bit-exact(數學+佈局證明)、f32-acc 3.27e-5(精度成本,遠優於 3e-3)**。M2 將以此 body 取代 `rcfr_terminal_block` 三支 incl-excl(bunching W=arena〔唯一可行法〕+ 非-bunching W=去牌 mask),wave 派工同板聚攏。bunching-OFF 保留 incl-excl 為 B=1 位元同決定性參照。

**M2 Step 1(首度 GPU bunching,river-only)**:`rcfr_dense_bunching_block`(block-cooperative thread-per-hero-row + transposed arena,full-H 空間)接進 wave —— `rcfr_terminal_block` 依 `GpuBunchTables.enabled` 分派(bunching→dense matvec、否則 incl-excl);wave kernel 加 `bt` 參數。上傳:`SlabRiverInit`/`slab_river_init` 加 per-board transposed arena + full-H by-hand strength(CSR by pair,off 長 1327)+ `bunching_num_combinations` + enabled 旗標(僅 enabled 時上傳;停用時 Rust 端空 Vec 懸空指標不解參考)。per-launch/single-block 參照路徑傳 `bunch_disabled()`(永走 incl-excl)。gate `m2_gpu_river_bunching_converges_to_cpu`(在 `slab-cfr/src/gpu_dense_terminal.rs`,#[ignore] release):GPU bunching 收斂到 CPU m2d Nash(expl 0.0022526、EV ∓6.911649、bunching_num_combinations 7297429)。非bunching → enabled=0 → incl-excl **位元同**(p1 B=1 bit-identity + p2g turn oracle 不變)。

**M2 Step 3(flop-initial 全解 = flop-lib 目標)完成**:`gpu_export.rs` chance `cf = base − bunching_num_dead_cards`(對齊 game.rs::chance_factor;`assert!` 防 u8 underflow)。`rcfr_dense_bunching_block` fold 改**三叉**(river→pair arena / turn→`arena_turn[turn_card]`〔CSR by turn card off 53〕/ flop→`arena_flop`〔單表〕);**pair/arena/str 解析移進 showdown 分支**(turn/flop-fold river_card==0xFF 不可進 gpu_card_pair_index → OOB)。`GpuBunchTables`/`SlabRiverInit`/`slab_river_init`/`free` 加 turn/flop arena。gate(gpu_dense_terminal.rs):`p3d`(turn-initial EV ∓7.003312 vs CPU ∓7.003328)、`p3e`(flop-initial EV ∓0.55515 vs ∓0.555152 Δ2.5e-6;三板態 fold + showdown + 2 層 chance + cf 43/42 全覆蓋)+ 非退化(策略差抓 fallback)。設計 + 對抗審查 workflow(wf_2eb7fe92 抓 3 HIGH:off-by-one 0..52、OOB fix、FFI 三層同序)。**剩餘**:Step 2 非bunching dense(valid-set+conflict mask,5.2× 速度);寬範圍 full-H arena 記憶體上限 → compact valid-set(未來);iso+bunching GPU 疊加。

**D 整合(register-block 終端,K=4)完成**:同板同型 ≤K 終端共用同一 arena 矩陣 W → 一次 load 跨 K reach 暫存器重用(GEMM 式)。`gpu_term_key=(turn<<9)|(river<<1)|is_fold`(**is_fold 入鍵必需**:river-fold 與 river-showdown 同板但 W 不同〔fold=純 arena;showdown=arena⊙sign〕,不可同 tile);`slab_river_init` 排序後切 ≤K 連續 tile(不跨鍵邊界)→ `d_tile_start`/`d_tile_count`/`num_tiles`(`Σcount==nt` fail-fast)。device fn **`rcfr_dense_bunching_block_kblock`**(代表節點解析 arena 段/型一次、`acc[K]`、per-k payoff/win-lose scalar、空段守衛、river_card==0xFF 防禦、runtime `k<count` 無哨兵);wave 終端相分派 `bt.enabled && !(phases&8)`→K-block 否則 per-terminal(bunching-dense 或 incl-excl,**非 bunching 位元同舊路徑**);`rcfr_persistent_wave` 加 `tile_start/tile_count/num_tiles` 參數;**`phases` bit3(8)= 驗證用「停用 K-block」開關**(走回 per-terminal dense → gate 逐位元比對 on/off)。**設計 workflow `wf_53bb8828`(4 facet + 4 對抗)→ GO_WITH_FIXES**;**與 per-terminal dense 逐位元相同**(同序累加 + scalar 施加位置對齊 + wave 無 atomic → 決定性 → 可 `==` 驗;gate `d_kblock_bit_identical_to_per_terminal` = 0 diff / 2.5M 值)。**效能**:flop-lib(961K)終端 140.30→88.98 ms/it = **1.58×**、整體 176.99→129.28 = **1.37×**、端到端 **49.76× vs CPU**(K=8 因暫存器壓力反退 1.12× → K=4 出貨)。`DENSE_KBLOCK_K` 一行 `#define` 可調。

**寬範圍 Part 1(compact valid-set arena)完成**:bunching arena/strength 由 **full-H(h_opp×h_hero,含 0-row)**改為 **compact valid-set(valid_opp×valid_hero,vr 序)** → 記憶體 ~×(valid/H)²(med 517→439MB、~33%@寬)、移除 full-H OOM guard。`gpu_export.rs` `build_block_compact`(只枚舉 `valid_indices_*` = term_valid 同源同序 + strength 同序壓縮)。kernel `rcfr_dense_bunching_block` + `rcfr_dense_bunching_block_kblock` 穿入 `tt`(GpuTermTables)、依板態解 `vh/vo/vH`(tt.vr/vt/vf bridge)、compact 索引 `abase[tv*vH_hero+th]`、bridge compact 位置→range 位置讀 cfr_row/寫 cfv(blocked hero 之 cfv 由相前 zero 保持 0)。**bit-identical 於 full-H**(丟 +0.0 項):p3d/p3e/m2 EV/expl/freq 逐字元不變、D K-block on/off 0-diff。寬範圍 SB vs BB 80% 全棧(+ Part 2 int16 arena + Part 3 int16 cfreach/cfv)實測 14.3GB fit 16GB(100% 18.8GB 需精簡樹)。

**寬範圍 Part 2(int16 arena)完成**:bunching arena 三表(river/turn/flop)`f32 → int16` + per-arena-type 全域 scale(`GpuBunchTables`/`SlabRiverInit`〔C+Rust〕/`SlabRiverState`/`GpuUploadData` 末端逐欄同序加 `*_scale[2]`)。host-only 量測(`lib_flop_arena_int16_quantize_check`)定錨:**arena 值恆整數(組合計數),max 1 家=259 / 2 家=58694 / 3 家=1.16e7** → `scale = if max≤32767 { 1.0 } else { max/32767 }`(`gpu_export.rs::quantize`,round+clamp[-32767,32767];先建 f32 compact 再量化+釋放暫存)。kernel `rcfr_dense_bunching_block`(+`_kblock`)內層讀 `(float)abase[..]`、scale 折進 per-terminal scalar(fold→`payoff*=ascale`、showdown→`win/lose*=ascale`;K-block 與 per-terminal 同位置)。**1 家蓋牌(現有全 gate)scale=1 → 位元等同 f32**(小整數於 int16/f32 皆精確 → m2/p3d/p3e 逐字元不變、D K-block 0-diff,不鬆任何 gate);**2+ 家量化相對誤差實測 ≤1.06e-4 « 0.5% pot**(gate `p3f_flop_2fold_bunching_int16_scale_converges`:2 家 scale≈1.42–1.49 GPU int16 解 → CPU f32 BR expl=0.0024、零和、非退化)。arena bytes 砍半(med 439→**220MB**);SB vs BB 80% 投影 **15.2GB ✓ FIT**(配 Part 3 int16 scratch)、100% 20.2GB ✗(需精簡樹)。**剩餘**:Part 3 fp16 cfreach/cfv。

**寬範圍 Part 3(fp16 cfreach/cfv 暫態 buffer,opt-in toggle)完成**:量測(debug FFI `slab_river_download_scratch` + `lib_flop_scratch_value_distribution`)→ cfreach/cfv **跨節點 ~20 數量級**(reach 沿樹乘性衰減)→ **線性 int16 不可行** → 改 **fp16**(指數涵蓋全範圍、均勻 ~0.05% 相對、無 scale/reduction)。`cf_ld<CF>/cf_st<CF>` helper(顯式特化;CF=float 編為 `p[i]`/`p[i]=v` **位元等同**、漏改 deref 在 `<__half>` 特化編譯期暴露;__half 用 `__half2float`/`__float2half_rn`)。wave device-fn 家族(`rcfr_down_node`/`rcfr_up_node`/`rcfr_terminal_block`/`rcfr_fold_block`/`rcfr_showdown_parallel`(_global)/`_seq`/`rcfr_dense_bunching_block`(_kblock)/`rcfr_persistent_wave`)模板化於 `CF`,**儲存式**(load half→f32、運算全 f32、store→half → 運算精度不變)。toggle:`fp16_scratch` 旗標 `GpuRiverSolver::new_batched_opts` → `SlabRiverInit`(C+Rust 末端 append)→ `SlabRiverState`(`d_cfreach`/`d_cfv` 改 `void*` + `esz=sizeof(__half)`)→ `run_wave_impl` `kfn` 選 `rcfr_persistent_wave<__half>`/`<float>`(占用率查詢+launch 同 kfn);非-wave 入口(run_iteration/run_persistent/download_scratch)fp16 回 `Err(990)`(f32-only 路徑,且 reduce_terminal 用自有 buffer)。**驗證**:V1 f32 預設**位元等同**(m2/p3d/p3e/p3f + d_kblock 0-diff → CF=float codegen 不變);V2 `lib_flop_fp16_scratch_converges`(**深樹 961K** 真觸發下溢):f32 expl 0.0628 vs fp16 0.0688、**EV Δ 6e-5**、同收斂平台;V3 `p3g_flop_2fold_int16_arena_fp16_scratch_converges`(int16 arena × fp16 疊加 → 不破壞性)。**scratch 砍半 → SB vs BB 80%(1061 手)= 15.2GB ✓ FIT 16GB**(100% 20.2GB ✗ 需精簡樹)。**寬範圍三部曲(compact + int16 arena + fp16 scratch)完成。**

### CUDA(`crates/slab-equity-cuda/cuda/`)

| 檔案 | 符號 | 說明 |
|------|------|------|
| **trivial.cu** | `slab_trivial_vector_add`、`slab_cuda_mem_info`(cudaMemGetInfo) | Phase G 向量加(toolchain 證明)+ VRAM 查詢(study UI GPU 預估;非鎖定檔,免動 river_cfr.cu)。 |
| **river_cfr.cu** | `slab_river_init`/`free`(生命週期 + host BFS 拓樸/終端清單 + scratch 配置)、`slab_river_reduce_terminal`(S3)、`slab_river_run_iteration`(S4)、`slab_river_run_persistent`(S5)、`slab_river_run_persistent_wave`(P1)、`slab_river_download`、`slab_river_download_scratch`(Part 3 量測唯讀) | river/turn/flop CFR kernel + FFI。Rust 端 `GpuRiverSolver::new_batched_opts(.,.,fp16_scratch)` 開 fp16(預設 `new`=f32)。device fn:`rcfr_fold_cfv`/`rcfr_showdown_cfv`(終端 per-hand)、`rcfr_downsweep_hand`/`rcfr_terminal_node`/`rcfr_upsweep_hand`(sweep body,per-launch/持久/wave 共用 → 位元同);薄 kernel `rcfr_downsweep`/`rcfr_terminal`/`rcfr_upsweep` + 持久 `rcfr_persistent` + **多 block grid.sync `rcfr_persistent_wave`(P1)**。**P2 chance**:`rcfr_down_node`/`rcfr_up_node` chance 分支(`reach/cf` + f64 代表和 + 同構 gather);`GpuIsoTables`。**P3 flop**:終端表 `(turn,river)-pair index`(`gpu_card_pair_index`,off 1327)+ flop-fold 單表 `vf`。**P4-B1**:`rcfr_persistent_wave` batch 維度 + `phases` 遮罩(診斷)。**B2 O(N) 終端**:`rcfr_fold_block`(block-cooperative incl-excl)、`rcfr_showdown_seq`(thread-0 序列,決定性參照)、**`rcfr_showdown_parallel`**(smem 全平行:prefSum 掃 + `ShowdownSmem` per-card atomic 散射 + 每 hero 查詢)、**`rcfr_showdown_parallel_global`**(大sol:`GpuShowdownScratch` global 緩衝 + chunked block-wide scan,M>256 走此、不再退序列);`rcfr_terminal_block` 統一入口(wave 用平行 showdown、per-launch/single-block 用序列);wave 終端相改 block-per-(batch,terminal)、傳 per-block global scratch slice。**D register-block**:`gpu_term_key`(turn<<9\|river<<1\|is_fold)切同板同型 ≤K tile(`d_tile_start/d_tile_count/num_tiles`)、device fn `rcfr_dense_bunching_block_kblock`(`DENSE_KBLOCK_K=4`,共用 arena 一次解析、`acc[K]` 跨 K reach 重用、per-k scalar、逐位元等同 per-terminal)、wave bunching 終端相分派 `bt.enabled && !(phases&8)`→K-block(bit3=驗證用停用開關)。**Part 1+2:arena = compact valid-set int16**(`GpuBunchTables.arena*` 為 `int16_t*` + `arena*_scale[2]`;kernel `(float)abase[..]`、scale 折進 per-terminal payoff/win-lose;1 家 scale=1 位元等同、bytes 砍半)。**Part 3:cfreach/cfv = fp16 暫態 buffer(opt-in toggle)**:wave device-fn 家族模板化於 `CF∈{float,__half}`,`cf_ld<CF>/cf_st<CF>` 儲存式(運算全 f32;CF=float 位元等同)、`run_wave_impl` 依 `s->fp16_scratch` 選 `rcfr_persistent_wave<__half>`/`<float>`(`d_cfreach`/`d_cfv` 改 `void*`、`esz=sizeof(__half)`);非-wave 入口 fp16 回 `Err(990)`。`slab_river_download_scratch`=唯讀 debug(量 cfreach/cfv 分布,fp16 拒絕)。`RCFR_MAXA=16`(僅 decision;chance≤48 用 f64);`RCFR_MAX_SD=256`(showdown smem 快路上限,>256 走 global scratch 全平行)。**節點鎖定(study UI lock/re-solve,2026-06-12)**:`SlabRiverState.d_locked` + `slab_river_upload_locked`(strategy 同佈局;**未鎖 (node,hand) = -1 哨兵**、鎖定手=正規化機率;null=清除);`rcfr_down_node`/`rcfr_up_node` 哨兵分支(`locked[off+h]≥0` → σ=鎖定分佈,up 端**跳過**累積策略/遺憾更新 = 凍結;未鎖手照常),參數穿線 thin/persistent/wave 全路徑(C 端 `locked` 指標**無 per-batch 偏移** → 僅 B=1 安全,resolve 恆 B=1);`locked=nullptr`(預設)→ 與今碼**逐位元同**(63 GPU 測試非回歸)。Rust 端 `GpuRiverSolver`(新增 `batch` 欄)`::upload_locked`:**B>1 + 非空鎖表 → `Err(992)`**(防未來批次 lib-build 走鎖定時 slot>0 誤讀 slot0 鎖表;Rust 層守門,不碰 river_cfr.cu);gate `gpu_locked_resolve_matches_cpu_locked`(部分鎖定 GPU vs CPU 受限解 EV 一致,見 [slab-cfr.md](./slab-cfr.md))。 |

### 已知噪聲

`cc` 內部 compiler-family 偵測探針(`nvcc -E`)印數行 build-script `cargo:warning`(第三方、build-time-only、不影響正確性;**rustc-level 0 warning**)。

---

## Phase 2 進度(turn/flop)

- ✅ **P0** grid.sync de-risk(`coop_probe.cu`,多 block cooperative kernel 於 RTX 5070 Ti/WDDM/Blackwell 可用)。
- ✅ **P1** BFS-wave 多 block `grid.sync()` 持久 kernel(`rcfr_persistent_wave`):平行 `(該層節點×手)`、層間 grid barrier,river 對 per-launch 位元同 → 可擴展大樹基礎。
- ✅ **P2** turn:**chance fanout**(`rcfr_down_node`/`rcfr_up_node` chance 分支)+ **花色同構**(被消去牌 gather perm 還原,等價 CPU `chance_sum_with_iso`)+ **per-board 終端表**。e2_turn(iso-OFF)+ x2(iso-ON,驗 perm 方向)皆對 oracle 收斂。
- ✅ **P3** flop:2 層 chance(turn-deal cf=45 → river-deal cf=44)+ **兩層花色同構**(走既有 chance gather kernel,無 kernel 改動)+ **三板態終端**(flop-fold/turn-fold/river)。唯一改動 = 終端表索引泛化:river/showdown 由 river-card(off 53)改 **(turn,river)-pair index**(`gpu_card_pair_index`,off 1327;統一三板態)+ **flop-fold 單表**(`GpuTermTables.vf`)。mono-flop 對 oracle 收斂(EV ∓1.2401);pair-indexing 對 river/turn/iso 非回歸。
- ✅ **P4** 真正速度裁決(`p4_bench_turn_flop_gpu_vs_cpu`,wave vs CPU rayon):turn-e2 **0.64×**、wide-mono-flop **0.72×**(GPU 輸)、narrow-mono-flop **3.19×**(贏,但因 CPU 22 手向量化差)。**BFS-wave grid.sync-barrier-bound**(~100µs/barrier × ~2·players·tree-depth;wide-mono 15.5ms/it ÷ ~150 barriers)→ 樹越深越輸。
- ✅ **P5** Phase 2 文件同步(本檔 + README changelog + codemap.md + 記憶)。
- ✅ **P4-B1** 批次吞吐 + phase 遮罩計時(`rcfr_persistent_wave` 加 batch 維度 + phases 遮罩、`new_batched`/`run_persistent_wave_phases`、`p4b1_*`):**否證 barrier-bound**(每-spot 成本對 B 幾乎不變)。**`p4b1_phase_breakdown` 鐵證瓶頸**:turn-e2 6427µs/it 中 **終端 reduce 96%**(6187µs)、barrier 1%、down 1%、up 2%;flop-mono 終端 73%。→ 真瓶頸 = **O(N²) 終端 reduce**(S3 直接法),CFR 核心(down+up)僅 3% 已遠快於 CPU。批次治不了 compute-bound。B=1/phases=7 位元同單-spot(非回歸)。
- ✅ **B2 O(N) 平行終端 reduce(去牌 incl-excl)**:**fold + showdown 皆全平行** —— `rcfr_fold_block`(Stage A atomic 散射建 minus[52]+sum、Stage B 每 hero O(1))+ `rcfr_showdown_parallel`(prefSum 平行 inclusive scan + per-card opp 桶 atomic 散射 + 每 hero 平行查詢)。終端 6066→2405(平行 showdown)→**705µs**(再平行 fold)(turn)→ **turn-e2 單-spot 3.64×/批次 B128 4.23×、flop 1.57×/~1.69× = GPU 大幅勝 CPU**。oracle 收斂全過。代價:atomic 散射**非決定性** → wave-vs-per-launch 位元同 gate 改收斂式(p2f/p2h/p3b→wave-converges、p1/p4b1 容差化)。fold parallel 旗標僅 wave 開(`sd!=null`);per-launch/single-block 留 thread-0 決定性參照。設計 workflow `wf_ab97a27e-ca5`。規格 [M3-Phase2-B2-terminal-ON-spec.md](../M3-Phase2-B2-terminal-ON-spec.md)。
- ✅ **B2-大sol 泛化(>256 手/board 也全平行)**:`rcfr_showdown_parallel_global`(`GpuShowdownScratch` 4 個 per-block 偏移的 global 指標 + **chunked block-wide inclusive scan** 支援 M>blockDim;小固定陣列 `cardOff/cardCnt/cardPos[53]`+chunk-total scratch 借 `sd->pref` 續用 smem)**取代** 舊「>256 退 thread-0 序列」慢路。`slab_river_init` 掃 `term_strength_river_off` 算 `sd_cap=max(sol−2)`;`run_wave_impl` 配 `grid×cap`(僅 `sd_cap>256` 才配、否則 nullptr → 窄/中範圍零額外配置)。gate `b2_wide_river_*`(100% 範圍 river,**M=1081 ≫256** → 確走 global 路;CI-fast expl 0.005、release 2000 迭代 expl **0.00019** EV 零和)。**速度 `b2_wide_bench_gpu_vs_cpu`**:wide-turn(1128 手、M=1081、48-river fanout)**GPU 1.56× 勝 CPU**(深樹+寬 showdown 主場;narrow turn smem 快路 3.64× 更高、global 走 global memory 故較低但 >1);wide-river(river-only 小樹)0.14× 輸(無 fanout 餵不飽 SM、樹太小,非 showdown 慢)。adversarial review `wf_a714be93-95f`:3 候選 / **0 真實缺陷**。規格 §7。
- ✅ **解庫管線 P0**(架構 P0→P5 增量,設計 workflow `wf_c7e4b00b-c4b` 定案 = 同-topo co-residency 批次 + per-slot 表):**per-slot `initial_weights`**(B×H 串接、`slab_river_init` 配置、wave root-init 讀 `iw_opp[b*H+h]`)+ **`new_batched_spots(&[GpuUploadData])`**(slot 結構相等 assert + 權重串接)+ **per-slot 下載** `slab_river_download(...,slot)` / `download_strategy_regrets_slot`。gate `lib_p0_per_slot_weights_and_download`(兩 slot 同結構不同權重同 launch 各自收斂 Nash:expl0 0.0076/expl1 0.0095/cross 6.02)。B=1 位元同 + 4 heavy oracle 收斂 gate 全過(wave 路徑不變)。**關鍵**:slab 依範圍過濾手牌 → 不同範圍/board = 不同手集 → 多-board 批次須 per-slot 表(P3 紋理分桶)。非-wave 路徑(run_iteration/run_persistent)只解 slot 0(已記註)。
- ⬜ **解庫 P1–P5(未來)**:P1 等距偏移→前綴和(位元同)、P2 int16 GPU→儲存匯出橋 + 落盤格式、**P3 紋理分桶同尺寸群批次(真正多-board 紅利,turn B128 4.23×/flop B64 ~1.69× 級)**、P4 全異質 co-residency 二分派工、P5 可選常駐佇列 + stream 重疊。顆粒度/spot-set 範圍待使用者拍板。
- ⬜ **其他未來**:Linux/TCC(消 WDDM barrier 延遲,但 P4-B1 已證 barrier 非主因 → 效益有限);多 board 批次(吞吐已證對 compute-bound 無助益,僅省 launch)。
## Solver-lifetime wave workspace reuse (2026-07-23)

### Architecture

`SlabRiverState` optionally owns wave temporaries for the lifetime of one solver handle. With `SLAB_GPU_REUSE_WAVE_WORKSPACE` enabled through the Rust wrapper, `d_disc` is sized for the largest wave seen and the four large-showdown buffers are sized for the largest occupancy grid when `sd_cap > 256`; each wave still copies its discount data and the kernels write fresh scratch contents. The default path keeps the original per-wave allocation/free behavior. No global or cross-solver storage is used, and `slab_river_free` releases both modes safely after partial initialization or CUDA errors.

### Modules

- `cuda/river_cfr.cu`: lazy allocation/grow-only helpers, solver-owned pointers, destructor cleanup, and `SlabRiverWorkspaceStats` counters for allocations, grows, reuses, peak bytes, waves, and conditional showdown scratch.
- `src/river_cfr.rs`: minimum FFI setter/stats contract and `GpuRiverSolver::new_batched_spots_with_workspace_reuse`; normal constructors remain OFF.
- `slab-cfr/src/gpu_export.rs`: validated environment parsing and profile-only stats collection; production timing remains uninstrumented when no profile result is supplied.

The B16/sleep1ms ON candidate exercised both ordinary discount workspace reuse and the `sd_cap > 256` showdown scratch branch. Across three runs it recorded `62` allocations, `38` grows, `1231` reuses, `1281` waves, and a `548340`-byte peak. Correctness passed; performance remained `NO_GO`, so the switch stays OFF by default.
## CUDA Events 四-wave profile fallback (2026-07-28)

### 架構

`GpuRiverSolver::run_persistent_wave_profiled` is an opt-in profile-only FFI path. With `SLAB_GPU_CUDA_EVENT_PROFILE_MODE=on`, it creates two CUDA events on the existing default stream for exactly four global waves selected by the Rust wave profiler; the default/off path does not create, record, synchronize, or destroy CUDA events. Event timing is supplementary and does not claim achieved occupancy or bandwidth.

### 模塊

- `cuda/river_cfr.cu`: records alloc/H2D host preparation, full cooperative-kernel event elapsed time, launch geometry, dynamic/static shared memory, registers, active blocks, theoretical occupancy, and resource-limit candidates. Event or CUDA attribute failure returns `PROFILE_ERROR=995` and cleans up events/temporary buffers.
- `src/river_cfr.rs` and `slab-cfr/src/gpu_export.rs`: keep the C/Rust layout and select four global captures from the configured bounded skip (default `223`, with `skip=236` used by the validated rerun) without changing compute ordering.
- `slab-nn-export/src/lib.rs`: writes profile-only JSON/log metadata and keeps OFF/ON output parity as a separate correctness gate.

### Stage1 static card buckets A/B result (2026-08-02)

The fresh start208 sequential A/B exercised the `M>256` global showdown path with static descriptors enabled only in the candidate. The candidate reduced persistent-wave registers from `125` to `124` with zero spills, but production core increased from `41.8504025 s` to `44.4368584 s` and harness wall increased from `48.5500906 s` to `50.550875 s`. Correctness and existing numeric tolerance passed; the opt-in is therefore `NO_GO` for speed and remains off by default. Evidence is in `data/stage1_static_card_buckets_20260730/ab_run1-summary.md`.

The profiler parser now accepts any non-negative skip up to 1,000,000 when ON; 223 remains the default experiment value and count remains exactly 4. OFF returns before parsing the capture range and never creates events.

## Global-showdown clock64 attribution wiring (2026-07-29)

### Architecture

`SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN=1` is a strict opt-in compile/runtime gate. At the existing `rcfr_showdown_parallel_global` entry and exit, each block keeps a local interval and emits one bounded profile record; host code allocates, zeroes, copies, and exports the buffer only when the gate is enabled. Existing full-wave CUDA Events remain the total-device timing source. The default path has no profile allocation or output and keeps the existing ABI behavior. `clock64` intervals are valid within a block; cross-SM aggregate ratios are approximate and are not achieved occupancy or bandwidth measurements.

### Modules

- `cuda/river_cfr.cu`: clock64 entry/exit, per-block local accumulation, four-wave-capacity buffer bounds, opt-in lifecycle, and cleanup.
- `src/river_cfr.rs`: `repr(C)` wave timing fields and layout assertion for the C ABI.
- `slab-cfr/src/gpu_export.rs`: strict env parsing, bounded four-record collection, and default/zero initialization checks.
- `slab-nn-export/src/lib.rs`: profile-only JSON fields for global cycles, total cycles, call count, ratio, and enable state.

The isolated default/candidate build and ptxas transcripts are under `data/scratch_global_showdown_attribution_20260729/`. This closure performed no GPU execution.

## 2026-07-30 r3 start208 phase canary

### 架構

The one-shot phase-only canary used the existing `rcfr_persistent_wave` clock64 boundaries with compile-time global `0`, wave phases `1`, and CUDA event mode `on`. It captured only the bounded four-wave range `223..226`; no numerical path, synchronization, or kernel ABI was changed by the run. The measured phase result is a block-time proxy, not a wall-time critical-path measurement.

### 模塊

- `cuda/river_cfr.cu`: phase timing source and null-safe normal-wave capture path; reviewed resource fingerprint remains `126 regs / 0 / 0`, final image `SHARED=9800`.
- `src/river_cfr.rs`: unchanged FFI boundary used by the r3 candidate.
- Evidence: `data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attr_gpu_probe_20260730_r3/` contains preflight/postflight, raw probe, device-event overhead, validation, and hashes. Profile overhead was not independently measurable in the single profile-only run.

## Wave-phase clock64 attribution (2026-07-30)

### 架構

`SLAB_GPU_PROFILE_WAVE_PHASES=1` is a strict compile-time opt-in mutually exclusive with global-showdown attribution. The existing `rcfr_persistent_wave` keeps its original `grid.sync` boundaries and numerical order, while thread 0 accumulates short-lived clock64 intervals for total, down, terminal, and up in shared memory. At wave completion, each launch block writes one zero-initialized 32-byte record. Host code derives `other` by subtraction in the same clock domain, validates finite shares, phase ordering, closure, and complete block coverage, then the existing CUDA event elapsed times weight the four captured waves. Default/off has no phase allocation, copies, or output.

### 模塊

- `build.rs`: strict `0|1` parsing, rerun dependency, and global/phase compile-time mutual exclusion.
- `cuda/river_cfr.cu`: `SlabWavePhaseBlockTiming`, 32-byte static assertion, shared timing at existing boundaries, bounded/zeroed buffer, runtime event-on fail-close, and host share validation; errors return `995`.
- `src/river_cfr.rs`: `repr(C)` phase fields and 176-byte `GpuWaveEventTiming` assertion.
- `slab-cfr/src/gpu_export.rs`: runtime mode matrix, raw phase record checks, four-record cap, synthetic waves `223..226`, `140` block/buffer checks, closure, and event-weighted aggregate.
- `slab-nn-export/src/lib.rs`: `Off/Global/Phase` formal gate and phase-only JSON export with `[down, terminal, up, other]` names.

The earlier build evidence is `data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attribution_build_20260730/`; its missing-`cl.exe` resource statement is historical. The reviewed r2 candidate was rebuilt through `vcvars64.bat` with actual CUDA objects and ptxas output; the corrected resource gate is recorded under `data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attribution_candidate_20260730_r2/`. No GPU was run.

### 2026-07-30 formal start208 wiring

The formal driver now selects the existing event-aware Rust wrapper only when the package compile-time global profile is `1` and runtime mode is `on/1`; compile-time off/0 retains the event-off path. CUDA kernel and C ABI ownership remain unchanged, including four-wave bounds and zero initialization. The earlier no-`cl.exe` transcript is superseded for the r2 candidate by the `vcvars64.bat` build evidence.

### 2026-07-30 single GPU attribution result (historical pre-correction)

The reviewed profile=1/LB2=2 harness executed the start208 B16/500 probe once. CUDA event attribution captured four enabled waves `223..226`; each record reports finite nonzero global cycles, total cycles, calls, blocks, buffer blocks, and ratio. The historical pre-correction resource note said `125` registers/thread; the corrected r2 gate is `126` registers/thread, `0/0` spills, final `SHARED=9800`, and the same `32768` registers/block / `2 blocks/SM` occupancy gate. The earlier Amdahl interpretation of the weighted ratio is historical and withdrawn; no kernel or ABI source was changed by the run.

### 2026-07-30 start208 attribution accounting correction

`0.010801625` is inverse effective parallelism, not a wall-time fraction. The corrected block-time proxy is `0.661276173`, with per-wave values `66.731%/65.636%/66.378%/65.773%` and proxy elimination upper bound `2.9523x`. Since critical-path wall time was not measured, the current classification is `INCONCLUSIVE`. Lineage is in `start208_attr_block_time_correction.json` and `.md`; raw probe artifacts remain unchanged.
The correction JSON SHA-256 is `48CD185CAB8D21B5C428026600CB5207A1FD95B4F359C35816DB98706916C120`, recorded in `start208_attr_block_time_correction.sha256.txt`.

### 2026-07-30 build/test revalidation

The existing default-off and opt-in candidate artifacts remain valid for the current dirty source. Fresh workspace release checking and the non-GPU targeted tests passed. The r2 candidate `rcfr_persistent_wave` resource gate is `126` registers/thread, `0/0` spills, final `SHARED=9800`, and equivalent to the prior `125`/`32768`-register-block, `2 blocks/SM` gate. No CUDA kernel was launched.

## 2026-07-30 phase resource-gate correction

### Architecture

The preserved stop result remains immutable lineage only. The r2 gate compares register allocation by the actual `32768 regs/block` resource file: `126` and `125` registers/thread both satisfy the `<=128` threshold and retain `2 blocks/SM`; final image shared memory is `9800`, equal to r1, with zero spill stores and loads. This is a resource-evidence correction only; no kernel or numeric path changed.

### Modules

- `data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attribution_candidate_20260730_r2/stop-result.txt`: preserved historical stop record; not overwritten.
- `data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attribution_candidate_20260730_r2/resource-gate-correction.json`: latest correction lineage and non-GPU gate summary.
- Profile opt-in no-CUDA is fail-closed; `no_cuda` remains only the default-off fallback. Targeted mode/weighted/closure tests, invalid `101` cases, default-off check, and workspace release check are recorded beside the correction evidence.

## 2026-07-30 r3 P0 capture-direction correction

### Architecture

The r2 resource result remains valid, but r2 source acceptance was `NO-GO` because `run_wave_impl` compared runtime profile flags with pointer presence. r3 changes the guard direction only: a null capture pointer is legal under compile-enabled global or phase builds and skips collection; a non-null pointer fails with `995` only when the corresponding runtime request is not compiled. The profiled C entrypoint still rejects its required null output. No ABI, kernel synchronization, null guard, or numerical work changed.

### Modules

- `cuda/river_cfr.cu`: minimal global/phase capture guards in `run_wave_impl`.
- `data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attribution_candidate_20260730_r3/`: exact old/new condition lineage and fresh non-GPU build/test evidence; harness SHA `91DE3AC0646AFED838D1F294C5ED913ADA1C243DA6B792B3D654C23AEDC7839A`, correction JSON SHA `02A01B97A70994BD9A0A4CCDE9D6521153F2CA838751FC0471AB2E7318434543`.

## 2026-07-30 profile capture null-safety and opt-in build gate

### Architecture

Compile-time global/phase profile definitions remain available for the profiled ABI, but runtime capture is controlled independently by the output pointer. The normal unprofiled wave may pass `nullptr` even in an opt-in kernel build; the kernel then skips profile initialization, clock64 capture, and output writes without changing `grid.sync` or numerical work. The profiled C entrypoint still rejects a null output with `995`. When either attribution flag is compile-time enabled, missing CUDA toolkit, missing `nvcc`, and CUDA `try_compile` errors fail closed; default-off keeps the `no_cuda` fallback.

### Modules

- `build.rs`: validates toolkit/nvcc presence and makes opt-in CUDA compilation fail closed while preserving default fallback.
- `cuda/river_cfr.cu`: passes a null-safe local attribution pointer and gates phase clock capture on the per-wave output pointer; no new synchronization or numerical branch is added.
- `src/river_cfr.rs`: retains the existing C ABI and null-output `995` contract.

The previous statement that the phase candidate used `no_cuda` fallback is withdrawn. The candidate's Cargo build-script output contains actual CUDA objects, MSVC selection, and ptxas resources; fresh verification is recorded under `data/scratch_global_showdown_attribution_20260729/formal_start208_phase_attribution_candidate_20260730_r2/`.

## rcfr_persistent_wave launch-bounds A/B (2026-07-28)

### Architecture

`build.rs` is the single compile-time gate for `SLAB_GPU_LAUNCH_BOUNDS_MIN_BLOCKS`. The default value is `0` and emits the original `rcfr_persistent_wave` declaration. The isolated candidate value `2` applies `__launch_bounds__(256, 2)` directly to the existing kernel. Only the minimum-blocks annotation changes; block size, shared layout, kernel math, data layout, chunk, and divisor remain unchanged.

### Modules

- `build.rs`: fail-closed `0/2` validation, `rerun-if-env-changed`, candidate-only ptxas verbosity, and Cargo CUDA define propagation.
- `cuda/river_cfr.cu`: one macro at the existing `rcfr_persistent_wave` declaration; no duplicated kernel implementation.
- `data/scratch_gpu_launch_bounds_b16_20260728/`: isolated compile commands, objects, ptxas log, resource diagnostics, hashes, and result evidence.

The candidate resource gate passed with `128` registers/thread, `2` active blocks/SM, theoretical occupancy `33.3333%`, and zero spill stores/loads. Three sequential B16/sleep1ms/workspace-OFF/event-OFF runs produced median wall `30.1664731s`, median CUDA wave-call `0.4615279796875s/record`, complete-bin SHA `63941036...`, and full correctness/parity/safety PASS. The result is `CANDIDATE_GO` only; default remains disabled and no formal artifact was generated.

The production 256-record canary uses the same LB2 CUDA binary/resource fingerprint, with workspace reuse and CUDA event profile explicitly OFF. No CUDA kernel interface or runtime allocation path is changed by the canary-driver wiring.

## Serial-showdown-only cursor96 diagnostic (2026-07-29)

### Architecture

`build.rs` validates the opt-in `SLAB_GPU_SHOWDOWN_SERIAL` value (`off`/`0` or `1`), tracks it with `rerun-if-env-changed`, and defines `SLAB_GPU_SHOWDOWN_SERIAL=1` only for an isolated candidate build. `rcfr_terminal_block` receives one branch selector: only the existing persistent-wave call can set it, causing showdown terminals to reuse `rcfr_showdown_seq`; per-launch, single-block persistent, legacy, and default-off wave calls pass `false`. No algorithm copy or runtime/default allocation path is added.

### Modules

- `build.rs`: strict compile-time env validation and CUDA define propagation; FMAD remains unset/default for this diagnostic.
- `cuda/river_cfr.cu`: one selector on the shared terminal entry and one compile-time selector at the existing persistent-wave call; all wrappers continue through the shared `run_wave_impl` path.
- `src/river_cfr.rs`: no ABI or runtime change; the diagnostic consumes the existing formal probe and resource/VRAM evidence.

The serial candidate is cursor96/B16/500, workspace OFF, CUDA events OFF, and `PROBE_ONLY`; it is not a production candidate or a new formal data path.

## LB2 10k candidate consumer contract (2026-07-29)

### Architecture

The CUDA layer is consumed by the isolated `slab-nn-export` candidate through the existing B16 batched solve path. The candidate selects compile-time LB2 (`SLAB_GPU_LAUNCH_BOUNDS_MIN_BLOCKS=2`) while keeping workspace reuse and CUDA event profiling OFF, so the CUDA kernel interface, math, block size, shared layout, data layout, chunk, and divisor are unchanged.

### Modules

- `cuda/river_cfr.cu`: existing `rcfr_persistent_wave` LB2 annotation is the only candidate code-generation difference; no candidate-specific kernel copy or runtime branch is added.
- `src/river_cfr.rs` and `slab-cfr/src/gpu_export.rs`: existing batched solve/download and sleep validation provide the runtime contract; workspace/event instrumentation remains disabled.
- `slab-nn-export/src/main.rs`: candidate-only orchestration records generation timing and correctness evidence around the shared CUDA path; it does not alter CUDA ownership or calculation order.

The isolated candidate target is `target/launch_bounds_lb2_10k_20260729`; its output can become `VALID` only after the exporter gates pass. This section documents the consumer contract, not a production-default enablement.

## Formal-driver matched 16-record probe (2026-07-29)

### Architecture

The isolated probe reuses the existing `rcfr_persistent_wave` LB2 binary and `GpuRiverSolver` wave/resource helpers. It queries occupancy/resource and VRAM state without CUDA event creation, while the actual solve keeps block size, shared layout, kernel math, data layout, chunk, sleep, and divisor unchanged.

### Modules

- `src/river_cfr.rs`: existing `wave_occupancy` and VRAM query helpers supply the resource fingerprint; the probe does not alter the CUDA ABI.
- `slab-cfr/src/gpu_export.rs`: existing profiled batch wrapper supplies host/GPU/download/wave timing; OFF remains event-free and production-default.
- `slab-nn-export/src/lib.rs`: profile-only consumer records formal workload metadata and writes `PROBE_ONLY`/`PROBE_GO`/`PROBE_NO_GO` artifacts, never a valid training dataset.

The 4-record short probe used the existing LB2 binary/resource helper with no CUDA events. Preflight reported `2 blocks/SM`, `128 registers/thread`, static shared `8744`, grid `140`, and stable VRAM query; the run timed out after the B GPU solve stage at 60 seconds, with no CUDA/TDR error reported and no data prefix written.
# 2026-08-03 Stage10 up NA4 fastpath retired (NO-GO)

## Architecture

The temporary SLAB_GPU_UP_NA4_FASTPATH macro, build plumbing, and rcfr_up_node
na==4 branch were removed after a strict state gate found 3 differing raw
strategy/regret streams and 55 bytes. No NA4 selector remains.
The earlier one-pair speed screen measured preliminary core improvement
`+0.65016224%`; strict state failure blocks GO and no three-pair run occurred.

## Modules

- cuda/river_cfr.cu: NA4 guard and specialized owner branch removed; NA2/NA3
  and generic fallback remain.
- Resource evidence: both persistent waves were 126 regs/912 stack/0 local/
  9776 static shared, with 2 blocks-SM/grid140.
- Evidence: ../../data/stage10_up_na4_fastpath_20260803/state_bitexact_probe/.
