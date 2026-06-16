# codemap — solver-lab(自足導覽)

> **隔離鐵律**:solver-lab 與 `pokersolver` / `TexasSolver` 程式碼**不互通**;本 codemap **自成一體、不指向也不被主專案 `codemap.md` 指向**(AGENTS.md §3/§5 的主專案同步規則不套用本資料夾)。
> 設計層藍圖見 [Phase1-架構設計書.md](./Phase1-架構設計書.md);逐里程碑改造計畫見 [改造計畫/index.md](./改造計畫/index.md);決策/查證/審查見 [決策摘要.md](./決策摘要.md)、[查證結果.md](./查證結果.md)、[審查備忘-R7.md](./審查備忘-R7.md)、[審查備忘-架構.md](./審查備忘-架構.md)。
> 🧠 **Tier B 研究線(2026-06-16;平行於 Phase 1。設計書 draft-0.5、M-B0 grounding gate A/B/C/D/G 全完成、M-B1 起步)**:DDLS + CFVnet 架構設計見 [docs/TierB-CFVnet-架構設計.md](./docs/TierB-CFVnet-架構設計.md)。DDLS 求解器置 `slab-cfr` 內 feature 模組(非獨立 crate;原 `slab-resolve` 已於 draft-0.3 移除);新 crate **`slab-nn`(已建:`CfvNet` 推論介面 + PBS 特徵化)** + **`slab-nn-export`(已建:資料產線 solved subgame root → (X=2920 PBS, Y=root CFV÷pot) → flat f32 `.bin` + JSON manifest)**。**`slab-nn` / `slab-nn-export` 皆不在 `default-members` → bare `cargo build` 不編、不傳染既有 workspace**;自有 TB-1~4 驗收;**絕不修改本 codemap 所列任何 oracle-locked 路徑**。
> 本檔為**程式碼導覽**(crate/檔案/職責),反映**實際已實作的碼**(M1 核心 river/turn/flop + M1-X 優化 + M2 精確 bunching + M4 interpreter 全鏈 + M3 GPU 全-CFR);模組細節見 `docs/codemap/<crate>.md`。

---

## 一句話架構

`Rust 引擎(slab-core 型別 → slab-tree 建樹 → slab-cfr DCFR+ 迭代,終端 equity 由 slab-equity[CPU]/slab-equity-cuda[GPU] 算)`;消費面 slab-cli(live)/ slab-ui(study)。Tier A+:HU 精確 + 精確 bunching(slab-bunching)+ GPU equity,**不訓神經網路**。

## Crate 依賴圖(workspace 9 crate)

```
slab-core ──┬─→ slab-eval ─┐
            ├─→ slab-tree   ├─→ slab-cfr ──→ slab-cli
            ├─→ slab-equity ┤        │
            ├─→ slab-bunching┘       └────→ slab-ui
            └─→ slab-equity-cuda(GPU,FFI;由 slab-cfr 在 M3 經 use_gpu 旗標選用)
```
- 鐵律(R4-H1/R7-ARCH):**slab-equity 為 data-only 純函式、不依賴 slab-equity-cuda**(避免 CUDA 傳染整 workspace);GPU 後端切換在 `slab-cfr::SlabGame::evaluate`。

## 貢獻邊界(前端 vs 後端)

- **前端區(可自由改)**:`ui/`(study UI 真前端,`slab serve` 供檔)+ `slab-ui/`(風格規格 design/;交接文件見 [crates/slab-ui/M4B-前端交接.md](./crates/slab-ui/M4B-前端交接.md))。
- **後端區(鎖定,最嚴謹才動刀)**:`slab-core/eval/tree/bunching/equity/cfr` + 接口 `slab-cli`。前端與後端唯一介面 = **slab-cli JSON 契約**(視為不可變 API)。
- **後端改動協定**:對 oracle 錨點逐函式移植 → oracle 數值 gate → 多方對抗式驗證(0 confirmed)→ 0 warning + 非回歸。理由:解算器「排列錯一格 → 靜默算錯整個解」,門檻必須極高。詳見前端交接文件 §1-2 與 README changelog 的里程碑紀律。

## 狀態總表(2026-06-07)= M1 核心(river/turn/flop 對 oracle)+ M1-X 優化(同構/rayon/配置重用/int16)+ M2 精確 bunching(1-4 fold + 三街 solve + equity 讀回)+ M4 interpreter 全鏈(導覽/同構/bunching/int16/chance)+ **M3 GPU 全-CFR(Phase 1/2 + B2 O(N) 終端 + 大sol global showdown)**

| crate | 職責 | 狀態 | 模組文件 |
|-------|------|------|---------|
| **slab-core** | 引擎共用型別(牌/範圍/動作/Game trait/量化/spot) | ✅ M1-A(+M1-X2 `Range::is_suit_isomorphic`) | [docs/codemap/slab-core.md](./docs/codemap/slab-core.md) |
| **slab-eval** | 手牌強度評估(7 取 5 位元法 + 4824 查表) | ✅ M1-A1 | [docs/codemap/slab-eval.md](./docs/codemap/slab-eval.md) |
| **slab-tree** | 下注尺寸語言 + 賽局動作樹建構 | ✅ M1-B | [docs/codemap/slab-tree.md](./docs/codemap/slab-tree.md) |
| **slab-cfr** | 引擎核心:遊戲狀態(SlabGame/SlabNode)+ DCFR+ 求解 + interpreter equity 讀回(root) | ✅ M1-C/D/E/F/**G**(river/turn/**flop**,2 層 chance)+ **M1-X1/X2/X3**(配置重用 / 花色同構 / rayon 3.4×)+ **M2-B/B2 bunching 整合**(river/turn/flop-initial solve,`bunching_num_*` + 同構 skip)+ **equity 係數表**(`bunching_coef_turn/flop`)+ **M4-1/M4-2/M4-3 interpreter 任意導覽節點 + 同構導覽**(`back_to_root`/`play`/`apply_history`/`strategy`/`expected_values`/`equity` 用 `interp_weights`+導覽板 + `cfvalues_ip`/`cfvalues_ip_c` + `apply_interp_swap`/`assign_zero_weights`〔同構導覽 **M4-3 非-bunching + M4-3b bunching**〕+ **M4-4 int16 interpreter(壓縮 decode)+ chance-node EV(`cfvalues_chance`)**;**interpreter 全鏈**對 oracle gate 通過)|→ **對 oracle:river 逐位元、turn 1e-4、flop 5e-6、同構 49→23 / 48→22、bunching EV(turn ∓7.003328 / flop ∓0.555152)、equity(WMEAN/樣本)皆一致** | [docs/codemap/slab-cfr.md](./docs/codemap/slab-cfr.md) |
| **slab-equity** | 終端 equity CPU 純函式(fold/showdown 2-pass) | ✅ M1-D | [docs/codemap/slab-equity.md](./docs/codemap/slab-equity.md) |
| **slab-bunching** | 精確 bunching 組合數(三相 inclusion-exclusion) | ✅ **M2-A 1-4 fold**(1-2 單執行緒;**3-4 AtomicF64+rayon 平行**,4-fold C(49,8)≈3.6GB + try_reserve 守衛;3-fold 黃金 + 3/4-fold oracle 整合驗收) | [docs/codemap/slab-bunching.md](./docs/codemap/slab-bunching.md) |
| slab-equity-cuda | CUDA C++ equity/CFR kernel + 粗界面 FFI | 🟢 **Phase 1 完成(S1–S8)= 正確性 GO**(Phase G toolchain;**river 全-CFR-on-GPU:3 拓樸序 sweep〔down-sweep reach/terminal-reduce/up-sweep DCFR+〕+ S5 單 block 持久 kernel + S7 對 e2 oracle ≈6 位小數〔expl 0.003013、EV ∓7.22658〕**,皆實機 RTX 5070 Ti)。**速度(S8)**:river GPU 輸 CPU(逐迭代 0.21× launch-bound、單 block 持久 0.04×、樹太小如預期)→ 不翻轉 GO。🟢 **Phase 2 完成(P0–P5)**:P0 grid.sync de-risk、P1 BFS-wave、**P2 turn chance fanout + 花色同構**、**P3 flop 2 層 chance + (turn,river)-pair 終端索引泛化** → **river+turn+flop 三街全-CFR 對 oracle 收斂**(turn ∓8.0387、x2-iso ∓2.1094、mono-flop ∓1.2401)。**P4 速度裁決**:現實 turn/flop **GPU 輸 CPU**(turn-e2 0.64×、wide-mono-flop 0.72×)。**P4-B1 批次實驗 + phase breakdown** 定位:終端 reduce 佔 96%、是唯一瓶頸(barrier 僅 1%;O(N²) 直接法下 turn 輸 0.64×)。**B2 = O(N) 平行終端 reduce(去牌 incl-excl)**:fold + showdown **皆全平行**(atomic 散射建 minus + prefSum 掃 + 每 hero 平行查詢)→ 終端 6066→**705µs**(turn)→ **turn-e2 單-spot 3.64×/批次 B128 4.23×、flop 1.57×/~1.69× = GPU 全-CFR 大幅勝 CPU**(oracle 收斂全過;代價 = atomic 散射非決定性,位元同 gate 改收斂式)。**B2-大sol 泛化**:`rcfr_showdown_parallel_global`(global scratch + chunked block-wide scan)讓 **>256 手/board 寬範圍 spot 也全平行**(取代 thread-0 序列慢路);gate `b2_wide_river`(100% 範圍 river,M=1081,2000 迭代 expl 0.00019、EV 零和)、adversarial review 0 真實缺陷 → 窄/中/寬範圍 showdown 皆全平行。**速度(`b2_wide_bench`)**:寬範圍 wide-turn(1128 手、M=1081)**GPU 1.56× 勝**(深樹+寬 showdown 主場);wide-river(river-only 小樹)0.14× 輸(樹太小、非 showdown 慢)。**正確性 GO、turn/flop 速度 GPU 大勝(批次愈大愈明顯,建解庫主場)**。**解庫管線 P0**(架構 P0→P5 增量,設計 workflow 定案):per-slot 權重 + per-slot 下載(`new_batched_spots`/`download_strategy_regrets_slot`)= 批次解多 spot 地基(gate `lib_p0_per_slot_weights_and_download`,兩 slot 各自收斂 Nash);**關鍵**:slab 依範圍過濾手牌 → 多-board/多-範圍批次須 per-slot 表(P3 紋理分桶,真正紅利)。 | (見 [模塊](./docs/codemap/slab-equity-cuda.md) + [規格](./docs/M3-Phase1-river-gpu-cfr-規格.md) + [改造計畫/M3.md](./改造計畫/M3.md) + [ROI 評估](./docs/M3-GPU-ROI評估.md)) |
| **slab-cli** | live 介面(stdio/JSON)+ **study UI HTTP bridge(`slab serve`)** | ✅ **M4-A**(常駐重用引擎;JSON 契約 solve/navigate/node/strategy/values;子進程 oracle gate;catch_unwind 韌性;隔離鐵律守)+ ✅ **節點鎖定協定**(lock/unlock/resolve;slab-cfr 鎖定 API;**per-hand 部分鎖定**〔零欄=不鎖〕+ **GPU kernel 鎖定重解**〔resolve gpu 旗標〕)+ ✅ **`slab serve`**(serve.rs:引擎執行緒 + 背景解算進度 atomics + 靜態檔/preflop 端點;解算中同步指令拒 409)+ 解庫(build-lib/lookup-flop/1755 canonical)+ preflop chart 查表 | [docs/codemap/slab-cli.md](./docs/codemap/slab-cli.md) |
| **slab-nn** 🧠 | **Tier B**:CFVnet 推論介面(`CfvNet` trait + `CfvOutput`)+ PBS 特徵向量化(2920 維硬契約) | 🟢 **M-B1 起步**:`pbs_features`(`pbs.rs`,2920 維 = 雙方 1326 reach + board 5×52 + street/position/pot_frac/spr/rake)+ `CfvNet`/`CfvOutput`(`lib.rs`);**僅依賴 slab-core**、7 測試綠、clippy 0;**不在 default-members**(bare build 不編);ort 推論後端為後續 `inference` feature | [docs/codemap/slab-nn.md](./docs/codemap/slab-nn.md) |
| **slab-nn-export** 🧠 | **Tier B**:CFVnet 訓練資料產線(solved subgame root → 訓練樣本 → 落盤) | 🟢 **M-B1**:`extract_training_pair(&mut SlabGame)`(X=`pbs_features` 2920 維、reach 經 `combo_index` scatter 到 1326;Y=`expected_value_per_hand`÷pot scatter 到 1326〔gate C raw root CFV〕)+ flat LE-f32 `.bin`(`RECORD_FLOATS`=5572/筆)+ serde JSON manifest;bin 驅動解 E2 river spot。依賴 slab-core/cfr/nn/tree、6 測試綠、clippy 0;**不在 default-members** | [docs/codemap/slab-nn-export.md](./docs/codemap/slab-nn-export.md) |
| slab-ui | study UI 風格規格(design/) | ✅ **真前端已交付(2026-06-12)**:實作落 **`ui/`**(vanilla 三檔,token 對齊 style-spec "felt & brass";座位圖選位→OOP/IP、52 牌 picker、13×13 策略/EV/EQ、runout 選牌、**節點鎖定/重解**、preflop 9 人桌分頁;第二輪加 **GTOW 逐層動作列 + Pio 可展開賽局樹 + 鎖定選格〔per-hand〕+ 翻前情境/碼深換算 + bunching checkbox/donk chips**;後續輪加 **翻前行動建構器 → GTOW 卡片式動作列〔直選位置=前位自動棄、點卡回溯改線〕+ bunching 13×13 拖曳塗選 + 重新開始檢視同步 + GPU 解算分塊讓渡防網頁凍結**;e2e + sonnet 審查團驗證)經 `slab serve` 供檔 —— 取代原 Tauri+Vue 計畫;本 crate `design/` 仍為風格唯一來源,src 為 M0 佔位 | [docs/codemap/slab-ui.md](./docs/codemap/slab-ui.md) |

## 建置/測試現況

- `cargo build --workspace` **0 warning**;`cargo test --workspace`(無 gpu feature)**143 非-ignored 測試綠**(slab-core 63 + slab-tree 16 + slab-cfr **37**〔含 M4-1~4 interpreter〕 + slab-equity 6 + slab-equity-cuda 2 + slab-eval 1 + slab-bunching 8 + **slab-cli 6**〔4 unit + 2 子進程 driver gate〕 + slab-ui 2 + doctest 2)+ **24 個 ignored heavy oracle/golden gate**(slab-eval 133M;slab-cfr `e2_oracle_turn`/`e3_oracle_flop`/`m2d_oracle_river_bunching`/`x2_oracle_mono_flop`/`x2_oracle_turn_river_iso`/`m2b2_oracle_turn_bunching`/`m2b2_oracle_flop_bunching`/`m2a_oracle_3fold_flop_bunching`/`m2a_oracle_4fold_flop_bunching`/`eq_oracle_flop_bunching`/`eq_oracle_turn_bunching`/`eq_oracle_mono_flop_bunching`/**interpreter `m4_2`/`m4_3`/`m4_3b`/`m4_4`〔chance_ev + int16 smoke〕**/**`m4_4_oracle_allin_chain_ip`〔all-in 鏈 oracle 數值 + cfvalues_ip 結構回歸〕/`m4_4_allin_chain_cfvalues_ip_int16`**;slab-bunching `bunching_{1,2,3}fold_uniform`)。
- **GPU 後端(`cargo test -p slab-cfr --features gpu`)**:slab-cfr 37→**54 非-ignored**(+17 GPU gate:river S1–S8 / p1 wave / p2a-b·p3a host+single-iter / p4b1 批次一致 / **`b2_wide_river_wave_converges` 大sol 收斂**)、ignored 20→**29**(+turn/iso/flop oracle 收斂 `p2g`/`p2i`/`p3c`、**`b2_wide_river_convergence_global_showdown`·`b2_wide_bench_gpu_vs_cpu` 大sol**、`p4`/`p4b1` 速度 bench)。GPU kernel/規格詳見 [slab-equity-cuda.md](./docs/codemap/slab-equity-cuda.md)。
- **架構審查(2026-06-05)**:M1 核心交叉瓶頸審查完成,修真 bug(allocate_memory all-in 跨街下溢)+ 優化路線圖(配置重用→同構→rayon→int16),見 [審查備忘-架構.md](./審查備忘-架構.md)。river/turn 可生產;**flop 實用化路線全數落地:✅ M1-X2 花色同構(turn-deal 49→23 / river-deal 48→22)+ ✅ M1-X3 rayon 平行(CellVec 內部可變,5 重 gate 77→22s ≈ 3.4×,結果逐位元不變、對抗式驗證 0 defect)**。flop 真實範圍 = 同構 13× × 平行 → 已具實用基礎(剩 int16 延 M3)。**✅ M2-B2 solve 路徑 bunching(2026-06-06)**:turn/flop-initial 接上精確 bunching(`bunching_num_turn/flop` + river 表同構 skip),2 條新 oracle gate(turn EV ∓7.003328 / flop ∓0.555152)+ 5 維對抗式驗證 0 finding;equity 係數表(interpreter 讀回端)延後。
- 另:heavy gate 以 `cargo test -p <crate> --release -- --ignored` 跑,皆綠。
- **oracle 驗收清單(M1-H)**:全部 20 個對 oracle 數值 gate 的索引(harness / spot / 涵蓋 / tol / 重現)見 [docs/oracle-gates.md](./docs/oracle-gates.md);黃金常數仍以**測試碼為單一事實來源**(清單只索引、不複製數字)。一鍵重生黃金值:[scripts/regen-oracle-goldens.ps1](./scripts/regen-oracle-goldens.ps1)(跑 `_refs` harness 印輸出)。
- **M3 GPU ROI 評估(2026-06-06)**:見 [docs/M3-GPU-ROI評估.md](./docs/M3-GPU-ROI評估.md)。實測終端 equity 僅佔 solve ~40-46%(Amdahl 天花板 ~2×)+ PCIe-bound 風險 + 現有 rayon 已 3.4× → **計畫中的 equity-FFI-offload 對單 spot 低 ROI、建議暫緩**(GPU 高價值用法 = 全 CFR on GPU / 多 board 批次,另案)。M3 動工與否待拍板。
- **數值驗收三重通過(M1 核心)**:① **river**:slab vs oracle(2000 迭代)**逐位元一致**。② **turn**(1 層 chance):賽局價值差 **1e-4**。③ **flop**(2 層 chance + 混合策略 + check-down showdown):對稱 spot Qh8d3c,slab −0.557298 vs oracle −0.557303(**差 5e-6**)、root 混合頻率 0.8267/0.1733 差 ~8e-5(`e3_oracle_flop_cross_validation`,ignored)。oracle harness = `_refs/postflop-solver/examples/slab_e{2_river,2_turn,3_flop}.rs`。**全後翻 HU 精確核心(bunching off)完成** → 下一步 M1-H(oracle fixtures)/ M1-X(壓縮·同構·rayon)→ **M2 bunching**。
- clippy:**`cargo clippy --workspace --all-targets` 0 warning(含 `--features gpu`)**。風格債已清(2026-06-07):機械可修者逐一修正(clone-on-copy / map_or / manual-strip / range-contains / is_multiple_of / bool-comparison / Default-field 等);已驗證引擎的**刻意風格**以 crate-level `#![allow]` + 理由註記保留(numeric index loop `needless_range_loop`、多參數熱函式 `too_many_arguments`、oracle 黃金常數全精度 `excessive_precision`、測試 setup `field_reassign`、防禦性 `.expect` `unnecessary_unwrap`、pedantic doc `doc_lazy_continuation`、查表常數 `large_const_arrays`、協定 enum `large_enum_variant`)。**全 bit-exact/oracle gate 通過 → 確認 0 行為變更**(e2 river 逐位元 + heavy 20 gate + bunching 1/2/3-fold goldens)。

## 核心設計決策(影響全域,詳見模組文件)

- **per-node storage**(slab-cfr):SlabNode 自帶 `strategy/regrets/cfvalues`,**非全域 storage+offset**。M1 核心為 `Vec<f32>`(零 raw pointer/RefCell/unsafe/全域別名,解 R5-H2/R7-RUST-2);**M1-X3 平行化**改為 `CellVec`(`UnsafeCell` 內部可變,**受控引入 unsafe**、對齊 oracle MutexLike)→ solver 持 `&[SlabNode]` 共享、chance fanout 平行;安全靠「單寫者/節點」不變量(每節點唯一路徑 + 不相交子樹 + 雙 pass 序列),經對抗式驗證 0 defect。契合 R7-ALGO-2 per-node int16 scale(int16 壓縮延 M3)。
- **牌編碼**:`Card.index() = rank*4 + suit`(0..51),與 oracle postflop-solver 完全一致 → 對照無轉換層(已逐值驗 `combo_index`)。
- **移植授權**:slab-eval 為 postflop-solver `hand.rs`+`hand_table.rs` 的 **near-verbatim port → AGPL 衍生作品**;其餘 crate 以「借演算法、單語言重寫」為原則(見 [NOTICES.md](./NOTICES.md))。
