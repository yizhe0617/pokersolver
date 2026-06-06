# codemap — solver-lab(自足導覽)

> **隔離鐵律**:solver-lab 與 `pokersolver` / `TexasSolver` 程式碼**不互通**;本 codemap **自成一體、不指向也不被主專案 `codemap.md` 指向**(AGENTS.md §3/§5 的主專案同步規則不套用本資料夾)。
> 設計層藍圖見 [Phase1-架構設計書.md](./Phase1-架構設計書.md);逐里程碑改造計畫見 [改造計畫/index.md](./改造計畫/index.md);決策/查證/審查見 [決策摘要.md](./決策摘要.md)、[查證結果.md](./查證結果.md)、[審查備忘-R7.md](./審查備忘-R7.md)、[審查備忘-架構.md](./審查備忘-架構.md)。
> 本檔為**程式碼導覽**(crate/檔案/職責),反映**實際已實作的碼**(M1-A/B/C);模組細節見 `docs/codemap/<crate>.md`。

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

- **前端區(可自由改)**:`slab-ui/`(study UI;詳細前端由外部開發者做,見 [crates/slab-ui/M4B-前端交接.md](./crates/slab-ui/M4B-前端交接.md))。
- **後端區(鎖定,最嚴謹才動刀)**:`slab-core/eval/tree/bunching/equity/cfr` + 接口 `slab-cli`。前端與後端唯一介面 = **slab-cli JSON 契約**(視為不可變 API)。
- **後端改動協定**:對 oracle 錨點逐函式移植 → oracle 數值 gate → 多方對抗式驗證(0 confirmed)→ 0 warning + 非回歸。理由:解算器「排列錯一格 → 靜默算錯整個解」,門檻必須極高。詳見前端交接文件 §1-2 與 README changelog 的里程碑紀律。

## 狀態總表(2026-06-05,**M1 核心完成**:M1-A~G,river/turn/flop 三重對 oracle 數值驗收)

| crate | 職責 | 狀態 | 模組文件 |
|-------|------|------|---------|
| **slab-core** | 引擎共用型別(牌/範圍/動作/Game trait/量化/spot) | ✅ M1-A(+M1-X2 `Range::is_suit_isomorphic`) | [docs/codemap/slab-core.md](./docs/codemap/slab-core.md) |
| **slab-eval** | 手牌強度評估(7 取 5 位元法 + 4824 查表) | ✅ M1-A1 | [docs/codemap/slab-eval.md](./docs/codemap/slab-eval.md) |
| **slab-tree** | 下注尺寸語言 + 賽局動作樹建構 | ✅ M1-B | [docs/codemap/slab-tree.md](./docs/codemap/slab-tree.md) |
| **slab-cfr** | 引擎核心:遊戲狀態(SlabGame/SlabNode)+ DCFR+ 求解 + interpreter equity 讀回(root) | ✅ M1-C/D/E/F/**G**(river/turn/**flop**,2 層 chance)+ **M1-X1/X2/X3**(配置重用 / 花色同構 / rayon 3.4×)+ **M2-B/B2 bunching 整合**(river/turn/flop-initial solve,`bunching_num_*` + 同構 skip)+ **equity 係數表**(`bunching_coef_turn/flop`)+ **M4-1/M4-2/M4-3 interpreter 任意導覽節點 + 同構導覽**(`back_to_root`/`play`/`apply_history`/`strategy`/`expected_values`/`equity` 用 `interp_weights`+導覽板 + `cfvalues_ip`/`cfvalues_ip_c` + `apply_interp_swap`/`assign_zero_weights`〔同構導覽 **M4-3 非-bunching + M4-3b bunching**〕+ **M4-4 int16 interpreter(壓縮 decode)+ chance-node EV(`cfvalues_chance`)**;**interpreter 全鏈**對 oracle gate 通過)|→ **對 oracle:river 逐位元、turn 1e-4、flop 5e-6、同構 49→23 / 48→22、bunching EV(turn ∓7.003328 / flop ∓0.555152)、equity(WMEAN/樣本)皆一致** | [docs/codemap/slab-cfr.md](./docs/codemap/slab-cfr.md) |
| **slab-equity** | 終端 equity CPU 純函式(fold/showdown 2-pass) | ✅ M1-D | [docs/codemap/slab-equity.md](./docs/codemap/slab-equity.md) |
| **slab-bunching** | 精確 bunching 組合數(三相 inclusion-exclusion) | ✅ **M2-A 1-4 fold**(1-2 單執行緒;**3-4 AtomicF64+rayon 平行**,4-fold C(49,8)≈3.6GB + try_reserve 守衛;3-fold 黃金 + 3/4-fold oracle 整合驗收) | [docs/codemap/slab-bunching.md](./docs/codemap/slab-bunching.md) |
| slab-equity-cuda | CUDA C++ equity kernel + 粗界面 FFI | ⬜ M0 空殼 → **M3** | (待 M3 後補) |
| **slab-cli** | live 介面(stdio/JSON,進程邊界接回 pokersolver) | ✅ **M4-A**(常駐重用引擎;JSON 契約 solve/navigate/node/strategy/values;子進程 oracle gate;catch_unwind 韌性;隔離鐵律守) | [docs/codemap/slab-cli.md](./docs/codemap/slab-cli.md) |
| slab-ui | study UI(Tauri,自有風格) | 🟡 **M4-B 風格交付**(`design/` mockup.html〔felt & brass〕+ style-spec.md〔元件↔JSON 綁定〕;Tauri+Vue app 待裝工具鏈) | 見 [slab-cli.md §風格交付](./docs/codemap/slab-cli.md) |

## 建置/測試現況

- `cargo build --workspace` **0 warning**;`cargo test --workspace` **139 非-ignored 測試綠**(slab-core 63 + slab-tree 16 + doctest 2 + slab-cfr **37**〔+M4-1/2/3 interpreter〕 + slab-equity 6 + slab-eval 1 + slab-bunching 8 + **slab-cli 6**〔4 unit + 2 子進程 driver gate〕)+ heavy ignored oracle gate(含 m4_2/m4_3 interpreter)+ **16 個 ignored heavy gate**(slab-eval 133M;slab-cfr `e2_oracle_turn`/`e3_oracle_flop`/`m2d_oracle_river_bunching`/`x2_oracle_mono_flop`/`x2_oracle_turn_river_iso`/`m2b2_oracle_turn_bunching`/`m2b2_oracle_flop_bunching`/`m2a_oracle_3fold_flop_bunching`/`m2a_oracle_4fold_flop_bunching`/**`eq_oracle_flop_bunching`**/**`eq_oracle_turn_bunching`**/**`eq_oracle_mono_flop_bunching`**;slab-bunching `bunching_{1,2,3}fold_uniform`)。
- **架構審查(2026-06-05)**:M1 核心交叉瓶頸審查完成,修真 bug(allocate_memory all-in 跨街下溢)+ 優化路線圖(配置重用→同構→rayon→int16),見 [審查備忘-架構.md](./審查備忘-架構.md)。river/turn 可生產;**flop 實用化路線全數落地:✅ M1-X2 花色同構(turn-deal 49→23 / river-deal 48→22)+ ✅ M1-X3 rayon 平行(CellVec 內部可變,5 重 gate 77→22s ≈ 3.4×,結果逐位元不變、對抗式驗證 0 defect)**。flop 真實範圍 = 同構 13× × 平行 → 已具實用基礎(剩 int16 延 M3)。**✅ M2-B2 solve 路徑 bunching(2026-06-06)**:turn/flop-initial 接上精確 bunching(`bunching_num_turn/flop` + river 表同構 skip),2 條新 oracle gate(turn EV ∓7.003328 / flop ∓0.555152)+ 5 維對抗式驗證 0 finding;equity 係數表(interpreter 讀回端)延後。
- 另:heavy gate 以 `cargo test -p <crate> --release -- --ignored` 跑,皆綠。
- **數值驗收三重通過(M1 核心)**:① **river**:slab vs oracle(2000 迭代)**逐位元一致**。② **turn**(1 層 chance):賽局價值差 **1e-4**。③ **flop**(2 層 chance + 混合策略 + check-down showdown):對稱 spot Qh8d3c,slab −0.557298 vs oracle −0.557303(**差 5e-6**)、root 混合頻率 0.8267/0.1733 差 ~8e-5(`e3_oracle_flop_cross_validation`,ignored)。oracle harness = `_refs/postflop-solver/examples/slab_e{2_river,2_turn,3_flop}.rs`。**全後翻 HU 精確核心(bunching off)完成** → 下一步 M1-H(oracle fixtures)/ M1-X(壓縮·同構·rayon)→ **M2 bunching**。
- clippy:`cargo build` gate 為 0 warning;`cargo clippy` 另有既有風格債(slab-core/tree/equity/eval 各 lib、slab-cfr 測試輔助),屬另案清理,**非 E1b/E2 引入**(slab-cfr lib 本身 clippy 乾淨)。

## 核心設計決策(影響全域,詳見模組文件)

- **per-node storage**(slab-cfr):SlabNode 自帶 `strategy/regrets/cfvalues`,**非全域 storage+offset**。M1 核心為 `Vec<f32>`(零 raw pointer/RefCell/unsafe/全域別名,解 R5-H2/R7-RUST-2);**M1-X3 平行化**改為 `CellVec`(`UnsafeCell` 內部可變,**受控引入 unsafe**、對齊 oracle MutexLike)→ solver 持 `&[SlabNode]` 共享、chance fanout 平行;安全靠「單寫者/節點」不變量(每節點唯一路徑 + 不相交子樹 + 雙 pass 序列),經對抗式驗證 0 defect。契合 R7-ALGO-2 per-node int16 scale(int16 壓縮延 M3)。
- **牌編碼**:`Card.index() = rank*4 + suit`(0..51),與 oracle postflop-solver 完全一致 → 對照無轉換層(已逐值驗 `combo_index`)。
- **移植授權**:slab-eval 為 postflop-solver `hand.rs`+`hand_table.rs` 的 **near-verbatim port → AGPL 衍生作品**;其餘 crate 以「借演算法、單語言重寫」為原則(見 [NOTICES.md](./NOTICES.md))。
