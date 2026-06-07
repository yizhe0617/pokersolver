# oracle-gates — solver-lab 對 oracle 數值驗收清單(M1-H fixtures 收編)

> **單一事實來源原則**:每個 gate 的**黃金常數**(oracle 跑出的期望值)就**寫在測試碼裡**(`game.rs` 的 `const` 區),
> 本清單**不複製數字**(避免雙處漂移),只做**索引 / 出處 / 重現**的權威目錄。要核對某數字 → 去該 gate 的 `file:line`。
>
> **oracle = postflop-solver**(AGPL 參考,clone 於 repo 外 `C:\pokersolver\_refs\postflop-solver`,**不入 repo**,見隔離鐵律)。
> 每個 gate 的 ground truth 由對應的 **oracle harness**(`_refs/postflop-solver/examples/slab_*.rs`)跑出;
> harness 亦不入 repo(依賴 oracle crate),但本清單記錄其檔名 + 重現指令,任何人有 `_refs` clone 即可重生。

---

## 1. 共用重現環境(Rust 1.96)

所有 oracle harness 以**同一套**指令跑(只差 `--example` 名):

```powershell
$env:RUSTFLAGS="-A dangerous_implicit_autorefs"
cargo run --release --no-default-features --features rayon `
  --example <slab_XXXX> `
  --manifest-path C:\pokersolver\_refs\postflop-solver\Cargo.toml
```

對 oracle crate(`_refs/postflop-solver`)套過的 **2 處 Rust 1.96 相容微調**(一次性,非 slab 碼):
1. `lib.rs` 的 `mod file;` 以 `#[cfg(feature="bincode")]` 包住(跳過 bincode 2.x 破壞性變更)。
2. `RUSTFLAGS="-A dangerous_implicit_autorefs"`(消 1.96 的 dangerous implicit autoref lint)。

**一鍵重生全部 oracle 黃金值**:見 [`scripts/regen-oracle-goldens.ps1`](../scripts/regen-oracle-goldens.ps1)
(跑全部 harness、印輸出;改 golden 時據此更新對應測試的 `const`)。

**跑 slab 端 gate**(對照黃金值):
```powershell
# 非-ignored(預設會跑):cargo test -p slab-cfr
# 單一 heavy gate:
cargo test -p slab-cfr --release -- --ignored <gate_fn_name>
# 全部 heavy gate:
cargo test -p slab-cfr --release -- --ignored
# GPU 全-CFR gate(§2b,需本機 CUDA + gpu feature):
cargo test -p slab-cfr --features gpu --release -- --ignored <gate_fn_name>
```

---

## 2. CPU 引擎 gate 清單(20 個;`game.rs` 測試模組)

> GPU 全-CFR 後端的 oracle/收斂 gate 另列 §2b(`gpu_export.rs`,需 `--features gpu`)。

> `ign` = `#[ignore]`(heavy,需 `--release -- --ignored`);空 = 非-ignored(預設跑)。
> 黃金常數在各 gate 的 `const` 區(見 `L`),本表不複製。`tol` 多為 `pot*0.005`。

| # | gate fn(`game.rs:L`) | ign | oracle harness | spot(街/板/範圍/pot·stack/bet) | 驗的路徑 | tol |
|---|---|---|---|---|---|---|
| 1 | `e2_oracle_river_cross_validation` :2743 | — | `slab_e2_river.rs` | River Td9d6h/Qc/2c,167/246h,pot200/st900,60%·e·a vs 2.5x+donk50%,bunch off | **river solve 逐位元**(E2 首個數值里程碑):EV/動作頻率 | 1.0 |
| 2 | `m4_2_oracle_navigation_cross_validation` :2810 | — | `slab_m4_2_navigation.rs` | 同 E2 river,2000 迭代 | **interpreter 任意節點**:ROOT cfvalues/**cfvalues_ip**、NAV cfvalues_cache、equity(interp_weights) | EV 0.5 / EQ 0.005 |
| 3 | `m4_4_oracle_chance_ev_cross_validation` :2893 | ign | `slab_m4_4_chance_ev.rs` | Flop Qh8d3c,Ck→Ck→turn-deal chance,1000 迭代,無同構 | **chance-node EV**:storage 方 node.cfvalues、另方 cfvalues_cache | 1.0 |
| 4 | `m4_4_int16_interpreter_smoke` :2932 | ign | —(重用 m4_2 f32 golden) | 同 E2 river,壓縮,2000 迭代 | **int16 interpreter**:3 條 decode(cfvalues_ip_c/cfvalues_c/cfvalues_cache)對 f32 | 4.0 |
| 5 | `m4_4_oracle_allin_chain_ip_cross_validation` :2992 | ign | `slab_m4_4_allin_chance_ip.rs` | Flop Qh8d3c,15/15h,pot60/**st45(SPR0.75)**,bet75%=全下,all-in 鏈,1000 迭代 | **(A)** ROOT + all-in 進入點 EV 對 oracle;**(B)** all-in 鏈 chance 節點 cfvalues_ip **allocate⟺save 一致性** | 2.0 |
| 6 | `m4_4_allin_chain_cfvalues_ip_int16_smoke` :3101 | ign | —(白箱) | 同 all-in 鏈,壓縮,1000 迭代 | int16 變體 cfvalues_ip_c 一致性 + scale>0(encode 已執行) | — |
| 7 | `m2d_oracle_river_bunching_cross_validation` :3145 | ign | `slab_m2d_river_bunching.rs` | 同 E2 river + 1 家蓋牌(dead=2),2000 迭代 | **river bunching solve**:EV 對比無 bunching 證非退化(M2 里程碑) | 1.0 |
| 8 | `m2b2_oracle_turn_bunching_cross_validation` :3223 | ign | `slab_m2b2_turn_bunching.rs` | Turn-init Td9d6h/Qc,pot200/st900,1 家蓋牌,2000 迭代 | **turn bunching**:bunching_num_turn + turn fanout EV/freq | 1.0 |
| 9 | `m2b2_oracle_flop_bunching_cross_validation` :3310 | ign | `slab_m2b2_flop_bunching.rs` | Flop-init Qh8d3c,pot60/st200,1 家蓋牌,1000 迭代 | **flop bunching**(2 層 chance):bunching_coef_flop + EV | 0.3 |
| 10 | `m2a_oracle_3fold_flop_bunching_cross_validation` :3392 | ign | `slab_m2a_3fold_flop_bunching.rs` | Flop-init Qh8d3c,3 家蓋牌 F1/F2/F3(dead=6),1000 迭代 | **3-fold bunching 平行**(combine_par::<6>+phase2_par),非均勻 | 0.3 |
| 11 | `m2a_oracle_4fold_flop_bunching_cross_validation` :3466 | ign(very heavy ~4GB) | `slab_m2a_4fold_flop_bunching.rs` | Flop-init Qh8d3c,4 家蓋牌(dead=8),joint C(49,8)≈3.6GB,1000 迭代 | **4-fold bunching 平行**(combine_par::<8>),try_reserve 守衛 | 0.3 |
| 12 | `eq_oracle_flop_bunching` :3568 | ign | `slab_eq_flop_bunching.rs` | Flop-init Qh8d3c,1 家蓋牌,**不 solve** | **equity 讀回**:bunching_coef_flop + equity_internal_bunching | 0.005 |
| 13 | `eq_oracle_turn_bunching` :3591 | ign | `slab_eq_turn_bunching.rs` | Turn-init Td9d6h/Qc,1 家蓋牌,167/250h,**不 solve** | bunching_coef_turn + equity_internal_bunching(turn) | 0.005 |
| 14 | `eq_oracle_mono_flop_bunching` :3622 | ign | `slab_eq_mono_flop_bunching.rs` | Mono-flop Th8h5h,1 家蓋牌,iso turns,**不 solve** | bunching_coef_flop **iso-swap 分支** + equity swap 還原 | 0.005 |
| 15 | `e3_oracle_flop_cross_validation` :3870 | ign | `slab_e3_flop.rs` | Flop-init Qh8d3c,對稱 QQ,99,AQs,KQs 15/15h,pot60/st200,bet75%,1000 迭代 | **flop 全鏈**(2 層 chance + showdown,E3 里程碑):EV/freq 近逐位元(5e-6) | 0.3 |
| 16 | `x2_oracle_mono_flop_cross_validation` :3983 | ign | `slab_x2_mono_flop.rs` | Mono-flop Th8h5h,AA,KK,QQ,AKs 22/22h,turn-deal iso 49→23,1000 迭代 | **turn+river 同構**(X2):apply_swap、isomorphism_card_turn 消去 | 0.3 |
| 17 | `m4_3_oracle_iso_navigation_cross_validation` :4068 | ign | `slab_m4_3_iso_navigation.rs` | 同 X2 mono-flop,導覽 Ck→Ck→turn 2d(消去)→river 2s(消去)→showdown | **同構導覽**(非-bunching):turn_swap/river_swap、apply_interp_swap 正反、cfvalues_ip post-chance | EV 1.0 / EQ 0.01 |
| 18 | `m4_3b_oracle_bunching_iso_cross_validation` :4173 | ign | `slab_m4_3b_bunching_iso.rs` | 同 X2 mono-flop + 1 家蓋牌,導覽同 iso 路徑,1000 迭代 | **同構+bunching 導覽**:cache/equity_internal_bunching swap、assign_zero_weights bunching | EV 1.0 / EQ 0.01 |
| 19 | `x2_oracle_turn_river_iso_cross_validation` :4290 | ign | `slab_x2_turn_river_iso.rs` | Turn-init mono-flop Th8h5h+turn 2h,22/22h,river-deal iso 48→22,1000 迭代 | **river-deal 同構**(chance_iso Some(turn) 分支、isomorphism_swap_river) | 0.3 |
| 20 | `e2_oracle_turn_cross_validation` :4415 | ign | `slab_e2_turn.rs` | Turn-init Td9d6h/Qc,167/250h,pot200/st900,同 E2 bet,2000 迭代 | **turn-init**(48× river fanout):chance_factor=44、valid_indices_turn、turn-fold | 1.0 |

**非-ignored(預設 CI):#1 e2_river、#2 m4_2**(其餘 18 為 heavy `--ignored`)。

---

## 2b. GPU 全-CFR gate 清單(`gpu_export.rs`;需 `cargo test -p slab-cfr --features gpu`)

> M3 GPU 把整條 DCFR+ 迭代搬上 GPU(常駐、零 PCIe),對**鎖定 CPU 引擎/oracle 容差驗證**(GPU float ≠ 逐位元,故為**收斂/容差**而非位元同)。
> 下列「收斂對 oracle」gate **重用 §2 對應 CPU spot 的同一組黃金常數**(不另設 harness);大sol gate 以「exploitability→0(Nash)」為真值。完整 GPU gate 清單(含 host 形狀 / single-iter / wave-vs-per-launch / 速度 bench)見 [slab-equity-cuda.md](codemap/slab-equity-cuda.md)。

| gate fn(`gpu_export.rs:L`) | ign | 對應 §2 oracle | 驗的路徑 | tol |
|---|---|---|---|---|
| `s7_gpu_convergence_matches_oracle` :1475 | — | #1 e2_river | **river 全-CFR-on-GPU 主 go/no-go**:2000 迭代 → 寫回 CPU → expl/EV/freq 對 e2 oracle ≈6 位小數 | pot·0.005 |
| `p2g_turn_convergence_matches_oracle` :526 | ign | #20 e2_turn | **turn**(chance fanout cf=44 + per-board 終端):expl/EV ∓8.0387/root freq | pot·0.005 |
| `p2i_x2_iso_convergence_matches_oracle` :608 | ign | #19 x2_turn_river_iso | **river-deal 同構**(唯一驗 perm 方向):EV ∓2.1094 | pot·0.005 |
| `p3c_mono_flop_convergence_matches_oracle` :727 | ign | #16 x2_mono_flop | **flop 2 層 chance**(turn-deal 45 + river-deal 44 + 兩層 iso):EV ∓1.2401 | pot·0.005 |
| `b2_wide_river_convergence_global_showdown` :863 | ign | —(Nash) | **B2-大sol global showdown**:100% 範圍 river(M=1081 ≫256 → global scratch 平行)2000 迭代 expl→0、EV 零和 | pot·0.005 |
| `b2_wide_river_wave_converges` :847 | — | —(Nash) | 同上 CI-fast(300 迭代 expl<1.0;確認走 global 路 M>256) | <1.0 |

**非-ignored(預設,需 `--features gpu`):`s7_gpu_convergence_matches_oracle`、`b2_wide_river_wave_converges`**(其餘為 heavy `--release --ignored`)。

---

## 3. slab 端並排 example(`crates/slab-cfr/examples/`)

非測試,供與 oracle harness **同 spot 並排對印**(手動 debug 用):

| file | 對應 oracle harness | 用途 |
|---|---|---|
| `e2_river.rs` | `slab_e2_river.rs` | E2 river spot:印 exploitability/EV/root 動作頻率 |
| `e2_turn.rs` | `slab_e2_turn.rs` | E2 turn-init:48× river fanout |
| `e3_flop.rs` | `slab_e3_flop.rs` | E3 flop-init:2 層 chance + showdown |
| `m2d_river_bunching.rs` | `slab_m2d_river_bunching.rs` | M2-D river bunching:加 1 家蓋牌印 EV |

---

## 4. 更新 golden 的流程(SOP)

1. 改了後端(走完整協定)→ 既有 oracle gate 可能需新 golden。
2. 跑 [`scripts/regen-oracle-goldens.ps1`](../scripts/regen-oracle-goldens.ps1)(或單跑某 harness,見 §1)取新值。
3. 把新值更新進對應 gate 的 `const` 區(`game.rs`,見 §2 的 `L`)。
4. `cargo test -p slab-cfr --release -- --ignored <gate>` 確認綠。
5. 同步本清單(若新增/移除 gate 或改 spot)。

> 新增 gate 時:在 `_refs` 寫對應 harness(`slab_<name>.rs`)→ 跑取 golden → slab 端寫 gate(const + harness 檔名 + 重現指令註解)→ 在本清單 §2 加一列 → 把 harness 名加進 regen 腳本。
