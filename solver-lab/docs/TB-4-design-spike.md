# TB-4 設計 spike(方法 / gate / 工作量;**不含重運算**)

> 上層:[TierB-CFVnet-架構設計.md](./TierB-CFVnet-架構設計.md)(draft-0.5)| 狀態快照見 [../codemap.md](../codemap.md)
> 本檔只**定方法、gate、工作量估算**,供決定是否投入算力;**不跑訓練/大規模求解**。
> 撰於 2026-06-17(承 TB-2 in-dist 複量後)。

---

## 0. 一句話

TB-2 在單一淺 turn 樹上**已飽和**(品質差 6× 的兩個 CFVnet〔相對 RMSE 0.68 vs 0.107〕都 GO 且貼量測地板),**量不出網路品質**。TB-4 的任務 = 用**深樹 + 多 spot** 把「網路誤差」逼成「可被剝削的真實損失」,得出 Tier B 的**權威裁決**。

---

## 1. 為什麼需要 TB-4(問題陳述)

| 來源 | 事實 |
|---|---|
| 設計書 §M11 | `compute_exploitability` 在**已被 NN 近似的 arena 內**算 = 量不到對手針對 NN 邊界誤差的剝削 → **必要非充分**;真實品質權威指標**收斂到 TB-4**(對 Tier A 全樹 oracle 的 H2H)。 |
| 本 session 實證 | TB-2(`ddls_tb2_locked_resolve_exploitability`,鎖 turn + 精確 river)在 `tiny_turn_game` 上:random-range net `expl_ddls=0.0014`、in-dist net `0.0005`,**兩者都 GO 貼地板(~0.001% pot)**;root-strat L1 高達 0.42/0.536(策略離精確解很遠卻近不可剝削)→ **turn 均衡流形平坦、淺樹對 NN 誤差不敏感**。 |

**結論**:TB-2 已盡其用,但它的「GO」對網路品質不敏感。要分辨「NN 夠不夠好」,必須讓 **turn 策略的誤差有地方放大成可剝削度** —— 即**更深的 turn betting + 統計上夠多的 spot**。

---

## 2. 權威定義(引設計書 §6 gate 表)

| gate | 範圍 | 指標 | 門檻 | 型態 |
|---|---|---|---|---|
| TB-2 | 截斷博弈內(鎖 turn + 精確 river) | 全樹 `exploitability / pot` | ≤ **2% pot** | `#[ignore]`(已實作、已 GO) |
| **TB-3** | 特定 turn 子博弈**隔離** | `abs(EV_tierA − EV_tierB) / pot` per-node | < **3% pot** | `#[ignore]`、NN checkpoint |
| **TB-4** | **Tier B 策略 vs Tier A+ oracle** | **H2H EV delta** | < **5% pot** | `#[ignore]`、**release gate** |

---

## 3. 核心方法

### 3.1 主路徑 = 深樹 + 多 spot 的「全樹可剝削度」(TB-2 的嚴格推廣)

直接**復用** `ddls_tb2_locked_resolve_exploitability`(鎖 DDLS 解出的 turn σ̄ → 精確重解 river → 全樹 `compute_exploitability`),但改三件事:

1. **更深的 turn 下注樹** —— 現 `tiny_turn_game` 僅 2–3 動作。改用**完整 turn betting**(如 `60%, e, a` + `2.5x` raise + donk,對齊 exporter `river_tree_config` 的尺寸但套在 turn)→ turn 決策節點數量級上升 → **均衡流形不再平坦** → NN 把 turn 策略帶偏的誤差,會被精確 river best-response **抓出來變成可剝削度**。這是讓 TB-2 不飽和的關鍵旋鈕。
2. **多 spot** —— 從 in-dist 取樣器抽 N 個 turn spot(隨機 flop+turn board × charts.json 真範圍),每個跑一次 harness。
3. **聚合 + 基線** —— 每 spot 同時記 `expl_ddls`(NN)與 `expl_exact`(純精確解、同 resolve_iters,當收斂地板基線);看 **`expl_ddls − expl_exact`**(NN 真正多付出的可剝削度,扣掉迭代地板)。

> **為何這是對的指標**:鎖 turn σ̄_ddls + 精確重解 river = **完全模擬部署**(DDLS 運行時到了 river 本來就會重解下一街);量到的 `expl_ddls` 就是「NN 誤差害 turn 策略偏掉、再被完美對手剝削」的真實損失。深樹讓這個損失不再被流形平坦掩蓋。

### 3.2 次路徑 = 字面 H2H EV delta(設計書命名的指標,當 sanity)

讓 **Tier B 策略**(turn=σ̄_ddls、river=部署時重解)與 **Tier A+ 精確策略**在同一 spot **對打**,算雙方 EV;`H2H delta = Tier B 玩家相對 Tier A+ 玩家少賺的 EV / pot`。
- 可**解析計算**(非蒙地卡羅):兩邊策略都固定 → 沿樹傳 reach × 終端 payoff 求遊戲值,無隨機誤差。
- **關係**:`exploitability`(對最壞 best-response)≥ `H2H delta`(對固定的 Tier A+ 對手)。∴ **主路徑的 exploitability gate 通過 ⇒ H2H delta 必然遠在 5% pot 內**;H2H 只作直覺對照,不是更嚴格的關卡。

### 3.3 TB-3 當「便宜 de-risk 前哨」(建議先做)

**在投入完整多 spot 前,先用 1 個深 turn 樹跑 TB-3**:單 spot、isolated turn 子博弈,比 `abs(EV_tierA − EV_tierB)/pot` per-node。
- **目的 = 證偽假設**:「深樹能否讓 TB-2 不飽和?」如果深樹下 `expl_ddls − expl_exact` 與 L1 開始**正相關**(壞網路 → 高可剝削度),代表方法有鑑別力,值得擴多 spot;若仍飽和(深樹流形也平),代表**turn-initial 深度不夠** → 必須先建 flop-initial 深 DDLS(見 §7 風險),TB-4 才有意義。
- 成本極低(~1 深 spot),**先跑這個再決定是否投入完整 TB-4**。

---

## 4. 復用 vs 新碼

| | 內容 |
|---|---|
| ✅ **直接復用** | `ddls_tb2_locked_resolve_exploitability`(harness 核心)、`compute_exploitability`、`OnnxCfvNet`、`load_chart_ranges`(charts.json 真範圍)、ONNX 批次化(已 7.3×) |
| 🆕 **新碼 A:深 turn 取樣器** | `sample_turn_game_indist`(類比現有 river 版,但 **board=flop+turn 4 牌**、套**深 turn TreeConfig**;reuse charts ranges)。⚠️ 現 `sample_river_game_indist` 產 **river spot(5 牌)= 訓練分佈**,**沒有 turn-spot 取樣器** —— 這是 TB-4 的必建件。 |
| 🆕 **新碼 B:多 spot 驅動 + 聚合** | 迴圈 N spot → 每 spot 跑 harness + 記 `(expl_ddls, expl_exact, L1, pot)` → 聚合(mean / p90 / max)→ 報表 + gate。CPU rayon 跨 spot 可平行(如生成)。 |
| 🆕 **新碼 C(可選):字面 H2H** | 兩固定策略沿樹解析求遊戲值 → EV delta。 |

**隔離鐵律不變**:全寫 `ddls.rs` / 新 test-harness / `slab-nn-export`;**零動 `solver.rs` locked oracle**(復用既有 locked-solve 路徑,如 TB-2)。

---

## 5. Gate 設計(建議)

- **per-spot**:`(expl_ddls − expl_exact) / pot`(扣迭代地板的淨可剝削度)。
- **聚合三狀態**:
  - **GO**:`mean ≤ 2% pot` **且** `p90 ≤ 4% pot`(exploitability 為主、嚴格)。
  - **BORDERLINE**:mean 達標但尾巴(p90/max)超 → 加大 resolve_iters / 查壞 spot 類型。
  - **NO-GO**:`mean > 2% pot` → NN 品質不足,回去擴訓練資料 / 換架構。
- **字面 H2H(§3.2)**:`H2H delta < 5% pot`(設計書門檻),作 sanity,預期遠寬鬆。
- **決定性(設計書 H8)**:CPU EP + 固定 seed + 固定 model checkpoint,否則 gate flaky。

---

## 6. 工作量估算

### 工程(一次性)
| 件 | 估時 |
|---|---|
| 新碼 A 深 turn 取樣器 | ~0.5 天 |
| 新碼 B 多 spot 驅動 + 聚合 + 報表 + gate | ~0.5–1 天 |
| 新碼 C 字面 H2H(可選) | ~0.5–1 天 |
| **合計** | **~1–2.5 天** |

### 算力(每次跑)
- **每 spot**:DDLS solve(NN-bound;深 turn 樹估 ~1–3 min,已含 ONNX 批次化)+ 精確全樹重解基線(深 turn 樹 exact,秒~分)≈ **~1–3 min/spot(CPU)**;GPU 可砍 solve 段(深 turn 樹夠大,GPU 划算)。
- **TB-3 de-risk**:~3–10 深 spot → **~10–30 min**。
- **完整 TB-4**:50–200 spot → **~1–8 hr CPU**(GPU 更快);可 rayon 跨 spot。
- 訓練**不需重跑**(用現有 `cfvnet_1m_indist.onnx`;若 NO-GO 才回去擴資料)。

---

## 7. 前提 / 風險 / 未解(**最重要**)

1. **🔴 flop-initial 深 DDLS 未建 → TB-4 初期限 turn-initial**。`ddls_recursive`(主路徑)只接 **river-root 截斷**(option b);`truncate_at_turn`(flop→turn-deal 截、option a)是**保留參考、未接線**。∴ 目前能跑的最深 = **turn-initial 樹**(截在 river-root)。**若 turn-initial 深樹仍飽和**(流形即使豐富 betting 也平),真正的鑑別力測試需 **flop-initial**(turn 策略上面還有整層 flop betting)→ 須先建 **M-B2 turn-splice**(turn 邊界遞迴 NN + chance-summing,屬大工程,非本 spike 範圍)。**§3.3 的 TB-3 de-risk 就是用來提早發現這條岔路。**
2. **🟡 postflop range 是近似(OOD 的更深層)**。in-dist 取樣用的是 **preflop** charts 範圍,直接當 turn range = 忽略「範圍經 flop/turn 下注收窄」的演化。NN 也用同樣 preflop-derived 範圍訓練 → **train/test 一致**,但兩者都不是真實 postflop range(真演化需解 preflop→flop→turn 線,我們沒有)。∴ TB-4 in-dist = 「preflop-chart-range-放在-turn」的受控但非全真分佈;這點要在裁決時誠實標註。
3. **🟡 精確 oracle 成本**。深 turn 樹的精確全樹解是最貴的基線;極深時可能主導每-spot 時間 → GPU offload。
4. **🟢 決定性**:CPU EP + 固定 seed(已是 TB-2 既有做法)。

---

## 8. 建議執行階梯

1. **(便宜)先做 TB-3 de-risk**:1 個**深 turn 樹**,單 spot,看 `expl_ddls − expl_exact` 與 L1 是否隨網路品質**開始分離**(深樹是否解飽和)。~10–30 min 算力 + ~0.5–1 天工程。
2. **若 TB-3 顯示有鑑別力** → 建多 spot 驅動,跑**完整 TB-4**(50–200 in-dist turn spot),出 GO/BORDERLINE/NO-GO 裁決。
3. **若 TB-3 仍飽和** → 結論是「turn-initial 深度不足」→ 決策點:投入 **M-B2 flop-initial turn-splice**(大工程)才能得到真正的 Tier B 裁決,或接受「Tier B 在 turn-initial 範圍夠用」的較弱結論。

> **裁決所需的最小投入** = 階梯 1(TB-3 de-risk)。建議先只做這一步,再依結果決定是否往 2 / 3 投入算力。

---

## 9. de-risk 結果(2026-06-17,已執行階梯 1)

**已實作** `tb3_deep_turn_desaturation_probe`(`crates/slab-cfr/src/ddls.rs`,`#[ignore]` + `inference`)= 3 個風格不同的深 turn spot(濕/乾/順面、SPR 5–8、11k–18k 節點、鎖 18–26 turn 決策節點)× 跑 locked-resolve harness;**跨兩網路(random-range rmse 0.68 vs in-dist 0.107)各一輪比對**。

| spot | random-range expl_ddls(% pot)/ L1 | in-dist expl_ddls(% pot)/ L1 |
|---|---|---|
| A 濕 Td9d6h-Qc | 0.0006(0.001%)/ 0.485 | 0.0016(0.002%)/ 0.440 |
| B 乾 As7c2d-Kh | 0.0017(0.002%)/ 0.384 | 0.0048(0.005%)/ 0.354 |
| C 順面 8h7h6s-2c | 0.0053(0.005%)/ 0.479 | 0.0066(0.007%)/ 0.454 |

**裁決 = turn-initial 確定飽和(🔴 §7.1 風險坐實)**:
1. 所有 spot `expl_ddls ≤ 0.007% pot`(離 2% 門檻 ~300×)。
2. **好網路(in-dist)在 3 個 spot 的 expl_ddls 全部「更高」** —— 與「品質好 → 更不可剝削」相反 ⇒ exploitability 是**雜訊地板、不隨網路品質變**。深 turn 樹(SPR 8、多 bet size)未能解飽和。
3. **機制坐實**:鎖 turn → **精確重解 river 吸收掉 turn 策略誤差** → 殘餘全樹可剝削度恆在地板。∴ **多 spot turn-initial TB-4 也會飽和、不值得投 1–8hr**。
4. 唯一弱訊號:`L1` 在 3 個 spot 都隨品質**微降**(in-dist 一致低 ~0.03–0.04)→ 好網路 turn 策略確實略近精確解;但 L1 非 go/no-go 指標、量級太小。

**∴ 真正能裁決 Tier B 的只有 flop-initial(M-B2 turn-splice)** —— turn 也用 NN(無精確重解吸收誤差)、上面再有 flop betting → NN 品質才會咬進可剝削度。turn-initial 的結論收斂為:**「DDLS + 精確重解 river 在 turn-initial 近不可剝削,但此 regime 對 NN 品質不敏感、無法當 Tier B 驗收」**(對部署是弱正面:即使 NN 不佳,runtime 精確重解下一街仍給近不可剝削的 turn-initial 策略)。

**決策點**:① 投入 **M-B2 flop-initial turn-splice**(大工程:turn 邊界遞迴 NN + chance-summing + 新 TB gate)才有真裁決;或 ② 接受 turn-initial 弱結論、Tier B 研究線暫停。
