# NOTICES — solver-lab 第三方來源與授權(L5)

> **D4:純自用、不分發 → AGPL 多半不觸發。** 本檔**預先**記錄借鑑來源,保留日後分發彈性。
> 參考源碼置於 repo 外 `C:\pokersolver\_refs\`,**未**併入本 repo。
> 本案路線是「**借演算法/數學、單語言重寫**」,**非複製整檔**;但移植點仍逐一登記出處。

## 借鑑來源

| 來源 | 授權 | 借了什麼 | 對應我方 crate |
|------|------|---------|--------------|
| `b-inary/postflop-solver` | **AGPL-3.0-or-later** | DCFR 迴圈、終端 equity 掃描、bunching 數學(包含-排除)、建樹/bet-size、range/card/hand 表示與評估 | slab-core / slab-eval / slab-tree / slab-cfr / slab-equity / slab-bunching |
| `krukah/robopoker` | **MIT** | 架構發想初期參考其手牌評估演算法概念;**實際移植來源已改為 postflop-solver `hand.rs`**(N-L1 澄清演進) | slab-eval(概念) |
| `bupticybee/TexasSolver`(CPU) | **AGPL v3** | console 驅動協定**概念**(次要交叉檢查 oracle) | slab-cli(概念) |
| `b-inary/desktop-postflop`(M4 屆時) | **AGPL-3.0** | Tauri + Vue 前端結構/元件/command 介面 | slab-ui |

> **⚠️ 移植深度標注(R7 + M2-A/B/C)**:下列 crate 採 **near-verbatim port** → 法律上**構成 postflop-solver 的 AGPL 衍生作品**(非 clean-room),日後若分發須完整履行 AGPL:
> - `slab-eval`:`hand.rs` 位元評估演算法 + `hand_table.rs` 全部常數表逐字。
> - `slab-cfr` solver/game/evaluation:DCFR+ 求解、終端評估、建樹 chance fanout 逐函式對照(per-node storage 為安全改寫,但邏輯逐行對齊);**M2-B `set_bunching_effect`** 逐函式對照 `game/base.rs:805-993`(river 路徑)。
> - `slab-equity`:終端 equity `evaluation.rs:41-151`(M1)+ **bunching `sliceop.rs:150-237`(`inner_product`/`inner_product_cond`)+ `evaluation.rs:271-322`(`evaluate_*_bunching`,M2-C)逐字**(安全索引取代 get_unchecked,chunk-8 浮點累加序保留)。
> - `slab-bunching`(M2-A):`atomic_float.rs` 逐字 + `bunching.rs` 的 `COMB_TABLE` 常數表 / 組合數索引 / 三相 inclusion-exclusion 邏輯逐字。
>
> **其餘 crate 以「借演算法、單語言重寫」為原則,移植深度應控制在 clean-room 範圍**(抄結構/數學概念 ≠ 抄逐行實作)。

## 出處紀錄方式
- 每個移植函式在程式碼註解標 `📌 來源 <file>:<line>`(同改造計畫的錨點格式)。
- 改造計畫 `M1.md`/`M2.md` 的 📌 錨點即逐函式對照表。

## 若日後改為「分發 / 讓他人經網路使用」
1. AGPL 即生效 → 須一併提供**完整對應源碼** + **改動說明** + 本 NOTICES。
2. 逐 crate 補：來源 repo、commit、授權全文、我方改動摘要。
3. 重新評估與 pokersolver(private)的進程邊界是否足以隔離授權傳染。

> 狀態(2026-06):純自用,本檔為**預備模板**,尚未觸發 AGPL 義務。
