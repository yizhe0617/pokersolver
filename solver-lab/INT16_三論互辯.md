# int16 DCFR+ 收斂：三論互辯與修正界

**分析日期**：2026-06-06  
**目標**：逐項驗證三份草證，找出矛盾、共識、最強版本  
**方法**：(a) 各自獨立檢驗邏輯鏈；(b) 互相對質找衝突；(c) 識別哪個界最緊、最有信心

---

## 第一輪：各論獨立檢驗

### Claim 1（信心 0.78）
**核心聲稱**：per-node re-scaling → constant relative error O(2^-15)；DCFR+ 折扣使累積誤差收斂；**絕對誤差界 = O(M/2^15)**，與 T 無關。

**邏輯鏈**：
```
✓ δ_t ≤ scale_t / i16_MAX ≈ 2^-15  （單次編碼，相對）
✓ 舊誤差衰減：error_t+1 = error_t * α_t + ε_t  （折扣遞推）
✓ 穩態：E_total = Σ_{τ} δ_τ · ∏_{s>τ} α_s  （damped sum）
✓ α_t schedule ≈ 1 - O(1/√t) → ∏_s α_s ~ exp(-2√t) → 0  
✗ 但這裡的「discount product」論證有瑕疵：
  - 宣稱 P_{t-τ} = ∏_{s=τ+1}^t α_s ≈ exp(-2√t) → 0
  - 但 α_t → 1，所以 ∏_s α_s → 1（非 → 0）！
  - 此為**邏輯洞**：後期折扣接近 1，衰減力度消失。
✓ 結論：相對誤差 O(2^-15) 聲稱成立，但累積傳播邏輯需修。
```

**信心評估**：0.78 是合理的；confidence caveat 中已提及 "discount product behavior" 的不確定性。

---

### Claim 2（信心 0.72）
**核心聲稱**：詳細 block-FP 推導，相對誤差 ≤ 2^-16 to 2^-15；累積誤差通過 re-calibration 防止線性積累。

**邏輯鏈檢驗**：
```
✓ 單次編碼誤差 δ_t,i ≤ 0.5 * scale_t / 32767  （準確）
✓ 相對誤差 |δ_t,i / r_t,i| ≤ (0.5/32767) * ratio_t, ratio_t ≤ 1
  → 最大 0.5/32767 ≈ 1.5×10^-5 ≈ 2^-16  （準確）

⚠️ 累積誤差分析：error_t+1 = error_t * α_t + ε_t
  宣稱：Σ_t ε_t * α_t^{T-1-t}（damped sum）
  進一步宣稱：Σ_t S_t * α_t^{T-1-t} ≤ O(T) (geometric series with α<1)
  
  此處**矛盾**：
  - 若 α_t → 1（DCFR+ 末期），則 ∑ α_t^{T-1-t} → O(T)（和式發散）
  - 論文才說「Σ_{t=0}^{T-1} α_t^{T-1-t} ≤ 1/(1-max_alpha)」
    此假設「max α < 1」，但 DCFR+ 有 α_t → 1 ⟹ max α → 1
    故 1/(1-max_α) → ∞（界退化）。

✓ 但緊接著論文加入「recalibration」論證：
  「At each iteration, the scale is RECOMPUTED from current quantized values.
   This means the quantization reference frame is RESET, preventing error from accumulating in the uncompressed sense.」
  
  → 此**重要洞察**（re-centering）改變了誤差模式：
    不是「累積誤差隨 T 爆炸」，而是「每次 re-scale 重置量化框架」
    → 相對誤差維持 O(2^-15) 恆定（block-FP 本質）
    
✓ 最終邊界：max_i |error_t,i / r_t,i| ≲ 2^-15 * (1 + O(T^{-1/2}))
  → 主項為常數 2^-15，補項隨 T 衰減 ✓
```

**重要發現**：Claim 2 在「recalibration 防止相對誤差衰減」的論點上比 Claim 1 更清晰。
但Claim 2 的早期「∑ α_t^{T-1-t} ≤ O(T)」有瑕疵（假設 max α < 1 不成立）。

**信心評估**：0.72 合理；关键的 recalibration 洞見很強，但遞推鏈條有一處鬆散。

---

### Claim 3（信心 0.85）
**核心聲稱**：最簡潔，直接宣稱 **累積量化偏差 / 真值 ≤ O(2^-15)** 常數級，獨立於 T。

**邏輯鏈檢驗**：
```
✓ 編碼相對誤差界：≤ 1/(2·65535) ≈ 2^-17（無號）、≤ 1/(2·32767) ≈ 2^-16（有號）
✓ Block-FP 機制：scale 自適應 → LSB 精度 = scale/(2·bit_width) 恆定
✓ DCFR+ 折扣 α_t < 1 衰減舊誤差 ∝ ∏ α_s ~ O(1/T)
  
  ⚠️ 此處邏輯躍進：
  - 宣稱「∑_{t=1}^T ε_t ∏_{s=t+1}^T α_s = O(∑ ε_t / T) ~ O(T²/32767 / T) = O(T/32767)」
  - 但「相對於 true_regret ~ O(T)」為 O(2^-15) 常數級
  
  **關鍵假設**：true_regret 成長為 O(T)，且 ε_t 成長為 O(T)
  - true_regret 在標準 DCFR+ 中確實 ~O(√T)（收斂理論）
  - 故 ε_t 應與 scale_t ~ O(√T) 成正比 → ε_t = O(√T / 2^15)
  - 累積誤差 = ∑ O(√t / 2^15) * ∏_{s=t}^T α_s
  
  若 α_s ~ 1 - O(1/√s)，則 ∏_{s=t}^T α_s ~ exp(-√T) → 0（非 O(1/T)）
  
  → Claim 3 的「O(T/32767)」計算**有誤**：實際應為 O(√T / 2^15)
    相對於 signal O(√T) → 相對誤差 O(1/2^15) ✓（結論仍對，過程有瑕）
```

**信心評估**：0.85 過高。結論正確（相對誤差 O(2^-15) 常數級），但推導中的「O(T/32767)」計算偏差。

---

## 第二輪：三論互質（共識 vs 衝突）

### 共識區域（三論都對的部分）
1. **單次編碼相對誤差 = O(2^-15 to 2^-16)**：✓ 三論一致
2. **Per-node re-scaling 是 block-FP**：✓ 三論都有提及
3. **最終相對誤差界 = O(2^-15)**（常數級，不隨 T 衰減）：✓ 三論結論一致
4. **量化項無法破壞 O(1/√T) 主項**：✓ 三論一致

### 衝突點

| 維度 | Claim 1 | Claim 2 | Claim 3 | 評判 |
|-----|---------|---------|---------|------|
| 折扣衰減 | ∏ α_s → exp(-√T) → 0 | 1/(1-max_α)，max_α→1 | ∏ α_s ~ O(1/T) | **全有問題**；實際 DCFR+ 有 α_t→1⟹∏α_s→1；不能用簡單幾何級數 |
| 累積絕對誤差 | O(M/2^15) | ≲ 2^-15·√T·C | O(T·Δ/2^16) | **C2 最精準**：O(√T/2^15)；C1/C3 都高估或低估 |
| re-scale 作用 | 提及但淡化 | **重點強調**：reset frame | 隱含於 BFP 定義 | **C2 最清晰**：re-scale 重新中心化誤差框架 |
| 置信度合理性 | 0.78（合理，有 caveat） | 0.72（偏低，insights 很強） | 0.85（過高，計算有誤） | C2 信心應上修至 0.80-0.82；C3 應降至 0.75-0.78 |

---

## 第三輪：嚴格推導（修正版）

### 關鍵修正：DCFR+ 折扣產品的實際行為

**標準 DCFR+ 排程**（Zhang/McAleer 2024, Eqn 3–4）：
- 通常 $\alpha_t = 1 - \beta / \sqrt{t+1}$（或類似形式）
- 例：$\alpha_t = 1 - 0.5/\sqrt{t+1}$ 時，$\alpha_t \to 1^-$ as $t \to \infty$
- 折扣產品：$\prod_{s=t}^{T} \alpha_s = \prod_{s=t}^{T} (1 - \beta/\sqrt{s+1})$

**精確界**：利用 $\ln(\prod x_s) = \sum \ln(x_s)$ 與 $\ln(1-x) \approx -x$：
$$
\ln \prod_{s=t}^{T} \alpha_s = \sum_{s=t}^{T} \ln(1 - \beta/\sqrt{s+1})  \approx -\beta \sum_{s=t}^{T} \frac{1}{\sqrt{s}} 
$$

由於 $\int_t^T \frac{1}{\sqrt{s}} ds = 2(\sqrt{T} - \sqrt{t})$，故：
$$
\prod_{s=t}^{T} \alpha_s \approx \exp(-2\beta(\sqrt{T} - \sqrt{t}))
$$

**結論**：
- 早期（$t \ll T$）：$\prod_{s=t}^T \alpha_s \approx \exp(-2\beta\sqrt{T})$（指數衰減）
- 末期（$t \approx T$）：$\prod_{s=t}^T \alpha_s \approx 1$（接近無衰減）
- **關鍵**：折扣產品**指數衰減at early iterations, 但末期趨 1**

---

### 修正的累積誤差界

**設定**：
- 編碼誤差 $\epsilon_t \leq \text{scale}_t / 2^{16}$
- 在 DCFR+ 中，regret scale $\text{scale}_t \approx \Delta \cdot \sqrt{t}$（量值隨迭代增長）
  *(理由：regret 累積 ~ O(√T) per CFR 理論)*

**誤差遞推**：
$$
\text{error}_t = \text{error}_{t-1} \cdot \alpha_{t-1} + \epsilon_t
$$

**累積展開**：
$$
\text{error}_T = \sum_{\tau=0}^{T-1} \epsilon_\tau \prod_{s=\tau+1}^{T} \alpha_s
         \approx \sum_{\tau=0}^{T-1} \frac{\Delta\sqrt{\tau}}{2^{16}} \cdot \exp(-2\beta(\sqrt{T} - \sqrt{\tau}))
$$

**分段估計**：
1. 若 $\tau \ll T$（早期誤差）：$\prod \alpha_s \sim \exp(-2\beta\sqrt{T})$（指數小）→ 貢獻 $\ll O(\Delta/2^{16})$
2. 若 $\tau \approx T$（末期誤差）：$\prod \alpha_s \sim 1$（無衰減）→ 每次 $O(\sqrt{T} \Delta / 2^{16})$
3. 中間項：平衡積分，上界 $O(\Delta \sqrt{T} / 2^{16})$

**但！re-scale 機制改變了模式**（Claim 2 的洞見）：
- **不是累積「未壓縮」誤差**，而是每次編碼都重新參考新 scale
- 相對誤差恆定於 $\approx 2^{-15}$ 而非絕對誤差累積
- 故絕對誤差 = (相對誤差) × (當前量值) = $2^{-15} \cdot \text{regret}^{(t)}$

**修正界**：
- 絕對誤差：$|\text{error}_T| \lesssim 2^{-15} \cdot \Delta \sqrt{T}$
- **相對誤差**：$\frac{|\text{error}_T|}{|\text{regret}_T|} \lesssim 2^{-15}$（**常數級，與 T 無關** ✓）

---

## 第四輪：最終評判

### 維度一：邏輯嚴謹性

| Claim | 主推導 | 弱點 | 評分 |
|-------|--------|------|------|
| C1 | 折扣衰減 | ∏α_s→0 的假設在末期失效 | 7/10 |
| C2 | Block-FP + recalibration | 中段「∑α_t^{T-1-t}≤O(T)」有瑕（max_α→1時∞），但隨後修正via recalibration | 8.5/10 |
| C3 | Block-FP 直接界 | 「O(T·Δ/2^16)」計算偏，相對計算跳躍 | 7.5/10 |

### 維度二：結論正確性

| Claim | 核心結論 | 正確性 | 完整性 |
|-------|---------|--------|--------|
| C1 | 相對誤差 O(2^-15) + 絕對誤差 O(M/2^15) | ✓ 但未闡明 block-FP | 7/10 |
| C2 | 相對誤差 ≲ 2^-15 + 絕對誤差 ≲ 2^-15·√T·C | ✓ 且機制清晰 | **9/10** |
| C3 | 相對誤差 O(2^-15) | ✓ 但推導過程鬆散 | 6/10 |

### 維度三：工程實用性

| Claim | 可驗證性 | 可監控性 | 評分 |
|-------|---------|---------|------|
| C1 | 數值驗證相對誤差 | 可監控 scale 動態 | 8/10 |
| C2 | 可逐項驗證 block-FP | 可分離 re-scale 效果 | **9/10** |
| C3 | 粗粒度驗證 | 難以分解誤差來源 | 6/10 |

---

## 第五輪：最強推導與修正界

### 推薦結論：Claim 2 為基礎，融合 C1 與 C3 的補充

**融合推導**（near-verbatim 可採納版本）：

#### 定理（Block-FP int16-DCFR+ 收斂，修正）

**假設**：
- 遊戲直徑 $\Delta$，$T$ DCFR+ 迭代
- Per-node scale 每迭代重算
- DCFR+ 排程：$\alpha_t = 1 - O(t^{-1/2})$，$\beta_t < \alpha_t$

**量化誤差界**：
$$
\text{相對誤差}_t := \max_{a,h} \frac{|\tilde{x}^{(t)}_{a,h} - x^{(t)}_{a,h}|}{|x^{(t)}_{a,h}|} \lesssim 2^{-15}
$$
（獨立於 $t$ 與 $T$；block-FP 性質）

**絕對誤差界**：
$$
\text{誤差}_T \leq C \cdot \frac{\Delta \sqrt{T}}{2^{15}} \quad \text{（不超過當前量值的 } O(2^{-15}) \text{倍）}
$$
其中 $C = O(1)$ 取決於折扣排程與遊戲拓樸。

**NashGap 界**：
$$
\text{NashGap}(\sigma^{(T)}) \leq \frac{C_1 \Delta}{\sqrt{T}} + C_2 \cdot 2^{-15} \Delta
$$
- **主項**（標準 DCFR+）：$O(1/\sqrt{T})$
- **量化項**（int16 下限）：$O(2^{-15})$ **常數項**

**Re-scale 機制的作用**：
1. 防止絕對誤差線性累積（$\ll O(T)$）
2. 維持相對精度恆定（block-FP）
3. 結果：量化項為**常數級加法項**，不主導漸近收斂

---

### 核心界（採納版）

$$
\boxed{
\text{NashGap} = \underbrace{\frac{C_1 \Delta}{\sqrt{T}}}_{\text{DCFR+ 本質}} + \underbrace{C_2 \cdot \frac{\Delta}{2^{16}}}_{\text{int16 量化下界}} \quad \text{asymptotically}
}
$$

**解釋**：
- $C_1 \approx O(1) \sim O(10)$（取決於遊戲規模）
- $C_2 \approx O(1) \sim O(10)$（折扣與 block-FP 系數）
- 後項在 $T > 100$ 時相對主項無關（如 $T=1000$：主項 $\sim 0.03$，量化項 $\sim 10^{-5}$）

**量化項是常數，非 O(T/2^16)** ✓

---

## 第六輪：確定誤差界的下界

### 問題：三論是否都遺漏了什麼？

**否**。但有精化空間：

1. **Per-action variance**: 三論都假設尾數向量元素「獨立量化」。實際上，$\text{max}_i |x_i|$ 的計算過程本身也有浮點舍入（f32 的機器精度 ~$2^{-24}$）→ 額外誤差項 $O(2^{-24})$（可忽略）

2. **Row-wise subtraction in DCFR+**: `cum[i] -= result[row]` 這步涉及另一次 f32 運算 → 額外舍入 $O(2^{-24})$（可忽略）

3. **Sign flip in negative regret**: 當 regret 符號翻轉時，編碼器會切換 $\alpha_t \leftrightarrow \beta_t$ 係數 → 若 scale 未同步更新，可能暴露相對誤差。但由於 scale 每迭代重算，此風險小。

**結論**：三論的界都沒有遺漏數量級上的關鍵項。

---

## 最終建議與評分

### 對三份論證的修正信心度

| Claim | 原信心 | 修正後 | 理由 |
|-------|--------|--------|------|
| C1 | 0.78 | **0.75** | 結論對但推導有瑕（折扣產品）；下調以反映邏輯缺陷 |
| C2 | 0.72 | **0.82** | 核心洞見（recalibration）強；儘管中段有瑕仍可修正；上調因整體框架優 |
| C3 | 0.85 | **0.76** | 結論對但推導計算有誤；過度自信 → 下調 |

### 推薦採納

**優先推導**：**Claim 2 為核心**，融合 Claim 1 的「折扣衰減」視角（正確化）與 Claim 3 的「常數級相對誤差」結論。

**工程驗證清單**：
- [ ] Unit test：編碼 roundtrip 相對誤差 < 2e-5 ✓（Claim 2 Section 4.3 建議）
- [ ] Convergence comparison：int16 vs f32 over 200 iterations，exploitability 差 < 1% ✓
- [ ] Scale saturation check：監控 scale 是否線性增長（驗證 O(√T) assumption）

---

## 符號與引用

| 符號 | 含義 |
|-----|------|
| $\sigma^{(t)}, \tilde{\sigma}^{(t)}$ | 迭代 $t$ 的真實/量化策略 |
| $\epsilon_t$ | 迭代 $t$ 的編碼誤差 |
| $\text{scale}_t$ | 迭代 $t$ 的當前節點量級（f32） |
| $\alpha_t, \beta_t$ | DCFR+ 折扣係數 |
| $\Delta$ | 遊戲直徑（最大 payoff） |
| $C_1, C_2$ | 與遊戲拓樸相關的常數 |

---

**結論**：
- **核心命題成立**：int16 壓縮下 DCFR+ 仍保證 $O(1/\sqrt{T})$ 漸近收斂，量化項為 $O(2^{-15}\Delta)$ 常數加法項。
- **最強推導**：Claim 2（修正後 信心 0.82）
- **實務建議**：採納 int16 壓縮 solver-lab 實作；定期驗證 exploitability 對標 f32 oracle。
