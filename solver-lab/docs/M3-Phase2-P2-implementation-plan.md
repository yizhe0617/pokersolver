# M3 Phase 2 — P2(turn:chance fanout + 花色同構)實作計畫

> 來源:設計 workflow `wf_a9856a9d-219`(4 並行 reader map CPU chance/iso 機制 + GPU 缺口 → 合成,5 agent / 372k tokens)。
> 承 [Phase 2 規格](./M3-Phase2-turnflop-gpu-cfr-規格.md) P1(BFS-wave 多 block grid.sync 已驗證、river 位元同)。**不動 CPU 引擎**。

---

## 0. 關鍵確認(驅動一切;皆有 file:line 錨點)

- **CPU chance 分支** `solver.rs:583-606`;reduction `chance_sum_with_iso`(`solver.rs:504-538`);表 dispatch `chance_iso`(`solver.rs:484-499`);`apply_swap`(`solver.rs:475-479`,**是自身的逆**:做兩次 = 還原)。
- **cf** = `((turn.is_none()?45:44) - bunching_dead) as f32`(`solver.rs:585`)。GPU 路徑 bunching_dead=0 → **turn-deal=45、river-deal=44**。
- **CPU up @ chance**:① 代表子 **f64、action-major** 求和(`solver.rs:516-521`);② 被消去 iso 卡在 **f64、refs 序**加(`solver.rs:525-534`);③ 末單次 f32 cast(`solver.rs:535-536`)。**注意:現有 GPU `rcfr_up_node` 的 opp 分支用 f32 求和(`river_cfr.cu:450`)→ chance 分支不可重用,需自己的 f64 累加器。**
- **down @ chance**:`child_cfreach[h] = cfreach[h]/cf`,**同一向量傳給每個代表子**(無 per-action 策略;`solver.rs:586-603`)。cfreach 在**對手手空間**。
- `SlabNode` 有 `turn/river: Option<Card>`(`node.rs:196,200`),`n.player` 原樣輸出 → GPU `(player & 4)` **已能偵測 chance**(PLAYER_CHANCE_FLAG=4),但 kernel 從未測、且無 per-node board/cf/iso 中繼資料。
- **BFS 分層(`river_cfr.cu:120-172`)對 chance 拓樸不需改** —— 已泛型 `children_start+a`,chance 代表子落在下一層、連續、僅代表。
- **最大(非-iso)結構改動**:wave 終端 reduce 綁單一 per-player board 表(`river_cfr.cu:658-690`)。turn-initial 需 **per-(turn,river) 表/river 子樹** + **turn-fold 表**(keyed by turn card)。`EvalData` 已證表存在:`valid_indices_turn`(per turn)、`valid_indices_river`/`hand_strength`(per (turn,river))。
- **驗證 spot**:**e2_oracle_turn**(river-deal、48 子、**無 iso**、167/250、root 4 動作;`game.rs:4415-4467`)= iso-OFF gate;**x2_oracle_turn_river_iso_cross_validation**(22 代表子、hearts turn iso-ON;`game.rs:4288-4316`)= iso-ON gate。

---

## 1. 上傳資料

### 1a. `GpuNode`(`gpu_types.rs` + `river_cfr.cu` 鏡像,`#[repr(C)]` 一致)
現 16 bytes。新增:`iso_offset:u32`(此 chance 節點被消去卡在 flat iso 陣列的起點)、`is_chance:u8`、`cf:u8`(45/44;非-chance=0)、`iso_len:u16`(被消去卡數=refs.len())、`turn_card:u8`(node.turn idx 或 0xFF)、`river_card:u8`(node.river idx 或 0xFF)。`turn_card`/`river_card` 兼作**終端表選擇子**(非-iso 也需)。

### 1b. flat iso 陣列(`GpuUploadData`,per chance node、per 被消去卡;**預解析**)
**最重要的適配**:GPU up-sweep 是 per-hand-column → **不上傳 (i,j) pairs,上傳已解析的 per-hand 置換**:
- `iso_rep: Vec<u16>`(各被消去卡的代表子 action index 0..num_actions,跨所有 chance node 串接)。
- `iso_card_suit: Vec<u8>`(被消去卡 suit=card&3;debug/assert 用)。
- `iso_perm: Vec<u16>`,扁平 `[entry e][player p]` 固定 stride=max_h:`perm(e,p,h)=iso_perm[(e*2+p)*max_h+h]`。**建法(host)**:identity `0..H_p`,再**按序 replay swap_table[suit][player] 的每個 (i,j) 做 `perm.swap(i,j)`**(= CPU `apply_swap` 對 row 做的事)→ gather `cfv[rep_row+perm[h]]` 重現 CPU 的 swapped-row 讀。per-player(swap 是 `[suit][player]`,player=求解 hero)。
- `num_chance: u32`(改為真實數,原斷言 0)。

### 1c. `SlabRiverInit`/`State`/free/malloc
加 device 指標 `iso_rep`/`iso_card_suit`/`iso_perm`/`iso_perm_stride(=max_h)`;malloc+memcpy 於 init、free 於 slab_river_free。`iso_offset/iso_len/cf/turn_card/river_card` 隨 GpuNode 陣列(已是整塊 memcpy)。

### 1d. per-board 終端表(非-iso 大改)
單一 per-player 表 → **board-indexed**:`valid_indices_river`/`hand_strength` per 出現的 river 卡(e2:48);`valid_indices_turn` per turn 卡(turn-fold);`rcfr_terminal_one` 依終端 node 的 `river_card`(有→river 表)/ `turn_card`(否則→turn-fold 表)選表。**iso 關掉也需**,否則 48 河子樹用同一張表(錯)。

---

## 2. Kernel 改動

### 2a. `rcfr_down_node`(`river_cfr.cu:345`)— chance 分支放 `(player&3)` 測**之前**
`if (nd.is_chance){ float scaled=my/(float)nd.cf; for a in 0..na cfreach[(cs+a)*stride+h]=scaled; return; }`。對手手空間;**無 regret/strat 讀**(chance strat_offset=u32::MAX,不可索引 regrets);**無 RCFR_MAXA 陣列**(na 可達 48>16,直接 stream)。

### 2b. `rcfr_up_node`(`river_cfr.cu:428`)— chance 分支放最前,f64,iso gather
`double acc=0; for a in 0..na acc+=(double)cfv[(cs+a)*stride+h];`(代表子,f64,action-major)
`for e in [iso_offset, +iso_len): rep=iso_rep[e]; src=iso_perm[(e*2+pass_player)*stride+h]; acc+=(double)cfv[(cs+rep)*stride+src];`(被消去,f64,refs 序;**gather 不就地 swap**——thread 共用代表 row)
`cfv[nid*stride+h]=(float)acc;`。hero 手空間;swap player = **pass_player**(非 opp);rep→arena child=`cs+rep`;**無 regret/strat 寫**。

### 2c. 終端 reduce per-board 選表(`rcfr_terminal_one` `river_cfr.cu:378`)
依 `nd.river_card`/`nd.turn_card` 選 valid_hero/str_hero(及 opp),board-indexed 陣列 + offset 表經 kernel 簽章 + cooperative args[] 傳入。

### 2d. launch plumbing(`river_cfr.cu:634` 簽章、`729-740` args[])
加 iso 指標 + board 表指標到 `rcfr_persistent_wave`(及 `rcfr_persistent`/per-launch,若仍用)+ cooperative args[]。per-level dispatch loop **不改**(chance 在 node fn 內處理)。

---

## 3. 有序步驟(P2a–P2k,各自可測)

- ✅ **P2a 純輸出 plumbing(2026-06-06,no-GPU host 測)**:`GpuNode` 加 iso_offset/iso_len/is_chance/cf/turn_card/river_card(Rust + `.cu` 鏡像 repr(C) 一致)、`GpuUploadData` 加 iso_rep/iso_card_suit/iso_perm/iso_perm_stride;`extract_gpu_upload_data` 填 per-node 欄位 + chance 分支依 `chance_iso` dispatch 解析 iso + **replay swap onto identity 建 iso_perm(兩玩家)**;單表抽取改 gate 在 `num_chance==0`(turn/flop 的 river=None 會 panic → 延 P2b per-board)。gate `p2a_chance_iso_export_shapes`:e2_turn(num_chance>0、chance `num_actions==48`/`cf==44`/`iso_len==0`、167/250)+ X2(`num_actions==22`/`iso_len==26`、`iso_rep<num_actions`、**perm 非 identity**)。river S1–S8/P0/P1 非回歸(46 passed)、新碼 clippy 乾淨。
- **P2b per-board 終端表**(分兩步):
  - ✅ **P2b-1 extract(host,2026-06-06)**:`GpuUploadData` 加 `term_valid_river/off`+`term_strength_river/off`(CSR by river card 0..52)+`term_valid_turn/off`(CSR by turn card)。`extract_gpu_upload_data` 由 `valid_indices_river[card_pair(turn,r)]`/`hand_strength`/`valid_indices_turn[t]` 建(turn 固定 → river/turn-init;flop-init turn=None 留空 P3;card_pair 公式內聯,私有於 game.rs)。gate `p2b_board_tables_shapes`:e2_turn 48 river board + 1 turn-fold(Qc);**river-only 1 river board(2c)且 board-indexed 資料 == 單表 accessor**(驗 card_pair 索引正確)。47 passed 非回歸、clippy 乾淨。
  - ✅ **P2b-2 kernel wiring(2026-06-06)**:board 表上傳(`SlabRiverInit`/`State` + `upload_bytes` malloc/H2D/free,off 固定 53)。`rcfr_terminal_one`/`_node` 改 **board-indexed**(依 `nd.river_card`!=0xFF→river CSR、否則 turn_card→turn-fold CSR;showdown 恆 river)。12 個 board 指標打包成 **`GpuTermTables`(by-value 傳 kernel)** → 免逐指標穿線;3 caller(per-launch `rcfr_terminal`、`rcfr_persistent`、`rcfr_persistent_wave` cooperative args)改傳 `make_term_tables(s)`。S3 isolated `reduce_terminal_test` 仍用單表(獨立 kernel,不動)。**river-only 走 board-indexed(1 river slot)→ S7 oracle 仍過(47 passed/0 failed)** + S4/S5/P1 位元同、clippy 乾淨、gpu-off 0 warning。
- ✅ **P2c down chance 分支 + P2d up chance 分支(含 iso gather)kernel(2026-06-07)**:
  - **`rcfr_down_node`(§2a)**:`if(nd.is_chance){ float scaled=my/(float)nd.cf; for a in 0..na cfreach[(cs+a)*stride+h]=scaled; return; }`,**置於 `na==1` passthrough 與 `(player&3)` 判斷之前**(chance 的 `player&3`=prev_player 會誤入 decision 路徑讀 `strat_offset=u32::MAX` → OOB)。對手手空間、無 regret 讀、na≤48 不碰 RCFR_MAXA 陣列。
  - **`rcfr_up_node`(§2b)**:同位置加 chance 分支 = `double acc=Σ_a cfv[(cs+a)*stride+h]`(f64、action-major)+ `Σ_e acc+=cfv[(cs+iso_rep[e])*stride + iso_perm[(e*2+player)*stride+h]]`(f64、refs 序、**gather 不就地 swap**)→ `cfv[nid]=(float)acc`。新增 `GpuIsoTables{iso_rep,iso_perm,iso_perm_stride}`(by-value)穿 `rcfr_up_node`→`rcfr_upsweep_hand`→3 kernel(per-launch/persistent/wave cooperative args)。iso 表上傳 `SlabRiverInit`/`State`+`upload_bytes`+free(空 → nullptr,e2_turn `iso_len=0` → gather loop 不執行)。
  - **RCFR_MAXA guard**:Rust 3 處 `max_a<=16` 斷言改 **只檢 decision 節點**(`is_chance==0 && is_terminal==0`;chance `num_actions` 達 48 但只用 f64 累加器)。
- ✅ **P2e turn 全解 gate(2026-06-07)**:`p2e_turn_single_iter_matches_cpu`(GPU run_iteration vs CPU solve_iteration(0),strategy max|Δ|=**0**、regrets **2.98e-7** f32-ULP)+ `p2g_turn_convergence_matches_oracle`(#[ignore] release,wave 2000 迭代寫回 → **expl=0.0099、EV ∓8.038694(oracle ∓8.038669)、root_freq 0.9640/0.0360**,皆 < pot*0.005)。驗 chance 拓樸 + 48-river per-board 終端 + cf=44 端到端(iso-OFF)。
- ✅ **P2f turn wave 路徑(2026-06-07)**:`p2f_turn_wave_matches_per_launch`(200 迭代,wave vs per-launch strategy/regrets max|Δ|=**0** 位元同)→ chance fanout 在多 block grid.sync 路徑正確。
- ✅ **P2h+P2i iso gather + 最終正確性(2026-06-07)**:`p2h_x2_iso_wave_matches_per_launch`(300 迭代,iso-ON wave vs per-launch 位元同)+ `p2i_x2_iso_convergence_matches_oracle`(#[ignore] release,wave 1000 迭代寫回 → **expl=0.0018、EV ∓2.109438(oracle ∓2.109493)、root_freq 0.9602/0.0398**)。**唯一驗 perm 方向的 gate**(e2_turn iso_len=0 無法驗;perm 反向/錯位 → 不收斂)→ **花色同構正確**。
- ✅ **非回歸(2026-06-07)**:river S4/S5/S7/P1 全過(`slab-cfr --features gpu` **50 passed/0 failed/23 ignored**)、river board-indexed(num_chance==0)1 river slot 不變、編輯檔 clippy 乾淨、gpu-off 0 rustc warning。
- **P2j 速度 sanity**(e2_oracle_turn;feeds P4)— 待 P4 統一量測。
- ✅ **P2k 文件同步**(2026-06-07):本計畫 + README changelog + codemap + 記憶。

---

## 4. Top 風險 + 雙驗

1. **apply_swap 方向 / perm 建構**:gather 讀 `cfv[(cs+rep)*stride+perm[h]]`,perm=identity replay swap pairs(序)。方向錯被自逆偽裝 → iso-OFF 過、真 iso 錯。**雙驗**:P2f 對 X2 CPU `chance_sum_with_iso` <1e-4;**絕不靠 e2(iso-off)驗此**。
2. **index 空間 / swap 哪個 player**:swap 在 **hero** 空間 `[elim_suit][pass_player]`;`/cf` 在 **opp** 空間。用 `[player^1]` 或對 reach 套 perm = 經典 bug。**雙驗**:P2c(reach/opp/無 perm)+ P2f(cfv/hero/perm)各自獨立 gate。
3. **f64 累加序**:代表 f64 action-major → 被消去 refs 序 → 末單次 f32。opp 分支的 f32 不可重用。**雙驗**:P2d/P2f per-hand <1e-4;e2 的 48-term 序若是已知非位元同(`game.rs:4409`)→ 保持 sequential ascending-a reduce 以守 pot*0.005(P2e)。
4. **cf 45 vs 44**:turn-deal=45、river-deal=44;e2/X2 皆 river-deal=44。export 時由 `n.turn.is_none()` 存 per-node,**不從深度推**。**雙驗**:P2a host 斷言 e2/X2 chance `cf==44`;P2e EV gate 抓常數倍率錯。
5. **rep=child action index、非 arena id/非卡;被消去卡無子樹**:`cs+rep` 為 arena child;`iso_card_suit` 只用 `&3`(已折進 perm)。**雙驗**:P2a 斷言 `max(iso_rep)<num_actions`;P2f cfv 比對。

---

## 5. 實作前需先讀碼的未決問題

1. **per-board 終端表的形狀 + 現有 accessor**(最大未知、最大碼量):`gpu_export.rs:50-52` 用 `valid_indices_for_river()`/`hand_strength_for_river()`(單 pair)。**須讀** SlabGame 如何暴露完整 per-(turn,river) + per-turn 表(`EvalData.valid_indices_river`/`valid_indices_turn` 背後的 builder,約 `game.rs` board-table 區),決定 §1d 是用 raw card 0..51 索引或 compacted (turn,river)-pair index,及 48 river 的 arena 大小。
2. **perm stride 用 max_h 或 per-player H**:OOP=167/IP=250,padding 到 max_h(250)是否可接受 vs per-player CSR。
3. **終端 node 的 `river`/`turn` 是否為其街道的 dealt 卡**:river-deal chance 自身 turn=Some/river=None,其 river 子 river=Some;確認**終端**descendant 帶 `river=Some(該卡)`(`build_tree_recursive game.rs:2331-2335` 設 child.river)→ `river_card` 是對的選表子。
4. **per-launch(`rcfr_persistent`/`run_iteration`)路徑是否仍驗證/使用** → 決定多少簽章/args[] 要加新指標。

**會改的檔**:`gpu_types.rs`(struct)、`gpu_export.rs:24-86`(chance+iso+board export)、`river_cfr.cu`(struct 鏡像 L12、init malloc/copy ~L104-168、free L63、`rcfr_down_node` L345、`rcfr_up_node` L428、`rcfr_terminal_one` L378、wave 簽章 L634 + args[] L729)。新測在 `game.rs:4288`(X2)/`4415`(e2_oracle_turn)旁。
