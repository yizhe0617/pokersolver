// M3 Phase 1 — river-only 全-CFR-on-GPU。
// S2:GpuSolverState 生命週期(裝置配置 + H2D 上傳 + 釋放)。kernel 於 S3/S4 加入。
//
// 記憶體模型(對齊 docs/M3-Phase1-river-gpu-cfr-規格.md §1):所有狀態一次配置、常駐 GPU,
// 解迴圈期間零 PCIe。樹拓樸用 global d_nodes(L2 cached;__constant__ 優化延後)。
#include <cuda_runtime.h>
#include <cooperative_groups.h>   // Phase 2 P1:多 block grid.sync 持久 kernel
#include <cuda_fp16.h>            // 寬範圍 Part 3:fp16 暫態 buffer(cfreach/cfv,opt-in)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef SLAB_GPU_LAUNCH_BOUNDS_MIN_BLOCKS
#define SLAB_GPU_LAUNCH_BOUNDS_MIN_BLOCKS 0
#endif
#if SLAB_GPU_LAUNCH_BOUNDS_MIN_BLOCKS == 0
#define RCFR_PERSISTENT_WAVE_LAUNCH_BOUNDS
#elif SLAB_GPU_LAUNCH_BOUNDS_MIN_BLOCKS == 2
#define RCFR_PERSISTENT_WAVE_LAUNCH_BOUNDS __launch_bounds__(256, 2)
#else
#error "SLAB_GPU_LAUNCH_BOUNDS_MIN_BLOCKS must be 0 or 2"
#endif

#ifndef SLAB_GPU_STATIC_CARD_BUCKETS
#define SLAB_GPU_STATIC_CARD_BUCKETS 0
#endif
#if SLAB_GPU_STATIC_CARD_BUCKETS != 0 && SLAB_GPU_STATIC_CARD_BUCKETS != 1
#error "SLAB_GPU_STATIC_CARD_BUCKETS must be 0 or 1"
#endif

#ifndef SLAB_GPU_CARD_BUCKET_PREFIX
#define SLAB_GPU_CARD_BUCKET_PREFIX 0
#endif
#if SLAB_GPU_CARD_BUCKET_PREFIX != 0 && SLAB_GPU_CARD_BUCKET_PREFIX != 1
#error "SLAB_GPU_CARD_BUCKET_PREFIX must be 0 or 1"
#endif
#if SLAB_GPU_CARD_BUCKET_PREFIX == 1 && SLAB_GPU_STATIC_CARD_BUCKETS == 0
#error "SLAB_GPU_CARD_BUCKET_PREFIX requires SLAB_GPU_STATIC_CARD_BUCKETS"
#endif

#ifndef SLAB_GPU_FUSED_CARD_PREFIX
#define SLAB_GPU_FUSED_CARD_PREFIX 0
#endif
#if SLAB_GPU_FUSED_CARD_PREFIX != 0 && SLAB_GPU_FUSED_CARD_PREFIX != 1
#error "SLAB_GPU_FUSED_CARD_PREFIX must be 0 or 1"
#endif
#if SLAB_GPU_FUSED_CARD_PREFIX == 1 && (SLAB_GPU_STATIC_CARD_BUCKETS == 0 || SLAB_GPU_CARD_BUCKET_PREFIX == 0)
#error "SLAB_GPU_FUSED_CARD_PREFIX requires static card buckets and card bucket prefix"
#endif

#ifndef SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN
#define SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN 0
#endif
#if SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN != 0 && SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN != 1
#error "SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN must be 0 or 1"
#endif
#if SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN == 1 && (SLAB_GPU_STATIC_CARD_BUCKETS == 0 || SLAB_GPU_CARD_BUCKET_PREFIX == 0)
#error "SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN requires static card buckets and card bucket prefix"
#endif

#ifndef SLAB_GPU_STATIC_HERO_BOUNDS
#define SLAB_GPU_STATIC_HERO_BOUNDS 0
#endif
#if SLAB_GPU_STATIC_HERO_BOUNDS != 0 && SLAB_GPU_STATIC_HERO_BOUNDS != 1
#error "SLAB_GPU_STATIC_HERO_BOUNDS must be 0 or 1"
#endif
#if SLAB_GPU_STATIC_HERO_BOUNDS == 1 && (SLAB_GPU_STATIC_CARD_BUCKETS == 0 || SLAB_GPU_CARD_BUCKET_PREFIX == 0)
#error "SLAB_GPU_STATIC_HERO_BOUNDS requires static card buckets and card bucket prefix"
#endif

#ifndef SLAB_GPU_CACHE_BUCKET_OFF
#define SLAB_GPU_CACHE_BUCKET_OFF 0
#endif
#if SLAB_GPU_CACHE_BUCKET_OFF != 0 && SLAB_GPU_CACHE_BUCKET_OFF != 1
#error "SLAB_GPU_CACHE_BUCKET_OFF must be 0 or 1"
#endif
#if SLAB_GPU_CACHE_BUCKET_OFF == 1 && (SLAB_GPU_STATIC_CARD_BUCKETS == 0 || SLAB_GPU_CARD_BUCKET_PREFIX == 0)
#error "SLAB_GPU_CACHE_BUCKET_OFF requires static card buckets and card bucket prefix"
#endif

#ifndef SLAB_GPU_UP_NA2_FASTPATH
#define SLAB_GPU_UP_NA2_FASTPATH 0
#endif
#if SLAB_GPU_UP_NA2_FASTPATH != 0 && SLAB_GPU_UP_NA2_FASTPATH != 1
#error "SLAB_GPU_UP_NA2_FASTPATH must be 0 or 1"
#endif

#ifndef SLAB_GPU_UP_NA3_FASTPATH
#define SLAB_GPU_UP_NA3_FASTPATH 0
#endif
#if SLAB_GPU_UP_NA3_FASTPATH != 0 && SLAB_GPU_UP_NA3_FASTPATH != 1
#error "SLAB_GPU_UP_NA3_FASTPATH must be 0 or 1"
#endif
#if SLAB_GPU_UP_NA3_FASTPATH == 1 && SLAB_GPU_UP_NA2_FASTPATH == 0
#error "SLAB_GPU_UP_NA3_FASTPATH=1 requires SLAB_GPU_UP_NA2_FASTPATH=1"
#endif

#ifndef SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN
#define SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN 0
#endif
#if SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN == 0
#define RCFR_GLOBAL_PROFILE_PARAM
#define RCFR_GLOBAL_PROFILE_ARG
#define RCFR_GLOBAL_PROFILE_LOCAL_PARAM
#define RCFR_GLOBAL_PROFILE_LOCAL_ARG
#define RCFR_GLOBAL_PROFILE_WAVE_LOCAL_ARG
#define RCFR_GLOBAL_PROFILE_NULL_ARG
#elif SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN == 1
#define RCFR_GLOBAL_PROFILE_PARAM , SlabGlobalShowdownBlockTiming* global_showdown_profile
#define RCFR_GLOBAL_PROFILE_ARG , global_showdown_profile
#define RCFR_GLOBAL_PROFILE_LOCAL_PARAM , SlabGlobalShowdownBlockTiming* global_showdown_local
#define RCFR_GLOBAL_PROFILE_LOCAL_ARG , global_showdown_local
#define RCFR_GLOBAL_PROFILE_WAVE_LOCAL_ARG , (global_showdown_profile ? &global_showdown_local : nullptr)
#define RCFR_GLOBAL_PROFILE_NULL_ARG , nullptr, nullptr
#else
#error "SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN must be 0 or 1"
#endif

#ifndef SLAB_GPU_PROFILE_GLOBAL_COMPONENT
#define SLAB_GPU_PROFILE_GLOBAL_COMPONENT 0
#endif
#if SLAB_GPU_PROFILE_GLOBAL_COMPONENT < 0 || SLAB_GPU_PROFILE_GLOBAL_COMPONENT > 3
#error "SLAB_GPU_PROFILE_GLOBAL_COMPONENT must be 0..3"
#endif
#if SLAB_GPU_PROFILE_GLOBAL_COMPONENT != 0 && SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN == 0
#error "non-whole global components require SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN"
#endif

#ifndef SLAB_GPU_PROFILE_WAVE_PHASES
#define SLAB_GPU_PROFILE_WAVE_PHASES 0
#endif
#if SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN == 1 && SLAB_GPU_PROFILE_WAVE_PHASES == 1
#error "SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN and SLAB_GPU_PROFILE_WAVE_PHASES are mutually exclusive"
#endif
#if SLAB_GPU_PROFILE_WAVE_PHASES == 0
#define RCFR_PHASE_PROFILE_PARAM
#define RCFR_PHASE_PROFILE_ARG
#elif SLAB_GPU_PROFILE_WAVE_PHASES == 1
#define RCFR_PHASE_PROFILE_PARAM , SlabWavePhaseBlockTiming* wave_phase_profile
#define RCFR_PHASE_PROFILE_ARG , (void*)&d_wave_phase
#else
#error "SLAB_GPU_PROFILE_WAVE_PHASES must be 0 or 1"
#endif

struct SlabGlobalShowdownBlockTiming {
    uint64_t first_start;
    uint64_t last_end;
    uint64_t total_cycles;
    uint64_t call_count;
};

#if SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN == 1
#define SLAB_GLOBAL_SHOWDOWN_RECORD(start_value, end_value) \
    do { \
        if (threadIdx.x == 0 && global_showdown_local) { \
            const uint64_t slab_global_showdown_end = (end_value); \
            if (global_showdown_local->call_count == 0) \
                global_showdown_local->first_start = (start_value); \
            global_showdown_local->last_end = slab_global_showdown_end; \
            global_showdown_local->total_cycles += slab_global_showdown_end - (start_value); \
            global_showdown_local->call_count += 1; \
        } \
    } while (0)
#endif

// Exactly four uint64 counters: one compact record per persistent-kernel block.
struct SlabWavePhaseBlockTiming {
    uint64_t total_cycles;
    uint64_t down_cycles;
    uint64_t terminal_cycles;
    uint64_t up_cycles;
};

// 寬範圍 Part 3:cfreach/cfv 暫態 buffer 的**儲存格式抽象**。CF ∈ {float, __half}(opt-in toggle)。
//   load/store helper 一律以 **float** 進出 → **儲存式**:load half→f32、運算全 f32、store f32→half(運算精度不變)。
//   量測:cfreach/cfv 跨節點動態範圍 ~20 數量級 → fp16 指數天然涵蓋(均勻 ~0.05% 相對精度、無 scale/reduction);
//   <6e-8 下溢僅影響可忽略深層微-reach。**CF=float 特化編譯為原生 p[i] / p[i]=v → 位元等同**(保 m2/p3d/p3e/d-kblock
//   0-diff);__half 特化用 __half2float / __float2half_rn(__float2half_rn(0.0f) = 正零 0x0000 → memset/blocked-hand 不變式維持)。
//   顯式特化(非 overload)→ 漏改的 raw deref 在 __half 特化編譯期暴露。WAVE 路徑專用(per-launch/single-block fp16 拒絕)。
template <typename CF> __device__ __forceinline__ float cf_ld(const CF* p, size_t i);
template <typename CF> __device__ __forceinline__ void  cf_st(CF* p, size_t i, float v);
template <> __device__ __forceinline__ float cf_ld<float>(const float* p, size_t i) { return p[i]; }
template <> __device__ __forceinline__ void  cf_st<float>(float* p, size_t i, float v) { p[i] = v; }
template <> __device__ __forceinline__ float cf_ld<__half>(const __half* p, size_t i) { return __half2float(p[i]); }
template <> __device__ __forceinline__ void  cf_st<__half>(__half* p, size_t i, float v) { p[i] = __float2half_rn(v); }

// 與 Rust gpu_types::GpuNode / GpuStrengthItem **相同 #[repr(C)] 佈局**(欄位順序/型別必須一致)。
struct GpuNode {
    int32_t  amount;
    uint32_t children_start;
    uint32_t strat_offset;
    uint32_t iso_offset;     // P2:chance 被消去同構牌在 flat iso 陣列起點
    uint16_t iso_len;        // P2:被消去同構牌數
    uint8_t  player;
    uint8_t  num_actions;
    uint8_t  is_terminal;
    uint8_t  is_fold;
    uint8_t  is_chance;      // P2:1 = chance 節點
    uint8_t  cf;             // P2:chance factor 45/44(非 chance=0)
    uint8_t  turn_card;      // P2:turn 牌 index 0..51,0xFF=未發
    uint8_t  river_card;     // P2:river 牌 index 0..51,0xFF=未發
};
struct GpuStrengthItem {
    uint16_t strength;
    uint16_t index;
};
static_assert(sizeof(GpuStrengthItem) == 4, "GpuStrengthItem ABI drift");

// 一次性上傳描述(mirror Rust SlabRiverInit, #[repr(C)])。指標指向 CPU 端 GpuUploadData 的陣列。
struct SlabRiverInit {
    const GpuNode* nodes;  uint32_t num_nodes;
    uint32_t strat_total_len;
    uint32_t h_oop; uint32_t h_ip;
    int32_t  starting_pot;
    float    num_combinations;
    uint32_t root_index;
    const uint8_t*  private_cards[2]; uint32_t private_cards_len[2]; // = 2*H
    const float*    initial_weights[2];                              // = H
    const uint16_t* same_hand_index[2];                              // = H
    const uint16_t* valid_indices[2]; uint32_t valid_len[2];
    const GpuStrengthItem* strength[2]; uint32_t strength_len[2];
    // P2b/P3:per-board 終端表。river/showdown off 長 1327(by (turn,river) pair);turn-fold off 長 53;flop-fold 單表。
    const uint16_t* term_valid_river[2]; uint32_t term_valid_river_len[2];
    const uint32_t* term_valid_river_off[2];
    const GpuStrengthItem* term_strength_river[2]; uint32_t term_strength_river_len[2];
    const uint32_t* term_strength_river_off[2];
    const uint16_t* term_valid_turn[2]; uint32_t term_valid_turn_len[2];
    const uint32_t* term_valid_turn_off[2];
    const uint16_t* term_valid_flop[2]; uint32_t term_valid_flop_len[2];   // P3:flop-fold(單表)
    // P2d:chance 花色同構表(跨所有 chance 節點串接;river-only/無同構 → 空,指標可 nullptr)。
    const uint16_t* iso_rep;  uint32_t iso_rep_len;
    const uint16_t* iso_perm; uint32_t iso_perm_len;
    uint32_t iso_perm_stride;
    // P4-B1:批次數(同時解的 spot 數;1 = 單-spot,與既有路徑位元同)。
    uint32_t batch;
    // M2:bunching dense 終端(transposed arena + by-hand strength,CSR by (turn,river) pair;off 長 1327)。
    //   bunching off → enabled=0、指標 nullptr、len 0。**欄位順序須與 .rs SlabRiverInit 末端一致**。
    // 寬範圍 Part 2:arena 改 int16(scale 見末端 bunch_arena_*_scale)。
    const int16_t*  bunch_arena[2];    uint32_t bunch_arena_len[2];
    const uint32_t* bunch_arena_off[2];
    const uint16_t* bunch_strength[2]; uint32_t bunch_strength_len[2];
    const uint32_t* bunch_strength_off[2];
    double          bunching_num_combinations;
    int             bunching_enabled;
    // M2 Step 3:turn-fold(CSR by turn card,off 53)/ flop-fold(單表)bunching arena。**順序須與 .rs 末端一致**。
    const int16_t*  bunch_arena_turn[2]; uint32_t bunch_arena_turn_len[2];
    const uint32_t* bunch_arena_turn_off[2];
    const int16_t*  bunch_arena_flop[2]; uint32_t bunch_arena_flop_len[2];
    // 寬範圍 Part 2:int16 反量化 scale(per-player;river/turn/flop 各一)。**順序須與 .rs 末端一致**。
    float           bunch_arena_scale[2];
    float           bunch_arena_turn_scale[2];
    float           bunch_arena_flop_scale[2];
    // 寬範圍 Part 3:cfreach/cfv 暫態 buffer 用 fp16(1=on)。**新增於末端 → 既有欄位 offset 不變(append-only)**。
    uint32_t        fp16_scratch;
    const uint32_t* showdown_bucket_off[2]; uint32_t showdown_bucket_off_len[2];
    const uint16_t* showdown_bucket_rank[2]; uint32_t showdown_bucket_rank_len[2];
    const uint16_t* hero_bounds[2]; uint32_t hero_bounds_len[2];
};

// P2b/P3:終端 board 表打包(by-value 傳給 kernel,免逐指標穿線)。
struct GpuTermTables {
    const uint32_t* bucket_off[2]; const uint16_t* bucket_rank[2];
    const uint16_t* hero_bounds[2];
    const uint16_t* vr[2];  const uint32_t* vro[2];   // river/showdown 有效手 CSR(**by (turn,river) pair index**;off len 1327)
    const GpuStrengthItem* sr[2]; const uint32_t* sro[2]; // river/showdown strength CSR(同上)
    const uint16_t* vt[2];  const uint32_t* vto[2];   // turn-fold 有效手 CSR(by turn card 0..52;off len 53)
    const uint16_t* vf[2];  uint32_t vf_len[2];        // P3:flop-fold 有效手(單一表,flop 固定)
    const uint8_t*  cards[2];                          // private_cards(板無關)
};

// M2:bunching dense 終端表打包(by-value 傳給 kernel)。bunching off → enabled=0、指標 nullptr。
//   arena[p] = hero=p 的 per-board transposed arena(CSR by (turn,river) pair,off len 1327;
//   段 = H_opp*H_hero、arena_t[v*H_hero+h]);str[p] = hero=p 的 per-board full-H by-hand 強度
//   (CSR by pair;段長 = H_p、0=阻擋/未評估哨兵)。對齊 CPU evaluate_*_bunching(M1 已對拍)。
//   **寬範圍 Part 2:arena 改 int16**(組合計數恆為整數;1 家蓋牌 max 259→scale=1 **位元等同**,2+ 家
//   max>32767→per-arena 全域 scale=max/32767、量化相對誤差 ≤1.06e-4 « 0.5% pot)。kernel 內層讀 (float)i16、
//   scale 折進 per-terminal payoff/win-lose(fold:payoff*=scale;showdown:win/lose*=scale)→ bytes 砍半、scale=1 時位元等同。
struct GpuBunchTables {
    int             enabled;
    double          num_comb;            // bunching_num_combinations(終端金額除數)
    const int16_t*  arena[2];   const uint32_t* arena_off[2];        // river-fold/showdown,CSR by (turn,river) pair(off 1327)
    const uint16_t* str[2];     const uint32_t* str_off[2];          // showdown by-hand 強度(僅 river)
    const int16_t*  arena_turn[2]; const uint32_t* arena_turn_off[2]; // turn-fold,CSR by turn card(off 53)
    const int16_t*  arena_flop[2]; uint32_t arena_flop_len[2];        // flop-fold,單表(無 off,aoff=0;len 供空段守衛)
    float           arena_scale[2];      // int16 反量化 scale(per-player;river)。scale=1 → 位元等同 f32。
    float           arena_turn_scale[2]; // turn-fold scale
    float           arena_flop_scale[2]; // flop-fold scale
};

// P3:(turn,river) → pair index(對齊 game.rs::card_pair_to_index;P2b 已驗證一致)。
__device__ __host__ inline uint32_t gpu_card_pair_index(uint32_t a, uint32_t b) {
    uint32_t lo = (a < b) ? a : b, hi = (a < b) ? b : a;
    return lo * (101u - lo) / 2u + hi - 1u;
}

// P2d:chance 花色同構表打包(up-sweep 用;by-value 傳給 kernel)。
//   iso_rep[iso_offset+e] = 第 e 個被消去牌的代表子 action index(0..num_actions);
//   iso_perm[(e2)*stride + h](e2 = (iso_offset+e)*2 + player)= 預解析 gather 置換:
//     cfv[rep][perm(h)] = (CPU apply_swap 後的) 被消去牌視角值 → 免就地 swap、無 race。
struct GpuIsoTables {
    const uint16_t* iso_rep;
    const uint16_t* iso_perm;
    uint32_t        iso_perm_stride;
};

// 常駐 GPU 狀態(host 持有裝置指標)。
struct SlabRiverState {
    GpuNode* d_nodes;  uint32_t num_nodes;
    float* d_strategy; float* d_regrets; uint32_t strat_total_len;
    // 節點鎖定(study UI lock/re-solve):strategy 同佈局;未鎖 (node,hand) = -1 哨兵、
    // 鎖定手 = 鎖定分佈機率。nullptr(預設)= 無鎖 → 所有路徑逐位元同今碼。
    // 批次(batch>1)時各 spot 共用同一鎖定表(resolve 恆單-spot;lib 批次不上鎖)。
    float* d_locked;
    uint32_t h[2];
    int32_t  starting_pot; float num_combinations; uint32_t root_index;
    uint8_t*  d_private_cards[2];
    float*    d_initial_weights[2];
    uint16_t* d_same_hand_index[2];
    uint16_t* d_valid_indices[2]; uint32_t valid_len[2];
    GpuStrengthItem* d_strength[2]; uint32_t strength_len[2];
    // S4:迭代 scratch + 拓樸。
    uint32_t* d_topo;                  // BFS 拓樸序(parent-before-child),len = num_nodes
    uint32_t* d_terminal_ids; uint32_t num_terminal; // 終端 node_id 清單
    // D:register-block 終端 K-tile —— 把已排序終端依(board,is_fold)切成 ≤K 連續 tile;wave 每 block 認領一 tile,
    //   同 tile K 個終端共用 arena W(只 load 一次、跨 K 暫存器重用)。bunching wave-only;非 bunching 仍 per-terminal。
    uint32_t* d_tile_start;            // 各 tile 在 d_terminal_ids 的起點,len = num_tiles
    uint32_t* d_tile_count;            // 各 tile 終端數(1..K),len = num_tiles
    uint32_t  num_tiles;
    uint32_t  max_h;                   // = max(h[0], h[1]),scratch 緩衝 stride
    int       fp16_scratch;            // 寬範圍 Part 3:cfreach/cfv 用 fp16(opt-in;0=f32 預設 位元等同)
    void*     d_cfreach;               // [node][opp_hand],down-sweep 輸出(stride = max_h)。型別 fp16_scratch?__half:float
    void*     d_cfv;                   // [node][hero_hand],terminal-reduce + up-sweep(stride = max_h)。同上
    // P1:BFS-wave 分層(grid.sync 逐層同步用)。d_topo 本身即 BFS=層序 → 直接當 level_nodes。
    uint32_t* d_level_start;           // 各層在 d_topo 的 offset,len = num_levels+1
    uint32_t  num_levels;              // 樹深(層數)
    // P2b/P3:per-board 終端表(device)。river/showdown off 長 1327(by (turn,river) pair);turn-fold off 長 53;flop-fold 單表。
    uint16_t* d_tvr[2]; uint32_t* d_tvr_off[2]; uint32_t tvr_len[2];
    GpuStrengthItem* d_tsr[2]; uint32_t* d_tsr_off[2]; uint32_t tsr_len[2];
    uint32_t* d_showdown_bucket_off[2]; uint32_t showdown_bucket_off_len[2];
    uint16_t* d_showdown_bucket_rank[2]; uint32_t showdown_bucket_rank_len[2];
    uint16_t* d_hero_bounds[2]; uint32_t hero_bounds_len[2];
    uint16_t* d_tvt[2]; uint32_t* d_tvt_off[2]; uint32_t tvt_len[2];
    uint16_t* d_tvf[2]; uint32_t tvf_len[2];   // P3:flop-fold(單表)
    // P2d:chance 花色同構表(device;up-sweep gather 用。river-only/無同構 → nullptr)。
    uint16_t* d_iso_rep;  uint32_t iso_rep_len;
    uint16_t* d_iso_perm; uint32_t iso_perm_len;
    uint32_t  iso_perm_stride;
    // P4-B1:批次吞吐 —— 同時解 batch 個 spot(strategy/regrets/cfreach/cfv 各 batch× 緩衝;tree/tables 共用)。
    uint32_t  batch;
    // B2-大sol:wave 平行 showdown global scratch 的容量 = max_M = max over board 之 (sol-2)
    //   (= 對手單板最大有效手數;init 由 term_strength_river_off 掃出)。M>RCFR_MAX_SD 的板才會用到。
    uint32_t  sd_cap;
    // Optional solver-lifetime wave workspace. Disabled by default to preserve the old A/B path.
    int       reuse_wave_workspace;
    float*    d_disc;
    uint32_t  d_disc_cap_iters;
    double*   d_sd_pref;
    double*   d_sd_cardCfr;
    uint16_t* d_sd_str;
    uint16_t* d_sd_cardStr;
    uint32_t  sd_grid_cap;
    uint64_t  workspace_allocation_count;
    uint64_t  workspace_grow_count;
    uint64_t  workspace_reuse_count;
    uint64_t  workspace_peak_bytes;
    uint64_t  workspace_wave_count;
    // M2:bunching dense 終端(device 指標;bunching off → 全 nullptr/0/enabled=0)。寬範圍 Part 2:arena 改 int16 + scale。
    int16_t*  d_bunch_arena[2];    uint32_t bunch_arena_len[2];
    uint32_t* d_bunch_arena_off[2];
    uint16_t* d_bunch_strength[2]; uint32_t bunch_strength_len[2];
    uint32_t* d_bunch_strength_off[2];
    double    bunching_num_combinations;
    int       bunching_enabled;
    // M2 Step 3:turn-fold / flop-fold bunching arena(fold-only,無強度)。
    int16_t*  d_bunch_arena_turn[2]; uint32_t bunch_arena_turn_len[2];
    uint32_t* d_bunch_arena_turn_off[2];
    int16_t*  d_bunch_arena_flop[2]; uint32_t bunch_arena_flop_len[2];
    // 寬範圍 Part 2:int16 反量化 scale(per-player;river/turn/flop)。
    float     bunch_arena_scale[2];
    float     bunch_arena_turn_scale[2];
    float     bunch_arena_flop_scale[2];
};

struct SlabRiverWorkspaceStats {
    uint64_t allocation_count;
    uint64_t grow_count;
    uint64_t reuse_count;
    uint64_t peak_bytes;
    uint64_t wave_count;
    int      enabled;
    int      showdown_scratch_enabled;
};

static constexpr int RCFR_CUDA_EVENT_PROFILE_ERROR = 995;
static constexpr size_t RCFR_DYNAMIC_SHARED_LIMIT_BYTES = 48u * 1024u;

static cudaError_t showdown_dynamic_shared_bytes(
    uint32_t sd_cap, const cudaDeviceProp& prop, size_t* out)
{
    if (!out) return cudaErrorInvalidValue;
    *out = 0;
#if SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN == 1
    if (sd_cap <= 256u) return cudaSuccess;
    const uint64_t bytes = 24ull * static_cast<uint64_t>(sd_cap);
    if (bytes > 0xffffffffull || bytes >= RCFR_DYNAMIC_SHARED_LIMIT_BYTES
        || bytes > static_cast<uint64_t>(prop.sharedMemPerBlock))
        return cudaErrorInvalidValue;
    *out = static_cast<size_t>(bytes);
#else
    (void)sd_cap;
    (void)prop;
#endif
    return cudaSuccess;
}

static cudaError_t showdown_total_shared_bytes(
    uint32_t static_bytes, size_t dynamic_bytes, const cudaDeviceProp& prop,
    uint32_t* out)
{
    if (!out || dynamic_bytes > static_cast<size_t>(UINT32_MAX))
        return cudaErrorInvalidValue;
    const size_t total = static_cast<size_t>(static_bytes) + dynamic_bytes;
    if (total < dynamic_bytes || total > static_cast<size_t>(UINT32_MAX)
        || total > static_cast<size_t>(prop.sharedMemPerBlock)
        || total > static_cast<size_t>(prop.sharedMemPerMultiprocessor))
        return cudaErrorInvalidValue;
    *out = static_cast<uint32_t>(total);
    return cudaSuccess;
}

struct SlabWaveEventTiming {
    double   alloc_h2d_host_ms;
    float    kernel_event_ms;
    float    theoretical_occupancy_pct;
    uint32_t grid_x;
    uint32_t block_x;
    uint32_t dynamic_shared_bytes;
    uint32_t static_shared_bytes;
    uint32_t total_shared_bytes;
    uint32_t registers_per_thread;
    uint32_t max_threads_per_block;
    uint32_t active_blocks_per_sm;
    uint32_t thread_block_limit;
    uint32_t register_block_limit;
    uint32_t shared_block_limit;
    uint32_t limiter_mask;
    uint32_t sd_cap;
    uint32_t launch_count;
    int      showdown_global_scratch;
    uint64_t global_showdown_cycles;
    uint64_t global_showdown_total_cycles;
    uint64_t global_showdown_call_count;
    uint32_t global_showdown_block_count;
    uint32_t global_showdown_buffer_blocks;
    float    global_showdown_ratio;
    int      global_showdown_profile_enabled;
    uint32_t phase_block_count;
    uint32_t phase_buffer_blocks;
    float    phase_mean_share[4];
    float    phase_min_share[4];
    float    phase_max_share[4];
    int      phase_profile_enabled;
};

static_assert(sizeof(SlabWaveEventTiming) == 184, "GpuWaveEventTiming ABI drift");
static_assert(sizeof(SlabWavePhaseBlockTiming) == 32, "SlabWavePhaseBlockTiming ABI drift");

static size_t workspace_bytes(const SlabRiverState* s) {
    size_t bytes = sizeof(float) * (size_t)3 * s->d_disc_cap_iters;
    if (s->sd_grid_cap != 0) {
        bytes += sizeof(double) * (size_t)s->sd_grid_cap * s->sd_cap;
        bytes += sizeof(double) * (size_t)s->sd_grid_cap * 2 * s->sd_cap;
#if SLAB_GPU_STATIC_CARD_BUCKETS == 0
        bytes += sizeof(uint16_t) * (size_t)s->sd_grid_cap * s->sd_cap;
        bytes += sizeof(uint16_t) * (size_t)s->sd_grid_cap * 2 * s->sd_cap;
#endif
    }
    return bytes;
}

static void workspace_update_peak(SlabRiverState* s) {
    size_t bytes = workspace_bytes(s);
    if (bytes > s->workspace_peak_bytes) s->workspace_peak_bytes = (uint64_t)bytes;
}

static cudaError_t ensure_disc_workspace(SlabRiverState* s, uint32_t n_iters) {
    if (s->d_disc && s->d_disc_cap_iters >= n_iters) return cudaSuccess;
    float* next = nullptr;
    cudaError_t e = cudaMalloc(&next, sizeof(float) * (size_t)3 * n_iters);
    if (e) return e;
    if (s->d_disc) {
        cudaFree(s->d_disc);
        s->workspace_grow_count++;
    }
    s->d_disc = next;
    s->d_disc_cap_iters = n_iters;
    s->workspace_allocation_count++;
    workspace_update_peak(s);
    return cudaSuccess;
}

static cudaError_t ensure_showdown_workspace(SlabRiverState* s, uint32_t grid) {
    if (s->sd_cap <= 256u) return cudaSuccess;
    if (s->d_sd_pref && s->sd_grid_cap >= grid) return cudaSuccess;

    size_t nblk = (size_t)grid;
    double* next_pref = nullptr;
    double* next_card_cfr = nullptr;
#if SLAB_GPU_STATIC_CARD_BUCKETS == 0
    uint16_t* next_str = nullptr;
    uint16_t* next_card_str = nullptr;
#endif
    cudaError_t e = cudaMalloc(&next_pref, sizeof(double) * nblk * s->sd_cap);
    if (!e) e = cudaMalloc(&next_card_cfr, sizeof(double) * nblk * 2 * s->sd_cap);
#if SLAB_GPU_STATIC_CARD_BUCKETS == 0
    if (!e) e = cudaMalloc(&next_str, sizeof(uint16_t) * nblk * s->sd_cap);
    if (!e) e = cudaMalloc(&next_card_str, sizeof(uint16_t) * nblk * 2 * s->sd_cap);
#endif
    if (e) {
        cudaFree(next_pref); cudaFree(next_card_cfr);
#if SLAB_GPU_STATIC_CARD_BUCKETS == 0
        cudaFree(next_str); cudaFree(next_card_str);
#endif
        return e;
    }

    bool grew = s->d_sd_pref != nullptr;
    cudaFree(s->d_sd_pref); cudaFree(s->d_sd_cardCfr);
#if SLAB_GPU_STATIC_CARD_BUCKETS == 0
    cudaFree(s->d_sd_str); cudaFree(s->d_sd_cardStr);
#endif
    s->d_sd_pref = next_pref;
    s->d_sd_cardCfr = next_card_cfr;
#if SLAB_GPU_STATIC_CARD_BUCKETS == 0
    s->d_sd_str = next_str;
    s->d_sd_cardStr = next_card_str;
#endif
    s->sd_grid_cap = grid;
    s->workspace_allocation_count += (SLAB_GPU_STATIC_CARD_BUCKETS == 1) ? 2 : 4;
    if (grew) s->workspace_grow_count++;
    workspace_update_peak(s);
    return cudaSuccess;
}

// 由 state 組 GpuTermTables(launcher 用)。
static GpuTermTables make_term_tables(const SlabRiverState* s) {
    GpuTermTables t;
    for (int p = 0; p < 2; p++) {
        t.vr[p] = s->d_tvr[p];  t.vro[p] = s->d_tvr_off[p];
        t.sr[p] = s->d_tsr[p];  t.sro[p] = s->d_tsr_off[p];
        t.bucket_off[p] = s->d_showdown_bucket_off[p];
        t.bucket_rank[p] = s->d_showdown_bucket_rank[p];
        t.hero_bounds[p] = s->d_hero_bounds[p];
        t.vt[p] = s->d_tvt[p];  t.vto[p] = s->d_tvt_off[p];
        t.vf[p] = s->d_tvf[p];  t.vf_len[p] = s->tvf_len[p];
        t.cards[p] = s->d_private_cards[p];
    }
    return t;
}

// 由 state 組 GpuIsoTables(up-sweep launcher 用)。
static GpuIsoTables make_iso_tables(const SlabRiverState* s) {
    GpuIsoTables t;
    t.iso_rep = s->d_iso_rep;
    t.iso_perm = s->d_iso_perm;
    t.iso_perm_stride = s->iso_perm_stride;
    return t;
}

// 終端 by-board 排序鍵(同板同型〔turn,river,is_fold〕相鄰):終端相一波 gridDim block 命中少數板 →
//   per-board arena/表 block(river/showdown=pair〔221KB@235手〕、turn-fold=turn card、flop-fold=單表)L2 重用;
//   且 D register-block 以此鍵把同板同型終端切 tile 共用 arena W。**is_fold 入鍵(最低位)是 D 正確性必需**:
//   river-fold 與 river-showdown 同〔turn,river〕但 W 結構不同(fold=純 arena+payoff;showdown=arena⊙sign),
//   絕不可同 tile。key = (turn_card<<9)|(river_card<<1)|is_fold(turn/river 0xFF=未發 → flop/turn-fold 自然各自成群)。
#define DENSE_KBLOCK_K 4   // D:register-block tile 上限(同板同型 ≤K 終端共用一次 arena load)。實測 K=4 最佳:
                           //   flop-lib 終端 1.58×(K=8 因暫存器壓力拖累整 wave kernel occupancy → 反退到 1.12×)。
static inline uint32_t gpu_term_key(const GpuNode& nd) {
    return ((uint32_t)nd.turn_card << 9) | ((uint32_t)nd.river_card << 1) | (uint32_t)(nd.is_fold ? 1u : 0u);
}
struct GpuTermSort { uint32_t key; uint32_t nid; };
static int cmp_gpu_term_sort(const void* a, const void* b) {
    uint32_t ka = ((const GpuTermSort*)a)->key, kb = ((const GpuTermSort*)b)->key;
    return (ka > kb) - (ka < kb);
}

// 由 state 組 GpuBunchTables(終端 launcher 用)。bunching off → enabled=0(kernel 走 incl-excl)。
static GpuBunchTables make_bunch_tables(const SlabRiverState* s) {
    GpuBunchTables t;
    t.enabled = s->bunching_enabled;
    t.num_comb = s->bunching_num_combinations;
    for (int p = 0; p < 2; p++) {
        t.arena[p] = s->d_bunch_arena[p];   t.arena_off[p] = s->d_bunch_arena_off[p];
        t.str[p]   = s->d_bunch_strength[p]; t.str_off[p]   = s->d_bunch_strength_off[p];
        t.arena_turn[p] = s->d_bunch_arena_turn[p]; t.arena_turn_off[p] = s->d_bunch_arena_turn_off[p];
        t.arena_flop[p] = s->d_bunch_arena_flop[p]; t.arena_flop_len[p] = s->bunch_arena_flop_len[p];
        t.arena_scale[p] = s->bunch_arena_scale[p];           // 寬範圍 Part 2:int16 反量化 scale
        t.arena_turn_scale[p] = s->bunch_arena_turn_scale[p];
        t.arena_flop_scale[p] = s->bunch_arena_flop_scale[p];
    }
    return t;
}

// 終端 dispatch 用的「停用」bunch 表(per-launch / single-block 決定性參照路徑 → 永走 incl-excl)。
static __device__ __host__ inline GpuBunchTables bunch_disabled() {
    GpuBunchTables t; t.enabled = 0; t.num_comb = 1.0;
    for (int p = 0; p < 2; p++) {
        t.arena[p] = nullptr; t.arena_off[p] = nullptr; t.str[p] = nullptr; t.str_off[p] = nullptr;
        t.arena_turn[p] = nullptr; t.arena_turn_off[p] = nullptr; t.arena_flop[p] = nullptr; t.arena_flop_len[p] = 0;
        t.arena_scale[p] = 1.0f; t.arena_turn_scale[p] = 1.0f; t.arena_flop_scale[p] = 1.0f;
    }
    return t;
}

extern "C" void slab_river_free(SlabRiverState* s) {
    if (!s) return;
    cudaFree(s->d_disc);
    cudaFree(s->d_sd_pref); cudaFree(s->d_sd_cardCfr); cudaFree(s->d_sd_str); cudaFree(s->d_sd_cardStr);
    cudaFree(s->d_nodes);
    cudaFree(s->d_strategy);
    cudaFree(s->d_regrets);
    cudaFree(s->d_locked);
    for (int p = 0; p < 2; p++) {
        cudaFree(s->d_private_cards[p]);
        cudaFree(s->d_initial_weights[p]);
        cudaFree(s->d_same_hand_index[p]);
        cudaFree(s->d_valid_indices[p]);
        cudaFree(s->d_strength[p]);
        cudaFree(s->d_tvr[p]); cudaFree(s->d_tvr_off[p]);
        cudaFree(s->d_tsr[p]); cudaFree(s->d_tsr_off[p]);
        cudaFree(s->d_showdown_bucket_off[p]);
        cudaFree(s->d_showdown_bucket_rank[p]);
        cudaFree(s->d_hero_bounds[p]);
        cudaFree(s->d_tvt[p]); cudaFree(s->d_tvt_off[p]);
        cudaFree(s->d_tvf[p]);
        cudaFree(s->d_bunch_arena[p]); cudaFree(s->d_bunch_arena_off[p]);
        cudaFree(s->d_bunch_strength[p]); cudaFree(s->d_bunch_strength_off[p]);
        cudaFree(s->d_bunch_arena_turn[p]); cudaFree(s->d_bunch_arena_turn_off[p]);
        cudaFree(s->d_bunch_arena_flop[p]);
    }
    cudaFree(s->d_iso_rep);
    cudaFree(s->d_iso_perm);
    cudaFree(s->d_topo);
    cudaFree(s->d_terminal_ids);
    cudaFree(s->d_tile_start);
    cudaFree(s->d_tile_count);
    cudaFree(s->d_cfreach);
    cudaFree(s->d_cfv);
    cudaFree(s->d_level_start);
    free(s);
}

extern "C" int slab_river_set_wave_workspace_reuse(SlabRiverState* s, int enabled) {
    if (!s || (enabled != 0 && enabled != 1)) return 997;
    s->reuse_wave_workspace = enabled;
    return 0;
}

extern "C" int slab_river_workspace_stats(const SlabRiverState* s, SlabRiverWorkspaceStats* out) {
    if (!s || !out) return 997;
    out->allocation_count = s->workspace_allocation_count;
    out->grow_count = s->workspace_grow_count;
    out->reuse_count = s->workspace_reuse_count;
    out->peak_bytes = s->workspace_peak_bytes;
    out->wave_count = s->workspace_wave_count;
    out->enabled = s->reuse_wave_workspace;
    out->showdown_scratch_enabled = s->sd_cap > 256u ? 1 : 0;
    return 0;
}

// 小工具:cudaMalloc + H2D 一塊 host buffer(bytes);失敗回非 0、成功設 *dptr。
static cudaError_t upload_bytes(void** dptr, const void* host, size_t bytes) {
    *dptr = nullptr;
    if (bytes == 0) return cudaSuccess;  // 空表:留 nullptr(kernel 不會解參考,因 off 區間長 0)
    cudaError_t e = cudaMalloc(dptr, bytes);
    if (e) return e;
    return cudaMemcpy(*dptr, host, bytes, cudaMemcpyHostToDevice);
}

// 配置 + 上傳。回傳 0=成功;非 0 = cudaError_t(失敗時已釋放部分配置)。*out 設為 handle 或 nullptr。
extern "C" int slab_river_init(const SlabRiverInit* in, SlabRiverState** out) {
    *out = nullptr;
    SlabRiverState* s = (SlabRiverState*)calloc(1, sizeof(SlabRiverState));
    if (!s) return 999;
    s->num_nodes = in->num_nodes;
    s->strat_total_len = in->strat_total_len;
    s->h[0] = in->h_oop;
    s->h[1] = in->h_ip;
    s->starting_pot = in->starting_pot;
    s->num_combinations = in->num_combinations;
    s->root_index = in->root_index;
    s->batch = in->batch ? in->batch : 1;   // P4-B1:同時解的 spot 數(1 = 單-spot)
    s->bunching_enabled = in->bunching_enabled;                     // M2:bunching dense 終端
    s->bunching_num_combinations = in->bunching_num_combinations;

    cudaError_t e;
    e = cudaMalloc(&s->d_nodes, sizeof(GpuNode) * in->num_nodes);                       if (e) goto fail;
    e = cudaMemcpy(s->d_nodes, in->nodes, sizeof(GpuNode) * in->num_nodes, cudaMemcpyHostToDevice); if (e) goto fail;
    // P4-B1:strategy/regrets 各 batch× 緩衝(每 spot 一份;tree/tables 共用)。
    e = cudaMalloc(&s->d_strategy, sizeof(float) * (size_t)in->strat_total_len * s->batch); if (e) goto fail;
    e = cudaMemset(s->d_strategy, 0, sizeof(float) * (size_t)in->strat_total_len * s->batch); if (e) goto fail;
    e = cudaMalloc(&s->d_regrets, sizeof(float) * (size_t)in->strat_total_len * s->batch);  if (e) goto fail;
    e = cudaMemset(s->d_regrets, 0, sizeof(float) * (size_t)in->strat_total_len * s->batch); if (e) goto fail;

    for (int p = 0; p < 2; p++) {
        uint32_t H = (p == 0) ? in->h_oop : in->h_ip;
        e = cudaMalloc(&s->d_private_cards[p], in->private_cards_len[p]);                if (e) goto fail;
        e = cudaMemcpy(s->d_private_cards[p], in->private_cards[p], in->private_cards_len[p], cudaMemcpyHostToDevice); if (e) goto fail;
        // 解庫 P0:initial_weights per-slot 化 = B×H 串接(slot b 的權重在 [b*H, (b+1)*H))。
        //   non-wave / B=1 路徑只用 slot 0(前 H)→ 與舊版位元同;wave root-init 依 b 偏移讀。
        e = cudaMalloc(&s->d_initial_weights[p], sizeof(float) * (size_t)H * s->batch);                     if (e) goto fail;
        e = cudaMemcpy(s->d_initial_weights[p], in->initial_weights[p], sizeof(float) * (size_t)H * s->batch, cudaMemcpyHostToDevice); if (e) goto fail;
        e = cudaMalloc(&s->d_same_hand_index[p], sizeof(uint16_t) * H);                  if (e) goto fail;
        e = cudaMemcpy(s->d_same_hand_index[p], in->same_hand_index[p], sizeof(uint16_t) * H, cudaMemcpyHostToDevice); if (e) goto fail;
        s->valid_len[p] = in->valid_len[p];
        e = cudaMalloc(&s->d_valid_indices[p], sizeof(uint16_t) * in->valid_len[p]);     if (e) goto fail;
        e = cudaMemcpy(s->d_valid_indices[p], in->valid_indices[p], sizeof(uint16_t) * in->valid_len[p], cudaMemcpyHostToDevice); if (e) goto fail;
        s->strength_len[p] = in->strength_len[p];
        e = cudaMalloc(&s->d_strength[p], sizeof(GpuStrengthItem) * in->strength_len[p]); if (e) goto fail;
        e = cudaMemcpy(s->d_strength[p], in->strength[p], sizeof(GpuStrengthItem) * in->strength_len[p], cudaMemcpyHostToDevice); if (e) goto fail;
        // P2b/P3:per-board 終端表。river/showdown off 長 1327(by (turn,river) pair);turn-fold off 長 53;
        //   flop-fold 單表(無 off)。空表 → upload_bytes 留 nullptr。
        s->tvr_len[p] = in->term_valid_river_len[p];
        e = upload_bytes((void**)&s->d_tvr[p], in->term_valid_river[p], sizeof(uint16_t) * in->term_valid_river_len[p]); if (e) goto fail;
        e = upload_bytes((void**)&s->d_tvr_off[p], in->term_valid_river_off[p], sizeof(uint32_t) * 1327);                if (e) goto fail;
        s->tsr_len[p] = in->term_strength_river_len[p];
        e = upload_bytes((void**)&s->d_tsr[p], in->term_strength_river[p], sizeof(GpuStrengthItem) * in->term_strength_river_len[p]); if (e) goto fail;
        e = upload_bytes((void**)&s->d_tsr_off[p], in->term_strength_river_off[p], sizeof(uint32_t) * 1327);             if (e) goto fail;
#if SLAB_GPU_STATIC_CARD_BUCKETS == 1
        if (!in->showdown_bucket_off[p] || in->showdown_bucket_off_len[p] != 1326u * 53u) {
            e = (cudaError_t)995; goto fail;
        }
        if (in->showdown_bucket_off[p][in->showdown_bucket_off_len[p] - 1u]
            != in->showdown_bucket_rank_len[p]) {
            e = (cudaError_t)995; goto fail;
        }
        s->showdown_bucket_off_len[p] = in->showdown_bucket_off_len[p];
        e = upload_bytes((void**)&s->d_showdown_bucket_off[p], in->showdown_bucket_off[p],
                         sizeof(uint32_t) * in->showdown_bucket_off_len[p]); if (e) goto fail;
        s->showdown_bucket_rank_len[p] = in->showdown_bucket_rank_len[p];
        e = upload_bytes((void**)&s->d_showdown_bucket_rank[p], in->showdown_bucket_rank[p],
                         sizeof(uint16_t) * (size_t)in->showdown_bucket_rank_len[p]); if (e) goto fail;
#endif
#if SLAB_GPU_STATIC_HERO_BOUNDS == 1
        if (!in->hero_bounds[p]
            || in->term_strength_river_len[p] > 0xffffffffu / 6u
            || in->hero_bounds_len[p] != 6u * in->term_strength_river_len[p]) {
            e = (cudaError_t)995; goto fail;
        }
        {
            const uint32_t* hero_off = in->term_strength_river_off[p];
            const uint32_t* opp_strength_off = in->term_strength_river_off[p ^ 1];
            const uint32_t* opp_bucket_off = in->showdown_bucket_off[p ^ 1];
            const GpuStrengthItem* hero_items = in->term_strength_river[p];
            const GpuStrengthItem* opp_items = in->term_strength_river[p ^ 1];
            const uint16_t* opp_bucket_rank = in->showdown_bucket_rank[p ^ 1];
            const uint32_t opp_bucket_rank_len = in->showdown_bucket_rank_len[p ^ 1];
            if (!hero_off || !opp_strength_off || !opp_bucket_off || !opp_bucket_rank
                || !hero_items || !opp_items
                || in->showdown_bucket_off_len[p ^ 1] != 1326u * 53u
                || hero_off[0] != 0u || opp_strength_off[0] != 0u
                || hero_off[1326] != in->term_strength_river_len[p]
                || opp_strength_off[1326] != in->term_strength_river_len[p ^ 1]
                || opp_bucket_off[0] != 0u
                || opp_bucket_off[0] > opp_bucket_rank_len
                || opp_bucket_off[1326u * 53u - 1u] != opp_bucket_rank_len) {
                e = (cudaError_t)995; goto fail;
            }
            for (uint32_t pi = 0; pi < 1326u; pi++) {
                uint32_t base = hero_off[pi], next = hero_off[pi + 1u];
                uint32_t opp_base = opp_strength_off[pi], opp_next = opp_strength_off[pi + 1u];
                uint32_t seg = next - base;
                uint32_t opp_seg = opp_next - opp_base;
                if (next < base || next > in->term_strength_river_len[p]
                    || opp_next < opp_base || opp_next > in->term_strength_river_len[p ^ 1]
                    || seg == 1u || opp_seg == 1u) {
                    e = (cudaError_t)995; goto fail;
                }
                uint32_t count = (seg >= 2u) ? seg - 2u : 0u;
                uint32_t opp_count = (opp_seg >= 2u) ? opp_seg - 2u : 0u;
                if (seg >= 2u) {
                    for (uint32_t rank = 1; rank < count; rank++) {
                        if (hero_items[base + rank].strength > hero_items[base + rank + 1u].strength) {
                            e = (cudaError_t)995; goto fail;
                        }
                    }
                }
                if (opp_seg >= 2u) {
                    for (uint32_t rank = 1; rank < opp_count; rank++) {
                        if (opp_items[opp_base + rank].strength > opp_items[opp_base + rank + 1u].strength) {
                            e = (cudaError_t)995; goto fail;
                        }
                    }
                }
                for (uint32_t card = 0; card < 52u; card++) {
                    uint32_t bucket = pi * 53u + card;
                    uint32_t bucket_begin = opp_bucket_off[bucket];
                    uint32_t bucket_end = opp_bucket_off[bucket + 1u];
                    if (bucket_end < bucket_begin || bucket_end > opp_bucket_rank_len) {
                        e = (cudaError_t)995; goto fail;
                    }
                    for (uint32_t k = bucket_begin; k < bucket_end; k++) {
                        uint32_t rank = opp_bucket_rank[k];
                        if (rank >= opp_count
                            || (k > bucket_begin
                                && opp_items[opp_base + rank].strength
                                    < opp_items[opp_base + opp_bucket_rank[k - 1u]].strength)) {
                            e = (cudaError_t)995; goto fail;
                        }
                    }
                }
                if (seg >= 2u) {
                    const uint16_t* bounds = in->hero_bounds[p] + 6u * base;
                    for (int k = 0; k < 6; k++) {
                        if (bounds[k] != 0) { e = (cudaError_t)995; goto fail; }
                    }
                    const uint16_t* tail = in->hero_bounds[p] + 6u * (base + seg - 1u);
                    for (int k = 0; k < 6; k++) {
                        if (tail[k] != 0) { e = (cudaError_t)995; goto fail; }
                    }
                }
                for (uint32_t rank = 0; rank < count; rank++) {
                    uint32_t item_index = base + 1u + rank;
                    const uint16_t* b = in->hero_bounds[p] + 6u * item_index;
                    if (b[0] > opp_count || b[1] > opp_count || b[0] > b[1]) {
                        e = (cudaError_t)995; goto fail;
                    }
                    uint32_t hand = hero_items[item_index].index;
                    uint32_t card_base = 2u * hand;
                    if (card_base + 1u >= in->private_cards_len[p]) {
                        e = (cudaError_t)995; goto fail;
                    }
                    for (int card_slot = 0; card_slot < 2; card_slot++) {
                        uint32_t card = in->private_cards[p][card_base + (uint32_t)card_slot];
                        if (card >= 52u) { e = (cudaError_t)995; goto fail; }
                        uint32_t bucket = pi * 53u + card;
                        uint32_t bucket_count = opp_bucket_off[bucket + 1u] - opp_bucket_off[bucket];
                        uint32_t lo = b[2u + 2u * (uint32_t)card_slot];
                        uint32_t hi = b[3u + 2u * (uint32_t)card_slot];
                        if (lo > bucket_count || hi > bucket_count || lo > hi) {
                            e = (cudaError_t)995; goto fail;
                        }
                    }
                }
            }
        }
        s->hero_bounds_len[p] = in->hero_bounds_len[p];
        e = upload_bytes((void**)&s->d_hero_bounds[p], in->hero_bounds[p],
                         sizeof(uint16_t) * (size_t)in->hero_bounds_len[p]); if (e) goto fail;
#else
        if (in->hero_bounds[p] || in->hero_bounds_len[p] != 0) {
            e = (cudaError_t)995; goto fail;
        }
#endif
        s->tvt_len[p] = in->term_valid_turn_len[p];
        e = upload_bytes((void**)&s->d_tvt[p], in->term_valid_turn[p], sizeof(uint16_t) * in->term_valid_turn_len[p]);  if (e) goto fail;
        e = upload_bytes((void**)&s->d_tvt_off[p], in->term_valid_turn_off[p], sizeof(uint32_t) * 53);                  if (e) goto fail;
        s->tvf_len[p] = in->term_valid_flop_len[p];
        e = upload_bytes((void**)&s->d_tvf[p], in->term_valid_flop[p], sizeof(uint16_t) * in->term_valid_flop_len[p]);  if (e) goto fail;
        // M2:bunching dense 終端表(transposed arena + by-hand strength,CSR by pair off 長 1327)。
        //   **僅 bunching 啟用時上傳**:停用時 Rust 端傳空 Vec(指標懸空、不可解參考)→ 整塊 gate,
        //   d_bunch_* 留 nullptr(calloc;kernel enabled=0 永不讀)。off 為固定 1327 長 → 不可用 len gate。
        if (in->bunching_enabled) {
            // 寬範圍 Part 2:arena 為 int16(sizeof(int16_t))+ per-arena 反量化 scale(複製進 state)。
            s->bunch_arena_len[p] = in->bunch_arena_len[p];
            e = upload_bytes((void**)&s->d_bunch_arena[p], in->bunch_arena[p], sizeof(int16_t) * (size_t)in->bunch_arena_len[p]);      if (e) goto fail;
            e = upload_bytes((void**)&s->d_bunch_arena_off[p], in->bunch_arena_off[p], sizeof(uint32_t) * 1327);                       if (e) goto fail;
            s->bunch_strength_len[p] = in->bunch_strength_len[p];
            e = upload_bytes((void**)&s->d_bunch_strength[p], in->bunch_strength[p], sizeof(uint16_t) * (size_t)in->bunch_strength_len[p]); if (e) goto fail;
            e = upload_bytes((void**)&s->d_bunch_strength_off[p], in->bunch_strength_off[p], sizeof(uint32_t) * 1327);                 if (e) goto fail;
            // Step 3:turn-fold arena(data 用 len gate;off 固定 53 須 enabled 才上傳)+ flop-fold 單表(len gate)。
            s->bunch_arena_turn_len[p] = in->bunch_arena_turn_len[p];
            e = upload_bytes((void**)&s->d_bunch_arena_turn[p], in->bunch_arena_turn[p], sizeof(int16_t) * (size_t)in->bunch_arena_turn_len[p]); if (e) goto fail;
            e = upload_bytes((void**)&s->d_bunch_arena_turn_off[p], in->bunch_arena_turn_off[p], sizeof(uint32_t) * 53);               if (e) goto fail;
            s->bunch_arena_flop_len[p] = in->bunch_arena_flop_len[p];
            e = upload_bytes((void**)&s->d_bunch_arena_flop[p], in->bunch_arena_flop[p], sizeof(int16_t) * (size_t)in->bunch_arena_flop_len[p]); if (e) goto fail;
            s->bunch_arena_scale[p] = in->bunch_arena_scale[p];
            s->bunch_arena_turn_scale[p] = in->bunch_arena_turn_scale[p];
            s->bunch_arena_flop_scale[p] = in->bunch_arena_flop_scale[p];
        }
    }

    // B2-大sol:掃 river strength CSR off(len 1327)算各 (turn,river) 板的 sol、取 max(sol-2) = wave
    //   平行 showdown global scratch 容量。M≤RCFR_MAX_SD 的板走 smem 快路(不耗此 scratch);>256 的板才用。
    {
        uint32_t max_m = 0;
        for (int p = 0; p < 2; p++) {
            const uint32_t* off = in->term_strength_river_off[p];
            if (!off) continue;
            for (uint32_t pi = 0; pi < 1326; pi++) {
                uint32_t seg = off[pi + 1] - off[pi];
                uint32_t m = (seg >= 2) ? (seg - 2) : 0;
                if (m > max_m) max_m = m;
            }
        }
        s->sd_cap = max_m;
    }

    // P2d:chance 花色同構表(跨節點串接;river-only/無同構 → 空 → nullptr)。
    s->iso_rep_len = in->iso_rep_len;
    s->iso_perm_len = in->iso_perm_len;
    s->iso_perm_stride = in->iso_perm_stride;
    e = upload_bytes((void**)&s->d_iso_rep,  in->iso_rep,  sizeof(uint16_t) * in->iso_rep_len);  if (e) goto fail;
    e = upload_bytes((void**)&s->d_iso_perm, in->iso_perm, sizeof(uint16_t) * in->iso_perm_len); if (e) goto fail;

    // ── S4:host 端建拓樸序(BFS,parent-before-child)+ 終端清單,上傳 + 配置迭代 scratch ──
    s->max_h = (in->h_oop > in->h_ip) ? in->h_oop : in->h_ip;
    {
        uint32_t n = in->num_nodes;
        uint32_t* topo  = (uint32_t*)malloc(sizeof(uint32_t) * n);
        uint32_t* queue = (uint32_t*)malloc(sizeof(uint32_t) * n);
        uint32_t* terms = (uint32_t*)malloc(sizeof(uint32_t) * n);
        uint32_t* depth = (uint32_t*)malloc(sizeof(uint32_t) * n);   // 各 node_id 的深度
        uint32_t* qdep  = (uint32_t*)malloc(sizeof(uint32_t) * n);   // queue 平行:各 queue 條目深度
        if (!topo || !queue || !terms || !depth || !qdep) { free(topo); free(queue); free(terms); free(depth); free(qdep); e = (cudaError_t)996; goto fail; }
        uint32_t qh = 0, qt = 0, ti = 0, nt = 0, max_depth = 0;
        queue[qt] = in->root_index; qdep[qt] = 0; qt++;
        while (qh < qt && ti < n) {
            uint32_t nid = queue[qh]; uint32_t d = qdep[qh]; qh++;
            topo[ti++] = nid;         // BFS 序 = 深度非遞減序 → topo 本身即「層序節點清單」
            depth[nid] = d;
            if (d > max_depth) max_depth = d;
            GpuNode nd = in->nodes[nid];
            if (nd.is_terminal) {
                terms[nt++] = nid;
            } else {
                for (uint32_t a = 0; a < nd.num_actions && qt < n; a++) {
                    queue[qt] = nd.children_start + a; qdep[qt] = d + 1; qt++;
                }
            }
        }
        s->num_terminal = nt;
        // **終端 by-board 排序(L2 重用,先量證終端佔 88%)**:把 terms[] 依 (turn,river) 板鍵排序 →
        //   wave 終端相一波 gridDim block 命中少數板 → per-board arena/表 block 駐 L2、跨終端重用
        //   (取代 scattered 每終端從 global 重讀 ~221KB → ~132GB/it 降至 ~板數×block)。**結果位元不變**:
        //   終端各寫自身 cfv 列(互不重疊)→ 順序不影響值;topo/level_start(down/up)不動。
        if (nt > 1) {
            GpuTermSort* tks = (GpuTermSort*)malloc(sizeof(GpuTermSort) * nt);
            if (tks) {
                for (uint32_t i = 0; i < nt; i++) {
                    tks[i].key = gpu_term_key(in->nodes[terms[i]]);
                    tks[i].nid = terms[i];
                }
                qsort(tks, nt, sizeof(GpuTermSort), cmp_gpu_term_sort);
                for (uint32_t i = 0; i < nt; i++) terms[i] = tks[i].nid;
                free(tks);
            }
        }
        // D:把已排序 terms[] 依完整鍵(board+is_fold)切成 ≤K 連續 tile。tile 不跨鍵邊界 → 同 tile 必同板同型 →
        //   共用 arena 段與(showdown)sign 合法。tile metadata 一次性算好(板結構跨迭代不變),wave 終端相 K-block 派工。
        uint32_t* tstart = (uint32_t*)malloc(sizeof(uint32_t) * (nt ? nt : 1));
        uint32_t* tcount = (uint32_t*)malloc(sizeof(uint32_t) * (nt ? nt : 1));
        uint32_t ntiles = 0;
        if (!tstart || !tcount) { free(tstart); free(tcount); free(topo); free(queue); free(terms); free(depth); free(qdep); e = (cudaError_t)996; goto fail; }
        {
            uint32_t i = 0;
            while (i < nt) {
                uint32_t key = gpu_term_key(in->nodes[terms[i]]);
                uint32_t run = 1;
                while (i + run < nt && gpu_term_key(in->nodes[terms[i + run]]) == key) run++;  // 同板同型最大連續段
                for (uint32_t off = 0; off < run; off += DENSE_KBLOCK_K) {
                    uint32_t c = run - off; if (c > DENSE_KBLOCK_K) c = DENSE_KBLOCK_K;
                    tstart[ntiles] = i + off; tcount[ntiles] = c; ntiles++;
                }
                i += run;
            }
        }
        s->num_tiles = ntiles;
        // 不變式:Σcount == nt(每終端恰屬一 tile,不漏不重)→ 破壞即派工邏輯錯 → fail-fast(避免靜默漏算終端)。
        { uint32_t sum = 0; for (uint32_t t = 0; t < ntiles; t++) sum += tcount[t];
          if (sum != nt) { free(tstart); free(tcount); free(topo); free(queue); free(terms); free(depth); free(qdep); e = (cudaError_t)995; goto fail; } }
        bool topo_ok = (ti == n);  // 全節點皆由 root 可達(樹不變式)
        // 層 offset:topo 已按深度非遞減 → level_start[d] = 第一個深度 d 的 topo index。
        uint32_t num_levels = max_depth + 1;
        s->num_levels = num_levels;
        uint32_t* lvl_start = (uint32_t*)malloc(sizeof(uint32_t) * (num_levels + 1));
        if (!lvl_start) { free(topo); free(queue); free(terms); free(depth); free(qdep); e = (cudaError_t)996; goto fail; }
        {
            uint32_t cur = 0;
            lvl_start[0] = 0;
            for (uint32_t i = 0; i < ti; i++) {
                uint32_t d = depth[topo[i]];
                while (cur < d) { cur++; lvl_start[cur] = i; }   // 進入新層 → 記 offset
            }
            for (uint32_t d = cur + 1; d <= num_levels; d++) lvl_start[d] = ti;
        }
        // 上傳拓樸 + 終端清單 + 層 offset
        e = cudaMalloc(&s->d_topo, sizeof(uint32_t) * n);
        if (!e) e = cudaMemcpy(s->d_topo, topo, sizeof(uint32_t) * n, cudaMemcpyHostToDevice);
        if (!e) e = cudaMalloc(&s->d_terminal_ids, sizeof(uint32_t) * (nt ? nt : 1));
        if (!e && nt) e = cudaMemcpy(s->d_terminal_ids, terms, sizeof(uint32_t) * nt, cudaMemcpyHostToDevice);
        // D:tile 派工表(d_terminal_ids 的索引區間)。
        if (!e) e = cudaMalloc(&s->d_tile_start, sizeof(uint32_t) * (ntiles ? ntiles : 1));
        if (!e && ntiles) e = cudaMemcpy(s->d_tile_start, tstart, sizeof(uint32_t) * ntiles, cudaMemcpyHostToDevice);
        if (!e) e = cudaMalloc(&s->d_tile_count, sizeof(uint32_t) * (ntiles ? ntiles : 1));
        if (!e && ntiles) e = cudaMemcpy(s->d_tile_count, tcount, sizeof(uint32_t) * ntiles, cudaMemcpyHostToDevice);
        if (!e) e = cudaMalloc(&s->d_level_start, sizeof(uint32_t) * (num_levels + 1));
        if (!e) e = cudaMemcpy(s->d_level_start, lvl_start, sizeof(uint32_t) * (num_levels + 1), cudaMemcpyHostToDevice);
        free(topo); free(queue); free(terms); free(depth); free(qdep); free(lvl_start); free(tstart); free(tcount);
        if (e) goto fail;
        if (!topo_ok) { e = (cudaError_t)995; goto fail; }  // 拓樸覆蓋不全 → 拓樸假設破壞
    }
    // 迭代 scratch:cfreach[node][opp_h] / cfv[node][hero_h],stride = max_h(兩玩家共用)。P4-B1:× batch。
    //   寬範圍 Part 3:fp16_scratch → 元素 2 bytes(__half)halves VRAM;否則 f32(預設,位元等同)。
    s->fp16_scratch = (int)in->fp16_scratch;
    {
        size_t esz = s->fp16_scratch ? sizeof(__half) : sizeof(float);
        size_t scl = esz * (size_t)in->num_nodes * s->max_h * s->batch;
        e = cudaMalloc(&s->d_cfreach, scl); if (e) goto fail;
        e = cudaMalloc(&s->d_cfv,     scl); if (e) goto fail;
    }

    *out = s;
    return 0;

fail:
    slab_river_free(s);
    return (int)e;
}

// ─────────────────────────────────────────────────────────────────────────────
// S3:cfr_reduce_terminal —— 單一終端對 `player` 的 per-hand CFV(對齊 CPU
//     slab_equity::terminal_fold / terminal_showdown_norake)。
//
// **設計(對規格 §2 的「smem f64 atomicAdd 共享聚合」之刻意偏離,已驗證等價)**:
//   採「每 hero 手一 thread、直接 O(N) 分類」而非共享 cfreach_minus[52] 掃描。
//   CPU 的去牌包含-排除 reach = Σ_全對手 − minus[c1] − minus[c2] (+ fold 的 same_hand)
//   恆等於「Σ_{對手手不含 c1/c2 的} cfreach」(同手項是對 (c1,c2) 對手的 incl-excl 修正,
//   而該手必含 c1 → 直接以去牌跳過即抵銷;showdown 同手強度相等 → 兩趟皆排除)。
//   故直接法位元上不等、但數學等價,且消除 atomic/掃描/哨兵的錯誤面。river 終端 N≤246、
//   17 終端 → O(N²) 可忽略;速度裁決依規格 §0 留 Phase 2 turn/flop。
//   f64 累加器對齊 CPU(reach 以 double 累加、payoff×reach 後轉 f32)。
//
//   並行軸:fold → thread tid ∈ [0, valid_hero_len);showdown → tid ∈ [0, str_hero_len−2)
//   (以排序強度表枚舉有效 hero 手,順帶取得 hero 強度;首尾哨兵跳過)。
//   cfv 由 launcher 先歸零 → 被公牌阻擋的 hero 手保持 0(對齊 CPU result 預歸零)。
// ─────────────────────────────────────────────────────────────────────────────

#define RCFR_MAXA 16   // 單節點最大動作數(river bet-tree 上界;run_iteration 會檢查)

// 單一 hero 手的 FOLD 終端 CFV(去牌包含-排除等價直接法,f64 累加)。
__device__ inline float rcfr_fold_cfv(
    double payoff, const float* cfreach,
    uint8_t hc1, uint8_t hc2,
    const uint16_t* valid_opp, uint32_t valid_opp_len, const uint8_t* cards_opp)
{
    double reach = 0.0;
    for (uint32_t k = 0; k < valid_opp_len; k++) {
        int o = valid_opp[k];
        uint8_t oc1 = cards_opp[2 * o], oc2 = cards_opp[2 * o + 1];
        if (oc1 == hc1 || oc1 == hc2 || oc2 == hc1 || oc2 == hc2) continue;  // 去牌
        reach += (double)cfreach[o];
    }
    return (float)(payoff * reach);
}

// 單一 hero 手(強度 s_h)的 SHOWDOWN 終端 CFV(對手較弱→win、較強→lose、平手→0)。
__device__ inline float rcfr_showdown_cfv(
    double amount_win, double amount_lose,
    uint16_t s_h, uint8_t hc1, uint8_t hc2, const float* cfreach,
    const GpuStrengthItem* str_opp, uint32_t str_opp_len, const uint8_t* cards_opp)
{
    double win = 0.0, lose = 0.0;
    for (uint32_t k = 1; k + 1 < str_opp_len; k++) {  // 去首尾哨兵
        GpuStrengthItem oe = str_opp[k];
        int o = oe.index;
        uint8_t oc1 = cards_opp[2 * o], oc2 = cards_opp[2 * o + 1];
        if (oc1 == hc1 || oc1 == hc2 || oc2 == hc1 || oc2 == hc2) continue;  // 去牌
        float cr = cfreach[o];
        if (oe.strength < s_h)      win  += (double)cr;
        else if (oe.strength > s_h) lose += (double)cr;
    }
    return (float)(amount_win * win + amount_lose * lose);
}

__global__ void slab_river_reduce_terminal_kernel(
    const GpuNode* nodes, uint32_t node_id, int player,
    const float* cfreach,                                  // 對手側,len = H_opp
    float* cfv,                                            // hero 側,len = H_hero(已歸零)
    const uint16_t* valid_hero, uint32_t valid_hero_len,
    const uint8_t*  cards_hero,                            // 2*H_hero(牌索引)
    const GpuStrengthItem* str_hero, uint32_t str_hero_len,
    const uint16_t* valid_opp, uint32_t valid_opp_len,
    const uint8_t*  cards_opp,                             // 2*H_opp
    const GpuStrengthItem* str_opp, uint32_t str_opp_len,
    int32_t starting_pot, float num_combinations)
{
    GpuNode nd = nodes[node_id];
    double half_pot    = 0.5 * ((double)starting_pot + 2.0 * (double)nd.amount);
    double amount_win  =  half_pot / (double)num_combinations;
    double amount_lose = -amount_win;

    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (nd.is_fold) {
        if ((uint32_t)tid >= valid_hero_len) return;
        int folded = nd.player & 3;                        // PLAYER_MASK = 3
        double payoff = (folded != player) ? amount_win : amount_lose;
        int h = valid_hero[tid];
        cfv[h] = rcfr_fold_cfv(payoff, cfreach, cards_hero[2 * h], cards_hero[2 * h + 1],
                               valid_opp, valid_opp_len, cards_opp);
    } else {
        if ((uint32_t)tid + 2 >= str_hero_len) return;     // tid ∈ [0, str_hero_len-2)
        GpuStrengthItem he = str_hero[tid + 1];
        int h = he.index;
        cfv[h] = rcfr_showdown_cfv(amount_win, amount_lose, he.strength,
                                   cards_hero[2 * h], cards_hero[2 * h + 1], cfreach,
                                   str_opp, str_opp_len, cards_opp);
    }
}

// S3 測試入口:上傳合成 cfreach(對手側 len)、跑單一終端 reduce、回傳 per-hand CFV(hero 側 len)。
// 回傳 0=成功;非 0 = cudaError_t。瞬時配置 d_cfreach/d_cfv(S4 將改為常駐 scratch)。
extern "C" int slab_river_reduce_terminal(
    SlabRiverState* s, uint32_t node_id, int player,
    const float* cfreach_host, uint32_t cfreach_len,
    float* cfv_host, uint32_t cfv_len)
{
    if (!s || player < 0 || player > 1) return 997;
    int opp = player ^ 1;

    float* d_cfreach = nullptr;
    float* d_cfv = nullptr;
    cudaError_t e;
    e = cudaMalloc(&d_cfreach, sizeof(float) * cfreach_len);                              if (e) goto done;
    e = cudaMemcpy(d_cfreach, cfreach_host, sizeof(float) * cfreach_len, cudaMemcpyHostToDevice); if (e) goto done;
    e = cudaMalloc(&d_cfv, sizeof(float) * cfv_len);                                      if (e) goto done;
    e = cudaMemset(d_cfv, 0, sizeof(float) * cfv_len);                                    if (e) goto done;

    {
        uint32_t vhl = s->valid_len[player];
        uint32_t shl = s->strength_len[player];
        uint32_t n_threads = (vhl > shl) ? vhl : shl;
        int block = 256;
        int grid = (int)((n_threads + block - 1) / block);
        if (grid < 1) grid = 1;
        slab_river_reduce_terminal_kernel<<<grid, block>>>(
            s->d_nodes, node_id, player,
            d_cfreach, d_cfv,
            s->d_valid_indices[player], s->valid_len[player],
            s->d_private_cards[player],
            s->d_strength[player], s->strength_len[player],
            s->d_valid_indices[opp], s->valid_len[opp],
            s->d_private_cards[opp],
            s->d_strength[opp], s->strength_len[opp],
            s->starting_pot, s->num_combinations);
        e = cudaGetLastError();                                                           if (e) goto done;
        e = cudaDeviceSynchronize();                                                      if (e) goto done;
    }

    e = cudaMemcpy(cfv_host, d_cfv, sizeof(float) * cfv_len, cudaMemcpyDeviceToHost);

done:
    cudaFree(d_cfreach);
    cudaFree(d_cfv);
    return (int)e;
}

// ─────────────────────────────────────────────────────────────────────────────
// S4:完整一迭代 = down-sweep(對手 reach)→ terminal-reduce → up-sweep(hero CFV + DCFR+ 更新)。
//
// **river-only(0 chance 節點)**:節點僅 hero-decision / opp-decision / terminal。chance/同構
//   延後 Phase 2(turn/flop)。**對齊 CPU `solve_recursive`(非壓縮 f32 路徑)**:
//   - down-sweep:一 thread = 一個 opp 手,沿拓樸序;opp 節點以 regret-match σ 乘進 reach 下傳、
//     hero 節點 reach 原樣下傳(對應 CPU opponent 分支 `frame.strat[a][h]*=cfreach[h]`)。
//   - terminal-reduce:reuse S3 device fn,讀 down-sweep 的 cfreach 行 → 寫 cfv 行(無效 hero 手由
//     cfv 歸零保持 0,對齊 CPU result 預歸零 + 終端只寫有效手)。
//   - up-sweep:一 thread = 一個 hero 手,沿**反拓樸序**;hero 節點 regret-match σ、node CFV =
//     Σσ·child、累積策略 `cum=cum·γ+σ`、累積遺憾 `cum=cum·(α|β)+cfv[a]−nodeCFV`;opp 節點 node
//     CFV = Σ child(σ 已於 down-sweep 折進 reach);單動作節點 passthrough、不更新(對應 CPU)。
//   各 sweep 內每 thread 只動自己的 hand 欄(column h)+ 拓樸序保證欄內依賴順序 → 跨 thread 無依賴、
//   **無需 grid.sync**。兩玩家趟 + 各 sweep **單一(預設)stream 序列**(pitfall #3)。
// ─────────────────────────────────────────────────────────────────────────────

// ── 單一手欄 / 單一終端的 sweep body(__device__,per-launch kernel 與 S5 持久 kernel **共用**
//    → 兩者位元同)。h/t* 由呼叫端給(grid 維度 or block-stride 皆可)。 ──

// down-sweep **單一節點 × 單一 opp 手**:讀 cfreach[nid][h] → 寫子節點 cfreach。
// `stride` = cfreach 緩衝行距(= max_h);`reg_stride` = regrets 行距(= 對手即 owner 手數 H_opp)。
// P1 BFS-wave(逐層、每 thread 一個 (node,hand))與 Phase 1 per-hand 全走樹 **共用此 body** → 位元同。
template <typename CF>   // 寬範圍 Part 3:CF ∈ {float,__half}(cfreach 儲存式;cf_ld/cf_st 進出 f32;CF=float 位元等同)
__device__ inline void rcfr_down_node(
    uint32_t nid, uint32_t h, const GpuNode* nodes, CF* cfreach, uint32_t stride,
    const float* regrets, const float* locked, uint32_t reg_stride, int pass_player)
{
    GpuNode nd = nodes[nid];
    if (nd.is_terminal) return;
    uint32_t cs = nd.children_start, na = nd.num_actions;
    float my = cf_ld<CF>(cfreach, (size_t)nid * stride + h);
    // P2c:chance 節點(須在 na==1 passthrough 與 (player&3) 判斷前 —— chance 的 player&3=prev_player
    //   會誤入 decision 路徑讀 strat_offset=u32::MAX → OOB)。對齊 CPU:reach/cf 同值傳每個代表子
    //   (被消去同構牌不下傳,於 up-sweep gather 還原)。na 可達 48,但此處不用暫存陣列。
    if (nd.is_chance) {
        float scaled = my / (float)nd.cf;
        for (uint32_t a = 0; a < na; a++) cf_st<CF>(cfreach, (size_t)(cs + a) * stride + h, scaled);
        return;
    }
    if (na == 1) { cf_st<CF>(cfreach, (size_t)cs * stride + h, my); return; }  // passthrough
    if ((nd.player & 3) != pass_player) {
        float sig[RCFR_MAXA]; uint32_t off = nd.strat_offset;
        // 節點鎖定:locked[off+h] ≥ 0 → 此 (node,hand) 鎖定 → σ = 鎖定分佈(已正規化機率,免 regret-match)。
        //   locked==nullptr(無鎖,預設)→ 原路徑逐位元同。
        if (locked && locked[(size_t)off + h] >= 0.0f) {
            for (uint32_t a = 0; a < na; a++) sig[a] = locked[(size_t)off + a * reg_stride + h];
        } else {
            float denom = 0.0f;
            for (uint32_t a = 0; a < na; a++) { float r = regrets[off + a * reg_stride + h]; r = r > 0.0f ? r : 0.0f; sig[a] = r; denom += r; }
            if (denom > 0.0f) { for (uint32_t a = 0; a < na; a++) sig[a] /= denom; }
            else { float u = 1.0f / (float)na; for (uint32_t a = 0; a < na; a++) sig[a] = u; }
        }
        for (uint32_t a = 0; a < na; a++) cf_st<CF>(cfreach, (size_t)(cs + a) * stride + h, my * sig[a]);
    } else {
        for (uint32_t a = 0; a < na; a++) cf_st<CF>(cfreach, (size_t)(cs + a) * stride + h, my);  // hero:原樣
    }
}

// down-sweep 單一 opp 手 h:root 初始化 + 沿拓樸序對每節點呼叫 rcfr_down_node(Phase 1 per-hand 路徑)。
__device__ inline void rcfr_downsweep_hand(
    uint32_t h, const GpuNode* nodes, const uint32_t* topo, uint32_t num_nodes,
    uint32_t root_index, int pass_player, float* cfreach, uint32_t stride,
    const float* regrets, const float* locked, uint32_t reg_stride, const float* iw_opp)
{
    cfreach[(size_t)root_index * stride + h] = iw_opp[h];
    for (uint32_t ti = 0; ti < num_nodes; ti++)
        rcfr_down_node(topo[ti], h, nodes, cfreach, stride, regrets, locked, reg_stride, pass_player);
}

// terminal-reduce **單一終端 × 單一 hero 手位 t**(P2b:board-indexed,依 nd.river_card/turn_card 查 CSR)。
// fold:river-fold → vr[river];turn-fold → vt[turn]。showdown(恆 river)→ sr[river]。t 越界 → no-op。
__device__ inline void rcfr_terminal_one(
    uint32_t nid, uint32_t t, int pass_player,
    const GpuNode* nodes, const float* cfreach, float* cfv, uint32_t stride,
    GpuTermTables tt, int32_t starting_pot, float num_combinations)
{
    GpuNode nd = nodes[nid];
    double half_pot    = 0.5 * ((double)starting_pot + 2.0 * (double)nd.amount);
    double amount_win  =  half_pot / (double)num_combinations;
    double amount_lose = -amount_win;
    const float* cfr_row = cfreach + (size_t)nid * stride;
    float* cfv_row = cfv + (size_t)nid * stride;
    int hero = pass_player, opp = pass_player ^ 1;
    const uint8_t* cards_hero = tt.cards[hero];
    const uint8_t* cards_opp  = tt.cards[opp];
    if (nd.is_fold) {
        const uint16_t *vh, *vo; uint32_t vhl, vol;
        if (nd.river_card != 0xFF) {           // river-fold(turn 必已發)→ (turn,river) pair 表
            uint32_t pi = gpu_card_pair_index(nd.turn_card, nd.river_card);
            vh = tt.vr[hero] + tt.vro[hero][pi]; vhl = tt.vro[hero][pi + 1] - tt.vro[hero][pi];
            vo = tt.vr[opp]  + tt.vro[opp][pi];  vol = tt.vro[opp][pi + 1]  - tt.vro[opp][pi];
        } else if (nd.turn_card != 0xFF) {     // turn-fold(river 未發)→ turn card 表
            uint32_t tc = nd.turn_card;
            vh = tt.vt[hero] + tt.vto[hero][tc]; vhl = tt.vto[hero][tc + 1] - tt.vto[hero][tc];
            vo = tt.vt[opp]  + tt.vto[opp][tc];  vol = tt.vto[opp][tc + 1]  - tt.vto[opp][tc];
        } else {                               // flop-fold(turn 未發)→ 單一 flop 表
            vh = tt.vf[hero]; vhl = tt.vf_len[hero];
            vo = tt.vf[opp];  vol = tt.vf_len[opp];
        }
        if (t >= vhl) return;
        int folded = nd.player & 3;
        double payoff = (folded != pass_player) ? amount_win : amount_lose;
        int hh = vh[t];
        cfv_row[hh] = rcfr_fold_cfv(payoff, cfr_row, cards_hero[2 * hh], cards_hero[2 * hh + 1], vo, vol, cards_opp);
    } else {                                   // showdown(恆 river)→ (turn,river) pair 表
        uint32_t pi = gpu_card_pair_index(nd.turn_card, nd.river_card);
        const GpuStrengthItem* sh = tt.sr[hero] + tt.sro[hero][pi]; uint32_t shl = tt.sro[hero][pi + 1] - tt.sro[hero][pi];
        const GpuStrengthItem* so = tt.sr[opp]  + tt.sro[opp][pi];  uint32_t sol = tt.sro[opp][pi + 1]  - tt.sro[opp][pi];
        uint32_t cnt = (shl >= 2) ? (shl - 2) : 0;
        if (t >= cnt) return;
        GpuStrengthItem he = sh[t + 1];
        int hh = he.index;
        cfv_row[hh] = rcfr_showdown_cfv(amount_win, amount_lose, he.strength, cards_hero[2 * hh], cards_hero[2 * hh + 1], cfr_row, so, sol, cards_opp);
    }
}

// terminal-reduce 單一終端 nid:hero 手位子集 [t0, +tstride) → 逐位呼叫 rcfr_terminal_one。
__device__ inline void rcfr_terminal_node(
    uint32_t nid, uint32_t t0, uint32_t tstride, int pass_player,
    const GpuNode* nodes, const float* cfreach, float* cfv, uint32_t stride,
    GpuTermTables tt, int32_t starting_pot, float num_combinations)
{
    GpuNode nd = nodes[nid];
    int hero = pass_player;
    uint32_t cnt;
    if (nd.is_fold) {
        if (nd.river_card != 0xFF) { uint32_t pi = gpu_card_pair_index(nd.turn_card, nd.river_card); cnt = tt.vro[hero][pi + 1] - tt.vro[hero][pi]; }
        else if (nd.turn_card != 0xFF) { uint32_t tc = nd.turn_card; cnt = tt.vto[hero][tc + 1] - tt.vto[hero][tc]; }
        else { cnt = tt.vf_len[hero]; }  // flop-fold(單表)
    } else {
        uint32_t pi = gpu_card_pair_index(nd.turn_card, nd.river_card); uint32_t shl = tt.sro[hero][pi + 1] - tt.sro[hero][pi]; cnt = (shl >= 2) ? (shl - 2) : 0;
    }
    for (uint32_t t = t0; t < cnt; t += tstride)
        rcfr_terminal_one(nid, t, pass_player, nodes, cfreach, cfv, stride, tt, starting_pot, num_combinations);
}

// ─────────────────────────────────────────────────────────────────────────────
// B2:O(N) 終端 reduce(去牌包含-排除,取代 rcfr_terminal_one 的 O(N²) 直接法)。
//   **block-cooperative**:一個 thread block 處理一個終端(呼叫端保證);
//   FOLD 用 smem minus[52]+sum(O(N) build + 每 hero O(1));SHOWDOWN(B2.1)暫留舊 O(N²) 直接法。
//   **Stage A 用 thread 0 序列建 minus(照 CPU 順序)→ 決定性 + 對 CPU fold 位元精確**
//   (atomicAdd 會非決定性 → 破壞 wave-vs-per-launch 位元同;故刻意序列)。三條 launch 路徑共用此 fn → 彼此位元同。
//   smem 由呼叫 kernel 宣告並傳入(s_sum 1×f64、s_minus 52×f64);可跨終端重用(每次重建)。
// ─────────────────────────────────────────────────────────────────────────────

// B2-showdown 平行版的 block smem(一終端用;sol-2 與 hero 數 ≤ 256)。
#define RCFR_MAX_SD 256
struct ShowdownSmem {
    double   pref[RCFR_MAX_SD];        // prefSum(cfr 沿 so 強度序累積,inclusive)
    double   cardCfr[2 * RCFR_MAX_SD]; // per-card opp 的 cfr(by card 分桶;桶內順序非決定)
    uint16_t str[RCFR_MAX_SD];         // so 強度(升冪;二分用)
    uint16_t cardStr[2 * RCFR_MAX_SD]; // per-card opp 的強度
    int      cardOff[53];
    int      cardCnt[53];
    int      cardPos[53];
};

// B2-大sol:M(=sol-2)> RCFR_MAX_SD 時的「全域 scratch」平行 showdown 用緩衝(per-block 一片;
//   呼叫端已加 blockIdx 偏移 → 指標直接索引 [0,M)/[0,2M))。把 smem 撐不下的 M-尺寸大陣列搬到 global,
//   小固定陣列(cardOff/cardCnt/cardPos[53]、chunk-total scratch)續用 ShowdownSmem(smem)。
//   sd!=null 但 M>256 的真實寬範圍 spot 改走此路 → 仍 O(N) 全平行(取代慢的 thread-0 序列備案)。
struct GpuShowdownScratch {
    double*   pref;     // [cap] prefSum(strength 序 inclusive)
    double*   cardCfr;  // [2*cap] per-card opp cfr
    uint16_t* str;      // [cap] strength(升冪)
    uint16_t* cardStr;  // [2*cap] per-card opp strength
};

// SHOWDOWN(B2 平行 O(N)、全佔用):block-cooperative。
//   build:① 平行 inclusive scan 建 prefSum(deterministic);② atomic 散射建 per-card opp 桶(順序非決定,但查詢只做和 → 容差內正確)。
//   query:每 hero 一 thread 平行 —— 二分 prefSum 邊界算 winSumAll/loseSumAll,掃 cardOpp[hc1/hc2] 過濾強度減去阻擋。
//   數學等價 CPU terminal_showdown_norake(win=Σ較弱未擋、lose=Σ較強未擋、平手 0)。**非位元同**(atomic 散射)。
//   M=sol-2 ≤ RCFR_MAX_SD → 全程 smem(此函式);M > RCFR_MAX_SD → 轉 rcfr_showdown_parallel_global
//   (全域 scratch、chunked scan;仍 O(N) 全平行)。f64 全程、末轉 f32。
template <typename CF> __device__ inline void rcfr_showdown_seq(
    GpuNode nd, const CF* cfr_row, CF* cfv_row,
    GpuTermTables tt, int pass_player, int32_t starting_pot, float num_combinations,
    double* s_minus);
template <typename CF> __device__ inline void rcfr_showdown_parallel_global(
    GpuNode nd, const CF* cfr_row, CF* cfv_row,
    GpuTermTables tt, int pass_player, int32_t starting_pot, float num_combinations,
    ShowdownSmem* sd, GpuShowdownScratch g RCFR_GLOBAL_PROFILE_PARAM RCFR_GLOBAL_PROFILE_LOCAL_PARAM);

template <typename CF>   // 寬範圍 Part 3:cfr_row/cfv_row 儲存式(cf_ld/cf_st)
__device__ inline void rcfr_showdown_parallel(
    GpuNode nd, const CF* cfr_row, CF* cfv_row,
    GpuTermTables tt, int pass_player, int32_t starting_pot, float num_combinations,
    ShowdownSmem* sd, GpuShowdownScratch g RCFR_GLOBAL_PROFILE_PARAM RCFR_GLOBAL_PROFILE_LOCAL_PARAM)
{
    int hero = pass_player, opp = pass_player ^ 1;
    const uint8_t* cards_hero = tt.cards[hero];
    const uint8_t* cards_opp  = tt.cards[opp];
    uint32_t pi = gpu_card_pair_index(nd.turn_card, nd.river_card);
    const GpuStrengthItem* sh = tt.sr[hero] + tt.sro[hero][pi]; uint32_t shl = tt.sro[hero][pi + 1] - tt.sro[hero][pi];
    const GpuStrengthItem* so = tt.sr[opp]  + tt.sro[opp][pi];  uint32_t sol = tt.sro[opp][pi + 1]  - tt.sro[opp][pi];
    uint32_t M = (sol >= 2) ? (sol - 2) : 0;   // 有效對手數(去首尾哨兵)
    if (M > RCFR_MAX_SD) {                       // 超 smem 容量 → 全域 scratch 平行版(大sol,仍全平行)
        rcfr_showdown_parallel_global<CF>(nd, cfr_row, cfv_row, tt, pass_player, starting_pot, num_combinations, sd, g RCFR_GLOBAL_PROFILE_ARG RCFR_GLOBAL_PROFILE_LOCAL_ARG);
        return;
    }
    double half_pot    = 0.5 * ((double)starting_pot + 2.0 * (double)nd.amount);
    double amount_win  =  half_pot / (double)num_combinations;
    double amount_lose = -amount_win;
    uint32_t tid = threadIdx.x, bd = blockDim.x;

    // 載入 so(去哨兵 → 密集 [0,M))+ 清 cardCnt。
    for (uint32_t c = tid; c < 52; c += bd) sd->cardCnt[c] = 0;
    if (tid < M) { sd->pref[tid] = (double)cf_ld<CF>(cfr_row, so[tid + 1].index); sd->str[tid] = so[tid + 1].strength; }
    __syncthreads();
    // inclusive scan(Hillis-Steele;M ≤ blockDim → 一 thread 一元素)。
    for (uint32_t d = 1; d < M; d <<= 1) {
        double add = 0.0; bool has = (tid < M && tid >= d);
        if (has) add = sd->pref[tid - d];
        __syncthreads();
        if (has) sd->pref[tid] += add;
        __syncthreads();
    }
    // per-card 計數(atomic)。
    if (tid < M) {
        int o = so[tid + 1].index; uint8_t oc1 = cards_opp[2 * o], oc2 = cards_opp[2 * o + 1];
        atomicAdd(&sd->cardCnt[oc1], 1); atomicAdd(&sd->cardCnt[oc2], 1);
    }
    __syncthreads();
    // exclusive prefix → cardOff + cardPos(thread 0;52 桶)。
    if (tid == 0) { int acc = 0; for (int c = 0; c < 52; c++) { sd->cardOff[c] = acc; sd->cardPos[c] = acc; acc += sd->cardCnt[c]; } }
    __syncthreads();
    // 散射(atomic 取桶位;桶內順序非決定)。
    if (tid < M) {
        int o = so[tid + 1].index; double cr = (double)cf_ld<CF>(cfr_row, o); uint16_t st = so[tid + 1].strength;
        uint8_t oc1 = cards_opp[2 * o], oc2 = cards_opp[2 * o + 1];
        int p1 = atomicAdd(&sd->cardPos[oc1], 1); sd->cardCfr[p1] = cr; sd->cardStr[p1] = st;
        int p2 = atomicAdd(&sd->cardPos[oc2], 1); sd->cardCfr[p2] = cr; sd->cardStr[p2] = st;
    }
    __syncthreads();
    // 查詢(每 hero 一 thread 平行)。
    double sumAll = (M > 0) ? sd->pref[M - 1] : 0.0;
    uint32_t Hh = (shl >= 2) ? (shl - 2) : 0;
    for (uint32_t hp = tid; hp < Hh; hp += bd) {
        GpuStrengthItem he = sh[hp + 1]; uint16_t s_h = he.strength; int hh = he.index;
        uint8_t hc1 = cards_hero[2 * hh], hc2 = cards_hero[2 * hh + 1];
        // lo = #{強度 < s_h}、lo2 = #{強度 <= s_h}(二分 sorted str)。
        int lo = 0, hi = (int)M; while (lo < hi) { int mid = (lo + hi) >> 1; if (sd->str[mid] < s_h) lo = mid + 1; else hi = mid; }
        int lo2 = 0, hi2 = (int)M; while (lo2 < hi2) { int mid = (lo2 + hi2) >> 1; if (sd->str[mid] <= s_h) lo2 = mid + 1; else hi2 = mid; }
        double winSumAll  = (lo  > 0) ? sd->pref[lo  - 1] : 0.0;
        double leSum      = (lo2 > 0) ? sd->pref[lo2 - 1] : 0.0;
        double loseSumAll = sumAll - leSum;
        double bw = 0.0, bs = 0.0;   // 阻擋:含 hc1/hc2 的對手(較弱/較強)
        int e0 = sd->cardOff[hc1], e1 = sd->cardOff[hc1] + sd->cardCnt[hc1];
        for (int kk = e0; kk < e1; kk++) { uint16_t st = sd->cardStr[kk]; if (st < s_h) bw += sd->cardCfr[kk]; else if (st > s_h) bs += sd->cardCfr[kk]; }
        e0 = sd->cardOff[hc2]; e1 = sd->cardOff[hc2] + sd->cardCnt[hc2];
        for (int kk = e0; kk < e1; kk++) { uint16_t st = sd->cardStr[kk]; if (st < s_h) bw += sd->cardCfr[kk]; else if (st > s_h) bs += sd->cardCfr[kk]; }
        double win = winSumAll - bw, lose = loseSumAll - bs;
        cf_st<CF>(cfv_row, hh, (float)(amount_win * win + amount_lose * lose));
    }
    __syncthreads();
}

// SHOWDOWN 全域 scratch 版(M=sol-2 > RCFR_MAX_SD 的寬範圍 spot;真實跟注範圍每板可達數百~千手)。
//   與 rcfr_showdown_parallel 同數學/同結果語義,但 M-尺寸大陣列(pref/cardCfr/str/cardStr)放 global
//   (g,呼叫端已加 per-block 偏移)→ 不受 256 smem 上限;以 **chunked block-wide inclusive scan**
//   (每 thread 連續區段序列 scan → chunk-total exclusive scan → 回補)支援 M > blockDim。小固定陣列
//   (cardOff/cardCnt/cardPos[53] + chunk-total scratch 借 sd->pref)續用 smem(故仰賴 blockDim ≤ RCFR_MAX_SD)。
//   **非位元同**(atomic 散射;同 smem 版)。取代舊「>256 → thread-0 序列」的占用率飢餓慢路。
template <typename CF>   // 寬範圍 Part 3:cfr_row/cfv_row 儲存式(cf_ld/cf_st)
__device__ inline void rcfr_showdown_parallel_global(
    GpuNode nd, const CF* cfr_row, CF* cfv_row,
    GpuTermTables tt, int pass_player, int32_t starting_pot, float num_combinations,
    ShowdownSmem* sd, GpuShowdownScratch g RCFR_GLOBAL_PROFILE_PARAM RCFR_GLOBAL_PROFILE_LOCAL_PARAM)
{
#if SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN == 1
    uint64_t global_showdown_start = 0;
#if SLAB_GPU_PROFILE_GLOBAL_COMPONENT == 0 || SLAB_GPU_PROFILE_GLOBAL_COMPONENT == 1
    if (threadIdx.x == 0 && global_showdown_local)
        global_showdown_start = clock64();
#endif
#endif
    int hero = pass_player, opp = pass_player ^ 1;
    const uint8_t* cards_hero = tt.cards[hero];
#if SLAB_GPU_STATIC_CARD_BUCKETS == 0
    const uint8_t* cards_opp  = tt.cards[opp];
#endif
    uint32_t pi = gpu_card_pair_index(nd.turn_card, nd.river_card);
    const GpuStrengthItem* sh = tt.sr[hero] + tt.sro[hero][pi]; uint32_t shl = tt.sro[hero][pi + 1] - tt.sro[hero][pi];
    const GpuStrengthItem* so = tt.sr[opp]  + tt.sro[opp][pi];  uint32_t sol = tt.sro[opp][pi + 1]  - tt.sro[opp][pi];
    uint32_t M = (sol >= 2) ? (sol - 2) : 0;
    double half_pot    = 0.5 * ((double)starting_pot + 2.0 * (double)nd.amount);
    double amount_win  =  half_pot / (double)num_combinations;
    double amount_lose = -amount_win;
    uint32_t tid = threadIdx.x, bd = blockDim.x;
#if SLAB_GPU_STATIC_CARD_BUCKETS == 1
    const uint32_t* bucket_off = tt.bucket_off[opp] + (size_t)pi * 53u;
    const uint16_t* bucket_rank = tt.bucket_rank[opp] + bucket_off[0];
#if SLAB_GPU_CACHE_BUCKET_OFF == 1 && SLAB_GPU_FUSED_CARD_PREFIX == 0
    if (M > 256 && tid < 53) {
        sd->cardOff[tid] = (int)(bucket_off[tid] - bucket_off[0]);
    }
#endif
#endif

    // 載入 so(去哨兵 → 密集 [0,M))到 global pref/str + 清 cardCnt(smem)。
    for (uint32_t c = tid; c < 52; c += bd) sd->cardCnt[c] = 0;
    for (uint32_t i = tid; i < M; i += bd) {
        g.pref[i] = (double)cf_ld<CF>(cfr_row, so[i + 1].index);
#if SLAB_GPU_STATIC_CARD_BUCKETS == 0
        g.str[i] = so[i + 1].strength;
#endif
    }
    __syncthreads();

    // chunked block-wide inclusive scan(strength 序;支援 M > blockDim)。
    //   ① 每 thread 連續區段 [lo,hi) 序列 inclusive scan、記 chunk total → sd->pref[tid](smem)。
    //   ② chunk total 的 inclusive scan(Hillis-Steele,smem)→ exclusive offset。③ 各 thread 回補整段。
    uint32_t C = (M + bd - 1) / bd;            // 每 thread 連續區段長(ceil)
    uint32_t lo = tid * C, hi = lo + C; if (hi > M) hi = M; if (lo > M) lo = M;
    double t_total = 0.0;
    for (uint32_t i = lo; i < hi; i++) { t_total += g.pref[i]; g.pref[i] = t_total; }  // 段內 inclusive
    sd->pref[tid] = t_total;                   // 借 sd->pref 當 chunk-total scratch(bd ≤ RCFR_MAX_SD)
    __syncthreads();
    for (uint32_t d = 1; d < bd; d <<= 1) {    // chunk total inclusive scan
        double add = 0.0; bool has = (tid >= d);
        if (has) add = sd->pref[tid - d];
        __syncthreads();
        if (has) sd->pref[tid] += add;
        __syncthreads();
    }
    double offset = (tid > 0) ? sd->pref[tid - 1] : 0.0;   // exclusive prefix(前面所有段之和)
    for (uint32_t i = lo; i < hi; i++) g.pref[i] += offset;
    __syncthreads();
#if SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN == 1
#if SLAB_GPU_PROFILE_GLOBAL_COMPONENT == 1
    SLAB_GLOBAL_SHOWDOWN_RECORD(global_showdown_start, clock64());
#elif SLAB_GPU_PROFILE_GLOBAL_COMPONENT == 2 || SLAB_GPU_PROFILE_GLOBAL_COMPONENT == 3
    if (threadIdx.x == 0 && global_showdown_local)
        global_showdown_start = clock64();
#endif
#endif

#if SLAB_GPU_STATIC_CARD_BUCKETS == 1 && SLAB_GPU_FUSED_CARD_PREFIX == 1
    if (M > 256) {
        if (tid < 52) {
            uint32_t begin = bucket_off[tid] - bucket_off[0];
            uint32_t end = bucket_off[tid + 1] - bucket_off[0];
            double running = 0.0;
            for (uint32_t k = begin; k < end; k++) {
                uint16_t rank = bucket_rank[k];
                int o = so[(uint32_t)rank + 1u].index;
                running += (double)cf_ld<CF>(cfr_row, o);
                g.cardCfr[k] = running;
            }
        }
    } else {
        for (uint32_t k = tid; k < 2u * M; k += bd) {
            uint16_t rank = bucket_rank[k];
            int o = so[(uint32_t)rank + 1u].index;
            g.cardCfr[k] = (double)cf_ld<CF>(cfr_row, o);
        }
    }
#elif SLAB_GPU_STATIC_CARD_BUCKETS == 1
    for (uint32_t k = tid; k < 2u * M; k += bd) {
        uint16_t rank = bucket_rank[k];
        int o = so[(uint32_t)rank + 1u].index;
        g.cardCfr[k] = (double)cf_ld<CF>(cfr_row, o);
    }
#else
    // Legacy per-call card count/prefix/atomic scatter path.
    for (uint32_t i = tid; i < M; i += bd) {
        int o = so[i + 1].index; uint8_t oc1 = cards_opp[2 * o], oc2 = cards_opp[2 * o + 1];
        atomicAdd(&sd->cardCnt[oc1], 1); atomicAdd(&sd->cardCnt[oc2], 1);
    }
    __syncthreads();
    if (tid == 0) { int acc = 0; for (int c = 0; c < 52; c++) { sd->cardOff[c] = acc; sd->cardPos[c] = acc; acc += sd->cardCnt[c]; } }
    __syncthreads();
    for (uint32_t i = tid; i < M; i += bd) {
        int o = so[i + 1].index; double cr = (double)cf_ld<CF>(cfr_row, o); uint16_t st = so[i + 1].strength;
        uint8_t oc1 = cards_opp[2 * o], oc2 = cards_opp[2 * o + 1];
        int p1 = atomicAdd(&sd->cardPos[oc1], 1); g.cardCfr[p1] = cr; g.cardStr[p1] = st;
        int p2 = atomicAdd(&sd->cardPos[oc2], 1); g.cardCfr[p2] = cr; g.cardStr[p2] = st;
    }
#endif
#if !(SLAB_GPU_STATIC_CARD_BUCKETS == 1 && SLAB_GPU_FUSED_CARD_PREFIX == 1)
    __syncthreads();
#else
    if (M <= 256) __syncthreads();
#endif

#if SLAB_GPU_CARD_BUCKET_PREFIX == 1
#if !(SLAB_GPU_STATIC_CARD_BUCKETS == 1 && SLAB_GPU_FUSED_CARD_PREFIX == 1)
    if (tid < 52) {
#if SLAB_GPU_CACHE_BUCKET_OFF == 1
        uint32_t begin = (M > 256) ? (uint32_t)sd->cardOff[tid] : bucket_off[tid] - bucket_off[0];
        uint32_t end = (M > 256) ? (uint32_t)sd->cardOff[tid + 1] : bucket_off[tid + 1] - bucket_off[0];
#else
        uint32_t begin = bucket_off[tid] - bucket_off[0];
        uint32_t end = bucket_off[tid + 1] - bucket_off[0];
#endif
        double running = 0.0;
        for (uint32_t k = begin; k < end; k++) {
            running += g.cardCfr[k];
            g.cardCfr[k] = running;
        }
    }
#else
    if (M <= 256 && tid < 52) {
        uint32_t begin = bucket_off[tid] - bucket_off[0];
        uint32_t end = bucket_off[tid + 1] - bucket_off[0];
        double running = 0.0;
        for (uint32_t k = begin; k < end; k++) {
            running += g.cardCfr[k];
            g.cardCfr[k] = running;
        }
    }
#endif
#endif
    __syncthreads();
#if SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN == 1
#if SLAB_GPU_PROFILE_GLOBAL_COMPONENT == 2
    SLAB_GLOBAL_SHOWDOWN_RECORD(global_showdown_start, clock64());
#elif SLAB_GPU_PROFILE_GLOBAL_COMPONENT == 3
    if (threadIdx.x == 0 && global_showdown_local)
        global_showdown_start = clock64();
#endif
#endif

    // 查詢(每 hero 一 thread 平行;grid-stride 蓋 Hh > blockDim)。
    double sumAll = (M > 0) ? g.pref[M - 1] : 0.0;
    uint32_t Hh = (shl >= 2) ? (shl - 2) : 0;
    for (uint32_t hp = tid; hp < Hh; hp += bd) {
        GpuStrengthItem he = sh[hp + 1]; uint16_t s_h = he.strength; int hh = he.index;
        uint8_t hc1 = cards_hero[2 * hh], hc2 = cards_hero[2 * hh + 1];
        // loA = #{strength < s_h},loB = #{strength <= s_h}.
#if SLAB_GPU_STATIC_HERO_BOUNDS == 1
        const uint32_t hero_bound_base = 6u * (tt.sro[hero][pi] + hp + 1u);
        const uint16_t* hero_bound = tt.hero_bounds[hero] + hero_bound_base;
        int loA = (int)hero_bound[0], loB = (int)hero_bound[1];
#elif SLAB_GPU_STATIC_CARD_BUCKETS == 0
        int loA = 0, hiA = (int)M; while (loA < hiA) { int mid = (loA + hiA) >> 1; if (g.str[mid] < s_h) loA = mid + 1; else hiA = mid; }
        int loB = 0, hiB = (int)M; while (loB < hiB) { int mid = (loB + hiB) >> 1; if (g.str[mid] <= s_h) loB = mid + 1; else hiB = mid; }
#else
        int loA = 0, hiA = (int)M; while (loA < hiA) { int mid = (loA + hiA) >> 1; if (so[mid + 1].strength < s_h) loA = mid + 1; else hiA = mid; }
        int loB = 0, hiB = (int)M; while (loB < hiB) { int mid = (loB + hiB) >> 1; if (so[mid + 1].strength <= s_h) loB = mid + 1; else hiB = mid; }
#endif
        double winSumAll  = (loA > 0) ? g.pref[loA - 1] : 0.0;
        double leSum      = (loB > 0) ? g.pref[loB - 1] : 0.0;
        double loseSumAll = sumAll - leSum;
        double bw = 0.0, bs = 0.0;   // 阻擋:含 hc1/hc2 的對手(較弱/較強)
#if SLAB_GPU_STATIC_CARD_BUCKETS == 1
#if SLAB_GPU_CARD_BUCKET_PREFIX == 1
        for (int card_slot = 0; card_slot < 2; card_slot++) {
            int c = card_slot == 0 ? (int)hc1 : (int)hc2;
#if SLAB_GPU_CACHE_BUCKET_OFF == 1
            uint32_t begin = (M > 256) ? (uint32_t)sd->cardOff[c] : bucket_off[c] - bucket_off[0];
            uint32_t end = (M > 256) ? (uint32_t)sd->cardOff[c + 1] : bucket_off[c + 1] - bucket_off[0];
#else
            uint32_t begin = bucket_off[c] - bucket_off[0];
            uint32_t end = bucket_off[c + 1] - bucket_off[0];
#endif
            uint32_t count = end - begin;
#if SLAB_GPU_STATIC_HERO_BOUNDS == 1
            uint32_t lower = hero_bound[2u + 2u * (uint32_t)card_slot];
            uint32_t first_above = hero_bound[3u + 2u * (uint32_t)card_slot];
#else
            uint32_t lower = 0, upper = count;
            while (lower < upper) {
                uint32_t mid = (lower + upper) >> 1;
                uint16_t rank = bucket_rank[begin + mid];
                if (so[(uint32_t)rank + 1u].strength < s_h) lower = mid + 1;
                else upper = mid;
            }
            uint32_t first_above = 0, last = count;
            while (first_above < last) {
                uint32_t mid = (first_above + last) >> 1;
                uint16_t rank = bucket_rank[begin + mid];
                if (so[(uint32_t)rank + 1u].strength <= s_h) first_above = mid + 1;
                else last = mid;
            }
#endif
            double total = count ? g.cardCfr[end - 1] : 0.0;
            double below = lower ? g.cardCfr[begin + lower - 1] : 0.0;
            double through = first_above ? g.cardCfr[begin + first_above - 1] : 0.0;
            bw += below;
            bs += total - through;
        }
#else
        for (int c : { (int)hc1, (int)hc2 }) {
            uint32_t e0 = bucket_off[c] - bucket_off[0];
            uint32_t e1 = bucket_off[c + 1] - bucket_off[0];
            for (uint32_t kk = e0; kk < e1; kk++) {
                uint16_t rank = bucket_rank[kk];
                uint16_t st = so[(uint32_t)rank + 1u].strength;
                if (st < s_h) bw += g.cardCfr[kk]; else if (st > s_h) bs += g.cardCfr[kk];
            }
        }
#endif
#else
        int e0 = sd->cardOff[hc1], e1 = sd->cardOff[hc1] + sd->cardCnt[hc1];
        for (int kk = e0; kk < e1; kk++) { uint16_t st = g.cardStr[kk]; if (st < s_h) bw += g.cardCfr[kk]; else if (st > s_h) bs += g.cardCfr[kk]; }
        e0 = sd->cardOff[hc2]; e1 = sd->cardOff[hc2] + sd->cardCnt[hc2];
        for (int kk = e0; kk < e1; kk++) { uint16_t st = g.cardStr[kk]; if (st < s_h) bw += g.cardCfr[kk]; else if (st > s_h) bs += g.cardCfr[kk]; }
#endif
        double win = winSumAll - bw, lose = loseSumAll - bs;
        cf_st<CF>(cfv_row, hh, (float)(amount_win * win + amount_lose * lose));
    }
    __syncthreads();
#if SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN == 1
#if SLAB_GPU_PROFILE_GLOBAL_COMPONENT == 0 || SLAB_GPU_PROFILE_GLOBAL_COMPONENT == 3
    SLAB_GLOBAL_SHOWDOWN_RECORD(global_showdown_start, clock64());
#endif
#endif
}

// FOLD:block-cooperative O(N) 包含-排除(對齊 slab_equity::terminal_fold)。
//   parallel=false → Stage A thread-0 序列建 minus(決定性、對 CPU 位元精確;per-launch/single-block 參照)。
//   parallel=true  → Stage A 全 thread atomic 散射建 minus(全佔用、快;順序非決定 → 容差內正確;wave 用)。
template <typename CF>   // 寬範圍 Part 3:cfr_row/cfv_row 儲存式(cf_ld/cf_st)
__device__ inline void rcfr_fold_block(
    GpuNode nd, const CF* cfr_row, CF* cfv_row,
    GpuTermTables tt, const uint16_t* same_hand_hero, int pass_player,
    int32_t starting_pot, float num_combinations,
    double* s_sum, double* s_minus /* [52] */, bool parallel)
{
    int hero = pass_player, opp = pass_player ^ 1;
    const uint8_t* cards_hero = tt.cards[hero];
    const uint8_t* cards_opp  = tt.cards[opp];
    const uint16_t *vh, *vo; uint32_t vhl, vol;
    if (nd.river_card != 0xFF) {           // river-fold → (turn,river) pair
        uint32_t pi = gpu_card_pair_index(nd.turn_card, nd.river_card);
        vh = tt.vr[hero] + tt.vro[hero][pi]; vhl = tt.vro[hero][pi + 1] - tt.vro[hero][pi];
        vo = tt.vr[opp]  + tt.vro[opp][pi];  vol = tt.vro[opp][pi + 1]  - tt.vro[opp][pi];
    } else if (nd.turn_card != 0xFF) {     // turn-fold → turn card
        uint32_t tc = nd.turn_card;
        vh = tt.vt[hero] + tt.vto[hero][tc]; vhl = tt.vto[hero][tc + 1] - tt.vto[hero][tc];
        vo = tt.vt[opp]  + tt.vto[opp][tc];  vol = tt.vto[opp][tc + 1]  - tt.vto[opp][tc];
    } else {                               // flop-fold → 單一 flop 表
        vh = tt.vf[hero]; vhl = tt.vf_len[hero];
        vo = tt.vf[opp];  vol = tt.vf_len[opp];
    }
    double half_pot    = 0.5 * ((double)starting_pot + 2.0 * (double)nd.amount);
    double amount_win  =  half_pot / (double)num_combinations;
    double amount_lose = -amount_win;
    int folded = nd.player & 3;
    double payoff = (folded != pass_player) ? amount_win : amount_lose;

    uint32_t tid = threadIdx.x, bd = blockDim.x;
    // Stage A:建 cfreach_sum + cfreach_minus[52]。
    if (!parallel) {
        // thread 0 序列(照 CPU 順序 → 位元精確、決定性)。
        if (tid == 0) {
            double sum = 0.0;
            for (int c = 0; c < 52; c++) s_minus[c] = 0.0;
            for (uint32_t k = 0; k < vol; k++) {
                int o = vo[k];
                float cr = cf_ld<CF>(cfr_row, o);
                if (cr != 0.0f) {                               // 對齊 CPU `if cfreach_i != 0.0`
                    double v = (double)cr;
                    uint8_t oc1 = cards_opp[2 * o], oc2 = cards_opp[2 * o + 1];
                    sum += v; s_minus[oc1] += v; s_minus[oc2] += v;
                }
            }
            *s_sum = sum;
        }
        __syncthreads();
    } else {
        // 全 thread atomic 散射(全佔用、快;順序非決定 → 容差內正確)。
        if (tid == 0) *s_sum = 0.0;
        for (uint32_t c = tid; c < 52; c += bd) s_minus[c] = 0.0;
        __syncthreads();
        for (uint32_t k = tid; k < vol; k += bd) {
            int o = vo[k];
            float cr = cf_ld<CF>(cfr_row, o);
            if (cr != 0.0f) {
                double v = (double)cr;
                uint8_t oc1 = cards_opp[2 * o], oc2 = cards_opp[2 * o + 1];
                atomicAdd(s_sum, v); atomicAdd(&s_minus[oc1], v); atomicAdd(&s_minus[oc2], v);
            }
        }
        __syncthreads();
    }
    // Stage B:每 hero 手 O(1)(平行)。reach = sum + same − minus[c1] − minus[c2](同 CPU 順序)。
    double sum = *s_sum;
    for (uint32_t t = tid; t < vhl; t += bd) {
        int hh = vh[t];
        uint8_t hc1 = cards_hero[2 * hh], hc2 = cards_hero[2 * hh + 1];
        uint16_t same_i = same_hand_hero[hh];
        double same = (same_i == 0xFFFF) ? 0.0 : (double)cf_ld<CF>(cfr_row, same_i);
        double reach = sum + same - s_minus[hc1] - s_minus[hc2];
        cf_st<CF>(cfv_row, hh, (float)(payoff * reach));
    }
    __syncthreads();   // 確保下個終端的 Stage A 歸零不與本終端 Stage B 讀取競爭
}

// SHOWDOWN:thread 0 序列 2-pass O(N)(逐字對齊 slab_equity::terminal_showdown_norake → 位元精確、決定性)。
//   只有 thread 0 跑(用 s_minus 為 scratch);呼叫端負責 __syncthreads。win/lose 用 partial(邊界當下)minus,平手不計。
template <typename CF>   // 寬範圍 Part 3:cfr_row/cfv_row 儲存式(僅 sd==null 的 per-launch/single-block 路徑用 → fp16 拒絕;
                         //   但 rcfr_terminal_block<__half> 仍編此呼叫 → 須對 __half 編得過。CF=float 時 += 仍位元等同)
__device__ inline void rcfr_showdown_seq(
    GpuNode nd, const CF* cfr_row, CF* cfv_row,
    GpuTermTables tt, int pass_player, int32_t starting_pot, float num_combinations,
    double* s_minus /* [52] thread-0 scratch */)
{
    int hero = pass_player, opp = pass_player ^ 1;
    const uint8_t* cards_hero = tt.cards[hero];
    const uint8_t* cards_opp  = tt.cards[opp];
    uint32_t pi = gpu_card_pair_index(nd.turn_card, nd.river_card);
    const GpuStrengthItem* sh = tt.sr[hero] + tt.sro[hero][pi]; uint32_t shl = tt.sro[hero][pi + 1] - tt.sro[hero][pi];
    const GpuStrengthItem* so = tt.sr[opp]  + tt.sro[opp][pi];  uint32_t sol = tt.sro[opp][pi + 1]  - tt.sro[opp][pi];
    double half_pot    = 0.5 * ((double)starting_pot + 2.0 * (double)nd.amount);
    double amount_win  =  half_pot / (double)num_combinations;
    double amount_lose = -amount_win;

    // Pass1(forward):對手嚴格較弱 → 贏(部分累加)。對齊 evaluation.rs:96-115。
    double sum = 0.0;
    for (int c = 0; c < 52; c++) s_minus[c] = 0.0;
    uint32_t i = 1;
    for (uint32_t p = 1; p + 1 < shl; p++) {           // 有效 hero [1, shl-2](去哨兵)
        uint16_t s_h = sh[p].strength;
        while (i + 1 < sol && so[i].strength < s_h) {  // 對手 [1, sol-2] 嚴格較弱
            int o = so[i].index; float cr = cf_ld<CF>(cfr_row, o);
            if (cr != 0.0f) { double v = (double)cr; uint8_t oc1 = cards_opp[2 * o], oc2 = cards_opp[2 * o + 1];
                sum += v; s_minus[oc1] += v; s_minus[oc2] += v; }
            i++;
        }
        int hh = sh[p].index; uint8_t hc1 = cards_hero[2 * hh], hc2 = cards_hero[2 * hh + 1];
        double reach = sum - s_minus[hc1] - s_minus[hc2];
        cf_st<CF>(cfv_row, hh, (float)(amount_win * reach));
    }
    // Pass2(reverse):對手嚴格較強 → 輸(累加)。對齊 evaluation.rs:118-141。
    sum = 0.0;
    for (int c = 0; c < 52; c++) s_minus[c] = 0.0;
    int j = (int)sol - 2;
    for (int p = (int)shl - 2; p >= 1; p--) {
        uint16_t s_h = sh[p].strength;
        while (j >= 1 && so[j].strength > s_h) {       // 哨兵 so[0].strength=0 → 不下溢
            int o = so[j].index; float cr = cf_ld<CF>(cfr_row, o);
            if (cr != 0.0f) { double v = (double)cr; uint8_t oc1 = cards_opp[2 * o], oc2 = cards_opp[2 * o + 1];
                sum += v; s_minus[oc1] += v; s_minus[oc2] += v; }
            j--;
        }
        int hh = sh[p].index; uint8_t hc1 = cards_hero[2 * hh], hc2 = cards_hero[2 * hh + 1];
        double reach = sum - s_minus[hc1] - s_minus[hc2];
        cf_st<CF>(cfv_row, hh, cf_ld<CF>(cfv_row, hh) + (float)(amount_lose * reach));  // += round-trip(CF=float 位元等同)
    }
}

// M2:dense bunching 終端(block-cooperative,thread-per-hero-row + transposed arena,**full-H 空間**)。
//   一 block 一 (b,terminal);block threads 以 grid-stride 認領 hero 列 h∈[0,H_hero)。對齊 CPU
//   evaluate_*_bunching(M1 已逐手對拍 f64 ~1e-7、f32 ~3e-5):
//     FOLD:    cfv[h] = payoff · Σ_v reach[v]·arena_t[v*H_hero+h]
//     SHOWDOWN:cfv[h] =          Σ_v reach[v]·arena_t[v*H_hero+h]·z(z=win/lose/0 依 opp_str[v] vs hero_str[h])
//   被公牌阻擋的英雄手(bunching offset==0)其 arena 整列為 0 → cfv=0(自動,無需 valid mask)。
//   reach/opp_str 由 L1 廣播(M0 證 reach 已 L1-cached,smem 不再加速)→ 直讀 global、免 smem 配置。
//   f32 累加(consumer Blackwell f64≈1/64 → 勿用;M1b 量 f32 對 CPU 僅 3e-5)。
template <typename CF>   // 寬範圍 Part 3:cfr_row/cfv_row 儲存式(cf_ld/cf_st);abase 仍 int16(Part 2)
__device__ inline void rcfr_dense_bunching_block(
    GpuNode nd, const CF* cfr_row, CF* cfv_row, int pass_player,
    int32_t starting_pot, GpuBunchTables bt, GpuTermTables tt)
{
    double half_pot = 0.5 * ((double)starting_pot + 2.0 * (double)nd.amount);
    double amount_win = half_pot / bt.num_comb;   // = CPU amount_win;amount_lose = -amount_win;tie=0
    // **compact valid-set bridge**(寬範圍 Part 1):arena/strength 現為 compact(僅有效手,vH_opp×vH_hero)。
    //   vh/vo = 有效手 range 位置(tt.vr/vt/vf = term_valid_*,與 arena 建置同源同序)→ thread 對有效 hero 位置 th,
    //   hh=vh[th] 為 range 位置(讀 cfr_row[vo[tv]] / 寫 cfv_row[hh]);arena compact 索引 abase[tv*vH_hero+th]。
    //   **位元等同 full-H**:丟掉的是 off==0 hero 列(cfv 本就 0)與 reach=0 對手項(+0.0)。pair/vr 解析在 river
    //   分支內(turn/flop-fold river_card==0xFF 不可進 gpu_card_pair_index → OOB);被阻擋 hero 之 cfv 由相前 zero 保持 0。
    // 寬範圍 Part 2:abase 為 int16(內層 (float)i16),ascale = per-arena 反量化 scale 折進 per-terminal scalar
    //   (fold:payoff*=ascale;showdown:win/lose*=ascale)→ scale=1(1 家蓋牌,max≤32767)時與 f32 路徑位元等同。
    const uint16_t *vh, *vo; uint32_t vH_hero, vH_opp; const int16_t* abase; uint32_t seg; float ascale;
    const uint16_t *hstr = nullptr, *ostr = nullptr;
    if (nd.river_card != 0xFF) {                       // river-fold/showdown:CSR by (turn,river) pair
        uint32_t pair = gpu_card_pair_index(nd.turn_card, nd.river_card);
        vh = tt.vr[pass_player]     + tt.vro[pass_player][pair];
        vH_hero = tt.vro[pass_player][pair + 1] - tt.vro[pass_player][pair];
        vo = tt.vr[pass_player ^ 1] + tt.vro[pass_player ^ 1][pair];
        vH_opp = tt.vro[pass_player ^ 1][pair + 1] - tt.vro[pass_player ^ 1][pair];
        uint32_t o = bt.arena_off[pass_player][pair];
        seg = bt.arena_off[pass_player][pair + 1] - o;
        abase = bt.arena[pass_player] + o; ascale = bt.arena_scale[pass_player];
        hstr = bt.str[pass_player]     + bt.str_off[pass_player][pair];     // compact(同 vr 序),len vH_hero
        ostr = bt.str[pass_player ^ 1] + bt.str_off[pass_player ^ 1][pair];
    } else if (nd.turn_card != 0xFF) {                 // turn-fold:CSR by turn card(原始 0..51)
        uint32_t tc = nd.turn_card;
        vh = tt.vt[pass_player]     + tt.vto[pass_player][tc];
        vH_hero = tt.vto[pass_player][tc + 1] - tt.vto[pass_player][tc];
        vo = tt.vt[pass_player ^ 1] + tt.vto[pass_player ^ 1][tc];
        vH_opp = tt.vto[pass_player ^ 1][tc + 1] - tt.vto[pass_player ^ 1][tc];
        uint32_t o = bt.arena_turn_off[pass_player][tc];
        seg = bt.arena_turn_off[pass_player][tc + 1] - o;
        abase = bt.arena_turn[pass_player] + o; ascale = bt.arena_turn_scale[pass_player];
    } else {                                           // flop-fold:單表(無 off)
        vh = tt.vf[pass_player];     vH_hero = tt.vf_len[pass_player];
        vo = tt.vf[pass_player ^ 1]; vH_opp  = tt.vf_len[pass_player ^ 1];
        seg = bt.arena_flop_len[pass_player];
        abase = bt.arena_flop[pass_player]; ascale = bt.arena_flop_scale[pass_player];
    }
    if (nd.is_fold) {
        int folded = nd.player & 3;
        float payoff = (float)((folded != pass_player) ? amount_win : -amount_win) * ascale;  // scale 折進 payoff
        for (uint32_t th = threadIdx.x; th < vH_hero; th += blockDim.x) {
            uint32_t hh = vh[th];
            float acc = 0.0f;
            if (seg != 0) {  // 空段 → cfv=0(整 hero range 撞此板;同 block 所有 thread 同 → 無分歧)
                for (uint32_t tv = 0; tv < vH_opp; tv++)
                    acc += cf_ld<CF>(cfr_row, vo[tv]) * (float)abase[(size_t)tv * vH_hero + th];
            }
            cf_st<CF>(cfv_row, hh, payoff * acc);
        }
    } else {
        // showdown 恆在 river(全板)→ hstr/ostr 已設;turn/flop(結構不可達)→ hstr null → 防禦性 cfv=0。
        float win = (float)amount_win * ascale, lose = -(float)amount_win * ascale;  // scale 折進 win/lose
        for (uint32_t th = threadIdx.x; th < vH_hero; th += blockDim.x) {
            uint32_t hh = vh[th];
            float acc = 0.0f;
            if (seg != 0 && hstr) {
                uint16_t hs = hstr[th];
                for (uint32_t tv = 0; tv < vH_opp; tv++) {
                    uint16_t os = ostr[tv];
                    float z = (os < hs) ? win : ((os > hs) ? lose : 0.0f);
                    acc += cf_ld<CF>(cfr_row, vo[tv]) * (float)abase[(size_t)tv * vH_hero + th] * z;
                }
            }
            cf_st<CF>(cfv_row, hh, acc);
        }
    }
    __syncthreads();
}

// D:register-block dense 終端 —— 一 block 處理同板同型 ≤K 終端(tile)。同 tile K 個終端共用同一 arena 矩陣 W
//   (fold=純 arena;showdown=arena⊙sign):thread h 對每個 v 只 load `abase[v*H_hero+h]` 一次、跨 K 個終端的
//   reach 在暫存器重用 → arena(L2)讀少 K× → 攻終端瓶頸。**位元等同 per-terminal 路徑**:各 acc[k] 與
//   rcfr_dense_bunching_block 完全相同地逐 v 累加(同序、同運算元、同 f32 op),且 scalar 施加位置對齊
//   (fold→sum 後乘 payoff;showdown→win/lose 入迴圈內 z)→「共用已載入的同值」與「重載同值」位元一致。
//   reach 每終端各自一列(cfreach_b + nid_k*stride),逐 v 由 global 廣播讀(同 per-terminal,不進 smem → 不動 occupancy)。
//   cnt 對 block 內所有 thread 一致(per-tile)→ `if(k<cnt)` 為齊一分支、無 warp 分歧。各終端寫自身 cfv 列(不重疊)。
template <typename CF>   // 寬範圍 Part 3:cfreach_b/cfv_b 儲存式(cf_ld/cf_st);abase 仍 int16(Part 2)
__device__ inline void rcfr_dense_bunching_block_kblock(
    const uint32_t* tile_nids, uint32_t tile_count, int pass_player,
    const GpuNode* nodes, const CF* cfreach_b, CF* cfv_b, uint32_t stride,
    int32_t starting_pot, GpuBunchTables bt, GpuTermTables tt)
{
    GpuNode nd0 = nodes[tile_nids[0]];   // 代表節點:同 tile 必同〔turn,river,is_fold〕(host gpu_term_key 切段保證)
    uint32_t cnt = tile_count; if (cnt > DENSE_KBLOCK_K) cnt = DENSE_KBLOCK_K;  // 守衛(host 已保證 ≤K)
    const CF* reach_k[DENSE_KBLOCK_K];
    CF*       cfvrow_k[DENSE_KBLOCK_K];
    for (uint32_t k = 0; k < cnt; k++) {
        reach_k[k]  = cfreach_b + (size_t)tile_nids[k] * stride;
        cfvrow_k[k] = cfv_b     + (size_t)tile_nids[k] * stride;
    }
    // compact valid-set bridge + arena 段(同 rcfr_dense_bunching_block;tile 同板同型 → 一次解析共用)。
    // 寬範圍 Part 2:abase int16、ascale 折進 payoff[k]/win_k/lose_k(與 per-terminal 同位置 → tile 內仍位元等同)。
    const uint16_t *vh, *vo; uint32_t vH_hero, vH_opp; const int16_t* abase; uint32_t seg; float ascale;
    const uint16_t *hstr = nullptr, *ostr = nullptr;
    if (nd0.river_card != 0xFF) {                       // river-fold/showdown:CSR by (turn,river) pair
        uint32_t pair = gpu_card_pair_index(nd0.turn_card, nd0.river_card);
        vh = tt.vr[pass_player]     + tt.vro[pass_player][pair];
        vH_hero = tt.vro[pass_player][pair + 1] - tt.vro[pass_player][pair];
        vo = tt.vr[pass_player ^ 1] + tt.vro[pass_player ^ 1][pair];
        vH_opp = tt.vro[pass_player ^ 1][pair + 1] - tt.vro[pass_player ^ 1][pair];
        uint32_t o = bt.arena_off[pass_player][pair];
        seg = bt.arena_off[pass_player][pair + 1] - o;
        abase = bt.arena[pass_player] + o; ascale = bt.arena_scale[pass_player];
        hstr = bt.str[pass_player]     + bt.str_off[pass_player][pair];
        ostr = bt.str[pass_player ^ 1] + bt.str_off[pass_player ^ 1][pair];
    } else if (nd0.turn_card != 0xFF) {                 // turn-fold:CSR by turn card
        uint32_t tc = nd0.turn_card;
        vh = tt.vt[pass_player]     + tt.vto[pass_player][tc];
        vH_hero = tt.vto[pass_player][tc + 1] - tt.vto[pass_player][tc];
        vo = tt.vt[pass_player ^ 1] + tt.vto[pass_player ^ 1][tc];
        vH_opp = tt.vto[pass_player ^ 1][tc + 1] - tt.vto[pass_player ^ 1][tc];
        uint32_t o = bt.arena_turn_off[pass_player][tc];
        seg = bt.arena_turn_off[pass_player][tc + 1] - o;
        abase = bt.arena_turn[pass_player] + o; ascale = bt.arena_turn_scale[pass_player];
    } else {                                            // flop-fold:單表
        vh = tt.vf[pass_player];     vH_hero = tt.vf_len[pass_player];
        vo = tt.vf[pass_player ^ 1]; vH_opp  = tt.vf_len[pass_player ^ 1];
        seg = bt.arena_flop_len[pass_player];
        abase = bt.arena_flop[pass_player]; ascale = bt.arena_flop_scale[pass_player];
    }
    if (nd0.is_fold) {
        float payoff[DENSE_KBLOCK_K];                       // 各終端 payoff(folded vs pass_player;amount 可不同 → 逐 k)
        for (uint32_t k = 0; k < cnt; k++) {
            GpuNode ndk = nodes[tile_nids[k]];
            double amount_win = (0.5 * ((double)starting_pot + 2.0 * (double)ndk.amount)) / bt.num_comb;
            int folded = ndk.player & 3;
            payoff[k] = (float)((folded != pass_player) ? amount_win : -amount_win) * ascale;  // scale 折進 payoff
        }
        for (uint32_t th = threadIdx.x; th < vH_hero; th += blockDim.x) {
            uint32_t hh = vh[th];
            float acc[DENSE_KBLOCK_K];
            #pragma unroll
            for (uint32_t k = 0; k < DENSE_KBLOCK_K; k++) acc[k] = 0.0f;
            if (seg != 0) {
                for (uint32_t tv = 0; tv < vH_opp; tv++) {
                    uint32_t vv = vo[tv];
                    float w = (float)abase[(size_t)tv * vH_hero + th];   // **一次 load,跨 K 重用**(int16→f32)
                    #pragma unroll
                    for (uint32_t k = 0; k < DENSE_KBLOCK_K; k++)
                        if (k < cnt) acc[k] += cf_ld<CF>(reach_k[k], vv) * w;
                }
            }
            #pragma unroll
            for (uint32_t k = 0; k < DENSE_KBLOCK_K; k++)
                if (k < cnt) cf_st<CF>(cfvrow_k[k], hh, payoff[k] * acc[k]);
        }
    } else {
        // showdown 恆在 river → hstr/ostr 已設;turn/flop(不可達)→ hstr null → 防禦性 cfv=0。
        float win_k[DENSE_KBLOCK_K], lose_k[DENSE_KBLOCK_K];  // win/lose 入迴圈 z(對齊 per-terminal → 位元一致)
        for (uint32_t k = 0; k < cnt; k++) {
            GpuNode ndk = nodes[tile_nids[k]];
            double amount_win = (0.5 * ((double)starting_pot + 2.0 * (double)ndk.amount)) / bt.num_comb;
            win_k[k] = (float)amount_win * ascale; lose_k[k] = -(float)amount_win * ascale;  // scale 折進 win/lose
        }
        for (uint32_t th = threadIdx.x; th < vH_hero; th += blockDim.x) {
            uint32_t hh = vh[th];
            float acc[DENSE_KBLOCK_K];
            #pragma unroll
            for (uint32_t k = 0; k < DENSE_KBLOCK_K; k++) acc[k] = 0.0f;
            if (seg != 0 && hstr) {
                uint16_t hs = hstr[th];
                for (uint32_t tv = 0; tv < vH_opp; tv++) {
                    uint32_t vv = vo[tv];
                    float w = (float)abase[(size_t)tv * vH_hero + th];
                    uint16_t os = ostr[tv];
                    #pragma unroll
                    for (uint32_t k = 0; k < DENSE_KBLOCK_K; k++)
                        if (k < cnt) {
                            float z = (os < hs) ? win_k[k] : ((os > hs) ? lose_k[k] : 0.0f);
                            acc[k] += cf_ld<CF>(reach_k[k], vv) * w * z;
                        }
                }
            }
            #pragma unroll
            for (uint32_t k = 0; k < DENSE_KBLOCK_K; k++)
                if (k < cnt) cf_st<CF>(cfvrow_k[k], hh, acc[k]);
        }
    }
    __syncthreads();
}

// 統一終端入口(block 處理單一終端 nid):**bunching → dense matvec**(rcfr_dense_bunching_block);否則
//   FOLD → O(N) rcfr_fold_block;SHOWDOWN → sd!=null 平行 O(N)(rcfr_showdown_parallel),否則 thread-0 序列。
// `cfreach_b`/`cfv_b` = 已加 batch 偏移的 spot 基底(內部再加 nid*stride)。`bt.enabled=0` → 走 incl-excl(位元同舊路徑)。
template <typename CF>   // 寬範圍 Part 3:cfreach_b/cfv_b 儲存式;CF 穿透到各終端 device fn
__device__ inline void rcfr_terminal_block(
    uint32_t nid, int pass_player,
    const GpuNode* nodes, const CF* cfreach_b, CF* cfv_b, uint32_t stride,
    GpuTermTables tt, const uint16_t* same_hand_hero,
    int32_t starting_pot, float num_combinations,
    double* s_sum, double* s_minus, ShowdownSmem* sd, GpuShowdownScratch g,
    GpuBunchTables bt, uint32_t H_hero, uint32_t H_opp, bool serial_showdown
    RCFR_GLOBAL_PROFILE_PARAM RCFR_GLOBAL_PROFILE_LOCAL_PARAM)
{
    GpuNode nd = nodes[nid];
    const CF* cfr_row = cfreach_b + (size_t)nid * stride;
    CF* cfv_row = cfv_b + (size_t)nid * stride;
    if (bt.enabled) {
        rcfr_dense_bunching_block<CF>(nd, cfr_row, cfv_row, pass_player, starting_pot, bt, tt);  // Part1:compact(用 tt.vr/vt/vf bridge)
        (void)H_hero; (void)H_opp;  // dense 改 compact → 由 tt 解 valid 計數;H_hero/H_opp 此路徑不再用
    } else if (nd.is_fold) {
        rcfr_fold_block<CF>(nd, cfr_row, cfv_row, tt, same_hand_hero, pass_player,
                        starting_pot, num_combinations, s_sum, s_minus, /*parallel=*/ sd != nullptr);
    } else if (sd != nullptr && !serial_showdown) {
        rcfr_showdown_parallel<CF>(nd, cfr_row, cfv_row, tt, pass_player, starting_pot, num_combinations, sd, g RCFR_GLOBAL_PROFILE_ARG RCFR_GLOBAL_PROFILE_LOCAL_ARG);
    } else {
        if (threadIdx.x == 0)
            rcfr_showdown_seq<CF>(nd, cfr_row, cfv_row, tt, pass_player, starting_pot, num_combinations, s_minus);
        __syncthreads();
    }
}

// up-sweep **單一節點 × 單一 hero 手**:讀子 cfv → 算 node CFV + DCFR+ 更新(終端 → no-op,cfv 已由 terminal 填)。
// `stride` = cfv 緩衝行距(= max_h);`reg_stride` = regrets/strategy 行距(= hero 即 owner 手數 H_hero)。
template <typename CF>   // 寬範圍 Part 3:cfv 儲存式(cf_ld/cf_st);regrets/strategy 仍 f32(DCFR+ 累加器不動)
__device__ inline void rcfr_up_node(
    uint32_t nid, uint32_t h, const GpuNode* nodes, CF* cfv, uint32_t stride,
    float* regrets, float* strategy, const float* locked, uint32_t reg_stride,
    float alpha, float beta, float gamma, int pass_player, GpuIsoTables iso)
{
    GpuNode nd = nodes[nid];
    if (nd.is_terminal) return;  // cfv 已由 terminal-reduce 填
    uint32_t cs = nd.children_start, na = nd.num_actions;
    // P2d:chance 節點(須在 na==1 與 (player&3) 判斷前 —— 同 down 的 OOB 風險)。對齊 CPU
    //   chance_sum_with_iso:代表子 f64 加總 + 被消去同構牌經 gather 置換還原(perm 預解析 →
    //   cfv[rep][perm(h)] 等價 CPU 就地 apply_swap-加總-還原,且只讀子列、只寫自身 → 無 race)。
    //   無同構(iso_len=0)→ 純代表加總,與無 iso 路徑逐位元一致。na 可達 48,僅 f64 累加器、不碰暫存陣列。
    if (nd.is_chance) {
        double acc = 0.0;
        for (uint32_t a = 0; a < na; a++) acc += (double)cf_ld<CF>(cfv, (size_t)(cs + a) * stride + h);
        uint32_t e1 = nd.iso_offset + nd.iso_len;
        for (uint32_t e = nd.iso_offset; e < e1; e++) {
            uint32_t rep = iso.iso_rep[e];
            uint32_t src = iso.iso_perm[((size_t)(e * 2 + pass_player)) * iso.iso_perm_stride + h];
            acc += (double)cf_ld<CF>(cfv, (size_t)(cs + rep) * stride + src);
        }
        cf_st<CF>(cfv, (size_t)nid * stride + h, (float)acc);
        return;
    }
    if (na == 1) { cf_st<CF>(cfv, (size_t)nid * stride + h, cf_ld<CF>(cfv, (size_t)cs * stride + h)); return; }  // passthrough
    if ((nd.player & 3) == pass_player) {
#if SLAB_GPU_UP_NA2_FASTPATH == 1
        if (na == 2) {
            uint32_t off = nd.strat_offset;
            float cv0 = cf_ld<CF>(cfv, (size_t)cs * stride + h);
            float cv1 = cf_ld<CF>(cfv, (size_t)(cs + 1) * stride + h);
            float sig0, sig1;
            bool h_locked = locked && locked[(size_t)off + h] >= 0.0f;
            if (h_locked) {
                sig0 = locked[(size_t)off + h];
                sig1 = locked[(size_t)off + reg_stride + h];
            } else {
                float r0 = regrets[off + h];
                float rp0 = r0 > 0.0f ? r0 : 0.0f;
                float r1 = regrets[off + reg_stride + h];
                float rp1 = r1 > 0.0f ? r1 : 0.0f;
                float denom = 0.0f;
                denom += rp0;
                denom += rp1;
                if (denom > 0.0f) {
                    sig0 = rp0 / denom;
                    sig1 = rp1 / denom;
                } else {
                    float u = 1.0f / (float)na;
                    sig0 = u;
                    sig1 = u;
                }
            }
            float ncfv = 0.0f;
            ncfv += sig0 * cv0;
            ncfv += sig1 * cv1;
            cf_st<CF>(cfv, (size_t)nid * stride + h, ncfv);
            if (!h_locked) {
                uint32_t idx0 = off + h;
                uint32_t idx1 = off + reg_stride + h;
                strategy[idx0] = strategy[idx0] * gamma + sig0;
                strategy[idx1] = strategy[idx1] * gamma + sig1;
                float c0 = regrets[idx0];
                float coef0 = (c0 >= 0.0f) ? alpha : beta;
                regrets[idx0] = c0 * coef0 + cv0 - ncfv;
                float c1 = regrets[idx1];
                float coef1 = (c1 >= 0.0f) ? alpha : beta;
                regrets[idx1] = c1 * coef1 + cv1 - ncfv;
            }
        }
#if SLAB_GPU_UP_NA3_FASTPATH == 1
        else if (na == 3) {
            uint32_t off = nd.strat_offset;
            float cv0 = cf_ld<CF>(cfv, (size_t)cs * stride + h);
            float cv1 = cf_ld<CF>(cfv, (size_t)(cs + 1) * stride + h);
            float cv2 = cf_ld<CF>(cfv, (size_t)(cs + 2) * stride + h);
            float sig0, sig1, sig2;
            bool h_locked = locked && locked[(size_t)off + h] >= 0.0f;
            if (h_locked) {
                sig0 = locked[(size_t)off + h];
                sig1 = locked[(size_t)off + reg_stride + h];
                sig2 = locked[(size_t)off + 2 * reg_stride + h];
            } else {
                float r0 = regrets[off + h];
                float rp0 = r0 > 0.0f ? r0 : 0.0f;
                float r1 = regrets[off + reg_stride + h];
                float rp1 = r1 > 0.0f ? r1 : 0.0f;
                float r2 = regrets[off + 2 * reg_stride + h];
                float rp2 = r2 > 0.0f ? r2 : 0.0f;
                float denom = 0.0f;
                denom += rp0;
                denom += rp1;
                denom += rp2;
                if (denom > 0.0f) {
                    sig0 = rp0 / denom;
                    sig1 = rp1 / denom;
                    sig2 = rp2 / denom;
                } else {
                    float u = 1.0f / (float)na;
                    sig0 = u;
                    sig1 = u;
                    sig2 = u;
                }
            }
            float ncfv = 0.0f;
            ncfv += sig0 * cv0;
            ncfv += sig1 * cv1;
            ncfv += sig2 * cv2;
            cf_st<CF>(cfv, (size_t)nid * stride + h, ncfv);
            if (!h_locked) {
                uint32_t idx0 = off + h;
                uint32_t idx1 = off + reg_stride + h;
                uint32_t idx2 = off + 2 * reg_stride + h;
                strategy[idx0] = strategy[idx0] * gamma + sig0;
                strategy[idx1] = strategy[idx1] * gamma + sig1;
                strategy[idx2] = strategy[idx2] * gamma + sig2;
                float c0 = regrets[idx0];
                float coef0 = (c0 >= 0.0f) ? alpha : beta;
                regrets[idx0] = c0 * coef0 + cv0 - ncfv;
                float c1 = regrets[idx1];
                float coef1 = (c1 >= 0.0f) ? alpha : beta;
                regrets[idx1] = c1 * coef1 + cv1 - ncfv;
                float c2 = regrets[idx2];
                float coef2 = (c2 >= 0.0f) ? alpha : beta;
                regrets[idx2] = c2 * coef2 + cv2 - ncfv;
            }
        }
#endif
        else {
#endif
        uint32_t off = nd.strat_offset;
        float cv[RCFR_MAXA];
        for (uint32_t a = 0; a < na; a++) cv[a] = cf_ld<CF>(cfv, (size_t)(cs + a) * stride + h);
        float sig[RCFR_MAXA];
        // 節點鎖定:鎖定 (node,hand) → σ = 鎖定分佈、**跳過**累積策略/遺憾更新(凍結);
        //   未鎖手照常 regret-match + DCFR+ 更新。locked==nullptr → 原路徑逐位元同。
        bool h_locked = locked && locked[(size_t)off + h] >= 0.0f;
        if (h_locked) {
            for (uint32_t a = 0; a < na; a++) sig[a] = locked[(size_t)off + a * reg_stride + h];
        } else {
            float denom = 0.0f;
            for (uint32_t a = 0; a < na; a++) { float r = regrets[off + a * reg_stride + h]; float rp = r > 0.0f ? r : 0.0f; sig[a] = rp; denom += rp; }
            if (denom > 0.0f) { for (uint32_t a = 0; a < na; a++) sig[a] /= denom; }
            else { float u = 1.0f / (float)na; for (uint32_t a = 0; a < na; a++) sig[a] = u; }
        }
        float ncfv = 0.0f; for (uint32_t a = 0; a < na; a++) ncfv += sig[a] * cv[a];
        cf_st<CF>(cfv, (size_t)nid * stride + h, ncfv);
        if (!h_locked) {
            for (uint32_t a = 0; a < na; a++) { uint32_t idx = off + a * reg_stride + h; strategy[idx] = strategy[idx] * gamma + sig[a]; }
            for (uint32_t a = 0; a < na; a++) { uint32_t idx = off + a * reg_stride + h; float c = regrets[idx]; float coef = (c >= 0.0f) ? alpha : beta; regrets[idx] = c * coef + cv[a] - ncfv; }
        }
#if SLAB_GPU_UP_NA2_FASTPATH == 1
        }
#endif
    } else {
        float s = 0.0f; for (uint32_t a = 0; a < na; a++) s += cf_ld<CF>(cfv, (size_t)(cs + a) * stride + h); cf_st<CF>(cfv, (size_t)nid * stride + h, s);
    }
}

// up-sweep 單一 hero 手 h:沿反拓樸序對每節點呼叫 rcfr_up_node(Phase 1 per-hand 路徑)。
__device__ inline void rcfr_upsweep_hand(
    uint32_t h, const GpuNode* nodes, const uint32_t* topo, uint32_t num_nodes,
    int pass_player, float* cfv, uint32_t stride, float* regrets, float* strategy,
    const float* locked, uint32_t reg_stride, float alpha, float beta, float gamma, GpuIsoTables iso)
{
    for (int ti = (int)num_nodes - 1; ti >= 0; ti--)
        rcfr_up_node(topo[ti], h, nodes, cfv, stride, regrets, strategy, locked, reg_stride, alpha, beta, gamma, pass_player, iso);
}

// 薄 kernel 包裝(per-launch S4 路徑)。
__global__ void rcfr_downsweep(
    const GpuNode* nodes, const uint32_t* topo, uint32_t num_nodes, uint32_t root_index,
    int pass_player, float* cfreach, uint32_t stride, const float* regrets, const float* locked,
    const float* iw_opp, uint32_t H_opp)
{
    uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H_opp) return;
    // opp 節點 owner = 對手 → regret 行距 = H_opp。
    rcfr_downsweep_hand(h, nodes, topo, num_nodes, root_index, pass_player, cfreach, stride, regrets, locked, H_opp, iw_opp);
}

__global__ void rcfr_terminal(
    const GpuNode* nodes, const uint32_t* term_ids, int pass_player,
    const float* cfreach, float* cfv, uint32_t stride,
    GpuTermTables tt, const uint16_t* same_hand_hero, int32_t starting_pot, float num_combinations)
{
    // block blockIdx.x 處理終端 blockIdx.x(已 block-per-terminal)→ B2 共用 rcfr_terminal_block。
    // 此路徑用 thread-0 序列 showdown(sd=nullptr,決定性);wave 才用平行 showdown。
    __shared__ double s_sum;
    __shared__ double s_minus[52];
    // per-launch = 決定性參照路徑;bunching 僅 wave 支援 → bunch_disabled()(H 引數不被 dense 分支讀)。
    rcfr_terminal_block(term_ids[blockIdx.x], pass_player,
        nodes, cfreach, cfv, stride, tt, same_hand_hero, starting_pot, num_combinations, &s_sum, s_minus, nullptr, GpuShowdownScratch{},
        bunch_disabled(), 0u, 0u, false RCFR_GLOBAL_PROFILE_NULL_ARG);
}

__global__ void rcfr_upsweep(
    const GpuNode* nodes, const uint32_t* topo, uint32_t num_nodes,
    int pass_player, float* cfv, uint32_t stride,
    float* regrets, float* strategy, const float* locked,
    float alpha, float beta, float gamma, uint32_t H_hero, GpuIsoTables iso)
{
    uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= H_hero) return;
    // hero 節點 owner = hero → regret/strategy 行距 = H_hero。
    rcfr_upsweep_hand(h, nodes, topo, num_nodes, pass_player, cfv, stride, regrets, strategy, locked, H_hero, alpha, beta, gamma, iso);
}

// 跑完整一迭代(player 0 then 1;各趟 down→terminal→up;單一預設 stream 序列)。
// α/β/γ 由 Rust 端 `DiscountParams` 算好傳入(折扣排程留在已驗證的 CPU 端,GPU 只用值)。
extern "C" int slab_river_run_iteration(SlabRiverState* s, float alpha, float beta, float gamma)
{
    if (!s) return 997;
    if (s->fp16_scratch) return 990;   // 寬範圍 Part 3:fp16 暫態 buffer 僅 wave 路徑支援(此 per-launch 路徑 f32-only)
    cudaError_t e = cudaSuccess;
    int block = 256;
    uint32_t stride = s->max_h;
    // fp16 已於上方拒絕 → 此處 d_cfreach/d_cfv 必為 f32,安全 cast。
    float* d_cfreach = (float*)s->d_cfreach; float* d_cfv = (float*)s->d_cfv;
    for (int player = 0; player < 2; player++) {
        int opp = player ^ 1;
        uint32_t H_opp = s->h[opp], H_hero = s->h[player];
        int grid_opp  = (int)((H_opp  + block - 1) / block); if (grid_opp  < 1) grid_opp  = 1;
        int grid_hero = (int)((H_hero + block - 1) / block); if (grid_hero < 1) grid_hero = 1;
        rcfr_downsweep<<<grid_opp, block>>>(s->d_nodes, s->d_topo, s->num_nodes, s->root_index,
            player, d_cfreach, stride, s->d_regrets, s->d_locked, s->d_initial_weights[opp], H_opp);
        e = cudaGetLastError(); if (e) return (int)e;
        e = cudaMemset(d_cfv, 0, sizeof(float) * (size_t)s->num_nodes * stride); if (e) return (int)e;
        if (s->num_terminal > 0) {
            rcfr_terminal<<<s->num_terminal, block>>>(s->d_nodes, s->d_terminal_ids, player,
                d_cfreach, d_cfv, stride, make_term_tables(s),
                s->d_same_hand_index[player], s->starting_pot, s->num_combinations);
            e = cudaGetLastError(); if (e) return (int)e;
        }
        rcfr_upsweep<<<grid_hero, block>>>(s->d_nodes, s->d_topo, s->num_nodes,
            player, d_cfv, stride, s->d_regrets, s->d_strategy, s->d_locked,
            alpha, beta, gamma, H_hero, make_iso_tables(s));
        e = cudaGetLastError(); if (e) return (int)e;
    }
    e = cudaDeviceSynchronize();
    return (int)e;
}

// 下載累積策略 + 累積遺憾(flat,len 須 = strat_total_len)供 CPU 比對/驗證。
//   解庫 P0:`slot` 選批次中第幾個 spot(0..batch);偏移 slot*strat_total_len。slot=0 與舊版位元同。
extern "C" int slab_river_download(SlabRiverState* s, float* strat_out, float* reg_out, uint32_t len, uint32_t slot)
{
    if (!s) return 997;
    if (len != s->strat_total_len) return 994;
    if (slot >= (s->batch ? s->batch : 1)) return 991;   // slot 越界
    cudaError_t e;
    size_t off = (size_t)slot * s->strat_total_len;
    e = cudaMemcpy(strat_out, s->d_strategy + off, sizeof(float) * len, cudaMemcpyDeviceToHost); if (e) return (int)e;
    e = cudaMemcpy(reg_out,   s->d_regrets  + off, sizeof(float) * len, cudaMemcpyDeviceToHost); return (int)e;
}

// 寬範圍 Part 3 前置量測(**唯讀 debug**,不改 solve):下載最後一次迭代的 d_cfreach / d_cfv(slot 0,
//   長 num_nodes*max_h)→ host 量值分布以定 int16 暫態 buffer 之量化 scale 方案。**不影響求解路徑**。
extern "C" int slab_river_download_scratch(SlabRiverState* s, float* cfreach_out, float* cfv_out, uint32_t len)
{
    if (!s) return 997;
    if (s->fp16_scratch) return 990;   // 寬範圍 Part 3:fp16 模式 buffer 為 __half → 以 f32 讀為亂碼 → 拒絕(量測用 f32 模式)
    if (len != (uint32_t)((size_t)s->num_nodes * s->max_h)) return 994;
    cudaError_t e;
    e = cudaMemcpy(cfreach_out, (const float*)s->d_cfreach, sizeof(float) * len, cudaMemcpyDeviceToHost); if (e) return (int)e;
    e = cudaMemcpy(cfv_out,     (const float*)s->d_cfv,     sizeof(float) * len, cudaMemcpyDeviceToHost); return (int)e;
}

// ─────────────────────────────────────────────────────────────────────────────
// S5:持久 kernel —— **單一 block**、迭代迴圈進 kernel,phase 間用 `__syncthreads()` 當 grid-wide
//   barrier(river 246 手 ≤ 256 threads → 1 block 足夠 → **免 cooperative-groups/grid.sync**,避開 WDDM
//   風險;**整解只 1 次 launch** → 消除 S8 量到的 launch 開銷)。複用與 per-launch 相同的 _hand/_node
//   device fn → 位元同。barriers:down→(zero cfv)→terminal→up,每玩家 4 個、皆在發散迴圈外(全 thread 抵達)。
//   折扣 α/β/γ 由 host `DiscountParams` 算好的 `discount[n*3]` 表上傳。**多 block(Phase 2 大樹)需改
//   cooperative-groups grid.sync,本步只覆蓋 river 單 block。**
// ─────────────────────────────────────────────────────────────────────────────
__global__ void rcfr_persistent(
    const GpuNode* nodes, const uint32_t* topo, uint32_t num_nodes, uint32_t root_index,
    const uint32_t* term_ids, uint32_t num_terminal,
    float* cfreach, float* cfv, uint32_t stride,
    float* regrets, float* strategy, const float* locked,
    const float* iw0, const float* iw1, GpuTermTables tt, GpuIsoTables iso,
    const uint16_t* same0, const uint16_t* same1,
    uint32_t h0, uint32_t h1, int32_t starting_pot, float num_combinations,
    const float* discount, uint32_t n_iters)
{
    uint32_t tid = threadIdx.x, bd = blockDim.x;
    size_t cfv_total = (size_t)num_nodes * stride;
    __shared__ double s_sum;
    __shared__ double s_minus[52];
    for (uint32_t it = 0; it < n_iters; it++) {
        float alpha = discount[it * 3 + 0], beta = discount[it * 3 + 1], gamma = discount[it * 3 + 2];
        for (int player = 0; player < 2; player++) {
            int opp = player ^ 1;
            uint32_t H_opp  = (opp == 0) ? h0 : h1;
            uint32_t H_hero = (player == 0) ? h0 : h1;
            const float* iw_opp = (opp == 0) ? iw0 : iw1;
            const uint16_t* same_hand_hero = (player == 0) ? same0 : same1;

            for (uint32_t h = tid; h < H_opp; h += bd)
                rcfr_downsweep_hand(h, nodes, topo, num_nodes, root_index, player, cfreach, stride, regrets, locked, H_opp, iw_opp);
            __syncthreads();
            for (size_t i = tid; i < cfv_total; i += bd) cfv[i] = 0.0f;
            __syncthreads();
            // B2:單 block 逐終端 block-cooperative O(N) fold + thread-0 序列 showdown(sd=nullptr,決定性)。
            for (uint32_t ti = 0; ti < num_terminal; ti++)
                rcfr_terminal_block(term_ids[ti], player, nodes, cfreach, cfv, stride, tt, same_hand_hero, starting_pot, num_combinations, &s_sum, s_minus, nullptr, GpuShowdownScratch{},
                    bunch_disabled(), 0u, 0u, false RCFR_GLOBAL_PROFILE_NULL_ARG);  // 單-block 持久 = 決定性參照;bunching 僅 wave
            __syncthreads();
            for (uint32_t h = tid; h < H_hero; h += bd)
                rcfr_upsweep_hand(h, nodes, topo, num_nodes, player, cfv, stride, regrets, strategy, locked, H_hero, alpha, beta, gamma, iso);
            __syncthreads();
        }
    }
}

// 跑 n_iters 迭代於**單次** launch(持久 kernel)。discount = host [n_iters*3](α,β,γ/迭代)。
extern "C" int slab_river_run_persistent(SlabRiverState* s, const float* discount, uint32_t n_iters)
{
    if (!s || n_iters == 0) return 997;
    if (s->fp16_scratch) return 990;   // 寬範圍 Part 3:fp16 僅 wave 路徑(此單 block 持久 kernel f32-only)
    cudaError_t e;
    float* d_disc = nullptr;
    e = cudaMalloc(&d_disc, sizeof(float) * 3 * n_iters);                                   if (e) return (int)e;
    e = cudaMemcpy(d_disc, discount, sizeof(float) * 3 * n_iters, cudaMemcpyHostToDevice);  if (e) { cudaFree(d_disc); return (int)e; }
    int block = 256;
    rcfr_persistent<<<1, block>>>(
        s->d_nodes, s->d_topo, s->num_nodes, s->root_index,
        s->d_terminal_ids, s->num_terminal,
        (float*)s->d_cfreach, (float*)s->d_cfv, s->max_h,
        s->d_regrets, s->d_strategy, s->d_locked,
        s->d_initial_weights[0], s->d_initial_weights[1], make_term_tables(s), make_iso_tables(s),
        s->d_same_hand_index[0], s->d_same_hand_index[1],
        s->h[0], s->h[1], s->starting_pot, s->num_combinations,
        d_disc, n_iters);
    e = cudaGetLastError();        if (e) { cudaFree(d_disc); return (int)e; }
    e = cudaDeviceSynchronize();
    cudaFree(d_disc);
    return (int)e;
}

// ─────────────────────────────────────────────────────────────────────────────
// P1:BFS-wave **多 block** 持久 kernel —— grid.sync() 逐層 barrier。可擴展到 turn/flop
//   大樹(平行 (該層節點 × 手),非「一 thread 走整棵樹」)。river 驗證架構;chance/iso 於 P2 加。
//   barriers/迭代:root-init → down(每層)→ zero → terminal → up(每層),全在發散迴圈外、
//   全 grid 一致抵達。複用 rcfr_down_node/terminal_one/up_node → 與 per-launch/單 block 位元同。
// ─────────────────────────────────────────────────────────────────────────────
namespace cg = cooperative_groups;

// P4-B1:batch 維度 —— **B 個 spot 共用同一組 grid.sync barrier**(barrier 數 = 樹深、不隨 B 增加 →
//   每 barrier 攤銷 B× 工作 → 把單-spot barrier-bound 的輸轉成吞吐贏)。device fn 完全不動,僅各層
//   grid-stride loop 乘 B + 用 spot 偏移指標(cfreach/cfv/regrets/strategy 各 B× 緩衝;tree/tables/iso 共用)。
//   B=1 → b 恆 0、偏移 0 → 與單-spot 路徑**位元同**(p1 gate 保住)。spot_scratch=num_nodes*stride、spot_strat=strat_total_len。
// 解庫優化試驗結論(2026-06-07):__launch_bounds__(256,6) 把占用率 3→6 blocks/SM,但終端相 89.7→90.2ms
//   **零加速**(終端非占用/latency-bound,而是 reduce 的 scattered 表讀 + smem-atomic 散射 + divergent
//   二分 的序列化成本)→ 移除(無益、略慢)。終端優化須走演算法面(減 atomic/divergence),非更多並行。
template <typename CF>   // 寬範圍 Part 3:cfreach/cfv 儲存式(CF ∈ {float,__half};fp16 opt-in toggle)。
                         //   CF=float 特化 = 位元等同今碼(cf_ld/cf_st 為 p[i]/p[i]=v);__half 特化由 run_wave_impl 依 fp16_scratch 選。
__global__ void RCFR_PERSISTENT_WAVE_LAUNCH_BOUNDS rcfr_persistent_wave(
    const GpuNode* nodes, const uint32_t* topo, uint32_t num_nodes,
    const uint32_t* level_start, uint32_t num_levels, uint32_t root_index,
    const uint32_t* term_ids, uint32_t num_terminal,
    const uint32_t* tile_start, const uint32_t* tile_count, uint32_t num_tiles,  // D:register-block tile 派工(bunching-only)
    CF* cfreach, CF* cfv, uint32_t stride,
    float* regrets, float* strategy, const float* locked,  // 節點鎖定(nullptr=無鎖;batch 共用,resolve 恆 B=1)
    const float* iw0, const float* iw1, GpuTermTables tt, GpuIsoTables iso, GpuBunchTables bt,
    const uint16_t* same0, const uint16_t* same1,
    uint32_t h0, uint32_t h1, int32_t starting_pot, float num_combinations,
    const float* discount, uint32_t n_iters,
    uint32_t batch, uint32_t spot_strat, uint32_t spot_scratch,
    double* sd_pref, double* sd_cardCfr, uint16_t* sd_str, uint16_t* sd_cardStr, uint32_t sd_cap,
    uint32_t phases RCFR_GLOBAL_PROFILE_PARAM RCFR_PHASE_PROFILE_PARAM)   // P4-B1 診斷:bit0=down / bit1=terminal / bit2=up 的**工作**遮罩(grid.sync 永遠保留)→ 量各相耗時。正常解 = 7。
                       // D:bit3(value 8)= 驗證用「停用 K-block」(bunching 走 per-terminal dense)→ gate 逐位元比對 K-block on/off。
{
    cg::grid_group grid = cg::this_grid();
#if SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN == 1
    extern __shared__ __align__(16) unsigned char showdown_dynamic_shared[];
#endif
    uint32_t gtid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t gstride = gridDim.x * blockDim.x;
    size_t cfv_total = (size_t)num_nodes * stride;
    __shared__ double s_sum;       // B2:終端相 fold 的 block-cooperative smem(per-block 重用)
    __shared__ double s_minus[52];
    __shared__ ShowdownSmem sd;    // B2:終端相 showdown 平行版 smem(~8KB;per-block 重用)
#if SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN == 1
    __shared__ SlabGlobalShowdownBlockTiming global_showdown_local;
    if (global_showdown_profile) {
        if (threadIdx.x == 0) global_showdown_local = SlabGlobalShowdownBlockTiming{};
        __syncthreads();
    }
#endif
#if SLAB_GPU_PROFILE_WAVE_PHASES == 1
    __shared__ SlabWavePhaseBlockTiming wave_phase_local;
    if (wave_phase_profile && threadIdx.x == 0) wave_phase_local = SlabWavePhaseBlockTiming{};
#endif
    // B2-大sol:M>RCFR_MAX_SD 的寬範圍 showdown 用 global scratch(per-block 一片;此 block 的偏移)。
    GpuShowdownScratch g_sd;
    g_sd.pref    = sd_pref    ? sd_pref    + (size_t)blockIdx.x * sd_cap     : nullptr;
    g_sd.cardCfr = sd_cardCfr ? sd_cardCfr + (size_t)blockIdx.x * 2 * sd_cap : nullptr;
    g_sd.str     = sd_str     ? sd_str     + (size_t)blockIdx.x * sd_cap     : nullptr;
    g_sd.cardStr = sd_cardStr ? sd_cardStr + (size_t)blockIdx.x * 2 * sd_cap : nullptr;
#if SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN == 1
    if (sd_cap > 256u) {
        double* base = reinterpret_cast<double*>(showdown_dynamic_shared);
        g_sd.pref = base;
        g_sd.cardCfr = base + sd_cap;
        g_sd.str = nullptr;
        g_sd.cardStr = nullptr;
    }
#endif

    for (uint32_t it = 0; it < n_iters; it++) {
        float alpha = discount[it * 3 + 0], beta = discount[it * 3 + 1], gamma = discount[it * 3 + 2];
        for (int player = 0; player < 2; player++) {
            int opp = player ^ 1;
            uint32_t H_opp  = (opp == 0) ? h0 : h1;
            uint32_t H_hero = (player == 0) ? h0 : h1;
            const float* iw_opp = (opp == 0) ? iw0 : iw1;
#if SLAB_GPU_PROFILE_WAVE_PHASES == 1
            uint64_t total_start = 0;
            if (wave_phase_profile && threadIdx.x == 0) total_start = clock64();
#endif

            // root cfreach init(每 spot 各自 root 行)
            for (size_t idx = gtid; idx < (size_t)batch * H_opp; idx += gstride) {
                uint32_t b = (uint32_t)(idx / H_opp), h = (uint32_t)(idx % H_opp);
                cf_st<CF>(cfreach, (size_t)b * spot_scratch + (size_t)root_index * stride + h, iw_opp[(size_t)b * H_opp + h]);
            }
            grid.sync();

            // down-sweep:層 0..num_levels-1(每層 × B spot;終端節點 no-op)
#if SLAB_GPU_PROFILE_WAVE_PHASES == 1
            uint64_t down_start = 0;
            if (wave_phase_profile && threadIdx.x == 0) down_start = clock64();
#endif
            for (uint32_t lvl = 0; lvl < num_levels; lvl++) {
                uint32_t l0 = level_start[lvl];
                uint32_t cnt = (level_start[lvl + 1] - l0) * H_opp;
                if (phases & 1u)
                for (size_t idx = gtid; idx < (size_t)batch * cnt; idx += gstride) {
                    uint32_t b = (uint32_t)(idx / cnt), rest = (uint32_t)(idx % cnt);
                    rcfr_down_node(topo[l0 + rest / H_opp], rest % H_opp, nodes,
                        cfreach + (size_t)b * spot_scratch, stride,
                        regrets + (size_t)b * spot_strat, locked, H_opp, player);
                }
                grid.sync();
            }
#if SLAB_GPU_PROFILE_WAVE_PHASES == 1
            if (wave_phase_profile && threadIdx.x == 0) {
                uint64_t down_end = clock64();
                wave_phase_local.down_cycles += down_end - down_start;
            }
#endif

            // zero cfv(全 B× 緩衝;無效 hero 終端手保持 0)
            for (size_t i = gtid; i < (size_t)batch * cfv_total; i += gstride) cf_st<CF>(cfv, i, 0.0f);
            grid.sync();
#if SLAB_GPU_PROFILE_WAVE_PHASES == 1
            uint64_t terminal_start = 0;
            if (wave_phase_profile && threadIdx.x == 0) terminal_start = clock64();
#endif

            // terminal-reduce。**bunching → D register-block**(一 block 一 (b,tile)、同 tile ≤K 終端共用 arena W,
            //   位元等同 per-terminal dense);**非 bunching → 一 block 一 (b,terminal)**(incl-excl,位元同舊路徑、零回歸)。
            //   rcfr_*_block 內 __syncthreads;同 block 所有 thread 共用 w 序列 → 一致抵達。grid.sync 在 if 外。
            if (phases & 2u) {
                // bunching 且未關 K-block(phases bit3) → D register-block;否則 per-terminal(bunching-dense 或 incl-excl)。
                //   bit3(value 8)= **驗證專用**「停用 K-block」開關(走回 per-terminal dense rcfr_dense_bunching_block),
                //   讓 gate 能對同 spot 跑 K-block-on/off 逐位元比對(正常解 phases=7 → K-block on)。
                if (bt.enabled && !(phases & 8u)) {
                    for (uint32_t w = blockIdx.x; w < batch * num_tiles; w += gridDim.x) {
                        uint32_t b = w / num_tiles, til = w % num_tiles;
                        rcfr_dense_bunching_block_kblock(term_ids + tile_start[til], tile_count[til], player, nodes,
                            cfreach + (size_t)b * spot_scratch, cfv + (size_t)b * spot_scratch,
                            stride, starting_pot, bt, tt);  // Part1:compact(tt bridge valid-set)
                    }
                } else {
                    const uint16_t* same_hand_hero = (player == 0) ? same0 : same1;
                    for (uint32_t w = blockIdx.x; w < batch * num_terminal; w += gridDim.x) {
                        uint32_t b = w / num_terminal, ti = w % num_terminal;
                        rcfr_terminal_block(term_ids[ti], player, nodes,
                            cfreach + (size_t)b * spot_scratch, cfv + (size_t)b * spot_scratch,
                            stride, tt, same_hand_hero, starting_pot, num_combinations, &s_sum, s_minus, &sd, g_sd,
                            bt, H_hero, H_opp,
#if defined(SLAB_GPU_SHOWDOWN_SERIAL)
                            true
#else
                            false
#endif
                            RCFR_GLOBAL_PROFILE_ARG RCFR_GLOBAL_PROFILE_WAVE_LOCAL_ARG);
                    }
                }
            }
            grid.sync();

            // up-sweep:層 num_levels-1..0(每層 × B spot;終端 no-op)
#if SLAB_GPU_PROFILE_WAVE_PHASES == 1
            uint64_t up_start = 0;
            if (wave_phase_profile && threadIdx.x == 0) {
                uint64_t terminal_end = clock64();
                wave_phase_local.terminal_cycles += terminal_end - terminal_start;
                up_start = terminal_end;
            }
#endif
            for (int lvl = (int)num_levels - 1; lvl >= 0; lvl--) {
                uint32_t l0 = level_start[lvl];
                uint32_t cnt = (level_start[lvl + 1] - l0) * H_hero;
                if (phases & 4u)
                for (size_t idx = gtid; idx < (size_t)batch * cnt; idx += gstride) {
                    uint32_t b = (uint32_t)(idx / cnt), rest = (uint32_t)(idx % cnt);
                    rcfr_up_node(topo[l0 + rest / H_hero], rest % H_hero, nodes,
                        cfv + (size_t)b * spot_scratch, stride,
                        regrets + (size_t)b * spot_strat, strategy + (size_t)b * spot_strat,
                        locked, H_hero, alpha, beta, gamma, player, iso);
            }
            grid.sync();
            }
#if SLAB_GPU_PROFILE_WAVE_PHASES == 1
            if (wave_phase_profile && threadIdx.x == 0) {
                uint64_t up_end = clock64();
                wave_phase_local.up_cycles += up_end - up_start;
                wave_phase_local.total_cycles += up_end - total_start;
            }
#endif
        }
    }
#if SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN == 1
    if (threadIdx.x == 0 && global_showdown_profile)
        global_showdown_profile[blockIdx.x] = global_showdown_local;
#endif
#if SLAB_GPU_PROFILE_WAVE_PHASES == 1
    if (wave_phase_profile && threadIdx.x == 0)
        wave_phase_profile[blockIdx.x] = wave_phase_local;
#endif
}

// P1:多 block grid.sync 持久 kernel 驅動(cudaLaunchCooperativeKernel + 占用率 cap grid)。
// 回傳 992 = 裝置不支援 cooperative launch(呼叫端 fallback run_persistent/run_iteration);
//      993 = 裝置查詢失敗;其餘 = cudaError_t。
// `phases` = down/terminal/up 工作遮罩(正常解 = 7;P4-B1 診斷用 0/1/5 量各相耗時)。
static int run_wave_impl(
    SlabRiverState* s,
    const float* discount,
    uint32_t n_iters,
    uint32_t phases,
    SlabWaveEventTiming* profile = nullptr)
{
    if (!s || n_iters == 0) return 997;
    if (profile) *profile = SlabWaveEventTiming{};
    bool global_profile_enabled = false;
    bool phase_profile_enabled = false;
    auto read_profile_flag = [](const char* name, bool* enabled) -> bool {
        const char* raw = std::getenv(name);
        if (!raw) {
            *enabled = false;
            return true;
        }
        if (raw[0] != '0' && raw[0] != '1') return false;
        if (raw[1] != '\0') return false;
        *enabled = raw[0] == '1';
        return true;
    };
    if (!read_profile_flag("SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN", &global_profile_enabled)
        || !read_profile_flag("SLAB_GPU_PROFILE_WAVE_PHASES", &phase_profile_enabled))
        return RCFR_CUDA_EVENT_PROFILE_ERROR;
    if (global_profile_enabled && phase_profile_enabled) return RCFR_CUDA_EVENT_PROFILE_ERROR;
#if SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN == 0
    if (profile && global_profile_enabled) return RCFR_CUDA_EVENT_PROFILE_ERROR;
#endif
#if SLAB_GPU_PROFILE_WAVE_PHASES == 1
    if (profile && phase_profile_enabled) {
        const char* event_mode = std::getenv("SLAB_GPU_CUDA_EVENT_PROFILE_MODE");
        if (!event_mode || std::strcmp(event_mode, "on") != 0)
            return RCFR_CUDA_EVENT_PROFILE_ERROR;
    }
#else
    if (profile && phase_profile_enabled) return RCFR_CUDA_EVENT_PROFILE_ERROR;
#endif
    int dev; cudaDeviceProp prop;
    if (cudaGetDevice(&dev)) return 993;
    if (cudaGetDeviceProperties(&prop, dev)) return 993;
    if (!prop.cooperativeLaunch) return 992;

    int block = 256;
    // 寬範圍 Part 3:依 fp16_scratch 選 wave kernel 實例(取址 → 強制實例化兩者)。占用率查詢與 launch 用**同一** kfn
    //   → grid 尺寸與 grid-導出的 global showdown scratch 配置對該實例自洽。CF=float 為預設(位元等同今碼)。
    void* kfn = s->fp16_scratch ? (void*)rcfr_persistent_wave<__half> : (void*)rcfr_persistent_wave<float>;
    uint32_t sd_cap = s->sd_cap;
    size_t dynamic_shared_bytes = 0;
    cudaError_t e = showdown_dynamic_shared_bytes(sd_cap, prop, &dynamic_shared_bytes);
    if (e) return (int)e;
    cudaFuncAttributes wave_attr{};
    e = cudaFuncGetAttributes(&wave_attr, kfn);
    if (e) return 993;
    const uint32_t static_smem = static_cast<uint32_t>(wave_attr.sharedSizeBytes);
    uint32_t total_smem = 0;
    e = showdown_total_shared_bytes(static_smem, dynamic_shared_bytes, prop, &total_smem);
    if (e) return (int)e;
    int max_bpsm = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &max_bpsm, kfn, block, dynamic_shared_bytes)) return 993;
    int grid = max_bpsm * prop.multiProcessorCount;
    if (grid < 1) grid = 1;

    using ProfileClock = std::chrono::steady_clock;
    ProfileClock::time_point prep_start;
    if (profile) prep_start = ProfileClock::now();
    float* d_disc = nullptr;
    double* d_sd_pref = nullptr; double* d_sd_cardCfr = nullptr;
    uint16_t* d_sd_str = nullptr; uint16_t* d_sd_cardStr = nullptr;
#if SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN == 1
    SlabGlobalShowdownBlockTiming* d_global_showdown = nullptr;
#endif
#if SLAB_GPU_PROFILE_WAVE_PHASES == 1
    SlabWavePhaseBlockTiming* d_wave_phase = nullptr;
#endif
    bool reuse_workspace = s->reuse_wave_workspace != 0;
    if (reuse_workspace) {
        s->workspace_wave_count++;
        bool can_reuse = s->d_disc && s->d_disc_cap_iters >= n_iters
            && (s->sd_cap <= RCFR_MAX_SD || (s->d_sd_pref && s->sd_grid_cap >= (uint32_t)grid));
        e = ensure_disc_workspace(s, n_iters);
        if (!e) e = ensure_showdown_workspace(s, (uint32_t)grid);
        if (e) return (int)e;
        if (can_reuse) s->workspace_reuse_count++;
        d_disc = s->d_disc;
        d_sd_pref = s->d_sd_pref; d_sd_cardCfr = s->d_sd_cardCfr;
        d_sd_str = s->d_sd_str; d_sd_cardStr = s->d_sd_cardStr;
        e = cudaMemcpy(d_disc, discount, sizeof(float) * 3 * n_iters, cudaMemcpyHostToDevice);
        if (e) return (int)e;
    } else {
        e = cudaMalloc(&d_disc, sizeof(float) * 3 * n_iters);                                   if (e) return (int)e;
        e = cudaMemcpy(d_disc, discount, sizeof(float) * 3 * n_iters, cudaMemcpyHostToDevice);  if (e) { cudaFree(d_disc); return (int)e; }
    }

    // B2-大sol:M>RCFR_MAX_SD 的板才需 global showdown scratch(per-block × cap)。窄/中範圍(max_M≤256)
    //   全走 smem 快路 → 不配(指標 nullptr,kernel 內 guard)。每片大小依本次 launch 的 grid 決定。
    if (!reuse_workspace && sd_cap > RCFR_MAX_SD) {
        size_t nblk = (size_t)grid;
        e = cudaMalloc(&d_sd_pref,    sizeof(double)   * nblk * sd_cap);     if (e) { cudaFree(d_disc); return (int)e; }
        e = cudaMalloc(&d_sd_cardCfr, sizeof(double)   * nblk * 2 * sd_cap); if (e) { cudaFree(d_disc); cudaFree(d_sd_pref); return (int)e; }
#if SLAB_GPU_STATIC_CARD_BUCKETS == 0
        e = cudaMalloc(&d_sd_str,     sizeof(uint16_t) * nblk * sd_cap);     if (e) { cudaFree(d_disc); cudaFree(d_sd_pref); cudaFree(d_sd_cardCfr); return (int)e; }
        e = cudaMalloc(&d_sd_cardStr, sizeof(uint16_t) * nblk * 2 * sd_cap); if (e) { cudaFree(d_disc); cudaFree(d_sd_pref); cudaFree(d_sd_cardCfr); cudaFree(d_sd_str); return (int)e; }
#endif
    }
    if (profile) {
        profile->alloc_h2d_host_ms =
            std::chrono::duration<double, std::milli>(ProfileClock::now() - prep_start).count();
    }

    uint32_t stride = s->max_h;
    uint32_t batch = s->batch ? s->batch : 1;
    uint32_t spot_strat = s->strat_total_len;
    uint32_t spot_scratch = s->num_nodes * stride;   // = cfv/cfreach 單 spot 元素數
    GpuTermTables tt = make_term_tables(s);  // by-value 傳入 → args 指向本地 tt
    GpuIsoTables iso = make_iso_tables(s);   // 同上(up-sweep chance gather 用)
    GpuBunchTables bt = make_bunch_tables(s); // M2:bunching dense 終端(enabled=0 → 走 incl-excl)
    auto cleanup_temporary = [&]() {
        if (!reuse_workspace) {
            cudaFree(d_disc);
            cudaFree(d_sd_pref); cudaFree(d_sd_cardCfr);
#if SLAB_GPU_STATIC_CARD_BUCKETS == 0
            cudaFree(d_sd_str); cudaFree(d_sd_cardStr);
#endif
        }
#if SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN == 1
        if (d_global_showdown) {
            cudaFree(d_global_showdown);
            d_global_showdown = nullptr;
        }
#endif
#if SLAB_GPU_PROFILE_WAVE_PHASES == 1
        if (d_wave_phase) {
            cudaFree(d_wave_phase);
            d_wave_phase = nullptr;
        }
#endif
    };
    cudaEvent_t event_start = nullptr;
    cudaEvent_t event_end = nullptr;
    auto cleanup_profile = [&]() {
        cudaDeviceSynchronize();
        if (event_start) cudaEventDestroy(event_start);
        if (event_end) cudaEventDestroy(event_end);
        cleanup_temporary();
    };
    if (profile) {
#if SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN == 1
        if (global_profile_enabled) {
            e = cudaMalloc(&d_global_showdown, sizeof(SlabGlobalShowdownBlockTiming) * static_cast<size_t>(grid));
            if (e) { cleanup_temporary(); return RCFR_CUDA_EVENT_PROFILE_ERROR; }
            e = cudaMemset(d_global_showdown, 0, sizeof(SlabGlobalShowdownBlockTiming) * static_cast<size_t>(grid));
            if (e) { cleanup_temporary(); return RCFR_CUDA_EVENT_PROFILE_ERROR; }
        }
#endif
#if SLAB_GPU_PROFILE_WAVE_PHASES == 1
        if (phase_profile_enabled) {
            e = cudaMalloc(&d_wave_phase, sizeof(SlabWavePhaseBlockTiming) * static_cast<size_t>(grid));
            if (e) { cleanup_temporary(); return RCFR_CUDA_EVENT_PROFILE_ERROR; }
            e = cudaMemset(d_wave_phase, 0, sizeof(SlabWavePhaseBlockTiming) * static_cast<size_t>(grid));
            if (e) { cleanup_temporary(); return RCFR_CUDA_EVENT_PROFILE_ERROR; }
        }
#endif
        const uint32_t thread_limit = static_cast<uint32_t>(prop.maxThreadsPerMultiProcessor / block);
        const uint32_t register_limit = wave_attr.numRegs > 0
            ? static_cast<uint32_t>(prop.regsPerMultiprocessor / (wave_attr.numRegs * block))
            : thread_limit;
        const uint32_t shared_limit = total_smem > 0
            ? static_cast<uint32_t>(prop.sharedMemPerMultiprocessor / total_smem)
            : thread_limit;
        const uint32_t min_limit = std::min(thread_limit, std::min(register_limit, shared_limit));
        profile->grid_x = static_cast<uint32_t>(grid);
        profile->block_x = static_cast<uint32_t>(block);
        profile->dynamic_shared_bytes = static_cast<uint32_t>(dynamic_shared_bytes);
        profile->static_shared_bytes = static_smem;
        profile->total_shared_bytes = total_smem;
        profile->registers_per_thread = static_cast<uint32_t>(wave_attr.numRegs);
        profile->max_threads_per_block = static_cast<uint32_t>(wave_attr.maxThreadsPerBlock);
        profile->active_blocks_per_sm = static_cast<uint32_t>(max_bpsm);
        profile->thread_block_limit = thread_limit;
        profile->register_block_limit = register_limit;
        profile->shared_block_limit = shared_limit;
        profile->limiter_mask = (min_limit == thread_limit ? 1u : 0u)
            | (min_limit == register_limit ? 2u : 0u)
            | (min_limit == shared_limit ? 4u : 0u);
        profile->theoretical_occupancy_pct = prop.maxThreadsPerMultiProcessor > 0
            ? 100.0f * static_cast<float>(max_bpsm * block) / static_cast<float>(prop.maxThreadsPerMultiProcessor)
            : 0.0f;
        profile->sd_cap = sd_cap;
        profile->launch_count = 1;
        profile->showdown_global_scratch = sd_cap > RCFR_MAX_SD ? 1 : 0;
#if SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN == 1
        profile->global_showdown_profile_enabled = global_profile_enabled ? 1 : 0;
        profile->global_showdown_buffer_blocks = global_profile_enabled ? static_cast<uint32_t>(grid) : 0;
#endif
#if SLAB_GPU_PROFILE_WAVE_PHASES == 1
        profile->phase_profile_enabled = phase_profile_enabled ? 1 : 0;
        profile->phase_buffer_blocks = phase_profile_enabled ? static_cast<uint32_t>(grid) : 0;
#endif
        e = cudaEventCreate(&event_start);
        if (e) {
            cleanup_temporary();
            return RCFR_CUDA_EVENT_PROFILE_ERROR;
        }
        e = cudaEventCreate(&event_end);
        if (e) {
            cleanup_profile();
            return RCFR_CUDA_EVENT_PROFILE_ERROR;
        }
        e = cudaEventRecord(event_start, 0);
        if (e) {
            cleanup_profile();
            return RCFR_CUDA_EVENT_PROFILE_ERROR;
        }
    }
    void* args[] = {
        (void*)&s->d_nodes, (void*)&s->d_topo, (void*)&s->num_nodes,
        (void*)&s->d_level_start, (void*)&s->num_levels, (void*)&s->root_index,
        (void*)&s->d_terminal_ids, (void*)&s->num_terminal,
        (void*)&s->d_tile_start, (void*)&s->d_tile_count, (void*)&s->num_tiles,  // D:register-block tile 派工
        (void*)&s->d_cfreach, (void*)&s->d_cfv, (void*)&stride,
        (void*)&s->d_regrets, (void*)&s->d_strategy, (void*)&s->d_locked,
        (void*)&s->d_initial_weights[0], (void*)&s->d_initial_weights[1], (void*)&tt, (void*)&iso, (void*)&bt,
        (void*)&s->d_same_hand_index[0], (void*)&s->d_same_hand_index[1],
        (void*)&s->h[0], (void*)&s->h[1], (void*)&s->starting_pot, (void*)&s->num_combinations,
        (void*)&d_disc, (void*)&n_iters,
        (void*)&batch, (void*)&spot_strat, (void*)&spot_scratch,
        (void*)&d_sd_pref, (void*)&d_sd_cardCfr, (void*)&d_sd_str, (void*)&d_sd_cardStr, (void*)&sd_cap,
        (void*)&phases
#if SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN == 1
        , (void*)&d_global_showdown
#endif
#if SLAB_GPU_PROFILE_WAVE_PHASES == 1
        RCFR_PHASE_PROFILE_ARG
#endif
    };
    e = cudaLaunchCooperativeKernel(
        kfn, dim3(grid), dim3(block), args, dynamic_shared_bytes, 0);
    if (e) {
        if (profile) cleanup_profile(); else cleanup_temporary();
        return (int)e;
    }
    if (profile) {
        e = cudaEventRecord(event_end, 0);
        if (e) { cleanup_profile(); return RCFR_CUDA_EVENT_PROFILE_ERROR; }
        e = cudaEventSynchronize(event_end);
        if (e) { cleanup_profile(); return RCFR_CUDA_EVENT_PROFILE_ERROR; }
        e = cudaEventElapsedTime(&profile->kernel_event_ms, event_start, event_end);
        if (e) { cleanup_profile(); return RCFR_CUDA_EVENT_PROFILE_ERROR; }
#if SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN == 1
        if (global_profile_enabled) {
            std::vector<SlabGlobalShowdownBlockTiming> host(static_cast<size_t>(grid));
            e = cudaMemcpy(host.data(), d_global_showdown,
                sizeof(SlabGlobalShowdownBlockTiming) * host.size(), cudaMemcpyDeviceToHost);
            if (e) { cleanup_profile(); return RCFR_CUDA_EVENT_PROFILE_ERROR; }
            uint64_t global_cycles = 0, total_cycles = 0, call_count = 0;
            uint32_t block_count = 0;
            for (const auto& row : host) {
                if (row.call_count == 0) continue;
                global_cycles = std::max(global_cycles, row.last_end - row.first_start);
                total_cycles += row.total_cycles;
                call_count += row.call_count;
                block_count += 1;
            }
            profile->global_showdown_cycles = global_cycles;
            profile->global_showdown_total_cycles = total_cycles;
            profile->global_showdown_call_count = call_count;
            profile->global_showdown_block_count = block_count;
            profile->global_showdown_ratio = global_cycles
                ? static_cast<float>(static_cast<double>(total_cycles) / static_cast<double>(global_cycles))
                : 0.0f;
        }
#endif
#if SLAB_GPU_PROFILE_WAVE_PHASES == 1
        if (phase_profile_enabled) {
            std::vector<SlabWavePhaseBlockTiming> host(static_cast<size_t>(grid));
            e = cudaMemcpy(host.data(), d_wave_phase,
                sizeof(SlabWavePhaseBlockTiming) * host.size(), cudaMemcpyDeviceToHost);
            if (e) { cleanup_profile(); return RCFR_CUDA_EVENT_PROFILE_ERROR; }
            double mean[4] = {0.0, 0.0, 0.0, 0.0};
            double min_share[4] = {1.0, 1.0, 1.0, 1.0};
            double max_share[4] = {0.0, 0.0, 0.0, 0.0};
            uint32_t block_count = 0;
            for (const auto& row : host) {
                uint64_t remaining = row.total_cycles;
                const uint64_t phases[3] = {
                    row.down_cycles, row.terminal_cycles, row.up_cycles,
                };
                double share[4] = {};
                if (remaining == 0) { cleanup_profile(); return RCFR_CUDA_EVENT_PROFILE_ERROR; }
                for (int i = 0; i < 3; ++i) {
                    if (phases[i] > remaining) { cleanup_profile(); return RCFR_CUDA_EVENT_PROFILE_ERROR; }
                    share[i] = static_cast<double>(phases[i]) / static_cast<double>(row.total_cycles);
                    remaining -= phases[i];
                }
                share[3] = static_cast<double>(remaining) / static_cast<double>(row.total_cycles);
                double closure = share[0] + share[1] + share[2] + share[3];
                if (!std::isfinite(closure) || std::abs(closure - 1.0) > 1e-6)
                    { cleanup_profile(); return RCFR_CUDA_EVENT_PROFILE_ERROR; }
                for (int i = 0; i < 4; ++i) {
                    mean[i] += share[i];
                    min_share[i] = std::min(min_share[i], share[i]);
                    max_share[i] = std::max(max_share[i], share[i]);
                }
                block_count += 1;
            }
            if (block_count == 0 || block_count != static_cast<uint32_t>(grid))
                { cleanup_profile(); return RCFR_CUDA_EVENT_PROFILE_ERROR; }
            for (int i = 0; i < 4; ++i) {
                mean[i] /= static_cast<double>(block_count);
                if (!std::isfinite(mean[i]) || !std::isfinite(min_share[i]) || !std::isfinite(max_share[i])
                    || min_share[i] > mean[i] || mean[i] > max_share[i])
                    { cleanup_profile(); return RCFR_CUDA_EVENT_PROFILE_ERROR; }
                profile->phase_mean_share[i] = static_cast<float>(mean[i]);
                profile->phase_min_share[i] = static_cast<float>(min_share[i]);
                profile->phase_max_share[i] = static_cast<float>(max_share[i]);
            }
            profile->phase_block_count = block_count;
            profile->phase_buffer_blocks = static_cast<uint32_t>(grid);
        }
#endif
    }
    e = cudaDeviceSynchronize();
    if (event_start) cudaEventDestroy(event_start);
    if (event_end) cudaEventDestroy(event_end);
    cleanup_temporary();
    return (int)e;
}

extern "C" int slab_river_run_persistent_wave(SlabRiverState* s, const float* discount, uint32_t n_iters)
{
    return run_wave_impl(s, discount, n_iters, 7u);  // 全相(正常解)
}

extern "C" int slab_river_run_persistent_wave_profiled(
    SlabRiverState* s,
    const float* discount,
    uint32_t n_iters,
    SlabWaveEventTiming* out)
{
    if (!out) return RCFR_CUDA_EVENT_PROFILE_ERROR;
    return run_wave_impl(s, discount, n_iters, 7u, out);
}

// 節點鎖定(study UI lock/re-solve):上傳鎖定策略表(strategy 同佈局,len 須 = strat_total_len;
//   未鎖 (node,hand) = -1 哨兵、鎖定手 = 鎖定分佈機率)。locked==nullptr → 清除(回無鎖路徑)。
//   錯誤碼:997=null state、996=len 不符。
extern "C" int slab_river_upload_locked(SlabRiverState* s, const float* locked, uint32_t len)
{
    if (!s) return 997;
    if (s->d_locked) { cudaFree(s->d_locked); s->d_locked = nullptr; }
    if (!locked) return 0;
    if (len != s->strat_total_len) return 996;
    cudaError_t e = cudaMalloc(&s->d_locked, sizeof(float) * (size_t)len);
    if (e) { s->d_locked = nullptr; return (int)e; }
    e = cudaMemcpy(s->d_locked, locked, sizeof(float) * (size_t)len, cudaMemcpyHostToDevice);
    if (e) { cudaFree(s->d_locked); s->d_locked = nullptr; return (int)e; }
    return 0;
}

// P4-B1 診斷:phase 遮罩計時(跳某相工作但保留所有 grid.sync)→ 量各相耗時佔比。結果非正確解。
extern "C" int slab_river_run_persistent_wave_phases(SlabRiverState* s, const float* discount, uint32_t n_iters, uint32_t phases)
{
    return run_wave_impl(s, discount, n_iters, phases);
}

// 解庫 M0 PoC:dense 矩陣終端 microbench kernel(warp-per-hero-row)。
//   每 (terminal) 一 block,8 warp 各認領 hero 列;lane 分攤 Σ_v cfr·W·sign。
//   use_arena=1 → W = arena[board*hv + h*V + v](量 bunching arena 頻寬;board = grouped?t/tpb:t%n_boards);
//   use_arena=0 → W=1(非-bunching dense 純算術上界)。out 寫 modulo 防 dead-code elim。合成資料、僅計時。
template <typename Acc>
__global__ void bench_dense_terminal_t(
    const float* __restrict__ arena, const float* __restrict__ reach,
    const uint16_t* __restrict__ opp_str, const uint16_t* __restrict__ hero_str,
    float* __restrict__ out, int H, int V, int n_terminals, int n_boards, int hv,
    int out_size, int use_arena, int grouped)
{
    // per-terminal 把 reach[V]+opp_str[V] 載 smem(跨該終端 H 個 hero 列重用 → 免 H× 重複 global 讀)。
    extern __shared__ char smem[];
    float* s_reach = (float*)smem;
    uint16_t* s_os = (uint16_t*)(s_reach + V);
    int tpb = (n_terminals + n_boards - 1) / n_boards;
    uint32_t warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    for (int t = blockIdx.x; t < n_terminals; t += gridDim.x) {
        int board = grouped ? (t / tpb) : (t % n_boards);
        if (board >= n_boards) board = n_boards - 1;
        size_t base = (size_t)board * hv;
        for (int v = (int)threadIdx.x; v < V; v += (int)blockDim.x) { s_reach[v] = reach[v]; s_os[v] = opp_str[v]; }
        __syncthreads();
        for (int h = (int)warp; h < H; h += 8) {
            size_t off_h = base + (size_t)h * V;
            uint16_t hs = hero_str[h];
            Acc acc = (Acc)0;
            for (int v = (int)lane; v < V; v += 32) {
                float w = use_arena ? arena[off_h + v] : 1.0f;
                uint16_t os = s_os[v];
                float sg = (os < hs) ? 1.0f : ((os > hs) ? -1.0f : 0.0f);
                acc += (Acc)(w * s_reach[v] * sg);
            }
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
            if (lane == 0) out[((size_t)board * H + h) % out_size] = (float)acc;
        }
        __syncthreads();
    }
}

// M0 PoC 變體:thread-per-hero-row + **transposed arena**([v][h] 欄優先)。
//   一 thread 一 hero 列(block=一終端,H≤blockDim):各自 V-長 acc 鏈 → 235 條獨立鏈、最大 ILP、無 shfl-reduce;
//   arena 以 base+v*H+h 取 → 同 v 下相鄰 thread(h,h+1)讀相鄰位址 → **coalesced**。reach/opp_str smem 廣播。
template <typename Acc>
__global__ void bench_dense_tpr_t(
    const float* __restrict__ arena, const float* __restrict__ reach,
    const uint16_t* __restrict__ opp_str, const uint16_t* __restrict__ hero_str,
    float* __restrict__ out, int H, int V, int n_terminals, int n_boards, int hv,
    int out_size, int use_arena, int grouped)
{
    extern __shared__ char smem[];
    float* s_reach = (float*)smem;
    uint16_t* s_os = (uint16_t*)(s_reach + V);
    int tpb = (n_terminals + n_boards - 1) / n_boards;
    int h = (int)threadIdx.x; // 一 thread 一 hero 列(H ≤ blockDim)
    for (int t = blockIdx.x; t < n_terminals; t += gridDim.x) {
        int board = grouped ? (t / tpb) : (t % n_boards);
        if (board >= n_boards) board = n_boards - 1;
        size_t base = (size_t)board * hv;
        for (int v = (int)threadIdx.x; v < V; v += (int)blockDim.x) { s_reach[v] = reach[v]; s_os[v] = opp_str[v]; }
        __syncthreads();
        if (h < H) {
            uint16_t hs = hero_str[h];
            Acc acc = (Acc)0;
            for (int v = 0; v < V; v++) {
                float w = use_arena ? arena[base + (size_t)v * H + h] : 1.0f; // transposed → coalesced across h
                uint16_t os = s_os[v];
                float sg = (os < hs) ? 1.0f : ((os > hs) ? -1.0f : 0.0f);
                acc += (Acc)(w * s_reach[v] * sg);
            }
            out[((size_t)board * H + h) % out_size] = (float)acc;
        }
        __syncthreads();
    }
}

// D PoC:**register-block over K same-board terminals**(GEMM 式 arena 重用)。同板 K 個終端共用同一
//   arena 矩陣 W → thread h 對每個 v 只 load `arena[v*H+h]` **一次**、跨 K 個終端的 reach 重用(暫存器)
//   → arena(L2)讀少 K× → 攻 118ms 終端瓶頸(memory-bandwidth-bound)。bench:K 個 reach 以 *(1+0.001k)
//   區隔防塌縮(arena 讀仍是每 v 一次,與是否塌縮無關 → 忠實量 K× 少讀)。
template <typename Acc, int K>
__global__ void bench_dense_tpr_kblock(
    const float* __restrict__ arena, const float* __restrict__ reach,
    const uint16_t* __restrict__ opp_str, const uint16_t* __restrict__ hero_str,
    float* __restrict__ out, int H, int V, int n_terminals, int n_boards, int hv,
    int out_size, int use_arena, int grouped)
{
    extern __shared__ char smem[];
    float* s_reach = (float*)smem;
    uint16_t* s_os = (uint16_t*)(s_reach + V);
    int tpb = (n_terminals + n_boards - 1) / n_boards;
    int h = (int)threadIdx.x;
    for (int t = blockIdx.x * K; t < n_terminals; t += gridDim.x * K) {
        int board = grouped ? (t / tpb) : (t % n_boards);   // K 連續終端同板(K ≪ tpb)
        if (board >= n_boards) board = n_boards - 1;
        size_t base = (size_t)board * hv;
        for (int v = (int)threadIdx.x; v < V; v += (int)blockDim.x) { s_reach[v] = reach[v]; s_os[v] = opp_str[v]; }
        __syncthreads();
        if (h < H) {
            uint16_t hs = hero_str[h];
            Acc acc[K];
            #pragma unroll
            for (int k = 0; k < K; k++) acc[k] = (Acc)0;
            for (int v = 0; v < V; v++) {
                float w = use_arena ? arena[base + (size_t)v * H + h] : 1.0f;  // **一次 load,跨 K 重用**
                uint16_t os = s_os[v];
                float rw = s_reach[v] * ((os < hs) ? 1.0f : ((os > hs) ? -1.0f : 0.0f));
                #pragma unroll
                for (int k = 0; k < K; k++) acc[k] += (Acc)(w * rw * (1.0f + 0.001f * k));
            }
            #pragma unroll
            for (int k = 0; k < K; k++) out[((size_t)board * H + h + k) % out_size] = (float)acc[k];
        }
        __syncthreads();
    }
}

// M0 PoC 啟動器:配置合成 arena/reach/strength/out,跑 dense 終端 microbench `reps` 次計時,回平均 ms。
//   mode 0 = warp-per-hero-row(off_h+v);mode 1 = thread-per-hero-row + transposed arena(v*H+h);
//   mode 2 = D register-block K=4(同板 arena 重用);mode 3 = K=8。
//   H=V=每板手數、n_terminals=總終端數、arena_mb=arena 大小(MB);use_arena/grouped 旗標。
extern "C" int slab_bench_dense_terminal(
    int H, int V, int n_terminals, int n_boards, int arena_mb, int use_arena, int grouped,
    int f32acc, int mode, int reps, double* out_ms)
{
    cudaError_t e;
    int dev; cudaDeviceProp prop;
    if (cudaGetDevice(&dev)) return 993;
    if (cudaGetDeviceProperties(&prop, dev)) return 993;
    int hv = H * V;
    size_t arena_floats = (size_t)arena_mb * 1024 * 1024 / 4;
    if (arena_floats < (size_t)n_boards * hv) arena_floats = (size_t)n_boards * hv; // 至少容 n_boards 板
    int out_size = n_boards * H; if (out_size < 1) out_size = 1;

    float *d_arena = nullptr, *d_reach = nullptr, *d_out = nullptr;
    uint16_t *d_os = nullptr, *d_hs = nullptr;
    e = cudaMalloc(&d_arena, sizeof(float) * arena_floats);                 if (e) goto done;
    e = cudaMemset(d_arena, 0x3f, sizeof(float) * arena_floats);            if (e) goto done; // 任意非零 bit pattern
    e = cudaMalloc(&d_reach, sizeof(float) * V);                            if (e) goto done;
    e = cudaMemset(d_reach, 0x3e, sizeof(float) * V);                       if (e) goto done;
    e = cudaMalloc(&d_os, sizeof(uint16_t) * V);                            if (e) goto done;
    e = cudaMemset(d_os, 0, sizeof(uint16_t) * V);                          if (e) goto done;
    e = cudaMalloc(&d_hs, sizeof(uint16_t) * H);                            if (e) goto done;
    e = cudaMemset(d_hs, 0, sizeof(uint16_t) * H);                          if (e) goto done;
    e = cudaMalloc(&d_out, sizeof(float) * out_size);                       if (e) goto done;

    {
        int block = 256, bpsm = 0;
        size_t smem = (size_t)V * sizeof(float) + (size_t)V * sizeof(uint16_t); // per-terminal reach+opp_str 快取
        // 占用率查詢用代表 kfn(mode 0/1 各自;mode 2/3 用 K-block f32 變體)。
        void* kfn = (mode == 2) ? (void*)bench_dense_tpr_kblock<float, 4>
                  : (mode == 3) ? (void*)bench_dense_tpr_kblock<float, 8>
                  : mode        ? (f32acc ? (void*)bench_dense_tpr_t<float>      : (void*)bench_dense_tpr_t<double>)
                                : (f32acc ? (void*)bench_dense_terminal_t<float> : (void*)bench_dense_terminal_t<double>);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bpsm, kfn, block, smem);
        int grid = bpsm * prop.multiProcessorCount; if (grid < 1) grid = 1;
        #define BENCH_ARGS d_arena, d_reach, d_os, d_hs, d_out, H, V, n_terminals, n_boards, hv, out_size, use_arena, grouped
        #define BENCH_LAUNCH() do { \
            if (mode == 2)      bench_dense_tpr_kblock<float, 4><<<grid, block, smem>>>(BENCH_ARGS); \
            else if (mode == 3) bench_dense_tpr_kblock<float, 8><<<grid, block, smem>>>(BENCH_ARGS); \
            else if (mode)    { if (f32acc) bench_dense_tpr_t<float> <<<grid, block, smem>>>(BENCH_ARGS); else bench_dense_tpr_t<double> <<<grid, block, smem>>>(BENCH_ARGS); } \
            else              { if (f32acc) bench_dense_terminal_t<float><<<grid, block, smem>>>(BENCH_ARGS); else bench_dense_terminal_t<double><<<grid, block, smem>>>(BENCH_ARGS); } \
        } while (0)
        // 暖機
        BENCH_LAUNCH();
        e = cudaDeviceSynchronize(); if (e) goto done;
        cudaEvent_t t0, t1; cudaEventCreate(&t0); cudaEventCreate(&t1);
        cudaEventRecord(t0);
        for (int r = 0; r < reps; r++) BENCH_LAUNCH();
        cudaEventRecord(t1); cudaEventSynchronize(t1);
        #undef BENCH_LAUNCH
        float ms = 0; cudaEventElapsedTime(&ms, t0, t1);
        cudaEventDestroy(t0); cudaEventDestroy(t1);
        e = cudaGetLastError();
        if (out_ms) *out_ms = (double)ms / (reps > 0 ? reps : 1);
    }
done:
    cudaFree(d_arena); cudaFree(d_reach); cudaFree(d_os); cudaFree(d_hs); cudaFree(d_out);
    return (int)e;
}

// ─────────────────────────────────────────────────────────────────────────────
// M1b:dense 終端**正確性** harness(獨立於 wave;對 CPU evaluate_*_bunching 對拍)。
//   單板 thread-per-hero-row + transposed arena `arena_t[v*H + h]`(M0 證 coalesced)。
//   - FOLD:    cfv[h] = payoff · Σ_v reach[v]·arena_t[v*H+h]
//   - SHOWDOWN: cfv[h] =          Σ_v reach[v]·arena_t[v*H+h]·z(z=win/lose/0,依 opp_str[v] vs hero_str[h])
//   被公牌阻擋的英雄手(off[h]==0)其 arena 整列為 0 → cfv=0(自動,無需顯式 mask)。
//   <Acc>:f64=證 kernel 數學/佈局正確(對 CPU f64 ~1e-6);f32=量消費級 Blackwell f32-acc 精度成本(供 M2 容差預算)。
template <typename Acc>
__global__ void dense_terminal_eval_k(
    const float* __restrict__ arena_t, const float* __restrict__ reach,
    const uint16_t* __restrict__ opp_str, const uint16_t* __restrict__ hero_str,
    float* __restrict__ cfv, int H, int V, int is_fold,
    float payoff, float win, float lose)
{
    extern __shared__ char smem[];
    float* s_reach = (float*)smem;
    uint16_t* s_os = (uint16_t*)(s_reach + V);
    for (int v = (int)threadIdx.x; v < V; v += (int)blockDim.x) { s_reach[v] = reach[v]; s_os[v] = opp_str[v]; }
    __syncthreads();
    for (int h = (int)threadIdx.x; h < H; h += (int)blockDim.x) {  // grid-stride(H 可超 blockDim)
        uint16_t hs = hero_str[h];
        Acc acc = (Acc)0;
        if (is_fold) {
            for (int v = 0; v < V; v++) acc += (Acc)(s_reach[v] * arena_t[(size_t)v * H + h]);
            cfv[h] = (float)(acc * (Acc)payoff);
        } else {
            for (int v = 0; v < V; v++) {
                uint16_t os = s_os[v];
                float z = (os < hs) ? win : ((os > hs) ? lose : 0.0f);
                acc += (Acc)(s_reach[v] * arena_t[(size_t)v * H + h] * z);
            }
            cfv[h] = (float)acc;
        }
    }
}

// M1b FFI:上傳單板 transposed arena + reach/strength,跑 dense 終端,回傳 per-hero CFV。
//   主機端佈局須與 SlabGame::build_bunching_arena_transposed 一致(arena_t[v*H+h]、reach/opp_str len=V、hero_str len=H)。
//   回傳 0=成功;非 0 = cudaError_t。f32acc!=0 → f32 累加,否則 f64。
extern "C" int slab_dense_terminal_eval(
    int H, int V, int is_fold, int f32acc,
    const float* arena_t, const float* reach,
    const uint16_t* opp_str, const uint16_t* hero_str,
    float payoff, float win, float lose,
    float* cfv_out)
{
    if (H <= 0 || V <= 0) return 996;
    cudaError_t e;
    float *d_arena = nullptr, *d_reach = nullptr, *d_cfv = nullptr;
    uint16_t *d_os = nullptr, *d_hs = nullptr;
    size_t hv = (size_t)V * (size_t)H;
    e = cudaMalloc(&d_arena, sizeof(float) * hv);                                              if (e) goto done;
    e = cudaMemcpy(d_arena, arena_t, sizeof(float) * hv, cudaMemcpyHostToDevice);              if (e) goto done;
    e = cudaMalloc(&d_reach, sizeof(float) * (size_t)V);                                       if (e) goto done;
    e = cudaMemcpy(d_reach, reach, sizeof(float) * (size_t)V, cudaMemcpyHostToDevice);         if (e) goto done;
    e = cudaMalloc(&d_os, sizeof(uint16_t) * (size_t)V);                                       if (e) goto done;
    e = cudaMemcpy(d_os, opp_str, sizeof(uint16_t) * (size_t)V, cudaMemcpyHostToDevice);       if (e) goto done;
    e = cudaMalloc(&d_hs, sizeof(uint16_t) * (size_t)H);                                       if (e) goto done;
    e = cudaMemcpy(d_hs, hero_str, sizeof(uint16_t) * (size_t)H, cudaMemcpyHostToDevice);      if (e) goto done;
    e = cudaMalloc(&d_cfv, sizeof(float) * (size_t)H);                                         if (e) goto done;
    {
        int block = 256;
        size_t smem = (size_t)V * sizeof(float) + (size_t)V * sizeof(uint16_t);
        if (f32acc)
            dense_terminal_eval_k<float> <<<1, block, smem>>>(d_arena, d_reach, d_os, d_hs, d_cfv, H, V, is_fold, payoff, win, lose);
        else
            dense_terminal_eval_k<double><<<1, block, smem>>>(d_arena, d_reach, d_os, d_hs, d_cfv, H, V, is_fold, payoff, win, lose);
        e = cudaGetLastError();          if (e) goto done;
        e = cudaDeviceSynchronize();     if (e) goto done;
    }
    e = cudaMemcpy(cfv_out, d_cfv, sizeof(float) * (size_t)H, cudaMemcpyDeviceToHost);
done:
    cudaFree(d_arena); cudaFree(d_reach); cudaFree(d_os); cudaFree(d_hs); cudaFree(d_cfv);
    return (int)e;
}

// 解庫優化診斷:量 rcfr_persistent_wave 的占用率(blocks/SM)+ smem/暫存器限制 →
//   判終端相是 latency/占用-bound(低占用、有 headroom)還是 compute-saturated。block=256。
extern "C" int slab_river_wave_occupancy(
    uint32_t sd_cap,
    int* out_bpsm, int* out_static_smem_bytes, int* out_regs, int* out_sm_count,
    int* out_dynamic_smem_bytes, int* out_total_smem_bytes, int* out_grid_x,
    int* out_shared_block_limit, int* out_limiter_mask)
{
    int dev; cudaDeviceProp prop;
    if (cudaGetDevice(&dev)) return 993;
    if (cudaGetDeviceProperties(&prop, dev)) return 993;
    int block = 256, bpsm = 0;  // 診斷查 f32 實例(與歷史數字可比;Part 3 fp16 為 opt-in,不改此診斷基準)
    cudaFuncAttributes attr;
    if (cudaFuncGetAttributes(&attr, (void*)rcfr_persistent_wave<float>)) return 993;
    size_t dynamic_bytes = 0;
    cudaError_t e = showdown_dynamic_shared_bytes(sd_cap, prop, &dynamic_bytes);
    if (e) return (int)e;
    uint32_t total_bytes = 0;
    e = showdown_total_shared_bytes(
        static_cast<uint32_t>(attr.sharedSizeBytes), dynamic_bytes, prop, &total_bytes);
    if (e) return (int)e;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &bpsm, (void*)rcfr_persistent_wave<float>, block, dynamic_bytes)) return 993;
    const uint32_t thread_limit = static_cast<uint32_t>(prop.maxThreadsPerMultiProcessor / block);
    const uint32_t register_limit = attr.numRegs > 0
        ? static_cast<uint32_t>(prop.regsPerMultiprocessor / (attr.numRegs * block))
        : thread_limit;
    const uint32_t shared_limit = total_bytes > 0
        ? static_cast<uint32_t>(prop.sharedMemPerMultiprocessor / total_bytes)
        : thread_limit;
    const uint32_t min_limit = std::min(thread_limit, std::min(register_limit, shared_limit));
    const int grid = std::max(1, bpsm * prop.multiProcessorCount);
    if (out_bpsm) *out_bpsm = bpsm;
    if (out_static_smem_bytes) *out_static_smem_bytes = (int)attr.sharedSizeBytes;
    if (out_regs) *out_regs = attr.numRegs;
    if (out_sm_count) *out_sm_count = prop.multiProcessorCount;
    if (out_dynamic_smem_bytes) *out_dynamic_smem_bytes = (int)dynamic_bytes;
    if (out_total_smem_bytes) *out_total_smem_bytes = (int)total_bytes;
    if (out_grid_x) *out_grid_x = grid;
    if (out_shared_block_limit) *out_shared_block_limit = (int)shared_limit;
    if (out_limiter_mask) *out_limiter_mask =
        (min_limit == thread_limit ? 1 : 0)
        | (min_limit == register_limit ? 2 : 0)
        | (min_limit == shared_limit ? 4 : 0);
    return 0;
}
