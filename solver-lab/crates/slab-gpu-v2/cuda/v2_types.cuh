#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

static constexpr uint8_t NODE_FLAG_TERMINAL = 1u << 0;
static constexpr uint8_t NODE_FLAG_FOLD     = 1u << 1;
static constexpr uint8_t NODE_FLAG_CHANCE   = 1u << 2;

static constexpr uint32_t V2_MAX_ACTIONS = 16u;

static constexpr uint8_t ALGO_DCFR_PLUS        = 0u;
static constexpr uint8_t ALGO_PDCFR_PLUS       = 1u;
static constexpr uint8_t ALGO_PDCFR_PLUS_REACH = 2u;

struct NodeV2 {
    int32_t  amount;
    uint32_t children_start;
    uint32_t strat_offset;
    uint16_t num_actions;
    uint8_t  player;
    uint8_t  flags;
    uint8_t  cf;
    uint8_t  river_card;
    uint16_t _pad0;
};

struct StrengthItemV2 {
    uint16_t strength;
    uint16_t index;
};

struct HeroBoundV2 {
    uint16_t lo_a;
    uint16_t lo_b;
    uint16_t lower0;
    uint16_t upper0;
    uint16_t lower1;
    uint16_t upper1;
};

struct SpotDescV2 {
    uint32_t node_off;
    uint32_t num_nodes;
    uint32_t topo_off;
    uint32_t level_off;
    uint32_t num_levels;
    uint32_t root_index;

    uint32_t term_off;
    uint32_t num_terminals;

    uint32_t strat_off;
    uint32_t strat_len;

    uint32_t scratch_off;
    uint32_t stride;

    uint32_t h0;
    uint32_t h1;
    int32_t  starting_pot;
    uint32_t _pad_comb;
    double   num_combinations;

    uint32_t iw0_off;
    uint32_t iw1_off;

    uint32_t cards0_off;
    uint32_t cards1_off;
    uint32_t same0_off;
    uint32_t same1_off;

    uint32_t turn_valid_off[2];
    uint32_t turn_valid_len[2];

    uint32_t river_slot_off;      // 52 uint8_t entries: river_card -> slot (0xFF unused)
    uint32_t num_river_boards;

    uint32_t river_valid_hdr_off[2]; // (num_river_boards + 1) uint32_t offsets into river_valid
    uint32_t river_valid_base[2];

    uint32_t sr_hdr_off[2];          // (num_river_boards + 1) uint32_t offsets into sr & hero_bounds
    uint32_t sr_base[2];
    uint32_t hero_bounds_base[2];

    uint32_t bucket_hdr_off[2];      // num_river_boards * 53 uint32_t offsets into bucket_opp_hand
    uint32_t bucket_opp_base[2];

    uint32_t turn_bucket_hdr_off[2]; // 53 uint32_t offsets into turn_bucket_opp_hand
    uint32_t turn_bucket_opp_base[2];

    uint32_t iso_rep_off;
    uint32_t iso_len;
    uint32_t iso_perm_off;

    uint32_t out_cfv0_off;
    uint32_t out_cfv1_off;
    uint32_t _pad_end;
};

static_assert(sizeof(SpotDescV2) == 216, "SpotDescV2 ABI size mismatch");

struct BatchBuffersV2 {
    const SpotDescV2*     descs;
    uint32_t              num_spots;
    uint32_t              total_nodes;
    uint32_t              total_topo;
    uint32_t              total_levels;
    uint32_t              total_terms;
    uint64_t              total_strat_elems;
    uint64_t              total_scratch_elems;

    const NodeV2*         nodes;
    const uint32_t*       topo;
    const uint32_t*       level_start;
    const uint32_t*       term_ids;

    const float*          iw;
    uint32_t              total_iw;

    const uint8_t*        cards;
    uint32_t              total_cards;

    const uint16_t*       same_hand;
    uint32_t              total_same_hand;

    const uint16_t*       turn_valid;
    uint32_t              total_turn_valid;

    const uint8_t*        river_slots;
    uint32_t              total_river_slots;

    const uint32_t*       river_valid_hdr;
    uint32_t              total_river_valid_hdr;
    const uint16_t*       river_valid;
    uint32_t              total_river_valid;

    const uint32_t*       sr_hdr;
    uint32_t              total_sr_hdr;
    const StrengthItemV2* sr;
    uint32_t              total_sr;
    const HeroBoundV2*    hero_bounds;
    uint32_t              total_hero_bounds;

    const uint32_t*       bucket_hdr;
    uint32_t              total_bucket_hdr;
    const uint16_t*       bucket_opp_hand;
    uint32_t              total_bucket_opp_hand;

    const uint32_t*       turn_bucket_hdr;
    uint32_t              total_turn_bucket_hdr;
    const uint16_t*       turn_bucket_opp_hand;
    uint32_t              total_turn_bucket_opp_hand;

    const uint16_t*       iso_rep;
    uint32_t              total_iso_rep;
    const uint16_t*       iso_perm;
    uint32_t              total_iso_perm;

    const float*          discount;
    uint32_t              n_iters;
    uint32_t              max_m;
    uint32_t              block_threads;
    uint8_t               use_bf16_cf;
    uint8_t               algo;
    uint16_t              _pad_flags;
    uint32_t              total_out_cfv;
    uint32_t              target_chunk_ms;
    uint32_t              yield_ms;
};

struct BatchTimingV2 {
    float h2d_ms;
    float kernel_ms;
    float d2h_ms;
};

struct GpuV2DeviceInfo {
    char     name[128];
    int32_t  device_id;
    int32_t  cc_major;
    int32_t  cc_minor;
    int32_t  sm_count;
    int32_t  max_threads_per_sm;
    int32_t  regs_per_sm;
    int32_t  max_smem_per_block;
    int32_t  max_smem_per_block_optin;
    int32_t  l2_cache_bytes;
    int32_t  kernel_exec_timeout_enabled;
    int32_t  tcc_driver;
    int32_t  driver_version;
    int32_t  runtime_version;
    int32_t  _pad0;
    uint64_t total_vram_bytes;
    uint64_t free_vram_bytes;
};

static_assert(sizeof(GpuV2DeviceInfo) == 200, "GpuV2DeviceInfo ABI size mismatch");

template <typename CF>
__device__ __forceinline__ float cf_load(const CF* ptr, size_t idx);

template <>
__device__ __forceinline__ float cf_load<float>(const float* ptr, size_t idx) {
    return ptr[idx];
}

template <>
__device__ __forceinline__ float cf_load<__nv_bfloat16>(const __nv_bfloat16* ptr, size_t idx) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    return __bfloat162float(ptr[idx]);
#else
    return 0.0f;
#endif
}

template <typename CF>
__device__ __forceinline__ void cf_store(CF* ptr, size_t idx, float val);

template <>
__device__ __forceinline__ void cf_store<float>(float* ptr, size_t idx, float val) {
    ptr[idx] = val;
}

template <>
__device__ __forceinline__ void cf_store<__nv_bfloat16>(__nv_bfloat16* ptr, size_t idx, float val) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    ptr[idx] = __float2bfloat16(val);
#else
    (void)ptr;
    (void)idx;
    (void)val;
#endif
}
