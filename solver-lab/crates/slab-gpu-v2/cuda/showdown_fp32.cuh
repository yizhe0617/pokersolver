#pragma once

#include "v2_types.cuh"

// Warp-per-terminal showdown evaluation (for max_m <= 256, 0 __syncthreads()).
template <typename CF, typename ACC>
__device__ __forceinline__ void showdown_warp(
    const NodeV2& nd,
    const CF* cfr_row,
    CF* cfv_row,
    const SpotDescV2& sd,
    const uint8_t* river_slots,
    const uint32_t* sr_hdr,
    const StrengthItemV2* sr,
    const HeroBoundV2* hero_bounds,
    const uint32_t* bucket_hdr,
    const uint16_t* bucket_opp_hand,
    const uint8_t* cards,
    int pass_player,
    ACC* w_pref,     // per-warp smem: max_m elements
    ACC* w_card_cfr  // per-warp smem: 2 * max_m elements
) {
    const int hero = pass_player;
    const int opp  = pass_player ^ 1;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t H_hero = (hero == 0) ? sd.h0 : sd.h1;

    for (uint32_t h = lane; h < H_hero; h += 32u) {
        cf_store<CF>(cfv_row, h, 0.0f);
    }

    const uint8_t slot = river_slots[sd.river_slot_off + nd.river_card];
    if (slot == 0xFF) {
        __syncwarp();
        return;
    }

    const uint32_t h_off = sr_hdr[sd.sr_hdr_off[hero] + slot];
    const uint32_t Hh    = sr_hdr[sd.sr_hdr_off[hero] + slot + 1u] - h_off;
    const uint32_t o_off = sr_hdr[sd.sr_hdr_off[opp] + slot];
    const uint32_t M     = sr_hdr[sd.sr_hdr_off[opp] + slot + 1u] - o_off;

    if (Hh == 0u || M == 0u) {
        __syncwarp();
        return;
    }

    const StrengthItemV2* sh = sr + sd.sr_base[hero] + h_off;
    const StrengthItemV2* so = sr + sd.sr_base[opp] + o_off;
    const HeroBoundV2* hb_ptr = hero_bounds + sd.hero_bounds_base[hero] + h_off;

    const uint32_t* b_off = bucket_hdr + sd.bucket_hdr_off[opp] + (uint32_t)slot * 53u;
    const uint32_t base_off = b_off[0];
    const uint16_t* opp_bucket_hands = bucket_opp_hand + sd.bucket_opp_base[opp] + base_off;

    // 1. Load opponent CF-reach in strength order
    for (uint32_t i = lane; i < M; i += 32u) {
        w_pref[i] = (ACC)cf_load<CF>(cfr_row, so[i].index);
    }
    __syncwarp();

    // 2. Single-warp chunked inclusive scan across w_pref[0..M)
    const uint32_t chunk = (M + 31u) >> 5;
    const uint32_t lo = lane * chunk;
    const uint32_t hi = (lo + chunk < M) ? (lo + chunk) : M;

    ACC t_sum = (ACC)0.0;
    for (uint32_t i = lo; i < hi; i++) {
        t_sum += w_pref[i];
        w_pref[i] = t_sum;
    }
    ACC w_val = t_sum;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        ACC up = __shfl_up_sync(0xFFFFFFFFu, w_val, d);
        if ((int)lane >= d) {
            w_val += up;
        }
    }
    const ACC excl = w_val - t_sum;
    for (uint32_t i = lo; i < hi; i++) {
        w_pref[i] += excl;
    }
    __syncwarp();

    // 3. Load card-bucketed opponent CF-reach (2*M entries)
    const uint32_t m2 = 2u * M;
    for (uint32_t k = lane; k < m2; k += 32u) {
        w_card_cfr[k] = (ACC)cf_load<CF>(cfr_row, opp_bucket_hands[k]);
    }
    __syncwarp();

    // 4. Per-card bucket inclusive prefix sum across 52 cards (32 lanes)
    for (uint32_t c = lane; c < 52u; c += 32u) {
        const uint32_t begin = b_off[c] - base_off;
        const uint32_t end   = b_off[c + 1u] - base_off;
        ACC running = (ACC)0.0;
        for (uint32_t k = begin; k < end; k++) {
            running += w_card_cfr[k];
            w_card_cfr[k] = running;
        }
    }
    __syncwarp();

    // 5. O(1) hero showdown query
    const ACC sum_all = w_pref[M - 1u];
    const ACC half_pot = (ACC)0.5 * ((ACC)sd.starting_pot + (ACC)2.0 * (ACC)nd.amount);
    const ACC amount_win = half_pot / (ACC)sd.num_combinations;
    const ACC amount_lose = -amount_win;
    const uint8_t* cards_hero = cards + ((hero == 0) ? sd.cards0_off : sd.cards1_off);

    for (uint32_t hp = lane; hp < Hh; hp += 32u) {
        const HeroBoundV2 hb = hb_ptr[hp];
        const uint16_t hh = sh[hp].index;
        const uint8_t hc1 = cards_hero[2u * hh];
        const uint8_t hc2 = cards_hero[2u * hh + 1u];

        const ACC win_sum_all = (hb.lo_a > 0u) ? w_pref[hb.lo_a - 1u] : (ACC)0.0;
        const ACC le_sum      = (hb.lo_b > 0u) ? w_pref[hb.lo_b - 1u] : (ACC)0.0;
        const ACC lose_sum_all = sum_all - le_sum;

        ACC bw = (ACC)0.0;
        ACC bs = (ACC)0.0;
        {
            const uint32_t begin = b_off[hc1] - base_off;
            const uint32_t end   = b_off[hc1 + 1u] - base_off;
            if (end > begin) {
                const ACC total   = w_card_cfr[end - 1u];
                const ACC below   = (hb.lower0 > 0u) ? w_card_cfr[begin + hb.lower0 - 1u] : (ACC)0.0;
                const ACC through = (hb.upper0 > 0u) ? w_card_cfr[begin + hb.upper0 - 1u] : (ACC)0.0;
                bw += below;
                bs += total - through;
            }
        }
        {
            const uint32_t begin = b_off[hc2] - base_off;
            const uint32_t end   = b_off[hc2 + 1u] - base_off;
            if (end > begin) {
                const ACC total   = w_card_cfr[end - 1u];
                const ACC below   = (hb.lower1 > 0u) ? w_card_cfr[begin + hb.lower1 - 1u] : (ACC)0.0;
                const ACC through = (hb.upper1 > 0u) ? w_card_cfr[begin + hb.upper1 - 1u] : (ACC)0.0;
                bw += below;
                bs += total - through;
            }
        }

        const ACC win  = win_sum_all - bw;
        const ACC lose = lose_sum_all - bs;
        cf_store<CF>(cfv_row, hh, (float)(amount_win * win + amount_lose * lose));
    }
    __syncwarp();
}

// Block-per-terminal showdown evaluation (for max_m > 256).
template <typename CF, typename ACC, int BLOCK_THREADS>
__device__ __forceinline__ void showdown_block(
    const NodeV2& nd,
    const CF* cfr_row,
    CF* cfv_row,
    const SpotDescV2& sd,
    const uint8_t* river_slots,
    const uint32_t* sr_hdr,
    const StrengthItemV2* sr,
    const HeroBoundV2* hero_bounds,
    const uint32_t* bucket_hdr,
    const uint16_t* bucket_opp_hand,
    const uint8_t* cards,
    int pass_player,
    ACC* s_pref,     // dynamic shared: at least max_m elements
    ACC* s_card_cfr, // dynamic shared: at least 2 * max_m elements
    ACC* s_warp      // static shared: at least 8 elements
) {
    const int hero = pass_player;
    const int opp  = pass_player ^ 1;
    const uint32_t tid = threadIdx.x;
    const uint32_t H_hero = (hero == 0) ? sd.h0 : sd.h1;

    for (uint32_t h = tid; h < H_hero; h += (uint32_t)BLOCK_THREADS) {
        cf_store<CF>(cfv_row, h, 0.0f);
    }

    const uint8_t slot = river_slots[sd.river_slot_off + nd.river_card];
    if (slot == 0xFF) {
        __syncthreads();
        return;
    }

    const uint32_t h_off = sr_hdr[sd.sr_hdr_off[hero] + slot];
    const uint32_t Hh    = sr_hdr[sd.sr_hdr_off[hero] + slot + 1u] - h_off;
    const uint32_t o_off = sr_hdr[sd.sr_hdr_off[opp] + slot];
    const uint32_t M     = sr_hdr[sd.sr_hdr_off[opp] + slot + 1u] - o_off;

    if (Hh == 0u || M == 0u) {
        __syncthreads();
        return;
    }

    const StrengthItemV2* sh = sr + sd.sr_base[hero] + h_off;
    const StrengthItemV2* so = sr + sd.sr_base[opp] + o_off;
    const HeroBoundV2* hb_ptr = hero_bounds + sd.hero_bounds_base[hero] + h_off;

    const uint32_t* b_off = bucket_hdr + sd.bucket_hdr_off[opp] + (uint32_t)slot * 53u;
    const uint32_t base_off = b_off[0];
    const uint16_t* opp_bucket_hands = bucket_opp_hand + sd.bucket_opp_base[opp] + base_off;

    // 1. Load opponent CF-reach in strength order into shared s_pref[0..M)
    for (uint32_t i = tid; i < M; i += (uint32_t)BLOCK_THREADS) {
        s_pref[i] = (ACC)cf_load<CF>(cfr_row, so[i].index);
    }
    __syncthreads();

    // 2. Chunked warp-shuffle inclusive scan across s_pref[0..M)
    const uint32_t chunk = (M + (uint32_t)BLOCK_THREADS - 1u) / (uint32_t)BLOCK_THREADS;
    const uint32_t lo = tid * chunk;
    const uint32_t hi = (lo + chunk < M) ? (lo + chunk) : M;

    ACC t_sum = (ACC)0.0;
    for (uint32_t i = lo; i < hi; i++) {
        t_sum += s_pref[i];
        s_pref[i] = t_sum;
    }

    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    ACC w_val = t_sum;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        ACC up = __shfl_up_sync(0xFFFFFFFFu, w_val, d);
        if ((int)lane >= d) {
            w_val += up;
        }
    }
    if (lane == 31u) {
        s_warp[warp] = w_val;
    }
    __syncthreads();

    constexpr uint32_t NUM_WARPS = (uint32_t)BLOCK_THREADS >> 5;
    if (warp == 0u && tid < NUM_WARPS) {
        ACC x = s_warp[tid];
        const unsigned mask = (1u << NUM_WARPS) - 1u;
        #pragma unroll
        for (int d = 1; d < (int)NUM_WARPS; d <<= 1) {
            ACC up = __shfl_up_sync(mask, x, d);
            if ((int)lane >= d) {
                x += up;
            }
        }
        s_warp[tid] = x;
    }
    __syncthreads();

    const ACC block_excl = ((warp > 0u) ? s_warp[warp - 1u] : (ACC)0.0) + (w_val - t_sum);
    for (uint32_t i = lo; i < hi; i++) {
        s_pref[i] += block_excl;
    }
    __syncthreads();

    // 3. Load card-bucketed opponent CF-reach (2*M entries) into shared s_card_cfr
    const uint32_t m2 = 2u * M;
    for (uint32_t k = tid; k < m2; k += (uint32_t)BLOCK_THREADS) {
        s_card_cfr[k] = (ACC)cf_load<CF>(cfr_row, opp_bucket_hands[k]);
    }
    __syncthreads();

    // 4. Per-card bucket inclusive prefix sum
    if (tid < 52u) {
        const uint32_t begin = b_off[tid] - base_off;
        const uint32_t end   = b_off[tid + 1u] - base_off;
        ACC running = (ACC)0.0;
        for (uint32_t k = begin; k < end; k++) {
            running += s_card_cfr[k];
            s_card_cfr[k] = running;
        }
    }
    __syncthreads();

    // 5. O(1) hero showdown query
    const ACC sum_all = s_pref[M - 1u];
    const ACC half_pot = (ACC)0.5 * ((ACC)sd.starting_pot + (ACC)2.0 * (ACC)nd.amount);
    const ACC amount_win = half_pot / (ACC)sd.num_combinations;
    const ACC amount_lose = -amount_win;
    const uint8_t* cards_hero = cards + ((hero == 0) ? sd.cards0_off : sd.cards1_off);

    for (uint32_t hp = tid; hp < Hh; hp += (uint32_t)BLOCK_THREADS) {
        const HeroBoundV2 hb = hb_ptr[hp];
        const uint16_t hh = sh[hp].index;
        const uint8_t hc1 = cards_hero[2u * hh];
        const uint8_t hc2 = cards_hero[2u * hh + 1u];

        const ACC win_sum_all = (hb.lo_a > 0u) ? s_pref[hb.lo_a - 1u] : (ACC)0.0;
        const ACC le_sum      = (hb.lo_b > 0u) ? s_pref[hb.lo_b - 1u] : (ACC)0.0;
        const ACC lose_sum_all = sum_all - le_sum;

        ACC bw = (ACC)0.0;
        ACC bs = (ACC)0.0;

        {
            const uint32_t begin = b_off[hc1] - base_off;
            const uint32_t end   = b_off[hc1 + 1u] - base_off;
            if (end > begin) {
                const ACC total   = s_card_cfr[end - 1u];
                const ACC below   = (hb.lower0 > 0u) ? s_card_cfr[begin + hb.lower0 - 1u] : (ACC)0.0;
                const ACC through = (hb.upper0 > 0u) ? s_card_cfr[begin + hb.upper0 - 1u] : (ACC)0.0;
                bw += below;
                bs += total - through;
            }
        }
        {
            const uint32_t begin = b_off[hc2] - base_off;
            const uint32_t end   = b_off[hc2 + 1u] - base_off;
            if (end > begin) {
                const ACC total   = s_card_cfr[end - 1u];
                const ACC below   = (hb.lower1 > 0u) ? s_card_cfr[begin + hb.lower1 - 1u] : (ACC)0.0;
                const ACC through = (hb.upper1 > 0u) ? s_card_cfr[begin + hb.upper1 - 1u] : (ACC)0.0;
                bw += below;
                bs += total - through;
            }
        }

        const ACC win  = win_sum_all - bw;
        const ACC lose = lose_sum_all - bs;
        cf_store<CF>(cfv_row, hh, (float)(amount_win * win + amount_lose * lose));
    }
    __syncthreads();
}
